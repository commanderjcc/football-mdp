"""One-play zero-sum decision uncertainty; no fitted artifacts are changed.

uv run --with matplotlib python scripts/kernel/decision_uncertainty.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from football_transition.core.dataset import DEFENSE, OFFENSE
from football_transition.core.rules import GameState, apply_outcome
from football_transition.kernel import data
from football_transition.kernel.sampler import integer_pmf, rules_action
from football_transition.transition.kernel import legal_outcome

STATES = (
    ("third_and_5", "3rd & 5 · own 35", 65, 3, 5, 5),
    ("third_and_10", "3rd & 10 · midfield", 50, 3, 10, 10),
    ("goal_from_8", "2nd & goal · opponent 8", 8, 2, 8, 8),
    ("chunk_play", "Two-minute chunk · own 25", 75, 1, 10, 15),
)
SCENARIOS = ("baseline", "no_prevent", "prevent_p05", "prevent_p95", "deattenuated_bound")
LABELS = ("Shipped posterior", "Prevent removed", "Prevent at 5th percentile",
          "Prevent at 95th percentile", "De-attenuation bound")
SUPPORT_TOL = 1e-7


def solve_game(a: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Maximizing row / minimizing column strategies, with deterministic tie handling.

    After solving the LP, the first saddle in row-major order is selected if
    one exists. Otherwise fixed action order and HiGHS dual simplex choose an optimal vertex (no perturbation
    or random tie breaking). The chosen support need not be uniquely identified.
    """
    m, n = a.shape
    row = linprog(np.r_[np.zeros(m), -1.], A_ub=np.c_[-a.T, np.ones(n)], b_ub=np.zeros(n),
                  A_eq=[np.r_[np.ones(m), 0.]], b_eq=[1.], bounds=[(0., None)] * m + [(None, None)],
                  method="highs-ds")
    if not row.success:
        raise RuntimeError(f"Equilibrium LP failed: {row.message}")
    # Inequality dual multipliers are the minimizing player's equilibrium.
    p, q = np.maximum(row.x[:-1], 0), np.maximum(-row.ineqlin.marginals, 0)
    p, q = p / p.sum(), q / q.sum()
    saddles = np.argwhere((a >= a.max(axis=0) - 1e-12) & (a <= a.min(axis=1)[:, None] + 1e-12))
    if len(saddles):
        i, j = saddles[0]
        p, q = np.eye(m)[i], np.eye(n)[j]
    gap = float(np.max(a @ q) - np.min(p @ a))
    if gap > 1e-7:
        raise RuntimeError(f"Equilibrium exploitability gap {gap}")
    return float(p @ a @ q), p, q


def payoff_draws(post: dict[str, np.ndarray], state: tuple) -> np.ndarray:
    """Integrate the rules-scored ordinary-play integer law, without simulation noise.

    Incompletions, sacks and turnovers cannot earn any of these positive-gain
    objectives. Conjugate timing/OOB/return parameters therefore integrate out.
    """
    key, _, y, down, need, threshold = state
    snap = GameState("O", "D", y, down=down, yards_to_go=need, quarter=2, seconds_remaining=120)
    reward = []
    for g in data.GAIN_GRID:
        outcome = legal_outcome(snap, "normal", float(g))
        nxt = apply_outcome(snap, rules_action("short", outcome), outcome, elapsed_seconds=0)
        td = nxt.offense_score == 6
        converted = nxt.offense == snap.offense and nxt.phase == "scrimmage" and nxt.down == 1
        reward.append(td if key == "goal_from_8" else
                      td or (converted if key.startswith("third") else outcome.gain >= threshold))
    band = int(data.band_of(y))
    pmf = integer_pmf(post["gain"][:, :, :, band], data.N_BINS)
    return post["mech"][:, :, :, band, 0] * (pmf @ np.asarray(reward, dtype=float))


def scenarios(a: np.ndarray, slope: float) -> dict[str, np.ndarray]:
    out = {"baseline": a, "no_prevent": a[:, :, 1:]}
    for percentile, name in ((5, "prevent_p05"), (95, "prevent_p95")):
        pinned = a.copy()
        pinned[:, :, 0] = np.percentile(a[:, :, 0], percentile, axis=0)
        out[name] = pinned
    center = a.mean(axis=2, keepdims=True)
    out["deattenuated_bound"] = np.clip(center + (a - center) / slope, 0, 1)
    return out


def interval(x: np.ndarray) -> dict:
    lo, median, hi = np.percentile(x, [5, 50, 95], axis=0)
    return {"median": median.tolist(), "lo": lo.tolist(), "hi": hi.tolist()}


def best_responses(a: np.ndarray, p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # numpy's first index resolves exact ties in the documented call order.
    row, col = a @ q, p @ a
    return (np.argmax(row >= row.max(axis=-1, keepdims=True) - 1e-10, axis=-1),
            np.argmax(col <= col.min(axis=-1, keepdims=True) + 1e-10, axis=-1))


def analyze(a: np.ndarray, reference: tuple | None = None) -> tuple[dict, dict]:
    mean = a.mean(axis=0)
    value, p, q = solve_game(mean)
    ref_p, ref_q = (p, q) if reference is None else reference
    baseline_o, baseline_d = best_responses(mean, p, q)
    solved = [solve_game(draw) for draw in a]
    values = np.array([s[0] for s in solved])
    offense, defense = np.array([s[1] for s in solved]), np.array([s[2] for s in solved])
    br_o, br_d = best_responses(a, p, q)
    flip_o = np.any((offense > SUPPORT_TOL) != (p > SUPPORT_TOL), axis=1)
    flip_d = np.any((defense > SUPPORT_TOL) != (q > SUPPORT_TOL), axis=1)
    summary = {
        "mean_matrix": mean.tolist(), "posterior_mean_equilibrium": {
            "value": value, "offense": p.tolist(), "defense": q.tolist(),
            "pure_best_response_offense": int(baseline_o), "pure_best_response_defense": int(baseline_d)},
        "value": interval(values), "offense": interval(offense), "defense": interval(defense),
        "posterior_mean_strategy_regret_offense": interval(np.maximum(values - (p @ a).min(axis=1), 0)),
        "posterior_mean_strategy_regret_defense": interval(np.maximum((a @ q).max(axis=1) - values, 0)),
        "support_probability_offense": (offense > SUPPORT_TOL).mean(axis=0).tolist(),
        "support_probability_defense": (defense > SUPPORT_TOL).mean(axis=0).tolist(),
        "flip_rate": {
            "offense_support": float(flip_o.mean()), "defense_support": float(flip_d.mean()),
            "either_support": float((flip_o | flip_d).mean()),
            "offense_pure_best_response": float(np.mean(br_o != baseline_o)),
            "defense_pure_best_response": float(np.mean(br_d != baseline_d)),
            "support_or_best_response": float(np.mean(flip_o | flip_d | (br_o != baseline_o) |
                                                       (br_d != baseline_d)))},
        "reference_support_changed": {
            "offense": bool(np.any((p > SUPPORT_TOL) != (ref_p > SUPPORT_TOL))),
            "defense": bool(np.any(((np.r_[0., q] if len(q) < len(ref_q) else q) > SUPPORT_TOL)
                                   != (ref_q > SUPPORT_TOL)))},
        "pure_best_response_probability_offense": (np.bincount(br_o, minlength=a.shape[1]) / len(a)).tolist(),
        "pure_best_response_probability_defense": (np.bincount(br_d, minlength=a.shape[2]) / len(a)).tolist(),
    }
    raw = {"value": values, "offense": offense, "defense": defense, "best_response_offense": br_o,
               "best_response_defense": br_d, "payoff": a}
    return summary, raw


def plot(results: dict, raw: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    colors = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00")
    for scenario, label in zip(SCENARIOS, LABELS):
        fig, axes = plt.subplots(4, 2, figsize=(15, 17), constrained_layout=True)
        for row, state in enumerate(STATES):
            for side, calls, ax in zip(("offense", "defense"), (OFFENSE, DEFENSE), axes[row]):
                draws = raw[f"{state[0]}__{scenario}__{side}"]
                if draws.shape[1] == 3:
                    draws = np.c_[np.zeros(len(draws)), draws]
                # Histograms preserve atoms at 0 and 1 that a smoothed violin hides.
                for i, call in enumerate(calls):
                    counts, edges = np.histogram(draws[:, i], bins=np.linspace(0, 1, 21))
                    widths = counts / len(draws) * .8
                    centers = (edges[:-1] + edges[1:]) / 2
                    ax.barh(centers, widths, height=.045, left=i - widths / 2,
                            color=colors[i], alpha=.85)
                ax.set(xticks=range(4), xticklabels=[c.replace("balanced_", "").title() for c in calls],
                       ylim=(-.04, 1.04), ylabel="Equilibrium weight (probability)",
                       title=f"{state[1]} · {side}")
        fig.suptitle(f"{label}: posterior equilibrium mixtures\nHistogram width = posterior mass (shared scale)",
                     fontsize=21)
        for ext in ("png", "pdf"):
            fig.savefig(out / f"mixtures_{scenario}.{ext}", dpi=240)
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), constrained_layout=True)
    for ax, state in zip(axes.flat, STATES):
        for i, scenario in enumerate(SCENARIOS):
            ci = results["states"][state[0]][scenario]["value"]
            ax.errorbar(ci["median"] * 100, i,
                        xerr=[[(ci["median"] - ci["lo"]) * 100], [(ci["hi"] - ci["median"]) * 100]],
                        fmt="o", markersize=9, capsize=5, color=colors[i], linewidth=3)
        ax.set(yticks=range(5), yticklabels=LABELS, title=state[1],
               xlabel="Offense game value (% success probability)")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.2)
    fig.suptitle("One-play game values: posterior median and 90% credible interval", fontsize=22)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"values.{ext}", dpi=240)
    plt.close(fig)


def write_report(results: dict, out: Path) -> None:
    def ci(x: dict) -> str:
        return f"{100*x['median']:.2f} [{100*x['lo']:.2f}, {100*x['hi']:.2f}]"

    def mix(weights: list, calls: tuple) -> str:
        return ", ".join(f"{c.replace('balanced_', '')} {100*w:.1f}%"
                         for c, w in zip(calls, weights) if w > SUPPORT_TOL)

    lines = [
        "# Does posterior uncertainty change the coaching decision?",
        "",
        ("Posterior uncertainty changes the selected equilibrium supports in all four illustrative states; "
        "the posterior-mean offenses are short on 3rd & 5 and 2nd & goal, and deep on 3rd & 10 and the "
        "two-minute chunk objective. The defense de-attenuation bound adds screen to the mean offense mix "
        "on 3rd & 5 and 2nd & goal, while the other two mean offense calls remain deep; "
        "these are conditional model decisions, not validated coaching recommendations."),
        "",
        ("Refs #36 and #77. All intervals below are equal-tailed posterior **90% credible intervals**, "
        "conditional on the shipped model and fixed labels; percentages are success probabilities unless stated."),
        "",
        "## Reproduce",
        "",
        "From the repository root, with the existing read-only `data/kernel/cells.npz`:",
        "",
        "```sh",
        "uv sync --locked",
        "uv run --with matplotlib python scripts/kernel/decision_uncertainty.py",
        "```",
        "",
        ("No refit, raw-data access or NumPyro is needed. The script reads the recovery slope from "
        "`reports/kernel/identifiability.json`, records input SHA-256 hashes, and uses every posterior draw. "
        "It writes `results.json` (all quoted analysis numbers), `draws.npz` (every draw's payoff, value, "
        "mixtures and pure best responses), this README, and PNG/PDF figures. Defense arrays and "
        "best-response indices use [aggressive, balanced_man, balanced_zone] when Prevent is removed; "
        "otherwise all arrays follow the call order in `results.json`. No random sampling is used; "
        "reruns produce byte-identical JSON. Plotting uses the existing optional matplotlib dependency via uv."),
        "",
        "## Payoffs and game",
        "",
        ("The offense maximizes and defense minimizes a one-play success probability. The states, in "
        "offense-relative coordinates, are 3rd & 5 at own 35 (P first down or offensive TD), 3rd & 10 at "
        "midfield (same objective), 2nd & goal at opponent 8 (P offensive TD), and 1st & 10 at own 25 "
        "(P gain ≥ 15 yards or offensive TD). The last is a two-minute **chunk-play proxy**: a clock-stop "
        "bonus would require an arbitrary yards-per-second exchange rate without a continuation value. "
        "This is not an MDP, end-of-half win probability, or a full coaching policy."),
        "",
        ("For each draw, integrate the integer gain PMF from `kernel.sampler.integer_pmf` against "
        "`legal_outcome` plus `core.rules.apply_outcome`, then multiply by ordinary-play mechanism mass. "
        "Incompletions, sacks, turnovers and safeties score zero. TD tails are folded at the goal line; "
        "conjugate OOB, clock and turnover-return parameters integrate out because they cannot change these "
        "rewards. This reproduces the penalty-free 3rd-and-5 machinery in `scripts/kernel/evaluate.py`. "
        "The maximum difference from every existing rounded cell interval is "
        f"**{results['third_and_5_report_max_rounded_difference']:.3f}**. There is no held-out comparison "
        "here, so game-clustered bootstrap CIs and 2024/2025 splits do not apply."),
        "",
        (f"Each of the **{results['draws']:,}** joint draws yields a 4×4 game (4×3 when Prevent is removed). "
        "SciPy `linprog(method='highs-ds')` solves the row LP and its inequality dual gives the defense mix. "
        "An exploitability-gap check guards each solution. Exact pure saddles choose the first row/column "
        "in the stored call order; other degeneracies use the deterministic simplex vertex. No jitter "
        "changes the payoffs. Supports use weight > 1e-7. Nonunique optima can have other supports, so "
        "support probabilities describe this selection rule, not uniquely identified optimal action sets."),
        "",
        ("For **each scenario separately**, the reference is the equilibrium of its posterior-mean payoff "
        "matrix (mean of products, not product of mean kernel parameters). Each draw's pure best response "
        "is against that fixed mean opponent mix; ties within 1e-10 choose the first call. Support flips "
        "and best-response flips are reported separately and as a union. A near tie can flip without "
        "material cost; regret below is the draw-optimal value minus the mean offense strategy's worst-case "
        "value, or the mean defense strategy's worst-case value minus the draw-optimal value."),
        "",
        "## Baseline decision uncertainty",
        "",
        ("| State | Value, median [90% CrI], % | Mean offense / defense | Either support flip, % | "
        "Offense / defense best-response flip, % | Any decision flip, % |"),
        "|---|---|---|---:|---:|---:|",
    ]
    for key, title, *_ in STATES:
        r = results["states"][key]["baseline"]
        eq, f = r["posterior_mean_equilibrium"], r["flip_rate"]
        lines.append(f"| {title} | {ci(r['value'])} | {mix(eq['offense'], OFFENSE)} / "
                     f"{mix(eq['defense'], DEFENSE)} | {100*f['either_support']:.2f} | "
                     f"{100*f['offense_pure_best_response']:.2f} / "
                     f"{100*f['defense_pure_best_response']:.2f} | {100*f['support_or_best_response']:.2f} |")
    lines += ["", "| State | Side / call | Weight median [90% CrI], % | P(in support), % |",
              "|---|---|---|---:|"]
    for key, title, *_ in STATES:
        r = results["states"][key]["baseline"]
        for side, calls in (("offense", OFFENSE), ("defense", DEFENSE)):
            for i, call in enumerate(calls):
                weight = {k: v[i] for k, v in r[side].items()}
                lines.append(f"| {title} | {side} / {call} | {ci(weight)} | "
                             f"{100*r['support_probability_' + side][i]:.2f} |")
    lines += ["", ("| State | Regret of mean offense strategy, pp [90% CrI] | "
              "Regret of mean defense strategy, pp [90% CrI] |"), "|---|---|---|"]
    for key, title, *_ in STATES:
        r = results["states"][key]["baseline"]
        lines.append(f"| {title} | {ci(r['posterior_mean_strategy_regret_offense'])} | "
                     f"{ci(r['posterior_mean_strategy_regret_defense'])} |")
    lines += [
        "", "## Sensitivity bounds", "",
        ("Prevent removal deletes its column. Low/high Prevent pins **each payoff cell in that column** "
        "to its marginal posterior 5th/95th percentile, keeping the other columns paired by draw. "
        "These are simultaneous, deliberately adversarial marginal endpoints, not joint credible "
        "events or refitted posteriors. The low endpoint collapses the central 90% value interval "
        "in these states, while rare draws can retain different values and supports; the zero-width "
        "interval is a consequence of pinning, not certainty."),
        "",
        ("For the de-attenuation bound, within each draw and offense row, use "
        "`clip(row_mean + (cell - row_mean) / slope, 0, 1)`. We use the strongest attenuation among "
        "the headline recovery quantities, the incompletion soft-label slope "
        f"**{results['deattenuation_slope']:.6f}**, uniformly on payoff contrasts. There is no measured "
        "recovery slope for these success payoffs: using the incompletion slope outside midfield and "
        "for these composite tails is an explicit stress assumption. Clipping can shift row means. "
        "This is a **sensitivity bound under the calibrated-label / conditional independence assumption, "
        "not an estimate, formal identified set, or evidence of corrected true calls**. It neither "
        "reverses the full mixing matrix nor repairs outcome-informed offensive labels."),
        "",
        "| State | Scenario | Value, median [90% CrI], % | Mean offense / defense | Any decision flip, % |",
        "|---|---|---|---|---:|",
    ]
    for key, title, *_ in STATES:
        for scenario, label in zip(SCENARIOS, LABELS):
            r = results["states"][key][scenario]
            eq = r["posterior_mean_equilibrium"]
            defense = DEFENSE[1:] if scenario == "no_prevent" else DEFENSE
            lines.append(f"| {title} | {label} | {ci(r['value'])} | "
                         f"{mix(eq['offense'], OFFENSE)} / {mix(eq['defense'], defense)} | "
                         f"{100*r['flip_rate']['support_or_best_response']:.2f} |")
    lines += [
        "", "## Figures and limitations", "",
        ("`values.png` / `values.pdf`: value medians and 90% CrIs, every sensitivity scenario. "
        "`mixtures_<scenario>.png` / `.pdf`: four states × both players, for each of the five scenarios. "
        "The histograms retain boundary atoms at zero and one; width denotes posterior probability mass "
        "on a shared scale. PNGs are 240 dpi; PDFs preserve vector graphics. All strategy-weight "
        "intervals, support probabilities and flip rates for every scenario are in `results.json`. "
        "Weight intervals are marginal: their medians need not sum to one. "
        "The omitted Prevent action in the removal scenario is displayed at zero weight."),
        "",
        ("The kernel ignores down, distance, clock and score by design; the rules supply the line to gain "
        "and field geometry, not state-specific learned behavior. Prevent is sparse and relies on pooling; "
        "posterior intervals omit label uncertainty, structural misspecification and causal identification. "
        "Offensive depth and sack/scramble labels use outcomes. These games optimize conditional "
        "one-play probabilities rather than learning what would happen after intervening on real "
        "coaching calls. They omit penalties, future downs, possession value, timeouts, score and "
        "opponent adaptation. The fixed labels and sensitivity choices can dominate parameter uncertainty; "
        "the figures should be presented with those limits on an academic poster."),
    ]
    (out / "README.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kernel", type=Path, default=Path("data/kernel"))
    ap.add_argument("--out", type=Path, default=Path("reports/decision-uncertainty"))
    ap.add_argument("--identifiability", type=Path, default=Path("reports/kernel/identifiability.json"))
    args = ap.parse_args()
    with np.load(args.kernel / "cells.npz") as f:
        post = {k: f[k].astype(float) for k in ("mech", "gain")}
    slope = json.loads(args.identifiability.read_text())["recovery"]["P(incomplete)"]["soft_slope"]
    results = {"draws": len(post["mech"]), "support_tolerance": SUPPORT_TOL,
               "deattenuation_slope": slope, "offense_calls": list(OFFENSE), "defense_calls": list(DEFENSE),
               "inputs_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                 (args.kernel / "cells.npz", args.identifiability)}, "states": {}}
    raw = {}
    for state in STATES:
        results["states"][state[0]] = {}
        matrices = scenarios(payoff_draws(post, state), slope)
        _, ref_p, ref_q = solve_game(matrices["baseline"].mean(axis=0))
        for scenario, a in matrices.items():
            reference = (ref_p, ref_q)
            summary, draws = analyze(a, reference)
            results["states"][state[0]][scenario] = summary
            raw.update({f"{state[0]}__{scenario}__{k}": v for k, v in draws.items()})
            print(state[0], scenario, summary["value"], flush=True)
    # Exact overlap check against the original report's rounded cell intervals.
    old = json.loads(Path("reports/kernel/evaluation.json").read_text())["third_and_5_conversion"]
    a = raw["third_and_5__baseline__payoff"]
    maximum = 0.
    for i, o in enumerate(OFFENSE):
        for j, d in enumerate(DEFENSE):
            maximum = max(maximum, float(np.max(np.abs(np.round(np.percentile(a[:, i, j], [5, 50, 95]), 3)
                                                                      - old[f"{o}/{d}"]))))
    results["third_and_5_report_max_rounded_difference"] = maximum
    if maximum > .001:
        raise RuntimeError(f"Existing payoff report mismatch: {maximum}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n")
    np.savez_compressed(args.out / "draws.npz", **raw)
    plot(results, raw, args.out)
    write_report(results, args.out)


if __name__ == "__main__":
    main()
