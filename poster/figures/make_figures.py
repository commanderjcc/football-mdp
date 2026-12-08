"""Draw the poster's own figures from committed reports and the shipped kernel posterior.

Figures are drawn at their printed size (one poster column is about 10.4 in wide), so the
fonts below are true point sizes on the A0 sheet. Every number comes from a committed report,
except the few values that are only published in prose; those carry their source inline.

    uv sync --locked --group bayes
    uv run python poster/figures/make_figures.py --kernel-dir data/kernel
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
COL_W = 7.1  # inches: the body width of one poster column (five columns on A0 landscape)

INK = "#1B1F24"
GRASS = "#2E6B30"
EASY = "#0072B2"
HARD = "#D55E00"
PREVENT = "#CC79A7"
GOOD = "#009E73"
GREY = "#8A8F96"
DEFENSE_COLOURS = {"prevent": PREVENT, "aggressive": HARD, "balanced_man": EASY, "balanced_zone": GOOD}
DEFENSE_NAMES = {"prevent": "Prevent", "aggressive": "Aggressive", "balanced_man": "Man", "balanced_zone": "Zone"}
OFFENSE = ["run", "screen", "short", "deep"]
DEFENSE = ["prevent", "aggressive", "balanced_man", "balanced_zone"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 20, "axes.titlesize": 21, "axes.labelsize": 20,
    "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 18, "axes.edgecolor": INK,
    "figure.constrained_layout.use": True,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.4,
    "figure.dpi": 100, "savefig.dpi": 220, "pdf.fonttype": 42, "svg.hashsalt": "poster",
})


def load(path: str) -> dict:
    return json.loads((ROOT / path).read_text())


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    # PNG copies are embedded in the README, where GitHub cannot render PDFs.
    (OUT / "png").mkdir(exist_ok=True)
    fig.savefig(OUT / "png" / f"{name}.png", bbox_inches="tight", dpi=150, facecolor="white",
                metadata={"Software": None})
    plt.close(fig)


def md_table(path: str, header: str) -> dict[str, list[int]]:
    """Parse the markdown table whose first cell is ``header`` into {row: [2021..2025]}."""
    lines = (ROOT / path).read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"| {header} |"))
    rows = {}
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        cells = [c.strip() for c in line.strip("|").split("|")]
        rows[cells[0]] = [int(c) for c in cells[1:]]
    return rows


# ---------------------------------------------------------------------------------------------
def label_sources() -> None:
    """Where the call labels come from, by season: observed, charted/measured, or inferred."""
    seasons = [2021, 2022, 2023, 2024, 2025]
    off = md_table("reports/dataset/summary.md", "offense_label_source")
    de = md_table("reports/dataset/summary.md", "defense_label_source")
    groups_off = {
        "Designed run / RPO (observed)": ["designed_run", "known_rpo"],
        "Charted or measured pass": ["ftn_screen", "primary_air_yards", "nonthrow_bdb_event",
                                     "nonthrow_live_time", "nonthrow_participation"],
        "Inferred pass (latent / imputed)": [k for k in off if k.startswith(("imputed", "latent", "presnap"))],
    }
    groups_def = {
        "Charted (PFF + tracking)": ["bdb_chart_or_tracking"],
        "Imputed (pre-snap model)": ["imputed_nonprevent"],
        "Prevent detector": ["situational_portable", "situational_tracking"],
    }
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 3.7), sharey=True)
    for ax, table, groups, title, colours in [(axes[0], off, groups_off, "Offense call", [GOOD, EASY, GREY]),
                                              (axes[1], de, groups_def, "Defense call", [EASY, GREY, PREVENT])]:
        totals = np.sum([table[k] for k in table], axis=0)
        bottom = np.zeros(len(seasons))
        for (name, keys), colour in zip(groups.items(), colours):
            share = np.sum([table[k] for k in keys], axis=0) / totals * 100
            ax.bar([f"’{s % 100}" for s in seasons], share, bottom=bottom, color=colour, width=0.75, label=name)
            bottom += share
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylim(0, 100)
        ax.tick_params(axis="x", rotation=0, labelsize=17)
    axes[0].set_ylabel("% of snaps")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (GOOD, EASY, GREY, PREVENT)]
    fig.legend(handles, ["observed", "charted / measured", "inferred", "Prevent rule"], loc="outside lower center",
               ncol=2, frameon=False, fontsize=18, handlelength=1.0, columnspacing=1.2)
    save(fig, "label_sources")


# ---------------------------------------------------------------------------------------------
def easy_scorecard() -> None:
    """Predicted vs observed rates for the composed 'easy' components (held-out seasons)."""
    k25 = load("reports/kernel/test-2025/evaluation.json")["calibration"]
    rows = [
        # (label, predicted %, observed %, group)  -- sources in comments
        ("FG make ’24", 84.12, 84.21, "kick"),  # kicking/README.md: full model, 1,165 attempts
        ("Extra point", 94.8, 95.8, "kick"),  # regulation-benchmark/README.md, n = 1,324
        ("Two-point try", 48.2, 46.2, "kick"),  # regulation-benchmark/README.md, n = 130
        ("Pre-snap flag, home", 2.27, 2.60, "pen"),  # penalty/README.md: home offenses
        ("Live flag, short", 6.08, 6.80, "pen"),  # penalty/README.md
        ("Live flag, run", 3.83, 4.01, "pen"),  # issue #86
    ]
    for key, label in [("incomplete", "Incomplete"), ("sack", "Sack"), ("interception", "Interception"),
                       ("offense TD", "Offense TD"), ("gain >= 10 or TD", "Gain ≥ 10 or TD")]:
        rows.append((label, 100 * k25[key]["predicted"], 100 * k25[key]["observed"], "kernel"))
    colour = {"kick": EASY, "pen": GOOD, "kernel": HARD}
    fig, ax = plt.subplots(figsize=(COL_W, 5.0))
    y = np.arange(len(rows))[::-1]
    for yi, (label, pred, obs, g) in zip(y, rows):
        ax.plot([obs, pred], [yi, yi], color=colour[g], lw=3, alpha=0.5)
        ax.scatter(obs, yi, s=240, facecolor="none", edgecolor=INK, lw=2.2, zorder=4)
        ax.scatter(pred, yi, s=100, color=colour[g], zorder=3)
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 10, 30, 100])
    ax.set_xticklabels(["1%", "3%", "10%", "30%", "100%"])
    ax.set_xlim(0.8, 130)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=17)
    ax.grid(axis="x", color="#DDDDDD", lw=1)
    ax.set_xlabel("rate, 2025 holdout (FG: 2024), log scale")
    handles = [plt.Line2D([], [], marker="o", ls="", ms=14, mfc="none", mec=INK, mew=2),
               plt.Line2D([], [], marker="o", ls="", ms=13, color=EASY),
               plt.Line2D([], [], marker="o", ls="", ms=13, color=GOOD),
               plt.Line2D([], [], marker="o", ls="", ms=13, color=HARD)]
    ax.legend(handles, ["observed", "kicks", "penalties", "kernel"], loc="lower center",
              bbox_to_anchor=(0.4, 1.0), ncol=4, frameon=False, fontsize=19, handletextpad=0.2,
              columnspacing=1.0)
    save(fig, "easy_scorecard")


# ---------------------------------------------------------------------------------------------
def clock_crps() -> None:
    m = load("reports/between-play-clock/metrics.json")
    names = [("placeholder_30s", "flat 30 s"), ("restart_only", "by restart"),
             ("situational", "shipped"), ("observed_tempo", "tempo known")]
    fig, ax = plt.subplots(figsize=(COL_W, 3.1))
    width = 0.38
    x = np.arange(len(names))
    for i, (split, colour) in enumerate([("validation", GREY), ("test", EASY)]):
        crps = m[split]["runoff"]["crps"]
        vals = [crps[k] for k, _ in names]
        bars = ax.bar(x + (i - 0.5) * width, vals, width, color=colour, label=f"{m[split]['season']}")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.1f}", ha="center", va="bottom", fontsize=17)
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in names], fontsize=18)
    ax.set_ylabel("CRPS (s)")
    ax.set_ylim(0, 7.2)
    ax.legend(frameon=False, loc="upper right", ncol=2)
    save(fig, "clock_crps")


# ---------------------------------------------------------------------------------------------
def feature_forest() -> None:
    """Held-out gain in log score per snap (millinats; positive = better) for each design decision."""
    ev = load("reports/kernel/evaluation.json")["differences"]
    rows = [  # label, mean, lo, hi (mnats/snap, positive = better), kept?
        ("Offense call", *(1000 * ev["offense call vs field only"][k] for k in ("mean", "lo", "hi")), True),
        ("Field position", 130.62, 125.41, 135.91, True),  # field-position/results.md (sign flipped from NLL)
        ("Drop 2021", 9.9, 8.9, 10.8, True),  # docs/kernel.md
        ("Defense call", *(1000 * ev["+ defense call vs offense only"][k] for k in ("mean", "lo", "hi")), True),
        ("Team strength", 1.48, 0.64, 2.25, False),  # team-strength-strategies: yards ridge vs league
        ("Snap weather", -1.712, -2.700, -0.719, False),  # weather/results.md
        ("Stadium", -1.882, -2.785, -1.048, False),  # stadium/README.md
    ]
    fig, ax = plt.subplots(figsize=(COL_W, 3.7))
    y = np.arange(len(rows))[::-1]
    for yi, (label, mean, lo, hi, kept) in zip(y, rows):
        c = GOOD if kept else (HARD if mean < 0 else GREY)
        ax.plot([lo, hi], [yi, yi], color=c, lw=4)
        ax.scatter(mean, yi, s=190, color=c, zorder=3, edgecolor="white", lw=1.5)
        if mean < 0:
            ax.annotate(f"{mean:+.1f}".replace("-", "−"), (lo, yi), xytext=(-6, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=17, color=c)
        else:
            ax.text(hi * 1.3 if hi > 2 else hi + 0.4, yi, f"{mean:+.1f}", va="center", fontsize=17, color=c)
    ax.axvline(0, color=INK, lw=1.4)
    ax.set_xscale("symlog", linthresh=2, linscale=1.0)
    ax.set_xlim(-40, 3000)
    ax.set_xticks([-2, 0, 2, 10, 100])
    ax.set_xticklabels(["−2", "0", "2", "10", "100"])
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=18)
    ax.set_xlabel("held-out gain, millinats / snap (symlog)")
    ax.grid(axis="x", color="#E3E3E3", lw=1)
    save(fig, "feature_forest")


# ---------------------------------------------------------------------------------------------
def goal_line_censoring(kernel_dir: Path) -> None:
    from football_transition.kernel.data import GAIN_GRID, band_of
    from football_transition.kernel.sampler import ScrimmageKernel

    k = ScrimmageKernel.load(kernel_dir)
    o, d = OFFENSE.index("short"), DEFENSE.index("balanced_zone")
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 3.1), sharey=True)
    for ax, y in zip(axes, [50, 8]):
        pmf = k._play_pmf[o, d, int(band_of(y))]
        g = np.asarray(GAIN_GRID)
        show = (g >= -8) & (g <= 45)
        live = show & (g < y)
        td = pmf[g >= y].sum()
        ax.bar(g[live], 100 * pmf[live], width=0.9, color=HARD, alpha=0.85)
        if y <= 45:  # every gain past the goal line is a touchdown: one censored bar, drawn clipped
            ax.axvspan(y - 0.5, 13, color=GRASS, alpha=0.18, lw=0)
            ax.text(y + 2.25, 7.5, f"TD\n{100 * td:.0f}%", ha="center", va="center", fontsize=19,
                    color=GRASS, fontweight="bold")
            ax.axvline(y - 0.5, color=INK, lw=2, ls="--")
            ax.text(y - 1, 14.5, "goal\nline", ha="right", va="top", fontsize=17)
        ax.set_title(f"ball on the {'50' if y == 50 else f'opp. {y}'}", loc="left", fontsize=19, fontweight="bold",
                     pad=8)
        ax.set_xlabel("yards gained")
        ax.set_xlim(-9, 46 if y == 50 else 13)
    axes[0].set_ylabel("% of completed plays")
    axes[0].set_ylim(0, 15)
    save(fig, "goal_line_censoring")


# ---------------------------------------------------------------------------------------------
def midfield_cells() -> None:
    """Posterior medians and 90% CrIs of expected yards per snap at midfield, by call pair."""
    cells = load("reports/kernel/evaluation.json")["midfield_cells"]["E[yards] per snap"]
    fig, ax = plt.subplots(figsize=(COL_W, 3.8))
    for i, o in enumerate(OFFENSE):
        for j, d in enumerate(DEFENSE):
            lo, med, hi = cells[f"{o}/{d}"]
            x = i + (j - 1.5) * 0.19
            ax.plot([x, x], [lo, hi], color=DEFENSE_COLOURS[d], lw=5, solid_capstyle="round")
            ax.scatter(x, med, s=110, color="white", edgecolor=DEFENSE_COLOURS[d], lw=2.5, zorder=3)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Run", "Screen", "Short", "Deep"])
    ax.set_ylabel("expected yards / snap")
    ax.grid(axis="y", color="#E3E3E3", lw=1)
    handles = [plt.Line2D([], [], color=DEFENSE_COLOURS[d], lw=6) for d in DEFENSE]
    ax.legend(handles, [DEFENSE_NAMES[d] for d in DEFENSE], ncol=4, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, 1.2), fontsize=19, handlelength=1.2)
    save(fig, "midfield_cells")


# ---------------------------------------------------------------------------------------------
def recovery_slopes() -> None:
    rec = load("reports/kernel/identifiability.json")["recovery"]
    names = [("P(incomplete)", "incomplete"), ("P(sack)", "sack"), ("P(interception)", "interception"),
             ("P(gain >= 10 | play)", "gain ≥ 10")]
    names = [(n, {"interception": "INT", "incomplete": "incompl."}.get(short, short)) for n, short in names]
    fig, ax = plt.subplots(figsize=(COL_W, 3.6))
    x = np.arange(len(names))
    w = 0.26
    series = [("one_hot_slope", "true calls", GREY), ("soft_slope", "soft labels", HARD),
              ("mixing_prediction_slope", "predicted by $M$", EASY)]
    for i, (key, label, colour) in enumerate(series):
        vals = [rec[n][key] for n, _ in names]
        bars = ax.bar(x + (i - 1) * w, vals, w, color=colour, label=label)
        if key == "soft_slope":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v / 2, f"{v:.2f}", ha="center", va="center",
                        rotation=90, fontsize=18, color="white", fontweight="bold")
    ax.axhline(1, color=INK, lw=1.4, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in names])
    ax.set_ylabel("recovered / true\ndefense effect")
    ax.set_ylim(0, 1.25)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22), fontsize=17,
              handlelength=1.0, columnspacing=1.0)
    save(fig, "recovery_slopes")


# ---------------------------------------------------------------------------------------------
def drive_outcomes() -> None:
    rates = load("reports/transition/drive_validation.json")["rates"]
    names = {"touchdown": "TD", "field_goal": "FG", "punt": "Punt", "turnover": "Turnover",
             "downs": "Downs", "other": "Other"}
    rates = [r for r in rates if r["result"] in names]
    fig, ax = plt.subplots(figsize=(COL_W, 3.3))
    x = np.arange(len(rates))
    w = 0.38
    real = [100 * r["empirical"] for r in rates]
    sim = [100 * r["simulated"] for r in rates]
    lo = [100 * (r["simulated"] - r["posterior_90"][0]) for r in rates]
    hi = [100 * (r["posterior_90"][1] - r["simulated"]) for r in rates]
    ax.bar(x - w / 2, real, w, color=GREY, label="real 2024 drives")
    ax.bar(x + w / 2, sim, w, color=HARD, label="simulated (90% posterior)")
    ax.errorbar(x + w / 2, sim, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=2.2, capsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels([names[r["result"]] for r in rates])
    ax.set_ylabel("% of drives")
    ax.set_ylim(0, 52)
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=17, bbox_to_anchor=(0.5, 1.12))
    save(fig, "drive_outcomes")


# ---------------------------------------------------------------------------------------------
def payoff_heatmap() -> None:
    cells = load("reports/kernel/evaluation.json")["third_and_5_conversion"]
    med = np.array([[cells[f"{o}/{d}"][1] for d in DEFENSE] for o in OFFENSE])
    fig, ax = plt.subplots(figsize=(COL_W * 0.85, 4.4))
    ax.imshow(med, cmap="Greens", vmin=0.30, vmax=0.60)
    for i, o in enumerate(OFFENSE):
        for j, d in enumerate(DEFENSE):
            lo, m, hi = cells[f"{o}/{d}"]
            ax.text(j, i - 0.1, f"{m:.2f}", ha="center", va="center", fontsize=19, fontweight="bold",
                    color="white" if m > 0.48 else INK)
            ax.text(j, i + 0.25, f"±{(hi - lo) / 2:.2f}", ha="center", va="center", fontsize=15,
                    color="white" if m > 0.48 else INK)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Prevent", "Aggr.", "Man", "Zone"], fontsize=17)
    ax.set_yticks(range(4))
    ax.set_yticklabels(["Run", "Screen", "Short", "Deep"], fontsize=19)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0)
    ax.get_xticklabels()[0].set_color(PREVENT)
    ax.get_xticklabels()[0].set_fontweight("bold")
    save(fig, "payoff_heatmap")


# ---------------------------------------------------------------------------------------------
def prevent_support() -> None:
    """Weighted Prevent training snaps (2022-23) by offense call x field band."""
    r = load("reports/prevent-difficulty/results.json")
    cells = np.array(r["train_support"]["cells"])[:, DEFENSE.index("prevent"), :]  # [offense, defense, band]
    bands = r["bands_yards_to_goal"]
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    shown = np.log10(cells + 1)
    ax.imshow(shown, cmap="RdPu", vmin=0, vmax=2.6, aspect="auto")
    for i in range(cells.shape[0]):
        for j in range(cells.shape[1]):
            v = cells[i, j]
            ax.text(j, i, "0" if v == 0 else f"{v:.0f}", ha="center", va="center", fontsize=17,
                    color="white" if shown[i, j] > 1.6 else (GREY if v == 0 else INK),
                    fontweight="bold" if v > 0 else "normal")
    ax.set_xticks(range(len(bands)))
    ax.set_xticklabels(bands, fontsize=17)
    ax.set_yticks(range(4))
    ax.set_yticklabels(["Run", "Screen", "Short", "Deep"])
    ax.set_xlabel("yards to the goal line")
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    save(fig, "prevent_support")


# ---------------------------------------------------------------------------------------------
def prevent_confounding() -> None:
    """Short passes, 2022-23: end-of-half window effect vs Prevent-label effect, field-matched."""
    c = load("reports/prevent-difficulty/results.json")["confounding"]["2022–23"]["short"]["contrasts"]
    rows = [("inside_minus_outside", "last 2:00 vs rest\n(no Prevent)", GREY),
            ("Prevent_minus_inside", "Prevent vs rest\nof last 2:00", PREVENT)]
    metrics = [("incomplete", "Incomplete"), ("oob", "Out of bounds")]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.3), sharey=True)
    for ax, (m, title) in zip(axes, metrics):
        for yi, (key, _, colour) in zip([1, 0], rows):
            v = c[key][m]
            lo, hi = 100 * np.array(v["ci95"])
            ax.plot([lo, hi], [yi, yi], color=colour, lw=6, solid_capstyle="round")
            ax.scatter(100 * v["point"], yi, s=150, color="white", edgecolor=colour, lw=3, zorder=3)
        ax.axvline(0, color=INK, lw=1.4)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlim(-15, 15)
        ax.set_xlabel("difference (pp)")
        ax.grid(axis="x", color="#E3E3E3", lw=1)
    axes[0].set_yticks([1, 0])
    axes[0].set_yticklabels([r[1] for r in rows], fontsize=17)
    axes[0].set_ylim(-0.6, 1.6)
    save(fig, "prevent_confounding")


# ---------------------------------------------------------------------------------------------
def end_of_half() -> None:
    """One-step calibration of clock-stopping outcomes by game-clock stratum (2024 and 2025)."""
    seasons = load("reports/end-of-half-calibration/results.json")["seasons"]
    strata = [("Q2 final 2:00", "Q2, last 2:00"), ("Q4 final 2:00", "Q4, last 2:00"),
              ("Everything else", "rest of game")]
    metrics = [("Incomplete", "Incomplete"), ("OOB | observed play/gain", "OOB | play")]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.9), sharey=True)
    for ax, (m, title) in zip(axes, metrics):
        for k, (season, colour, dy) in enumerate([("2024", GREY, 0.14), ("2025", EASY, -0.14)]):
            for yi, (stratum, _) in zip([2, 1, 0], strata):
                v = seasons[season]["strata"][stratum]["metrics"][m]
                lo, hi = 100 * np.array(v["ci95"])
                ax.plot([lo, hi], [yi + dy] * 2, color=colour, lw=5, solid_capstyle="round",
                        label=season if yi == 2 else None)
                ax.scatter(100 * v["observed_minus_predicted"], yi + dy, s=90, color="white", edgecolor=colour,
                           lw=2.5, zorder=3)
        ax.axvline(0, color=INK, lw=1.4)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("obs. − pred. (pp)")
        ax.grid(axis="x", color="#E3E3E3", lw=1)
    axes[0].set_yticks([2, 1, 0])
    axes[0].set_yticklabels([s[1] for s in strata], fontsize=17)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False, fontsize=17,
               handlelength=1.2)
    save(fig, "end_of_half")


# ---------------------------------------------------------------------------------------------
def decision_support() -> None:
    """Share of posterior draws in which each call is in the one-play equilibrium support."""
    states = load("reports/decision-uncertainty/results.json")["states"]
    order = [("third_and_5", "3rd & 5\nown 35"), ("third_and_10", "3rd & 10\nmidfield"),
             ("goal_from_8", "2nd & goal\nopp. 8"), ("chunk_play", "2-min chunk\nown 25")]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.9), sharey=True)
    fig.get_layout_engine().set(wspace=0.02)
    for ax, side, labels, cmap in [(axes[0], "offense", ["Run", "Scr", "Shrt", "Deep"], "Oranges"),
                                   (axes[1], "defense", ["Prev", "Aggr", "Man", "Zone"], "RdPu")]:
        m = 100 * np.array([states[k]["baseline"][f"support_probability_{side}"] for k, _ in order])
        ax.imshow(m, cmap=cmap, vmin=0, vmax=130, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=17,
                        color="white" if m[i, j] > 70 else INK, fontweight="bold" if m[i, j] >= 20 else "normal")
        ax.set_xticks(range(4))
        ax.set_xticklabels(labels, fontsize=17)
        ax.xaxis.tick_top()
        ax.set_title(side, fontweight="bold", pad=34, fontsize=19)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[1].get_xticklabels()[0].set_color(PREVENT)
    axes[1].get_xticklabels()[0].set_fontweight("bold")
    axes[0].set_yticks(range(4))
    axes[0].set_yticklabels([n for _, n in order], fontsize=17, linespacing=1.0)
    save(fig, "decision_support")


# ---------------------------------------------------------------------------------------------
def prior_sensitivity() -> None:
    """Two headline claims refit under every prior and label choice (dot = median, bar = 90% CrI)."""
    claims = load("reports/prior-sensitivity/results.json")["poster_claims"]["alternatives"]
    rows = [("shipped", "Shipped model"), ("sigma025", "Prior scale 0.25"), ("sigma05", "Prior scale 0.5"),
            ("sigma25", "Prior scale 2.5"), ("base10", "Wider baseline"), ("hard", "Yes/no labels"),
            ("charted", "Charted calls only"), ("multiple_imputation", "Resampled labels")]
    panels = [("run_prevent_minus_zone_conversion", None, "Run, 3rd & 5\nPrevent − zone", (-3, 14)),
              ("deep_minus_short_explosive_by_defense", 0, "Deep − short\n10+ yd vs Prevent", (-2, 34))]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 4.0), sharey=True, width_ratios=(1, 1.3))
    for ax, (key, pick, title, xlim) in zip(axes, panels, strict=True):
        ax.axhspan(-0.5, 2.5, color="#EEF3EA", zorder=-2)
        for i, (name, _) in enumerate(rows):
            lo, mid, hi = 100 * np.array(claims[name][key] if pick is None else claims[name][key][pick])
            colour = GOOD if lo > 0 else GREY
            y = len(rows) - 1 - i
            ax.plot([lo, hi], [y, y], color=colour, lw=6, solid_capstyle="round")
            ax.plot(mid, y, "o", color=colour, ms=12, mec="white", mew=1.5)
        ax.axvline(0, color=HARD, lw=2, ls="--")
        ax.set_title(title, fontsize=17, fontweight="bold")
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.6, 7.6)
        ax.grid(axis="x", color="#E3E3E3", lw=1)
    axes[1].text(0.8, 4.5, "prior\nchoices", color="#5B7A4D", fontsize=16, va="center", style="italic")
    axes[1].text(0.8, 1, "label\nchoices", color="#5B7A4D", fontsize=16, va="center", style="italic")
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([label for _, label in reversed(rows)], fontsize=17)
    fig.supxlabel("difference, percentage points", fontsize=17)
    save(fig, "prior_sensitivity")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel-dir", type=Path, default=ROOT / "data/kernel")
    args = parser.parse_args()
    label_sources()
    easy_scorecard()
    clock_crps()
    feature_forest()
    goal_line_censoring(args.kernel_dir)
    midfield_cells()
    recovery_slopes()
    drive_outcomes()
    payoff_heatmap()
    prevent_support()
    prevent_confounding()
    end_of_half()
    decision_support()
    prior_sensitivity()


if __name__ == "__main__":
    main()
