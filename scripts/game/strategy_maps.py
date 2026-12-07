"""What does equilibrium end-of-half coaching look like? Strategy maps from the possession solver.

Reads (or solves and caches) the possession-solver tables and writes
``strategy_maps.json`` plus figures to ``reports/end-of-half-game``:

- ``drill``: two-minute-drill equilibrium call mixtures by clock, Q4 down 3 and Q2 tied;
- ``field_goal``: where a field-goal attempt on 1st–3rd down is the equilibrium action;
- ``clock``: tempo and timeout choices after an in-bounds 1st-down play, by margin and clock;
- ``kneel``: Q2 kneel-or-attack by field position and clock;
- ``try`` and ``onside``: two-point and onside-kick choices by margin and clock (Q4).

uv run --with matplotlib python scripts/game/strategy_maps.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from football_transition.core.dataset import DEFENSE, OFFENSE
from football_transition.game.coaches import Planner
from football_transition.game.possession import ACTIONS
from football_transition.game.value import DEFAULT_PATH, WinProbability
from football_transition.kernel.sampler import ScrimmageKernel
from football_transition.transition import Models

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GRAY = "#9c9c9c"
INK, INK2 = "#191919", "#666666"
CALL_COLORS = dict(zip(OFFENSE, (BLUE, ORANGE, AQUA, YELLOW), strict=True))
DEF_COLORS = dict(zip(DEFENSE, (VIOLET, RED, GREEN, MAGENTA), strict=True))


def drill(planner: Planner, quarter: int, margin: int, receives: bool, y: int, a: int, b: int) -> dict:
    game, tables = planner.tables("possession", quarter, margin, receives)
    out = {"quarter": quarter, "margin": margin, "yardline_100": y, "down": 1, "to_go": 10, "timeouts": [a, b],
           "defense_calls": list(game.calls), "clock": [], "value": [], "offense": [], "defense": []}
    for t in range(120, 0, -5):
        d = game.snap_decision(tables, t, y, 1, 10, a, b)
        out["clock"].append(t)
        out["value"].append(round(d.value, 4))
        out["offense"].append([round(float(p), 4) for p in d.offense])
        out["defense"].append([round(float(p), 4) for p in d.defense])
    return out


def field_goal_map(planner: Planner, quarter: int, margin: int, receives: bool, down: int, a: int, b: int) -> dict:
    game, tables = planner.tables("possession", quarter, margin, receives)
    clocks, yards = list(range(2, 61, 2)), list(range(1, 46))
    best = []
    for t in clocks:
        row = []
        for y in yards:
            d = game.snap_decision(tables, t, y, down, min(10, y), a, b)
            row.append(ACTIONS[int(np.argmax(d.offense))] if d.offense[4:].max() == 1 else "play")
        best.append(row)
    return {"quarter": quarter, "margin": margin, "down": down, "timeouts": [a, b], "clock": clocks,
            "yardline_100": yards, "action": best}


def clock_map(planner: Planner, quarter: int, margins: range, y: int, a: int, b: int) -> dict:
    clocks = list(range(5, 121, 5))
    grid = []
    for m in margins:
        game, tables = planner.tables("possession", quarter, m, False)
        row = []
        for t in clocks:
            c = game.clock_options(tables, t, y, 2, 6, a, b)
            row.append("offense_timeout" if c.offense_calls_timeout else
                       "defense_timeout" if c.defense_calls_timeout else c.best_tempo)
        grid.append(row)
    return {"quarter": quarter, "margin": list(margins), "clock": clocks, "yardline_100": y, "down": 2, "to_go": 6,
            "timeouts": [a, b], "choice": grid}


def kneel_map(planner: Planner, margin: int, receives: bool, a: int, b: int) -> dict:
    game, tables = planner.tables("possession", 2, margin, receives)
    clocks, yards = list(range(2, 61, 2)), list(range(50, 100, 2))
    gain = []
    for t in clocks:
        row = []
        for y in yards:
            d = game.snap_decision(tables, t, y, 1, 10, a, b)
            row.append(round(float(max(d.value - d.special[0], 0.0)), 5))  # value of not kneeling
        gain.append(row)
    return {"margin": margin, "receives_second_half": receives, "timeouts": [a, b], "clock": clocks,
            "yardline_100": yards, "attack_gain": gain}


def try_map(planner: Planner, margins: range) -> dict:
    cont = planner.game(4, 0, False).cont
    clocks = list(range(0, 121, 5))
    gain = []
    for m in margins:
        v = cont.try_values(m)
        gain.append([round(float(v["two_point"][t, 2, 2] - v["extra_point"][t, 2, 2]), 5) for t in clocks])
    return {"margin_before_touchdown": list(margins), "clock": clocks, "timeouts": [2, 2],
            "two_point_gain": gain, "rates": planner.models.try_probabilities}


def onside_map(planner: Planner, margins: range) -> dict:
    cont = planner.game(4, 0, False).cont
    clocks = list(range(5, 121, 5))
    gain = [[round(float(cont._kick_value(m, "onside")[t, a, 3] - cont._kick_value(m, "standard")[t, a, 3]), 5)
             for t in clocks] for m in margins for a in (0, 3)]
    return {"margin": list(margins), "kicking_timeouts": [0, 3], "receiving_timeouts": 3, "clock": clocks,
            "onside_gain": gain}


def behaviour(games: Path) -> dict:
    """Decisions per half by coach and quarter in the tournament (offense actions, tempo, timeouts, tries, kicks)."""
    import pandas as pd

    frame = pd.read_json(games, lines=True)
    rows = [(r.a if side == "A" else r.b, r.quarter, action, n) for r in frame.itertuples()
            for key, n in r.actions.items() for side, action in [key.split(":", 1)]]
    counts = pd.DataFrame(rows, columns=["coach", "quarter", "action", "n"]).groupby(
        ["quarter", "coach", "action"]).n.sum()
    halves = pd.concat([frame[["a", "quarter"]].rename(columns={"a": "coach"}),
                        frame[["b", "quarter"]].rename(columns={"b": "coach"})]).groupby(["quarter", "coach"]).size()
    rates = (counts / halves.reindex(counts.droplevel("action").index).to_numpy()).round(3)
    return {f"Q{q}": {coach: rates.loc[(q, coach)].to_dict() for coach in rates.loc[q].index.unique("coach")}
            for q in rates.index.unique("quarter")}


def plot(results: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "pdf.fonttype": 42})
    # 1. Two-minute drill mixtures.
    panels = [k for k in results if k.startswith("drill")]
    fig, axes = plt.subplots(len(panels), 2, figsize=(13, 3.6 * len(panels)), constrained_layout=True, squeeze=False)
    for row, key in zip(axes, panels, strict=True):
        r = results[key]
        t = np.array(r["clock"])
        off = np.array(r["offense"])
        stack = [off[:, i] for i in range(4)] + [off[:, 4:].sum(1)]
        row[0].stackplot(t, *stack, colors=[*CALL_COLORS.values(), GRAY], edgecolor="white", linewidth=1,
                         labels=[*OFFENSE, "kneel/spike/kick"])
        de = np.array(r["defense"])
        row[1].stackplot(t, *de.T, colors=[DEF_COLORS[c] for c in r["defense_calls"]], edgecolor="white",
                         linewidth=1, labels=[c.replace("_", " ") for c in r["defense_calls"]])
        title = (f"Q{r['quarter']}, margin {r['margin']:+d}, 1st & 10 at own {100 - r['yardline_100']}, "
                 f"timeouts {r['timeouts'][0]}–{r['timeouts'][1]}{r.get('note', '')}")
        for ax, side in zip(row, ("Offense", "Defense"), strict=True):
            ax.set(xlim=(120, 5), ylim=(0, 1), xlabel="Seconds left in the quarter", ylabel="Equilibrium probability",
                   title=f"{side}: {title}")
            ax.title.set_fontsize(10.5)
            ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False, fontsize=9)
    fig.savefig(out / "drill_mixtures.png", dpi=200)
    plt.close(fig)

    # 2. Field-goal and kneel maps.
    fg = [k for k in results if k.startswith("field_goal")]
    fig, axes = plt.subplots(1, len(fg) + 1, figsize=(5.2 * (len(fg) + 1), 4.6), constrained_layout=True)
    names = ["play", "field_goal", "spike", "kneel", "punt"]
    cmap = ListedColormap(["#eeeeee", BLUE, ORANGE, AQUA, YELLOW])
    for ax, key in zip(axes, fg, strict=False):
        r = results[key]
        code = np.array([[names.index(a) for a in row] for row in r["action"]])
        ax.imshow(code, origin="lower", aspect="auto", cmap=cmap, vmin=-0.5, vmax=4.5,
                  extent=(0.5, 45.5, 1, 61))
        ax.set(xlabel="Yards to the goal line", ylabel="Seconds left", title=(
            f"Q{r['quarter']}, margin {r['margin']:+d}, down {r['down']}: equilibrium action"))
        ax.title.set_fontsize(10.5)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#eeeeee", BLUE, ORANGE, AQUA)]
    axes[0].legend(handles, ["scrimmage call", "field goal", "spike", "kneel"], loc="upper right", fontsize=9,
                   frameon=True)
    r = results["kneel"]
    im = axes[-1].imshow(np.array(r["attack_gain"]) * 100, origin="lower", aspect="auto", cmap="Blues",
                         extent=(49, 99, 1, 61), vmin=0)
    axes[-1].set(xlabel="Yards to the goal line", ylabel="Seconds left",
                 title=f"Q2, margin {r['margin']:+d}: win % gained by attacking instead of kneeling")
    axes[-1].title.set_fontsize(10.5)
    fig.colorbar(im, ax=axes[-1], label="Percentage points")
    fig.savefig(out / "kick_and_kneel_maps.png", dpi=200)
    plt.close(fig)

    # 3. Clock choices.
    r = results["clock"]
    names = ["hurry", "normal", "drain", "offense_timeout", "defense_timeout"]
    code = np.array([[names.index(c) for c in row] for row in r["choice"]])
    fig, ax = plt.subplots(figsize=(8.5, 5), constrained_layout=True)
    ax.imshow(code, origin="lower", aspect="auto", cmap=ListedColormap([ORANGE, "#dddddd", BLUE, AQUA, VIOLET]),
              vmin=-0.5, vmax=4.5, extent=(2.5, 122.5, r["margin"][0] - 0.5, r["margin"][-1] + 0.5))
    ax.set(xlabel="Seconds left (Q4)", ylabel="Offense score margin",
           title=(f"Dead ball, clock running: 2nd & 6 at the {r['yardline_100']}, timeouts "
                  f"{r['timeouts'][0]}–{r['timeouts'][1]}"))
    ax.invert_xaxis()
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (ORANGE, "#dddddd", BLUE, AQUA, VIOLET)]
    ax.legend(handles, ["hurry", "normal huddle", "drain the play clock", "offense timeout", "defense timeout"],
              loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    fig.savefig(out / "clock_choices.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel-dir", type=Path, default=Path("data/kernel"))
    parser.add_argument("--leaf", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/game/tables"))
    parser.add_argument("--output", type=Path, default=Path("reports/end-of-half-game"))
    parser.add_argument("--games", type=Path, default=Path("reports/end-of-half-game/tournament/games.jsonl"))
    args = parser.parse_args()
    kernel, models, leaf = ScrimmageKernel.load(args.kernel_dir), Models.load(), WinProbability.load(args.leaf)

    def planner(calls=DEFENSE) -> Planner:
        return Planner(kernel.params, models, leaf, horizon=120, cache_dir=args.cache_dir, leaf_path=args.leaf,
                       defense_calls=calls, keep=2)

    full, no_prevent = planner(), planner(DEFENSE[1:])
    results = {
        "drill_q4_down3": drill(full, 4, -3, False, 75, 2, 3),
        "drill_q4_down3_no_prevent": {**drill(no_prevent, 4, -3, False, 75, 2, 3), "note": " (no Prevent)"},
        "drill_q2_tied": drill(full, 2, 0, False, 75, 2, 3),
        "field_goal_q4_down3_third": field_goal_map(full, 4, -3, False, 3, 0, 3),
        "field_goal_q2_tied_second": field_goal_map(full, 2, 0, False, 2, 1, 3),
        "kneel": kneel_map(full, 0, False, 3, 3),
        "clock": clock_map(full, 4, range(-8, 9), 50, 2, 2),
        "try": try_map(full, range(-14, 15)),
        "onside": onside_map(full, range(-16, 1)),
        "behaviour_per_half": behaviour(args.games),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "strategy_maps.json").write_text(json.dumps(results) + "\n")
    plot(results, args.output)


if __name__ == "__main__":
    main()
