"""
The reading of the blended-style guesser (decision log 2026-12-21, "Plan: blended-style guesser, an
extension of the search exploration").

Inputs are six run_weighted_guess.py runs on the styles table, over the same dev deals (seed 42,
256 deals, 16 chains, read at ≤ 15 unseen cards):
  at 200 steps: hard (the net's top 3), soft (Softmax over the net's Q), blend (every rival judged
    by all three bots averaged) and told (each rival judged by the bot really in its seat);
  at 400 steps: blend and told again, to see whether longer chains would change the answer.
All runs guess at the same decisions, so they share one bootstrap draw of deals and every
difference between two runs is paired.

p_eq is guess quality on the keep_true scale: 0 = no better than dealing the unseen cards at
random, 1 = the true hands. The report gives, for each run, p_eq over all unseen cards and over the
cards each rival style really holds, then reads the pre-set rule:
  blend reaches 0.5                -> plan the paired points eval;
  blend misses and told reaches    -> one style for everyone is too blurry, decide with Nate;
  both miss                        -> guesser work stops, negative result kept;
  anything else                    -> decide with Nate.
"Reaches" is CI low >= 0.5 at 200 steps, the main reading (Nate, 2026-12-21, before the reading run).
"Misses" is CI high < 0.5 at 200 and at 400 steps.

Known limit: the per-style numbers are a diagnostic. They pick cards by their true owner, so a
guesser that leans toward one seat looks better on that seat's cards and worse on the others'.

Run: PYTHONPATH=src:scripts .venv/bin/python scripts/oracle_arms/blend_report.py RUN.npz (six of them, any order)
Output: results/specialist_analysis/blend_guesser/blend_report.{json,png}
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from oracle_arms.run_cheating_search import BOOTSTRAP_SEED, STYLES_FIELD
from oracle_arms.run_weighted_guess import BLEND_GUESSER, SEATS_PER_TABLE, TOLD_GUESSER, mixed_field_seats
from oracle_arms.tuning_report import (
    cutoff_reading,
    load_run,
    paired_step_difference,
    rows_at_or_below,
    rows_in_key_order,
)
from owner_probe.keep_true_scale import keep_true_with_ci
from stacker.style_profiles import draw_deals

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "results" / "specialist_analysis" / "blend_guesser"
SEARCH_CUTOFF = 15
# The bar: about the guess quality at which late search started to pay on styles (sweep, 2026-12-21).
BAR = 0.5
SHORT_STEPS = 200
LONG_STEPS = 400
HARD_GUESSER = "hard"
SOFT_GUESSER = "soft"
# The runs the rule needs, as (guesser, steps), in the order they are printed and plotted.
NEEDED_RUNS = [
    (HARD_GUESSER, SHORT_STEPS),
    (SOFT_GUESSER, SHORT_STEPS),
    (BLEND_GUESSER, SHORT_STEPS),
    (BLEND_GUESSER, LONG_STEPS),
    (TOLD_GUESSER, SHORT_STEPS),
    (TOLD_GUESSER, LONG_STEPS),
]
# Settings every run must share, or the runs did not guess at the same decisions the same way.
SHARED_SETTINGS = ["field", "deals", "seed", "sampler", "chains", "stride", "max_unseen"]
# The styles table's rivals in seat order (run_cheating_search.field_agents_for).
STYLE_NAMES = ["heuristic", "greedy", "60M net"]
SEARCHER_NAME = "searcher"
ALL_CARDS = "all cards"
# The rule's four outcomes.
PLAN_POINTS_EVAL = "blend reaches 0.5: plan the paired points eval"
ONE_STYLE_TOO_BLURRY = "blend misses, told reaches: one style is too blurry, decide with Nate"
STOP_GUESSER_WORK = "both miss: guesser work stops, negative result kept"
DECIDE_WITH_NATE = "no clear answer: decide with Nate"
FIGURE_SIZE = (9, 4.5)
FIGURE_DPI = 150
GROUP_COLORS = ["black", "tab:orange", "tab:green", "tab:blue"]
# Sideways gap between one run's four points, in x-axis units (runs are 1 apart).
POINT_SPACING = 0.15


def blend_verdict(blend_short, blend_long, told_short, told_long):
    """
    The pre-set rule on four p_eq 95% CIs, each a (low, high) pair: blend and told, at SHORT_STEPS
    and at LONG_STEPS. Returns one of the four outcome strings.
    A CI that contains the bar neither reaches nor misses, so it falls through to "decide".
    """
    blend_reaches = blend_short[0] >= BAR
    told_reaches = told_short[0] >= BAR
    # A miss must hold for longer chains too, else the fault could be too few steps, not the guesser.
    blend_misses = blend_short[1] < BAR and blend_long[1] < BAR
    told_misses = told_short[1] < BAR and told_long[1] < BAR

    if blend_reaches:
        return PLAN_POINTS_EVAL
    elif blend_misses and told_reaches:
        return ONE_STYLE_TOO_BLURRY
    elif blend_misses and told_misses:
        return STOP_GUESSER_WORK
    else:
        return DECIDE_WITH_NATE


def cards_held_by_style(labels, deals, style_name):
    """
    Which unseen cards one rival style really holds.
    labels int [T, C]: each card's true owner per decision, counted from the searcher (0 = the seat
      after it, 1 = the next, 2 = the seat before it), other values = no rival. deals int [T].
    style_name: one of STYLE_NAMES. Returns float [T, C]: 1 on that style's cards, 0 elsewhere.
    """
    held = np.zeros(labels.shape, dtype=np.float64)
    for row in range(len(deals)):
        # Seat the names the way the game seated the agents, then find how far round the style sits.
        seat_names, searcher_seat = mixed_field_seats(int(deals[row]), SEARCHER_NAME, STYLE_NAMES)
        seats_after_searcher = (seat_names.index(style_name) - searcher_seat) % SEATS_PER_TABLE
        held[row] = labels[row] == seats_after_searcher - 1
    return held


def style_readings(run, times_picked):
    """
    p_eq with its 95% CI over all unseen cards and over each style's cards, at the search cutoff.
    run: a load_run dict. times_picked int [R, D]: the deal draw shared by every run.
    Returns dict: ALL_CARDS or style name -> keep_true_with_ci's dict.
    """
    readings = {ALL_CARDS: cutoff_reading(run, SEARCH_CUTOFF, times_picked)}
    rows = rows_in_key_order(run, rows_at_or_below(run, SEARCH_CUTOFF))
    for style_name in STYLE_NAMES:
        # The scorer averages over the cards marked 1, so marking one style's cards scores only those.
        held = cards_held_by_style(run["labels"][rows], run["deal"][rows], style_name)
        readings[style_name] = keep_true_with_ci(run["card_losses"][rows], run["floor_losses"][rows], held,
                                                 run["deal"][rows], times_picked)
    return readings


def load_needed_runs(npz_paths):
    """
    The six runs, keyed by (guesser, steps) as read from each run's json, never from its file name.
    Raises ValueError if a run is missing, repeated or unexpected, or if settings differ.
    Returns (runs, settings): two dicts with NEEDED_RUNS as keys.
    """
    runs = {}
    settings = {}
    for npz_path in npz_paths:
        run_settings = json.loads(Path(npz_path).with_suffix(".json").read_text())
        # The net-based guessers are both stored as "q"; only the soft one has a temperature.
        guesser = run_settings["guesser"]
        if guesser not in (BLEND_GUESSER, TOLD_GUESSER):
            if run_settings["temperature"] is None:
                guesser = HARD_GUESSER
            else:
                guesser = SOFT_GUESSER
        key = (guesser, run_settings["steps"])
        if key in runs or key not in NEEDED_RUNS:
            raise ValueError(f"repeated or unexpected run {key}: {npz_path}")
        runs[key] = load_run(npz_path)
        settings[key] = run_settings

    for key in NEEDED_RUNS:
        if key not in runs:
            raise ValueError(f"missing run {key}")
        for name in SHARED_SETTINGS:
            if settings[key][name] != settings[NEEDED_RUNS[0]][name]:
                raise ValueError(f"run {key} has a different {name}: {settings[key][name]}")
    if settings[NEEDED_RUNS[0]]["field"] != STYLES_FIELD:
        raise ValueError("these are not styles-table runs")

    # The guesser changes from 200 to 400 steps only in its steps, else the change is not the chains'.
    for guesser in (BLEND_GUESSER, TOLD_GUESSER):
        if settings[(guesser, SHORT_STEPS)]["slip"] != settings[(guesser, LONG_STEPS)]["slip"]:
            raise ValueError(f"the two {guesser} runs have different slips")
    return runs, settings


def plot_readings(readings, verdict, png_path):
    """
    p_eq with its CI, one group of points per run: all cards in black, then each style's cards.
    readings: dict (guesser, steps) -> style_readings dict. verdict: the title's outcome string.
    """
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    groups = [ALL_CARDS] + STYLE_NAMES
    for group_index in range(len(groups)):
        positions = []
        values = []
        below = []
        above = []
        for run_index in range(len(NEEDED_RUNS)):
            reading = readings[NEEDED_RUNS[run_index]][groups[group_index]]
            positions.append(run_index + group_index * POINT_SPACING)
            values.append(reading["p_equivalent"])
            below.append(reading["p_equivalent"] - reading["p_equivalent_low"])
            above.append(reading["p_equivalent_high"] - reading["p_equivalent"])
        axis.errorbar(positions, values, yerr=[below, above], fmt="o", capsize=3,
                      color=GROUP_COLORS[group_index], label=groups[group_index])
    axis.axhline(BAR, color="grey", linestyle="--", linewidth=0.8, label="bar 0.5")
    axis.axhline(0, color="black", linewidth=0.8)

    run_names = []
    for guesser, steps in NEEDED_RUNS:
        run_names.append(f"{guesser}\n{steps} steps")
    axis.set_xticks(list(range(len(NEEDED_RUNS))))
    axis.set_xticklabels(run_names)
    axis.set_ylabel("guess quality p_eq (0 = random, 1 = true hands)")
    axis.set_title(verdict, fontsize="medium")
    axis.legend(fontsize="small")
    figure.tight_layout()
    figure.savefig(png_path, dpi=FIGURE_DPI)
    plt.close(figure)


def main():
    """Reads the six runs, applies the rule, and writes and prints the report."""
    parser = argparse.ArgumentParser(description="Reading of the blended-style guesser.")
    parser.add_argument("runs", nargs="+", help="the six run_weighted_guess .npz files, any order")
    args = parser.parse_args()
    runs, settings = load_needed_runs(args.runs)

    # One draw of deals, shared by every run, so their differences are paired.
    first_run = runs[NEEDED_RUNS[0]]
    deal_count = len(np.unique(first_run["deal"][rows_at_or_below(first_run, SEARCH_CUTOFF)]))
    times_picked = draw_deals(deal_count, np.random.default_rng(BOOTSTRAP_SEED))

    readings = {}
    intervals = {}
    minus_hard = {}
    for key in NEEDED_RUNS:
        readings[key] = style_readings(runs[key], times_picked)
        all_cards = readings[key][ALL_CARDS]
        intervals[key] = (all_cards["p_equivalent_low"], all_cards["p_equivalent_high"])
        # Also the check that this run guessed at the same decisions as the hard run: it raises if not.
        minus_hard[key] = paired_step_difference(first_run, runs[key], SEARCH_CUTOFF, times_picked)
    longer_chains = {}
    for guesser in (BLEND_GUESSER, TOLD_GUESSER):
        longer_chains[guesser] = paired_step_difference(runs[(guesser, SHORT_STEPS)], runs[(guesser, LONG_STEPS)],
                                                        SEARCH_CUTOFF, times_picked)
    verdict = blend_verdict(intervals[(BLEND_GUESSER, SHORT_STEPS)], intervals[(BLEND_GUESSER, LONG_STEPS)],
                            intervals[(TOLD_GUESSER, SHORT_STEPS)], intervals[(TOLD_GUESSER, LONG_STEPS)])

    report_rows = []
    for key in NEEDED_RUNS:
        report_rows.append({"guesser": key[0], "steps": key[1], "slip": settings[key]["slip"],
                            "temperature": settings[key]["temperature"], "readings": readings[key],
                            "minus_hard": minus_hard[key]})
    report = {"verdict": verdict, "bar": BAR, "cutoff": SEARCH_CUTOFF, "deals_with_decisions": deal_count,
              "runs": report_rows, "change_200_to_400_steps": longer_chains, "inputs": args.runs}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "blend_report.json").write_text(json.dumps(report, indent=2) + "\n")
    plot_readings(readings, verdict, OUTPUT_DIR / "blend_report.png")

    for key in NEEDED_RUNS:
        for group, reading in readings[key].items():
            print(f"{key[0]} {key[1]} steps, {group}: p_eq {reading['p_equivalent']:.3f} "
                  f"[{reading['p_equivalent_low']:.3f}, {reading['p_equivalent_high']:.3f}]")
    for guesser, change in longer_chains.items():
        print(f"{guesser}, 400 - 200 steps: {change['difference']:+.3f} "
              f"[{change['difference_low']:+.3f}, {change['difference_high']:+.3f}]")
    print(f"verdict: {verdict}")


if __name__ == "__main__":
    main()
