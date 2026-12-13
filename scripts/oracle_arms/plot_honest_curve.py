"""
Plots the honest search keep_true curve (stage plan `specialist_levers`, stage 2c piece 9).

Each point is one run of run_cheating_search.py: the search player's points per hand minus the
greedy specialist's, against the same noisy field, with its 95% deal-bootstrap interval. The
x axis is keep_true, the chance that a guessed deal keeps each unseen card with its true owner:
0 is a fair guess from the seat's own view, 1 is the cheating search (its own earlier run). The
curve shows how good a guess about the rival hands must be before search beats the specialist.
The dashed line is the +0.05 reading rule, which is read at keep_true 0 only.

Late-only runs (decision log 2026-12-12): each extra series is the same players searching only at
or below one cutoff of unseen cards (run_cheating_search --search-cutoff), one series per cutoff
found on disk. Cutoff 15 has a pre-registered rule, read by hand: late keep_true 1 upper bound
below +0.05 closes the late path; late keep_true 0.5 lower bound above 0 says an honest late-only
search is worth building. The other cutoffs (the cutoff dial sweep) are diagnostics with no rule.

Run: PYTHONPATH=src:scripts .venv/bin/python scripts/oracle_arms/plot_honest_curve.py
Output: results/specialist_explore/oracle_cheating_search/honest_curve_k16_field-eps0.25.{csv,png}
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results" / "specialist_explore" / "oracle_cheating_search"
# The curve's run settings: guesses per turn and the field's off-top move rate.
SAMPLES = 16
FIELD_EPSILON = 0.25
# The cheating search's run on the same field is the keep_true 1 point.
CHEATING_KEEP_TRUE = 1.0
# The +0.05 points-per-hand reading rule (decision log 2026-12-11).
READING_THRESHOLD = 0.05
# Late-only summaries carry this file tag, followed by their cutoff.
LATE_TAG = "late-u"
# Horizontal nudge per cutoff series so points at the same keep_true do not hide each other.
SERIES_OFFSET = 0.012
# Colors for the cutoff series, earliest first; blue stays the whole-game curve's.
SERIES_COLORS = ["tab:purple", "tab:orange", "tab:green", "tab:red", "tab:brown", "tab:pink"]
FIGURE_SIZE = (6, 4)
FIGURE_DPI = 150


def curve_rows():
    """
    One row per point of the curve, sorted by keep_true: keep_true, gap, gap_low, gap_high,
    deals, override_rate and the agent that played it. Honest points come from their summary
    files; the cheating search's summary on the same field is the keep_true 1 point.
    """
    rows = []
    pattern = f"summary_honest-k{SAMPLES}-p*_field-eps{FIELD_EPSILON:.2f}.json"
    for path in sorted(RESULTS_DIR.glob(pattern)):
        summary = json.loads(path.read_text())
        rows.append(curve_row(summary["keep_true"], summary, "honest"))

    cheating_path = RESULTS_DIR / f"summary_field-eps{FIELD_EPSILON:.2f}.json"
    cheating_summary = json.loads(cheating_path.read_text())
    rows.append(curve_row(CHEATING_KEEP_TRUE, cheating_summary, "cheating"))

    rows.sort(key=row_keep_true)
    return rows


def late_series():
    """
    The late-only points grouped by cutoff: {cutoff: rows sorted by keep_true}, rows in the same
    form as curve_rows. Every late summary on this field counts: an honest run with SAMPLES
    guesses sits at its keep_true, the cheating search's run at keep_true 1.
    """
    series = {}
    pattern = f"summary_{LATE_TAG}*_field-eps{FIELD_EPSILON:.2f}.json"
    for path in sorted(RESULTS_DIR.glob(pattern)):
        summary = json.loads(path.read_text())
        cutoff = summary["search_cutoff"]
        if summary["agent"] == "cheating":
            row = curve_row(CHEATING_KEEP_TRUE, summary, "cheating", cutoff)
        elif summary["samples"] == SAMPLES:
            row = curve_row(summary["keep_true"], summary, "honest", cutoff)
        else:
            continue
        if cutoff not in series:
            series[cutoff] = []
        series[cutoff].append(row)

    for cutoff in series:
        series[cutoff].sort(key=row_keep_true)
    return series


def curve_row(keep_true, summary, agent, search_cutoff=None):
    """One curve point from a run summary; search_cutoff None is the whole-game search."""
    return {
        "keep_true": keep_true, "search_cutoff": search_cutoff, "gap": summary["gap"], "gap_low": summary["gap_low"],
        "gap_high": summary["gap_high"], "deals": summary["deals"],
        "override_rate": summary["override_rate"], "agent": agent,
    }


def row_keep_true(row):
    return row["keep_true"]


def error_bar_series(rows):
    """keep_trues, gaps, and the distances below and above each gap, for errorbar."""
    keep_trues = []
    gaps = []
    below = []
    above = []
    for row in rows:
        keep_trues.append(row["keep_true"])
        gaps.append(row["gap"])
        below.append(row["gap"] - row["gap_low"])
        above.append(row["gap_high"] - row["gap"])
    return keep_trues, gaps, below, above


def write_curve(rows, late):
    """
    Writes the whole-game curve and the late-only series (late: {cutoff: rows}) as one CSV and
    one PNG beside the run summaries; returns the PNG path.
    """
    late_rows = []
    for cutoff in sorted(late):
        for row in late[cutoff]:
            late_rows.append(row)
    stem = f"honest_curve_k{SAMPLES}_field-eps{FIELD_EPSILON:.2f}"
    with open(RESULTS_DIR / f"{stem}.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows + late_rows:
            writer.writerow(row)

    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    keep_trues, gaps, below, above = error_bar_series(rows)
    axis.errorbar(keep_trues, gaps, yerr=[below, above], marker="o", capsize=4, color="tab:blue",
                  label="search every turn")
    # One series per cutoff, earliest search (largest cutoff) first, each nudged sideways.
    series_index = 0
    for cutoff in sorted(late, reverse=True):
        series_index += 1
        keep_trues, gaps, below, above = error_bar_series(late[cutoff])
        shifted = []
        for keep_true in keep_trues:
            shifted.append(keep_true - series_index * SERIES_OFFSET)
        color = SERIES_COLORS[(series_index - 1) % len(SERIES_COLORS)]
        axis.errorbar(shifted, gaps, yerr=[below, above], marker="s", capsize=4, linestyle=":",
                      color=color, label=f"search at ≤ {cutoff} unseen cards")
    axis.axhline(0, color="black", linewidth=0.8)
    axis.axhline(READING_THRESHOLD, color="grey", linestyle="--", linewidth=0.8, label="+0.05 rule (read at 0)")
    axis.set_xlabel("keep_true: chance a guess keeps each unseen card with its owner")
    axis.set_ylabel("search − specialist, points per hand")
    axis.set_title(f"Honest search, top 3 moves, k = {SAMPLES}, field ε = {FIELD_EPSILON}")
    axis.legend(loc="lower right", fontsize="small")
    figure.tight_layout()
    png_path = RESULTS_DIR / f"{stem}.png"
    figure.savefig(png_path, dpi=FIGURE_DPI)
    plt.close(figure)
    return png_path


def main():
    rows = curve_rows()
    late = late_series()
    printed = list(rows)
    for cutoff in sorted(late):
        printed.extend(late[cutoff])
    for row in printed:
        print(f"keep_true {row['keep_true']:.2f}, cutoff {row['search_cutoff']}: "
              f"{row['gap']:+.3f} [{row['gap_low']:+.3f}, {row['gap_high']:+.3f}]")
    print(f"figure: {write_curve(rows, late)}")


if __name__ == "__main__":
    main()
