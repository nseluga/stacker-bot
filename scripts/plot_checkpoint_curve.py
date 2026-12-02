"""
Plots one training run's learning curve from the files scripts/evaluate_checkpoints.py writes
(stage plan specialist_explore, stage 4 piece 14; several files on one figure: stage plan
specialist, stage 1).

One panel: training samples seen (x) against the checkpoint's mean points per deal over the
field (y), one line per field agent, the 95% bootstrap CI as a band, and 0 marked. A band clear
of 0 is an edge on these dev deals (exploration, not evidence).

The evaluation writes one file per kind of field: the plain fields (heuristic, greedy) in one,
each mixed table (mixed-styles, mixed-nets) in its own. Several files given together are drawn on
the same axes, so the fields can be compared at each checkpoint. They must come from the same
run, dev-deal seed and deal count; otherwise the points are not comparable and the script stops.

It also prints, per point, the standard deviation of the per-deal differences and the smallest
edge that many deals can detect, 2.8 σ / √N (2.8 = 1.96 + 0.84: a two-sided 5% false alarm rate
and 80% power; stage plan baselines, Colas 2018). The deal count was planned from σ = 0.376.

Run from the repo root:
    .venv/bin/python scripts/plot_checkpoint_curve.py --curve results/<slug>/runs/<run>/<name>.csv
Reads <name>.csv and <name>.json (for the deal count). Writes <name>.png beside them.

All of a run's fields on one figure (--out is required with more than one file). Name each curve
file in full: a glob such as *mixed-nets*.csv also matches its per-deal *_deals.csv file.
    .venv/bin/python scripts/plot_checkpoint_curve.py \\
        --curve <dir>/<fields name>.csv <dir>/<styles name>.csv <dir>/<nets name>.csv \\
        --out <dir>/<run>_all_fields.png
"""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Power-analysis multiplier: z for a two-sided 5% test (1.96) plus z for 80% power (0.84).
POWER_MULTIPLIER = 2.8
# The x-axis is in millions of samples.
SAMPLES_PER_MILLION = 1_000_000

# Colors: categorical slots of the dataviz reference palette in fixed order (heuristic and greedy
# as in plot_pilot.py); a field not listed here gets matplotlib's next default color. Orange and
# yellow sit at the palette checker's normal-vision floor when every line can cross every other,
# so each field also gets its own marker shape. Text and grid in neutrals.
FIELD_COLORS = {
    "heuristic": "#2a78d6",
    "greedy": "#eb6834",
    "mixed-styles": "#00b894",
    "mixed-nets": "#f2a600",
}
FIELD_MARKERS = {"heuristic": "o", "greedy": "s", "mixed-styles": "^", "mixed-nets": "D"}
DEFAULT_MARKER = "o"
TEXT_SECONDARY = "#52514e"
GRID_COLOR = "#e4e3df"
BAND_ALPHA = 0.2


def read_curve(curve_path):
    """
    Reads one curve file and its summary.
    curve_path: Path of a <name>.csv from evaluate_checkpoints.py (columns checkpoint, samples,
    field, mean, ci_low, ci_high, standard_deviation, seconds), with <name>.json beside it.
    Returns (summary dict, rows_by_field): rows_by_field[field] is that field's rows in file
    order, which is training order.
    """
    summary = json.loads(curve_path.with_suffix(".json").read_text())
    rows_by_field = {}
    with open(curve_path) as handle:
        for row in csv.DictReader(handle):
            field = row["field"]
            if field not in rows_by_field:
                rows_by_field[field] = []
            rows_by_field[field].append(row)
    return summary, rows_by_field


def plot_curve(curve_paths, plot_path):
    """
    Draws every field of the given curve files on one figure and prints each point's σ and
    detectable edge.
    curve_paths: list of Paths of <name>.csv files from evaluate_checkpoints.py, each with its
    <name>.json beside it; all from one run, one dev-deal seed and one deal count.
    plot_path: Path the PNG is written to.
    Returns (plot_path, figure). Raises SystemExit when the files differ in run, seed or deal
    count, or when two files hold the same field.
    """
    # The first file sets the run, seed and deal count every other file must match: points from
    # another run or another deal set are not comparable, and the detectable edge below uses one
    # deal count for every point.
    first_summary = None
    # rows_by_field[field] = that field's rows; source_by_field[field] = the file it came from.
    rows_by_field = {}
    source_by_field = {}
    for curve_path in curve_paths:
        summary, file_rows_by_field = read_curve(curve_path)
        if first_summary is None:
            first_summary = summary
        for key in ("run", "seed", "deals"):
            if summary[key] != first_summary[key]:
                raise SystemExit(
                    f"{curve_path} has {key} {summary[key]!r}, but {curve_paths[0]} has "
                    f"{first_summary[key]!r}; only curves of one run on one deal set plot together"
                )
        # One line per field: a field in two files would mix two sources in one line.
        for field, rows in file_rows_by_field.items():
            if field in rows_by_field:
                raise SystemExit(
                    f"field {field!r} is in both {source_by_field[field]} and {curve_path}"
                )
            rows_by_field[field] = rows
            source_by_field[field] = curve_path
    deals = first_summary["deals"]

    figure, axis = plt.subplots(figsize=(9, 5))
    for field, rows in rows_by_field.items():
        millions = []
        means = []
        lows = []
        highs = []
        for row in rows:
            millions.append(int(row["samples"]) / SAMPLES_PER_MILLION)
            means.append(float(row["mean"]))
            lows.append(float(row["ci_low"]))
            highs.append(float(row["ci_high"]))
            sigma = float(row["standard_deviation"])
            detectable = POWER_MULTIPLIER * sigma / math.sqrt(deals)
            print(
                f"{int(row['samples']):>12,} samples vs {field}: mean {float(row['mean']):+.3f}, "
                f"σ {sigma:.3f}, detects {detectable:.3f}"
            )
        # None: matplotlib picks its next default color.
        color = FIELD_COLORS.get(field)
        marker = FIELD_MARKERS.get(field, DEFAULT_MARKER)
        (line,) = axis.plot(
            millions, means, marker=marker, markersize=4, linewidth=2, color=color,
            label=f"vs {field}",
        )
        # The band takes the line's color, whichever way it was chosen.
        axis.fill_between(millions, lows, highs, color=line.get_color(), alpha=BAND_ALPHA,
                          linewidth=0)

    axis.axhline(0, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    axis.set_xlabel("training samples seen (millions)")
    axis.set_ylabel("mean points per deal over the field (95% bootstrap CI)")
    axis.set_title(
        f"{first_summary['run']}: {deals} dev deals, seed {first_summary['seed']}", loc="left",
        fontsize=11,
    )
    axis.grid(color=GRID_COLOR, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    axis.legend(frameon=False, fontsize=9, loc="lower right")

    figure.tight_layout()
    figure.savefig(plot_path, dpi=150)
    return plot_path, figure


def main():
    """Parses the command line and plots the named curve files."""
    parser = argparse.ArgumentParser(description="Plot a run's checkpoint curve.")
    parser.add_argument("--curve", required=True, type=Path, nargs="+", help="curve .csv files")
    parser.add_argument("--out", type=Path, help="the PNG; required with more than one file")
    args = parser.parse_args()
    # One file keeps the old default, <name>.png beside it. Several files have no natural name,
    # and a default could overwrite one file's own plot, so they need --out.
    if args.out is not None:
        plot_path = args.out
    elif len(args.curve) == 1:
        plot_path = args.curve[0].with_suffix(".png")
    else:
        raise SystemExit("give --out for a combined plot of several curve files")
    plot_path, _ = plot_curve(args.curve, plot_path)
    print(f"wrote {plot_path}")


if __name__ == "__main__":
    main()
