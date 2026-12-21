"""
The S4 reading of the softmax plan (decision log 2026-12-20, "Plan: softmax play model (S1–S4),
pre-registered tuning and dev-eval rules").

The soft search at the S3-chosen T against three fields on dev seed 41, each paired deal by deal
with the hard search on the same deals (Dial 5 for the ε 0.25 field, eval 2 for heuristic and
styles). Per field: the soft search's gain over the specialist (its own per-deal CI) and soft
minus hard per deal with a 95% deal-bootstrap CI. Pass (decision log 2026-12-21, which amends the
2026-12-20 rule): the heuristic and styles gains, the fields that stand in for the site's players,
both have CI low > 0. The ε 0.25 field is a readout only: its rivals play exactly the guesser's
own model, and no site player does. A pass is not a claim: it leads to a pre-registered sealed confirm.

Run: PYTHONPATH=src:scripts .venv/bin/python scripts/oracle_arms/soft_eval_report.py --temperature T
Output: results/specialist_levers/soft_play_model/s4_report.{json,png}
"""

import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from oracle_arms.run_cheating_search import BOOTSTRAP_SEED
from stacker.evaluate import bootstrap_ci

REPO_ROOT = Path(__file__).resolve().parents[2]
HARD_DIR = REPO_ROOT / "results" / "specialist_explore" / "oracle_cheating_search"
SOFT_DIR = HARD_DIR
OUTPUT_DIR = REPO_ROOT / "results" / "specialist_levers" / "soft_play_model"
RUN_TAG = "late-u15_mcmc-c16-s200"
# (field, hard file tag, soft file tag before _soft-T<T>, the tag after it)
FIELDS = (
    ("eps0.25", "_field-eps0.25_seed41", "_field-eps0.25"),
    ("heuristic", "_field-heuristic_seed41", "_field-heuristic"),
    ("styles", "_field-styles_seed41", "_field-styles"),
)
SEED_TAG = "_seed41"
FIGURE_SIZE = (10, 4)
FIGURE_DPI = 150


def read_gaps(path):
    """{deal index: gap} from one run's per_deal CSV."""
    gaps = {}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            gaps[int(row["deal"])] = float(row["gap"])
    return gaps


def paired_differences(soft_gaps, hard_gaps):
    """Soft minus hard gap per deal, in deal order. Raises ValueError if the deal sets differ."""
    if sorted(soft_gaps) != sorted(hard_gaps):
        raise ValueError("soft and hard were not run on the same deals; they cannot be paired")
    differences = []
    for deal in sorted(soft_gaps):
        differences.append(soft_gaps[deal] - hard_gaps[deal])
    return differences


def s4_passes(heuristic_gain_low, styles_gain_low):
    """The S4 rule (decision log 2026-12-21): both site-like fields' gain CI lows above 0."""
    return heuristic_gain_low > 0.0 and styles_gain_low > 0.0


def main():
    """Reads the three soft runs and their hard pairs, writes the report and plot, prints them."""
    parser = argparse.ArgumentParser(description="S4 reading of the softmax plan.")
    parser.add_argument("--temperature", type=float, required=True)
    args = parser.parse_args()
    soft_suffix = f"_soft-T{args.temperature:g}{SEED_TAG}"

    rows = []
    for field, hard_tag, soft_tag in FIELDS:
        hard_summary = json.loads((HARD_DIR / f"summary_{RUN_TAG}{hard_tag}.json").read_text())
        soft_summary = json.loads((SOFT_DIR / f"summary_{RUN_TAG}{soft_tag}{soft_suffix}.json").read_text())
        hard_gaps = read_gaps(HARD_DIR / f"per_deal_{RUN_TAG}{hard_tag}.csv")
        soft_gaps = read_gaps(SOFT_DIR / f"per_deal_{RUN_TAG}{soft_tag}{soft_suffix}.csv")
        difference, difference_low, difference_high = bootstrap_ci(
            paired_differences(soft_gaps, hard_gaps), random.Random(BOOTSTRAP_SEED))
        rows.append({
            "field": field, "deals": soft_summary["deals"],
            "soft_gap": soft_summary["gap"], "soft_gap_low": soft_summary["gap_low"], "soft_gap_high": soft_summary["gap_high"],
            "hard_gap": hard_summary["gap"], "hard_gap_low": hard_summary["gap_low"], "hard_gap_high": hard_summary["gap_high"],
            "soft_minus_hard": difference, "soft_minus_hard_low": difference_low, "soft_minus_hard_high": difference_high,
            "soft_override_rate": soft_summary["override_rate"], "soft_git_commit": soft_summary["git_commit"],
        })
    by_field = {}
    for row in rows:
        by_field[row["field"]] = row
    passes = s4_passes(by_field["heuristic"]["soft_gap_low"], by_field["styles"]["soft_gap_low"])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {"temperature": args.temperature, "passes": passes, "fields": rows}
    (OUTPUT_DIR / "s4_report.json").write_text(json.dumps(report, indent=2) + "\n")

    # Left: hard and soft gains side by side per field. Right: soft minus hard per field.
    figure, (gain_axis, difference_axis) = plt.subplots(1, 2, figsize=FIGURE_SIZE)
    for index in range(len(rows)):
        row = rows[index]
        for offset, prefix, color, label in ((-0.12, "hard", "tab:grey", "hard top-3"),
                                             (0.12, "soft", "tab:blue", f"soft T {args.temperature:g}")):
            gap = row[f"{prefix}_gap"]
            below = gap - row[f"{prefix}_gap_low"]
            above = row[f"{prefix}_gap_high"] - gap
            if index == 0:
                legend_label = label
            else:
                legend_label = None
            gain_axis.errorbar([index + offset], [gap], yerr=[[below], [above]], marker="o", capsize=4,
                               color=color, label=legend_label)
        below = row["soft_minus_hard"] - row["soft_minus_hard_low"]
        above = row["soft_minus_hard_high"] - row["soft_minus_hard"]
        difference_axis.errorbar([index], [row["soft_minus_hard"]], yerr=[[below], [above]], marker="o", capsize=4,
                                 color="black")
    labels = []
    for row in rows:
        labels.append(row["field"])
    for axis in (gain_axis, difference_axis):
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_xticks(list(range(len(rows))))
        axis.set_xticklabels(labels)
    gain_axis.set_ylabel("search − specialist, points per hand")
    gain_axis.set_title("gain over the specialist")
    gain_axis.legend(fontsize="small")
    difference_axis.set_ylabel("soft − hard, points per hand")
    difference_axis.set_title("soft minus hard, paired by deal")
    if passes:
        verdict = "pass"
    else:
        verdict = "fail"
    figure.suptitle(f"S4: soft play model at T {args.temperature:g} vs hard top-3 (dev seed 41): {verdict}")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "s4_report.png", dpi=FIGURE_DPI)
    plt.close(figure)

    for row in rows:
        print(f"{row['field']}: soft {row['soft_gap']:+.4f} [{row['soft_gap_low']:+.4f}, {row['soft_gap_high']:+.4f}], "
              f"hard {row['hard_gap']:+.4f}, soft - hard {row['soft_minus_hard']:+.4f} "
              f"[{row['soft_minus_hard_low']:+.4f}, {row['soft_minus_hard_high']:+.4f}]")
    print(f"S4 passes: {passes}")


if __name__ == "__main__":
    main()
