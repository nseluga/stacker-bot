"""
Eval 2 plot (not gating; decision log 2026-12-20): the honest late MCMC search against fields it
does not model.

The search's guesser assumes its rivals are the ε 0.25 noisy specialist. Three dev runs on seed 41
put it against: that field itself (Dial 5), the heuristic bot in every field seat, and the M3 styles
table (heuristic, greedy, the 60M net). For each, the left panel shows the search's gain over the
greedy specialist (points per hand, 95% deal-bootstrap CI) and the right panel how often the
guesser found no deal that explains the rivals' moves and fell back to uniform guesses.

Run: PYTHONPATH=src:scripts .venv/bin/python scripts/oracle_arms/plot_field_robustness.py
Output: results/specialist_explore/oracle_cheating_search/field_robustness_late-u15_mcmc-c16-s200_seed41.{csv,png}
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results" / "specialist_explore" / "oracle_cheating_search"
RUN_TAG = "late-u15_mcmc-c16-s200"
# (label, file tag) per field, the field the guesser models first.
FIELDS = (
    ("ε 0.25 specialist\n(modelled, Dial 5)", "_field-eps0.25_seed41"),
    ("heuristic", "_field-heuristic_seed41"),
    ("styles table", "_field-styles_seed41"),
)
OUTPUT_STEM = f"field_robustness_{RUN_TAG}_seed41"
FIGURE_SIZE = (10, 4)
FIGURE_DPI = 150


def main():
    """Reads the three summaries, writes the table and the two-panel plot, prints the table."""
    rows = []
    for label, tag in FIELDS:
        summary = json.loads((RESULTS_DIR / f"summary_{RUN_TAG}{tag}.json").read_text())
        rows.append({
            "field": label.replace("\n", " "), "deals": summary["deals"], "gap": summary["gap"],
            "gap_low": summary["gap_low"], "gap_high": summary["gap_high"],
            "searched_turns": summary["searched_turns"], "override_rate": summary["override_rate"],
            "fallback_share": summary["fallback_share"], "git_commit": summary["git_commit"],
        })
    with open(RESULTS_DIR / f"{OUTPUT_STEM}.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    labels = []
    for label, _tag in FIELDS:
        labels.append(label)
    positions = list(range(len(rows)))
    figure, (gap_axis, fallback_axis) = plt.subplots(1, 2, figsize=FIGURE_SIZE)
    for index in positions:
        row = rows[index]
        below = row["gap"] - row["gap_low"]
        above = row["gap_high"] - row["gap"]
        gap_axis.errorbar([index], [row["gap"]], yerr=[[below], [above]], marker="o", capsize=5, color="tab:blue")
    gap_axis.axhline(0, color="black", linewidth=0.8)
    gap_axis.set_xticks(positions)
    gap_axis.set_xticklabels(labels, fontsize="small")
    gap_axis.set_ylabel("search − specialist, points per hand")
    gap_axis.set_title("gain over the specialist")

    fallback_shares = []
    for row in rows:
        fallback_shares.append(row["fallback_share"])
    fallback_axis.bar(positions, fallback_shares, color="tab:red")
    fallback_axis.set_xticks(positions)
    fallback_axis.set_xticklabels(labels, fontsize="small")
    fallback_axis.set_ylim(0, 1)
    fallback_axis.set_ylabel("share of searched turns")
    fallback_axis.set_title("no explaining deal found (uniform fallback)")
    figure.suptitle("Honest late MCMC search vs fields it does not model (dev seed 41)")
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / f"{OUTPUT_STEM}.png", dpi=FIGURE_DPI)
    plt.close(figure)

    for row in rows:
        print(f"{row['field']}: {row['gap']:+.4f} [{row['gap_low']:+.4f}, {row['gap_high']:+.4f}], deals {row['deals']}, "
              f"searched {row['searched_turns']}, overrides {row['override_rate']:.3f}, fallback {row['fallback_share']:.3f}")


if __name__ == "__main__":
    main()
