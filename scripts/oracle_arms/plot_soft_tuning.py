"""
Plot of the S3 reading of the softmax plan (decision log 2026-12-20; soft_tuning_report.py).

Guess quality (p_eq on the keep_true ruler, ≤ 15 unseen cards, 16 chains × 200 steps, 95%
deal-bootstrap CI) of the hard top-3 guesser and the soft guesser: left, on the mixed table (ε 0.25,
heuristic and v0.1 rivals, 256 deals, seed 40) at the three tried temperatures; right, on the ε 0.25
field (64 deals, seed 40), where the hard model is exactly the rivals' rule, at the chosen T.

Run: PYTHONPATH=src:scripts .venv/bin/python scripts/oracle_arms/plot_soft_tuning.py
Output: results/specialist_levers/soft_play_model/s3_p_eq.{csv,png}
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from oracle_arms.soft_tuning_report import SEARCH_CUTOFF, run_temperature, shared_draw
from oracle_arms.tuning_report import cutoff_reading, load_run

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = REPO_ROOT / "results" / "specialist_analysis" / "weighted_guess"
OUTPUT_DIR = REPO_ROOT / "results" / "specialist_levers" / "soft_play_model"
MIXED_STEM = "ceiling_dev_n256_seed40_mcmc_c16_s200_stride1_u15_field-mixed"
MIXED_RUNS = (MIXED_STEM, f"{MIXED_STEM}_soft-T0.063", f"{MIXED_STEM}_soft-T0.126", f"{MIXED_STEM}_soft-T0.252")
EPS_RUNS = ("ceiling_dev_n64_seed40_mcmc_c16_s200_stride1_u25", "ceiling_dev_n64_seed40_mcmc_c16_s200_stride1_u15_soft-T0.063")
FIGURE_SIZE = (10, 4)
FIGURE_DPI = 150


def readings(stems):
    """One row per run: field label, guesser label, p_eq and CI at ≤ 15 unseen, one shared draw."""
    runs = []
    for stem in stems:
        runs.append(load_run(RUNS_DIR / f"{stem}.npz"))
    times_picked = shared_draw(runs[0])
    rows = []
    for index in range(len(stems)):
        temperature = run_temperature(RUNS_DIR / f"{stems[index]}.npz")
        if temperature is None:
            guesser = "hard top-3"
        else:
            guesser = f"soft T {temperature:g}"
        reading = cutoff_reading(runs[index], SEARCH_CUTOFF, times_picked)
        rows.append({"guesser": guesser, "p_eq": reading["p_equivalent"], "low": reading["p_equivalent_low"],
                     "high": reading["p_equivalent_high"], "decisions": reading["decisions"]})
    return rows


def main():
    """Reads both fields' runs, writes the table and the two-panel plot, prints the table."""
    panels = (("mixed table (256 deals)", readings(MIXED_RUNS)), ("ε 0.25 field (64 deals)", readings(EPS_RUNS)))
    with open(OUTPUT_DIR / "s3_p_eq.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["field", "guesser", "p_eq", "low", "high", "decisions"])
        writer.writeheader()
        for field, rows in panels:
            for row in rows:
                writer.writerow({"field": field, **row})

    figure, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE, sharey=True)
    for axis, (field, rows) in zip(axes, panels):
        for index in range(len(rows)):
            row = rows[index]
            if row["guesser"] == "hard top-3":
                color = "tab:grey"
            else:
                color = "tab:blue"
            axis.errorbar([index], [row["p_eq"]], yerr=[[row["p_eq"] - row["low"]], [row["high"] - row["p_eq"]]],
                          marker="o", capsize=5, color=color)
            print(f"{field}, {row['guesser']}: p_eq {row['p_eq']:.3f} [{row['low']:.3f}, {row['high']:.3f}], "
                  f"decisions {row['decisions']}")
        labels = []
        for row in rows:
            labels.append(row["guesser"])
        axis.set_xticks(list(range(len(rows))))
        axis.set_xticklabels(labels, fontsize="small")
        axis.set_title(field)
    axes[0].set_ylabel("guess quality p_eq (≤ 15 unseen)")
    figure.suptitle("S3: soft vs hard guesser, guess quality (dev seed 40)")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "s3_p_eq.png", dpi=FIGURE_DPI)
    plt.close(figure)


if __name__ == "__main__":
    main()
