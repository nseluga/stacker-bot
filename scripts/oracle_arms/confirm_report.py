"""
The Dial 6 confirm report (cutoff dial; decision log 2026-12-19, "Pre-registered: honest late MCMC
search, dev eval (Dial 5) and confirm plan (Dial 6)").

The honest late MCMC search was played against the greedy specialist on the same 200 sealed 4p1d
deals three times: with the W512 120M nets of seeds 20, 21 and 23 (each net plays every role),
scored at test seeds 0, 1 and 2. The pre-registered reading pools the three: for each deal, the
mean of its three per-deal gaps; the claim passes when the 95% deal-bootstrap CI of that pooled
mean has its lower bound above 0. Each net's own gap and CI, and the mean ± spread over nets, are
reported beside it. The Dial 5 dev point (seed 41, net 20) is drawn for reference, not pooled.

Run: PYTHONPATH=src:scripts .venv/bin/python scripts/oracle_arms/confirm_report.py
Output: results/specialist_levers/mcmc_search_confirm/confirm_report.{json,csv,png}
"""

import csv
import json
import random
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stacker.evaluate import bootstrap_ci

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIRM_DIR = REPO_ROOT / "results" / "specialist_levers" / "mcmc_search_confirm"
DEV_DIR = REPO_ROOT / "results" / "specialist_explore" / "oracle_cheating_search"
DEV_SUMMARY = "summary_late-u15_mcmc-c16-s200_field-eps0.25_seed41.json"
RUN_TAG = "late-u15_mcmc-c16-s200_field-eps0.25"
# The pre-registered confirm pairs: (net training seed, test seed), and each run's file tag.
CONFIRM_RUNS = ((20, 0, "_seed0_confirm"), (21, 1, "_seed1_net-seed21_confirm"), (23, 2, "_seed2_net-seed23_confirm"))
BOOTSTRAP_SEED = 22
FIGURE_SIZE = (7, 4)
FIGURE_DPI = 150


def read_gaps(path):
    """{deal index: gap} from one run's per_deal CSV."""
    gaps = {}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            gaps[int(row["deal"])] = float(row["gap"])
    return gaps


def pooled_gaps(gaps_by_net):
    """
    The per-deal gap averaged over nets, in deal order.
    gaps_by_net: list of {deal index: gap}, one per net; every net must hold the same deals,
      since pooling pairs the nets deal by deal.
    Returns a list of floats, one per deal. Raises ValueError if the deal sets differ.
    """
    deals = sorted(gaps_by_net[0])
    for gaps in gaps_by_net:
        if sorted(gaps) != deals:
            raise ValueError("the nets were not scored on the same deals; they cannot be pooled")

    pooled = []
    for deal in deals:
        total = 0.0
        for gaps in gaps_by_net:
            total = total + gaps[deal]
        pooled.append(total / len(gaps_by_net))
    return pooled


def main():
    """Reads the three confirm runs, writes the pooled reading and the plot, prints them."""
    rows = []
    gaps_by_net = []
    for net_seed, test_seed, tag in CONFIRM_RUNS:
        gaps = read_gaps(CONFIRM_DIR / f"per_deal_{RUN_TAG}{tag}.csv")
        gaps_by_net.append(gaps)
        summary = json.loads((CONFIRM_DIR / f"summary_{RUN_TAG}{tag}.json").read_text())
        rows.append({
            "run": f"net {net_seed}, test seed {test_seed}", "gap": summary["gap"], "gap_low": summary["gap_low"],
            "gap_high": summary["gap_high"], "deals": summary["deals"], "searched_turns": summary["searched_turns"],
            "override_rate": summary["override_rate"], "fallback_share": summary["fallback_share"],
            "git_commit": summary["git_commit"],
        })

    # The pre-registered reading: pooled per deal over the three nets, deal-bootstrap CI.
    pooled_mean, pooled_low, pooled_high = bootstrap_ci(pooled_gaps(gaps_by_net), random.Random(BOOTSTRAP_SEED))
    net_means = []
    for row in rows:
        net_means.append(row["gap"])
    if pooled_low > 0:
        verdict = "pass"
    else:
        verdict = "fail"
    report = {
        "pooled_gap": pooled_mean, "pooled_low": pooled_low, "pooled_high": pooled_high, "verdict": verdict,
        "net_mean": statistics.mean(net_means), "net_spread_sd": statistics.stdev(net_means), "runs": rows,
    }
    (CONFIRM_DIR / "confirm_report.json").write_text(json.dumps(report, indent=2) + "\n")
    with open(CONFIRM_DIR / "confirm_report.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    # One point per net, the pooled reading, and the dev point it was pre-registered from.
    dev = json.loads((DEV_DIR / DEV_SUMMARY).read_text())
    labels = []
    gaps = []
    below = []
    above = []
    for row in rows:
        labels.append(row["run"].replace(", ", "\n"))
        gaps.append(row["gap"])
        below.append(row["gap"] - row["gap_low"])
        above.append(row["gap_high"] - row["gap"])
    labels.append("pooled\n(pre-registered)")
    gaps.append(pooled_mean)
    below.append(pooled_mean - pooled_low)
    above.append(pooled_high - pooled_mean)
    labels.append("Dial 5 dev\n(seed 41, net 20)")
    gaps.append(dev["gap"])
    below.append(dev["gap"] - dev["gap_low"])
    above.append(dev["gap_high"] - dev["gap"])

    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    positions = list(range(len(labels)))
    colors = ["tab:blue", "tab:blue", "tab:blue", "black", "tab:grey"]
    for index in positions:
        axis.errorbar([index], [gaps[index]], yerr=[[below[index]], [above[index]]], marker="o", capsize=5,
                      color=colors[index])
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, fontsize="small")
    axis.set_ylabel("search − specialist, points per hand")
    axis.set_title(f"Honest late MCMC search, sealed deals, 200 per net: {verdict} (CI low > 0)")
    figure.tight_layout()
    png_path = CONFIRM_DIR / "confirm_report.png"
    figure.savefig(png_path, dpi=FIGURE_DPI)
    plt.close(figure)

    for row in rows:
        print(f"{row['run']}: {row['gap']:+.4f} [{row['gap_low']:+.4f}, {row['gap_high']:+.4f}], "
              f"overrides {row['override_rate']:.3f}, fallback {row['fallback_share']:.3f}")
    print(f"pooled: {pooled_mean:+.4f} [{pooled_low:+.4f}, {pooled_high:+.4f}] -> {verdict}")
    print(f"net mean ± sd: {report['net_mean']:+.4f} ± {report['net_spread_sd']:.4f}")
    print(f"figure: {png_path}")


if __name__ == "__main__":
    main()
