"""
Builds the skill ladder's new rungs on dev deals (stage plan `specialist_analysis`, headroom H1).

H1 asks whether the dev net is near the top of what any player can reach: if the gaps between
rungs shrink toward zero above the net, little room is left. Every rung is measured the same way,
so the bars line up: the agent sits in one seat against 3 copies of the dev net (seed 20, W1024),
every deal is played once per rotation (the agent moved through all 4 seats), and the edge is the
agent's mean points per hand minus 0.75, the field's share (evaluate.paired_differences). That is
the measure the belief-search eval used, so its k = 1 / 16 / 64 edges sit on the same ladder.
This script adds the rungs below the net: random, greedy and heuristic.
Dev deals only: there is no confirm path, so sealed deals are never loaded.
Run from the repo root, e.g. the 20-deal timing probe:
    PYTHONPATH=src:scripts .venv/bin/python scripts/build_skill_ladder.py --deals 20
Output: results/specialist_analysis/skill_ladder_dev_n<N>_seed<S>.csv (one row per agent) and a
.json beside it (arguments, git commit, seconds).
The figure (all rungs, read from files on disk):
    PYTHONPATH=src:scripts .venv/bin/python scripts/build_skill_ladder.py --deals 1000 --plot
writes results/specialist_analysis/skill_ladder.{csv,png}. The search rungs are read, unchanged, from
the M5 results on the belief_search branch (git show); the BR rung is a proxy, see on_disk_rungs.
"""

import argparse
import csv
import functools
import json
import random
import subprocess
import time
from pathlib import Path

import matplotlib

# Draw to files only; no window opens.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from build_seed_agreement import DEV_NET_RUN, load_net
from evaluate_agents import AGENTS, git_state, select_deals

from stacker.dmc import checkpoint_agent
from stacker.evaluate import bootstrap_ci, paired_differences

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results" / "specialist_analysis"
# Every net here is a 4p1d specialist.
FOUR_PLAYERS = 4
# The stage's dev deal seed (stage plan specialist_analysis).
DEV_DEAL_SEED = 22
# The ladder agent holds one seat (1 vs 3), seat 0 at rotation 0.
ONE_SEAT = (0,)
# Seeds the bootstrap's resampling, so a rerun gives the same CI.
BOOTSTRAP_SEED = 0
LADDER_COLUMNS = ["agent", "deals", "edge", "low", "high"]

# The M5 belief-search evals: search in one seat vs 3 dev nets on dev deals seed 22, the same edge
# as ladder_edges. Read from the belief_search branch, so no M5 file is copied or changed.
SEARCH_BRANCH = "belief_search"
SEARCH_DIR = "results/belief_search/runs/" + DEV_NET_RUN + "/" + DEV_NET_RUN + "_ckpt93750_search_"
# (file suffix, deals) per search eval; the k1-4 file holds both k = 1 and k = 4.
SEARCH_FILES = [("k1-4_eval_dev_n1000_seed22.csv", 1000), ("k16_eval_dev_n300_seed22.csv", 300),
                ("k64_eval_dev_n300_seed22.csv", 300)]
# The dev BR (seed 33), trained and scored against the M3 net (seed 20, 37,500 updates), not the dev
# net: the nearest BR on disk, so its rung is drawn as a proxy (lab notebook 2026-12-06).
BR_DIR = REPO_ROOT / "results" / "specialist" / "runs" / "4p1d_dmc_teapot_a24_u6250_seed33_br"
BR_FILE_PREFIX = ("4p1d_dmc_teapot_a24_u6250_seed33_br_eval_dev_n1000_seed22_vs_"
                  "4p1d_dmc_teapot_a24_u37500_seed20_width1024-adam-lr3e-4_ckpt37500_ckpt")
# Its curve is flat from 8M samples on (2,500 updates) to the end at 20M (6,250), every 625 updates.
BR_FLAT_CHECKPOINTS = [2500, 3125, 3750, 4375, 5000, 5625, 6250]
BR_LABEL = "BR vs M3 net (proxy)"
# The dev net against copies of itself scores 0 exactly (it uses no randomness).
NET_LABEL = "dev net"
FIGURE_SIZE = (8, 5)
# Soft charcoal for the measured rungs; the proxy is hatched and lighter.
BAR_COLOR = "#3a3630"
PROXY_COLOR = "#9a948a"


def ladder_edges(agents, deck_orders, field_agent, seed, rng):
    """
    Each agent's paired edge against a field of one agent in every other seat.
    agents: {name: agent}, the agents to place on the ladder, each played alone in one seat.
    deck_orders: list of deals (lists of Cards); position = deal_index. field_agent: the 3 other seats.
    seed: names the agents' rng per deal and rotation, as paired_differences does.
    rng: a random.Random for the bootstrap.
    Returns one dict per agent, in the order given: agent, deals, edge (mean points per hand − 0.75;
    above 0 = stronger than the field), and the 95% bootstrap CI over deals (low, high).
    """
    rows = []
    for name, agent in agents.items():
        # The agent is the test seat; the field sits everywhere else.
        differences = paired_differences(deck_orders, FOUR_PLAYERS, agent, field_agent, ONE_SEAT, seed)
        edge, low, high = bootstrap_ci(differences, rng)
        rows.append({"agent": name, "deals": len(differences), "edge": edge, "low": low, "high": high})
    return rows


def on_disk_rungs():
    """
    The rungs already measured elsewhere, as ladder rows (agent, deals, edge, low, high) plus a
    "proxy" flag: search k = 1, 4, 16, 64 from the belief_search branch, and the dev BR.
    The BR row's edge is the mean of its flat checkpoints (8–20M samples) and its low / high are
    the smallest and largest of those checkpoint means, not a bootstrap CI.
    """
    rows = []
    for suffix, deals in SEARCH_FILES:
        # git show reads the file as committed on the branch, from any worktree of this repo.
        text = subprocess.run(["git", "show", SEARCH_BRANCH + ":" + SEARCH_DIR + suffix], cwd=REPO_ROOT,
                              capture_output=True, text=True, check=True).stdout
        for line in csv.DictReader(text.splitlines()):
            rows.append({"agent": "search k=" + line["samples_per_move"], "deals": deals,
                         "edge": float(line["mean"]), "low": float(line["ci_low"]),
                         "high": float(line["ci_high"]), "proxy": False})

    br_means = []
    for checkpoint in BR_FLAT_CHECKPOINTS:
        with open(BR_DIR / (BR_FILE_PREFIX + str(checkpoint) + ".csv")) as br_file:
            for line in csv.DictReader(br_file):
                br_means.append(float(line["mean"]))
    rows.append({"agent": BR_LABEL, "deals": 1000, "edge": sum(br_means) / len(br_means),
                 "low": min(br_means), "high": max(br_means), "proxy": True})
    return rows


def write_skill_ladder(ladder_csv_path, results_dir=RESULTS_DIR):
    """
    All rungs on one figure: horizontal bars of the edge vs 3 dev nets with their 95% CI, weakest at
    the bottom, a 0 line at the dev net. ladder_csv_path: piece 1's CSV (random, greedy, heuristic).
    Writes skill_ladder.csv (every rung) and skill_ladder.png in results_dir.
    """
    rows = []
    with open(ladder_csv_path) as ladder_file:
        for line in csv.DictReader(ladder_file):
            rows.append({"agent": line["agent"], "deals": int(line["deals"]), "edge": float(line["edge"]),
                         "low": float(line["low"]), "high": float(line["high"]), "proxy": False})
    rows.append({"agent": NET_LABEL, "deals": 0, "edge": 0.0, "low": 0.0, "high": 0.0, "proxy": False})
    for row in on_disk_rungs():
        rows.append(row)

    # Weakest first, so the strongest rung ends up on top.
    rows.sort(key=lambda row: row["edge"])

    with open(results_dir / "skill_ladder.csv", "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=LADDER_COLUMNS + ["proxy"])
        writer.writeheader()
        writer.writerows(rows)

    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    for position in range(len(rows)):
        row = rows[position]
        # Error bar lengths are distances from the edge to each end of the interval.
        error = [[row["edge"] - row["low"]], [row["high"] - row["edge"]]]
        if row["proxy"]:
            axis.barh(position, row["edge"], color=PROXY_COLOR, hatch="//", xerr=error, capsize=3)
        else:
            axis.barh(position, row["edge"], color=BAR_COLOR, xerr=error, capsize=3)
        # The value beside each bar, on the side away from 0.
        if row["edge"] < 0:
            axis.text(row["low"] - 0.02, position, f"{row['edge']:+.3f}", va="center", ha="right", fontsize=8)
        else:
            axis.text(row["high"] + 0.02, position, f"{row['edge']:+.3f}", va="center", ha="left", fontsize=8)

    labels = []
    for row in rows:
        if row["deals"] > 0:
            labels.append(f"{row['agent']}  (n={row['deals']})")
        else:
            labels.append(row["agent"])
    axis.set_yticks(range(len(rows)))
    axis.set_yticklabels(labels)
    axis.axvline(0, color=BAR_COLOR, linewidth=1)
    axis.set_xlim(-0.9, 0.2)
    axis.set_xlabel("edge vs 3 dev nets (points per hand − 0.75), 95% CI")
    axis.set_title("Skill ladder on dev deals (seed 22): one seat vs 3 dev nets\n"
                   "BR proxy: range of its 8–20M checkpoints vs the M3 net, not a CI")
    figure.tight_layout()
    figure.savefig(results_dir / "skill_ladder.png", dpi=150)
    plt.close(figure)


def main(argv=None):
    """
    Parses the command line, scores random, greedy and heuristic against 3 dev nets, writes the
    ladder CSV and a summary, prints each rung. argv: the arguments as a list; None reads the real
    command line. Returns the CSV's path.
    """
    parser = argparse.ArgumentParser(description="Skill ladder rungs vs 3 dev nets, dev deals.")
    parser.add_argument("--deals", type=int, required=True, help="number of dev deals N")
    parser.add_argument("--seed", type=int, default=DEV_DEAL_SEED, help="dev deal seed, ≥ 10")
    parser.add_argument("--plot", action="store_true", help="draw the figure from the N-deal CSV, no games")
    args = parser.parse_args(argv)

    run_name = f"skill_ladder_dev_n{args.deals}_seed{args.seed}"
    if args.plot:
        write_skill_ladder(RESULTS_DIR / (run_name + ".csv"))
        return RESULTS_DIR / "skill_ladder.png"

    # The dev net fills the three field seats.
    net, history_window = load_net(DEV_NET_RUN)
    net_agent = functools.partial(checkpoint_agent, net, history_window)

    # confirm=False: dev shuffles from the seed; select_deals refuses a test seed (0–2).
    deck_orders = select_deals(FOUR_PLAYERS, args.deals, args.seed, confirm=False)

    start = time.perf_counter()
    rows = ladder_edges(AGENTS, deck_orders, net_agent, args.seed, random.Random(BOOTSTRAP_SEED))
    play_seconds = time.perf_counter() - start

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / (run_name + ".csv")
    with open(csv_path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=LADDER_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    commit, uncommitted_code = git_state(REPO_ROOT)
    summary = {
        "field": DEV_NET_RUN,
        "deals": args.deals,
        "seed": args.seed,
        "play_seconds": play_seconds,
        "git_commit": commit,
        "uncommitted_code": uncommitted_code,
    }
    (RESULTS_DIR / (run_name + ".json")).write_text(json.dumps(summary, indent=2) + "\n")

    print(f"{run_name}: {play_seconds:.1f} s")
    for row in rows:
        print(f"{row['agent']}: {row['edge']:+.3f} [{row['low']:+.3f}, {row['high']:+.3f}]")
    return csv_path


if __name__ == "__main__":
    main()
