"""
How often players leave the specialist's top 3 moves (diagnostic for the honest late MCMC search;
decision log 2026-12-20, Dial 6 Finding, ⚑ limit; site play per decision log 2026-12-05).

The search guesses rivals' hands by asking which deals explain their past moves, assuming each
rival plays like the specialist: its top move, or with probability ε its 2nd or 3rd. A rival move
outside the specialist's top 3 makes every deal, the true one included, look impossible, and the
search falls back to uniform guesses. This script measures how often that happens for:
  site humans: every human decision on stackerbot.org (anonymized export, data/site-play/);
  heuristic, greedy, the W512 net (BASE_RUN) and the site's W1024 v0.1 net: each in all four
    seats of 200 dev deals (seed 22).
Each decision with a choice is ranked by two nets, W512 BASE_RUN (the search's opponent model) and
v0.1 (what site players faced). The nets ranking each other's moves show how far two strong
players disagree, the reference for reading the human shares.

Two readings, per player type and ranking net:
  rank shares: of decisions with a choice, the share played at rank 1, at 2-3, outside the top 3;
  breaks guesser: of seat-hands (one seat in one hand), the share whose first move outside the top 3
    comes before the seat's view turns late (15 or fewer cards in the other seats' hands), so a
    late search of any rival would already see the true deal ruled out.
Diagnostic only, never evidence. Only aggregates and anonymous per-player counts are written.

Run: PYTHONPATH=src:scripts .venv/bin/python scripts/site_play/run_top3_coverage.py
Output: results/specialist_levers/top3_coverage/{summary.json, by_type.csv, by_player.csv, rank_shares.png}
"""

import argparse
import csv
import functools
import json
import multiprocessing
import statistics
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from evaluate_agents import git_state, select_deals

from stacker.agents import greedy_agent
from stacker.decision_table import net_q_values, play_deal_recording_decisions, site_hand_rows
from stacker.dmc import checkpoint_agent, load_checkpoint_net
from stacker.heuristic import heuristic_agent

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = REPO_ROOT / "runs" / "specialist_explore"
SITE_EXPORT = REPO_ROOT / "data" / "site-play" / "4p1d_site_2026-12-20.jsonl"
OUTPUT_DIR = REPO_ROOT / "results" / "specialist_levers" / "top3_coverage"
CHECKPOINT = "checkpoint_037500.pt"
# The two ranking nets: the search's opponent model, and the net the site serves as v0.1.
RANKING_NETS = {
    "w512": "4p1d_dmc_teapot_a24_u37500_seed20_adam-lr3e-4",
    "v0.1": "4p1d_dmc_teapot_a24_u37500_seed23_width1024-adam-lr3e-4",
}
FOUR_PLAYERS = 4
DEV_DEAL_SEED = 22
AGENT_SEED = 22
DEFAULT_DEV_DEALS = 200
DEFAULT_WORKERS = 12
THREADS_PER_WORKER = 1
TOP_MOVES = 3
LATE_UNSEEN = 15
MIN_PLAYER_SEAT_HANDS = 20
SITE_HUMANS = "site humans"
DEV_PLAYERS = ("heuristic", "greedy", "w512", "v0.1")
FIGURE_SIZE = (11, 4.5)
FIGURE_DPI = 150

# Each worker's two ranking nets, loaded once by load_worker_nets.
worker_nets = {}


def load_run_net(run_name):
    """(net, history_window) of run_name at CHECKPOINT, as load_checkpoint_net returns it."""
    run_dir = RUNS_DIR / run_name
    config = json.loads((run_dir / "config.json").read_text())
    return load_checkpoint_net(run_dir / CHECKPOINT, config)


def load_worker_nets():
    """Pool initializer: one torch thread, both ranking nets loaded once."""
    torch.set_num_threads(THREADS_PER_WORKER)
    for net_name, run_name in RANKING_NETS.items():
        worker_nets[net_name] = load_run_net(run_name)


def compact_rows(rows_by_net, player, hand_key, people):
    """
    One small tuple per decision with a choice, holding both nets' ranks of the move played.
    rows_by_net: {net name: rows}, the same decisions in the same order under each net's scoring.
    player: the player type; people: per seat, an anonymous person number, or None to use player.
    Returns a list of (player, person, hand_key, seat, turn_index, late, {net name: rank}).
    """
    first_rows = rows_by_net["w512"]
    compact = []
    for row_number in range(len(first_rows)):
        row = first_rows[row_number]
        if row["forced"]:
            continue
        # Cards in the other seats' hands: what this seat cannot see, the search cutoff's measure.
        other_cards = 0
        for seat in range(FOUR_PLAYERS):
            if seat != row["seat"]:
                other_cards += row[f"cards_left_{seat}"]
        ranks = {}
        for net_name, rows in rows_by_net.items():
            ranks[net_name] = rows[row_number]["chosen_rank"]
        person = None
        if people is not None:
            person = people[row["seat"]]
        compact.append((player, person, hand_key, row["seat"], row["turn_index"], other_cards <= LATE_UNSEEN, ranks))
    return compact


def site_job(job):
    """Ranks every human choice of one site hand by both nets. job: (line index, parsed line)."""
    line_index, site_hand = job
    rows_by_net = {}
    for net_name, (net, history_window) in worker_nets.items():
        rows = site_hand_rows(site_hand, line_index, functools.partial(net_q_values, net, history_window))
        if rows is None:
            return []
        rows_by_net[net_name] = rows
    return compact_rows(rows_by_net, SITE_HUMANS, f"site:{line_index}", site_hand["people"])


def dev_job(job):
    """
    Plays one dev deal with one player type in all four seats and ranks every choice by both nets.
    job: (player type, deal index, deck order). The agent rng is named by AGENT_SEED and the deal, so
    both scoring passes replay the same game.
    """
    player, deal_index, deck_order = job
    if player == "heuristic":
        agent = heuristic_agent
    elif player == "greedy":
        agent = greedy_agent
    else:
        net, history_window = worker_nets[player]
        agent = functools.partial(checkpoint_agent, net, history_window)
    rows_by_net = {}
    for net_name, (net, history_window) in worker_nets.items():
        q_scorer = functools.partial(net_q_values, net, history_window)
        rows, _points = play_deal_recording_decisions(deck_order, deal_index, FOUR_PLAYERS, agent, q_scorer, AGENT_SEED)
        rows_by_net[net_name] = rows
    return compact_rows(rows_by_net, player, f"dev:{deal_index}", None)


def rank_shares(decisions, net_name):
    """(rank 1, rank 2-3, outside top 3) shares of decisions under net_name's ranking."""
    counts = [0, 0, 0]
    for decision in decisions:
        rank = decision[6][net_name]
        if rank == 1:
            counts[0] += 1
        elif rank <= TOP_MOVES:
            counts[1] += 1
        else:
            counts[2] += 1
    shares = []
    for count in counts:
        shares.append(count / len(decisions))
    return shares


def breaks_guesser_share(decisions, net_name):
    """
    Of seat-hands, the share whose first move outside net_name's top 3 comes before the seat's first
    late decision (or the seat has none). Returns (share, seat-hands).
    """
    by_seat_hand = {}
    for decision in decisions:
        key = (decision[2], decision[3])
        if key not in by_seat_hand:
            by_seat_hand[key] = []
        by_seat_hand[key].append(decision)
    breaking = 0
    for seat_decisions in by_seat_hand.values():
        seat_decisions.sort(key=turn_of)
        for decision in seat_decisions:
            # Late reached first: any later miss comes too late to matter for this measure.
            if decision[5]:
                break
            if decision[6][net_name] > TOP_MOVES:
                breaking += 1
                break
    return breaking / len(by_seat_hand), len(by_seat_hand)


def turn_of(decision):
    """Sort key: a decision's turn index."""
    return decision[4]


def main():
    """Ranks every decision, writes the summary, the two CSVs and the plot, and prints the table."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--dev-deals", type=int, default=DEFAULT_DEV_DEALS)
    parser.add_argument("--site-hands", type=int, default=None, help="first N site hands only (smoke)")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    for run_name in RANKING_NETS.values():
        if not (RUNS_DIR / run_name / CHECKPOINT).exists():
            parser.error(f"missing net checkpoint {RUNS_DIR / run_name / CHECKPOINT}")

    site_jobs = []
    with open(SITE_EXPORT) as export_file:
        for line_index, line in enumerate(export_file):
            if args.site_hands is not None and line_index >= args.site_hands:
                break
            site_jobs.append((line_index, json.loads(line)))
    deck_orders = select_deals(FOUR_PLAYERS, args.dev_deals, DEV_DEAL_SEED, confirm=False)
    dev_jobs = []
    for player in DEV_PLAYERS:
        for deal_index in range(len(deck_orders)):
            dev_jobs.append((player, deal_index, deck_orders[deal_index]))

    start = time.perf_counter()
    decisions_by_type = {SITE_HUMANS: []}
    for player in DEV_PLAYERS:
        decisions_by_type[player] = []
    with multiprocessing.Pool(args.workers, initializer=load_worker_nets) as pool:
        for compact in pool.imap_unordered(site_job, site_jobs, chunksize=8):
            decisions_by_type[SITE_HUMANS].extend(compact)
        for compact in pool.imap_unordered(dev_job, dev_jobs):
            if len(compact) > 0:
                decisions_by_type[compact[0][0]].extend(compact)
    seconds = time.perf_counter() - start

    # One row per player type and ranking net.
    type_rows = []
    for player, decisions in decisions_by_type.items():
        for net_name in RANKING_NETS:
            rank_1, rank_2_3, outside = rank_shares(decisions, net_name)
            breaks, seat_hands = breaks_guesser_share(decisions, net_name)
            type_rows.append({
                "player": player, "ranked_by": net_name, "choices": len(decisions), "rank_1": rank_1,
                "rank_2_3": rank_2_3, "outside_top_3": outside, "seat_hands": seat_hands, "breaks_guesser": breaks,
            })

    # Per person: anonymous number and counts only; the spread uses people with enough seat-hands.
    decisions_by_person = {}
    for decision in decisions_by_type[SITE_HUMANS]:
        person = decision[1]
        if person not in decisions_by_person:
            decisions_by_person[person] = []
        decisions_by_person[person].append(decision)
    player_rows = []
    for person in sorted(decisions_by_person):
        decisions = decisions_by_person[person]
        row = {"person": person, "choices": len(decisions)}
        for net_name in RANKING_NETS:
            rank_1, rank_2_3, outside = rank_shares(decisions, net_name)
            breaks, seat_hands = breaks_guesser_share(decisions, net_name)
            row["seat_hands"] = seat_hands
            row[f"outside_top_3_{net_name}"] = outside
            row[f"breaks_guesser_{net_name}"] = breaks
        player_rows.append(row)
    spread = {}
    for net_name in RANKING_NETS:
        regular_shares = []
        for row in player_rows:
            if row["seat_hands"] >= MIN_PLAYER_SEAT_HANDS:
                regular_shares.append(row[f"outside_top_3_{net_name}"])
        spread[net_name] = {
            "players": len(regular_shares), "median": statistics.median(regular_shares),
            "min": min(regular_shares), "max": max(regular_shares),
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    commit, uncommitted_code = git_state(REPO_ROOT)
    summary = {
        "by_type": type_rows, "human_outside_top_3_spread": spread, "min_player_seat_hands": MIN_PLAYER_SEAT_HANDS,
        "site_export": SITE_EXPORT.name, "site_hands": len(site_jobs), "dev_deals": args.dev_deals,
        "dev_deal_seed": DEV_DEAL_SEED, "ranking_nets": RANKING_NETS, "late_unseen": LATE_UNSEEN,
        "seconds": seconds, "git_commit": commit, "uncommitted_code": uncommitted_code,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for path, rows in ((args.output_dir / "by_type.csv", type_rows), (args.output_dir / "by_player.csv", player_rows)):
        with open(path, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

    # One panel per ranking net: a stacked bar per player type (rank 1, 2-3, outside the top 3).
    figure, axes = plt.subplots(1, len(RANKING_NETS), figsize=FIGURE_SIZE, sharey=True)
    for axis, net_name in zip(axes, RANKING_NETS):
        labels = []
        rank_1_shares = []
        rank_2_3_shares = []
        outside_shares = []
        for row in type_rows:
            if row["ranked_by"] == net_name:
                labels.append(f"{row['player']}\nbreaks {row['breaks_guesser']:.0%}")
                rank_1_shares.append(row["rank_1"])
                rank_2_3_shares.append(row["rank_2_3"])
                outside_shares.append(row["outside_top_3"])
        positions = list(range(len(labels)))
        bottoms = []
        for index in positions:
            bottoms.append(rank_1_shares[index] + rank_2_3_shares[index])
        axis.bar(positions, rank_1_shares, color="tab:green", label="rank 1")
        axis.bar(positions, rank_2_3_shares, bottom=rank_1_shares, color="tab:olive", label="rank 2-3")
        axis.bar(positions, outside_shares, bottom=bottoms, color="tab:red", label="outside top 3")
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, fontsize="small")
        axis.set_title(f"ranked by {net_name}")
    axes[0].set_ylabel("share of decisions with a choice")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    figure.suptitle("Where each player's moves sit in the net's ranking (breaks: seat-hands off the top 3 before late)")
    figure.tight_layout()
    figure.savefig(args.output_dir / "rank_shares.png", dpi=FIGURE_DPI)
    plt.close(figure)

    for row in type_rows:
        print(f"{row['player']:12s} by {row['ranked_by']:5s}: choices {row['choices']:6d}, rank 1 {row['rank_1']:.3f}, "
              f"2-3 {row['rank_2_3']:.3f}, outside {row['outside_top_3']:.3f}, breaks guesser {row['breaks_guesser']:.3f}")
    for net_name, values in spread.items():
        print(f"humans outside top 3 by {net_name}, {values['players']} players: median {values['median']:.3f}, "
              f"range {values['min']:.3f}-{values['max']:.3f}")
    print(f"seconds: {seconds:.0f}")


if __name__ == "__main__":
    main()
