"""
Builds one agent's decision table on dev deals (stage plan `specialist_analysis`, stage 1, piece 4).

Plays each dev deal once with the agent in all four seats and writes one row per decision
(stacker.decision_table). A net agent's rows also carry the net's Q for every legal move. Dev deals
only: the script has no confirm path, so sealed deals are never loaded (decision log 2026-12-05).
Run from the repo root, e.g. the dev net on 20 deals:
    PYTHONPATH=src .venv/bin/python scripts/build_decision_table.py \
        --agent 4p1d_dmc_teapot_a24_u93750_seed20_width1024-adam-lr3e-4 --deals 20
or the heuristic: --agent heuristic.
Output: runs/specialist_analysis/<agent>_dev_n<N>_seed<S>.jsonl (one row per line) and a .json
beside it (arguments, git commit, deal and row counts, seconds to play).
--agent site instead replays the site export (data/site-play/, gitignored, never evidence) into
runs/specialist_analysis/site_<date>.jsonl: human seats only, no Q, away seats dropped
(stacker.decision_table.site_hand_rows). --deals and --seed do not apply to it.
"""

import argparse
import functools
import json
import time
from pathlib import Path

from evaluate_agents import git_state, select_deals

from stacker.decision_table import net_q_values, play_deal_recording_decisions, site_hand_rows
from stacker.dmc import checkpoint_agent, load_checkpoint_net
from stacker.heuristic import heuristic_agent

REPO_ROOT = Path(__file__).resolve().parents[1]
# The copied nets, one folder per training run (piece 3).
NETS_DIR = REPO_ROOT / "runs" / "specialist"
OUTPUT_DIR = REPO_ROOT / "runs" / "specialist_analysis"
# Every net here is a 4p1d specialist.
FOUR_PLAYERS = 4
# The stage's dev deal seed (stage plan specialist_analysis).
DEV_DEAL_SEED = 22
HEURISTIC = "heuristic"
SITE = "site"
# The anonymized site export (stage plan specialist_analysis): one hand per line, web card integers.
SITE_EXPORT = REPO_ROOT / "data" / "site-play" / "4p1d_site_2026-12-05.jsonl"
SITE_RUN_NAME = "site_2026-12-05"
CHECKPOINT_FILE = "checkpoint_093750.pt"


def main(argv=None):
    """
    Parses the command line, plays the deals, and writes the table and its summary.
    argv: the arguments as a list; None reads the real command line (a test passes its own).
    Returns the table's path.
    """
    parser = argparse.ArgumentParser(description="One agent's decision table on dev deals.")
    parser.add_argument(
        "--agent", required=True, help=f"a run folder in {NETS_DIR}, heuristic, or site"
    )
    parser.add_argument("--deals", type=int, help="number of dev deals N (not for site)")
    parser.add_argument("--seed", type=int, default=DEV_DEAL_SEED, help="dev deal seed, ≥ 10")
    args = parser.parse_args(argv)

    if args.agent == SITE:
        return write_site_table()
    if args.deals is None:
        parser.error("--deals is required for a net or the heuristic")

    # The heuristic chooses alone; a net chooses with checkpoint_agent and is scored with
    # net_q_values, both bound to the same net and history window.
    if args.agent == HEURISTIC:
        agent = heuristic_agent
        q_scorer = None
    else:
        run_dir = NETS_DIR / args.agent
        config = json.loads((run_dir / "config.json").read_text())
        net, history_window = load_checkpoint_net(run_dir / CHECKPOINT_FILE, config)
        agent = functools.partial(checkpoint_agent, net, history_window)
        q_scorer = functools.partial(net_q_values, net, history_window)

    # confirm=False: dev shuffles from the seed; select_deals refuses a test seed (0–2).
    deck_orders = select_deals(FOUR_PLAYERS, args.deals, args.seed, confirm=False)

    run_name = f"{args.agent}_dev_n{args.deals}_seed{args.seed}"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table_path = OUTPUT_DIR / (run_name + ".jsonl")
    summary_path = OUTPUT_DIR / (run_name + ".json")

    # Rows are written deal by deal, so memory holds one deal at a time.
    start = time.perf_counter()
    row_count = 0
    with open(table_path, "w") as table_file:
        for deal_index in range(len(deck_orders)):
            rows, _seat_points = play_deal_recording_decisions(
                deck_orders[deal_index], deal_index, FOUR_PLAYERS, agent, q_scorer, args.seed
            )
            for row in rows:
                table_file.write(json.dumps(row) + "\n")
            row_count += len(rows)
    play_seconds = time.perf_counter() - start

    commit, uncommitted_code = git_state(REPO_ROOT)
    summary = {
        "agent": args.agent,
        "deals": args.deals,
        "seed": args.seed,
        "rows": row_count,
        "play_seconds": play_seconds,
        "seconds_per_deal": play_seconds / args.deals,
        "git_commit": commit,
        "uncommitted_code": uncommitted_code,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{run_name}: {args.deals} deals, {row_count} rows, {play_seconds:.1f} s")
    return table_path


def write_site_table():
    """
    Replays every hand of the site export and writes its rows, the same way main writes an agent's.
    Returns the table's path. A hand that starts mid-game gives no rows and is counted as skipped.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table_path = OUTPUT_DIR / (SITE_RUN_NAME + ".jsonl")
    summary_path = OUTPUT_DIR / (SITE_RUN_NAME + ".json")

    start = time.perf_counter()
    hands = 0
    hands_skipped = 0
    row_count = 0
    with open(SITE_EXPORT) as export_file, open(table_path, "w") as table_file:
        # The line's index is the hand's deal number, so a row can be traced back to its line.
        for line_index, line in enumerate(export_file):
            rows = site_hand_rows(json.loads(line), line_index)
            if rows is None:
                hands_skipped += 1
                continue
            hands += 1
            for row in rows:
                table_file.write(json.dumps(row) + "\n")
            row_count += len(rows)
    play_seconds = time.perf_counter() - start

    commit, uncommitted_code = git_state(REPO_ROOT)
    summary = {
        "agent": SITE,
        "source": SITE_EXPORT.name,
        "hands": hands,
        "hands_skipped": hands_skipped,
        "rows": row_count,
        "play_seconds": play_seconds,
        "git_commit": commit,
        "uncommitted_code": uncommitted_code,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{SITE_RUN_NAME}: {hands} hands, {hands_skipped} skipped, {row_count} rows")
    return table_path


if __name__ == "__main__":
    main()
