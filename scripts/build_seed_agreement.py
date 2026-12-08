"""
Builds the N5 seed-agreement table on dev deals (stage plan `specialist_analysis`, stage 2, piece 7).

The question: do the three W1024 confirm seeds pick the same move in the same position? One chooser,
the dev net (seed 20, W1024), plays each dev deal in all four seats, which fixes the positions. At
every decision each scorer (the dev net itself and W1024 seeds 0, 1, 2) names its best move and its
top-1 minus top-2 Q margin (stacker.decision_table.seed_agreement_rows). Dev deals only: there is no
confirm path, so sealed deals are never loaded.
Run from the repo root, e.g. the 20-deal timing probe:
    PYTHONPATH=src .venv/bin/python scripts/build_seed_agreement.py --deals 20
Output: runs/specialist_analysis/seed_agreement_dev_n<N>_seed<S>.jsonl (one row per decision) and a
.json beside it (arguments, git commit, rows, seconds, and the two self-checks below).
Self-checks, printed and saved:
  the dev scorer's top move equals the move played on every choice (the scorers saw what the
  chooser saw), and the rows' played moves equal the stage 1 dev-net table's at the same deal and
  turn (the replay is the stage 1 game).
"""

import argparse
import functools
import json
import time
from pathlib import Path

from evaluate_agents import git_state, select_deals

from stacker.decision_table import net_q_values, seed_agreement_rows
from stacker.dmc import checkpoint_agent, load_checkpoint_net

REPO_ROOT = Path(__file__).resolve().parents[1]
# The copied nets, one folder per training run (stage 1, piece 3).
NETS_DIR = REPO_ROOT / "runs" / "specialist"
OUTPUT_DIR = REPO_ROOT / "runs" / "specialist_analysis"
CHECKPOINT_FILE = "checkpoint_093750.pt"
# Every net here is a 4p1d specialist.
FOUR_PLAYERS = 4
# The stage's dev deal seed (stage plan specialist_analysis).
DEV_DEAL_SEED = 22

# The chooser, and the scorer names written into each row (top_<name>, margin_<name>).
DEV_NET_RUN = "4p1d_dmc_teapot_a24_u93750_seed20_width1024-adam-lr3e-4"
DEV = "dev"
SCORER_RUNS = {
    DEV: DEV_NET_RUN,
    "seed0": "4p1d_dmc_teapot_a24_u93750_seed0_w1024",
    "seed1": "4p1d_dmc_teapot_a24_u93750_seed1_w1024",
    "seed2": "4p1d_dmc_teapot_a24_u93750_seed2_w1024",
}
# The stage 1 dev-net table (1,000 dev deals, seed 22) the replay is checked against.
DEV_NET_TABLE = OUTPUT_DIR / f"{DEV_NET_RUN}_dev_n1000_seed22.jsonl"


def load_net(run_name):
    """One copied net and its history window, as dmc.load_checkpoint_net returns them."""
    run_dir = NETS_DIR / run_name
    config = json.loads((run_dir / "config.json").read_text())
    return load_checkpoint_net(run_dir / CHECKPOINT_FILE, config)


def self_agreement(rows):
    """
    Share of choice rows (two or more legal moves) where the dev scorer's top move is the move the
    chooser played. The chooser is the dev net, so anything below 1 means the scorers were shown a
    different position than the one the chooser decided on.
    Returns (agreeing rows, choice rows).
    """
    agreeing = 0
    choices = 0
    for row in rows:
        if row["forced"]:
            continue
        choices += 1
        if row[f"top_action_{DEV}"] == row["action"]:
            agreeing += 1
    return agreeing, choices


def stage_one_matches(rows, table_path):
    """
    How many rows play the same move at the same (deal, turn) as the stage 1 dev-net table.
    rows: this run's rows; table_path: the stage 1 table. Returns (matching rows, rows), or None
    when the table is not on disk (it is gitignored, so a fresh clone lacks it).
    """
    if not table_path.exists():
        return None
    deal_count = 0
    for row in rows:
        deal_count = max(deal_count, row["deal"] + 1)

    # The stage 1 move at every (deal, turn) this run covers.
    stage_one_action = {}
    with open(table_path) as table_file:
        for line in table_file:
            stage_one_row = json.loads(line)
            if stage_one_row["deal"] < deal_count:
                stage_one_action[(stage_one_row["deal"], stage_one_row["turn_index"])] = stage_one_row["action"]

    matching = 0
    for row in rows:
        if stage_one_action.get((row["deal"], row["turn_index"])) == row["action"]:
            matching += 1
    return matching, len(rows)


def main(argv=None):
    """
    Parses the command line, replays the deals, writes the table and summary, prints the checks.
    argv: the arguments as a list; None reads the real command line (a test passes its own).
    Returns the table's path.
    """
    parser = argparse.ArgumentParser(description="N5 seed agreement on dev deals.")
    parser.add_argument("--deals", type=int, required=True, help="number of dev deals N")
    parser.add_argument("--seed", type=int, default=DEV_DEAL_SEED, help="dev deal seed, ≥ 10")
    args = parser.parse_args(argv)

    # Every scorer is net_q_values bound to its own net; the dev scorer's net also chooses.
    scorers_by_name = {}
    for name, run_name in SCORER_RUNS.items():
        net, history_window = load_net(run_name)
        scorers_by_name[name] = functools.partial(net_q_values, net, history_window)
    dev_net, dev_history_window = load_net(DEV_NET_RUN)
    agent = functools.partial(checkpoint_agent, dev_net, dev_history_window)

    # confirm=False: dev shuffles from the seed; select_deals refuses a test seed (0–2).
    deck_orders = select_deals(FOUR_PLAYERS, args.deals, args.seed, confirm=False)

    run_name = f"seed_agreement_dev_n{args.deals}_seed{args.seed}"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table_path = OUTPUT_DIR / (run_name + ".jsonl")
    summary_path = OUTPUT_DIR / (run_name + ".json")

    # Rows are written deal by deal; all are kept too, for the self-checks at the end.
    start = time.perf_counter()
    all_rows = []
    with open(table_path, "w") as table_file:
        for deal_index in range(len(deck_orders)):
            rows = seed_agreement_rows(
                deck_orders[deal_index], deal_index, FOUR_PLAYERS, agent, scorers_by_name, args.seed
            )
            for row in rows:
                table_file.write(json.dumps(row) + "\n")
                all_rows.append(row)
    play_seconds = time.perf_counter() - start

    agreeing, choices = self_agreement(all_rows)
    stage_one = stage_one_matches(all_rows, DEV_NET_TABLE)

    commit, uncommitted_code = git_state(REPO_ROOT)
    summary = {
        "chooser": DEV_NET_RUN,
        "scorers": SCORER_RUNS,
        "deals": args.deals,
        "seed": args.seed,
        "rows": len(all_rows),
        "choice_rows": choices,
        "dev_self_agreement": [agreeing, choices],
        "stage_one_matches": stage_one,
        "play_seconds": play_seconds,
        "seconds_per_deal": play_seconds / args.deals,
        "git_commit": commit,
        "uncommitted_code": uncommitted_code,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{run_name}: {args.deals} deals, {len(all_rows)} rows, {play_seconds:.1f} s")
    print(f"dev self-agreement: {agreeing} of {choices} choices")
    print(f"moves equal to the stage 1 dev-net table: {stage_one}")
    return table_path


if __name__ == "__main__":
    main()
