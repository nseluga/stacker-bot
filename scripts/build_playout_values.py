"""
Builds the real-deal playout table on dev deals (stage plan `specialist_analysis`, stage 3, piece 3).

At every choice the dev net (seed 20, W1024) makes, every legal move is played out on the real
deal (stacker.decision_table.move_playout_values), so A2 and A3 can compare, on average, what each
move scored against what the net thought of it (decision log 2026-12-07). Two opponent fields:
  self       the dev net in all four seats, one game per deal (the stage 1 dev-net games);
  heuristic  the net in one seat and the heuristic in the other three, one game per rotation
             (4 per deal), the agent rng named per rotation as evaluate.rotation_scores names it.
Dev deals only: there is no confirm path, so sealed deals are never loaded.
Run from the repo root, e.g. the 20-deal timing probe:
    PYTHONPATH=src .venv/bin/python scripts/build_playout_values.py --field self --deals 20
Output: runs/specialist_analysis/playouts_<field>_dev_n<N>_seed<S>.jsonl (one row per net choice) and a
.json beside it (arguments, git commit, rows, seconds, and the self-checks below).
Self-checks, printed and saved:
  the chosen move's playout equals the game's final points on every row (a branch never leaks into
  the game or into the next branch), and, for the self field, the moves equal the stage 1 dev-net
  table's at the same deal and turn (the replay is the stage 1 game).
"""

import argparse
import functools
import json
import time
from pathlib import Path

from build_seed_agreement import DEV_NET_RUN, DEV_NET_TABLE, load_net, stage_one_matches
from evaluate_agents import git_state, select_deals

from stacker.decision_table import move_playout_values, net_q_values
from stacker.dmc import checkpoint_agent
from stacker.evaluate import rotated_seats
from stacker.heuristic import heuristic_agent

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "runs" / "specialist_analysis"
# Every net here is a 4p1d specialist.
FOUR_PLAYERS = 4
# The stage's dev deal seed (stage plan specialist_analysis).
DEV_DEAL_SEED = 22
# The two opponent fields (decision log 2026-12-07).
SELF = "self"
HEURISTIC = "heuristic"
# In the heuristic field the net holds one seat (1 vs 3), seat 0 at rotation 0.
NET_FORMAT = (0,)


def chosen_playout_matches(rows):
    """How many rows' chosen-move playout equals the game's final points. Returns (matching, rows)."""
    matching = 0
    for row in rows:
        if row["playout_values"][row["chosen_index"]] == row["final_points"]:
            matching += 1
    return matching, len(rows)


def main(argv=None):
    """
    Parses the command line, plays the deals with every net choice branched, writes the table and
    summary, prints the checks. argv: the arguments as a list; None reads the real command line.
    Returns the table's path.
    """
    parser = argparse.ArgumentParser(description="Real-deal playout values of every net choice, dev deals.")
    parser.add_argument("--field", choices=[SELF, HEURISTIC], required=True, help="who sits in the other seats")
    parser.add_argument("--deals", type=int, required=True, help="number of dev deals N")
    parser.add_argument("--seed", type=int, default=DEV_DEAL_SEED, help="dev deal seed, ≥ 10")
    args = parser.parse_args(argv)

    # The net plays its seats and scores its own choices with the same weights.
    net, history_window = load_net(DEV_NET_RUN)
    net_agent = functools.partial(checkpoint_agent, net, history_window)
    q_scorer = functools.partial(net_q_values, net, history_window)

    # confirm=False: dev shuffles from the seed; select_deals refuses a test seed (0–2).
    deck_orders = select_deals(FOUR_PLAYERS, args.deals, args.seed, confirm=False)

    # The games each deal is played as: (rotation, seat agents, net seats).
    games = []
    if args.field == SELF:
        games.append((0, [net_agent] * FOUR_PLAYERS, tuple(range(FOUR_PLAYERS))))
    else:
        for rotation in range(FOUR_PLAYERS):
            net_seats = rotated_seats(NET_FORMAT, rotation, FOUR_PLAYERS)
            seat_agents = []
            for seat in range(FOUR_PLAYERS):
                if seat in net_seats:
                    seat_agents.append(net_agent)
                else:
                    seat_agents.append(heuristic_agent)
            games.append((rotation, seat_agents, net_seats))

    run_name = f"playouts_{args.field}_dev_n{args.deals}_seed{args.seed}"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table_path = OUTPUT_DIR / (run_name + ".jsonl")
    summary_path = OUTPUT_DIR / (run_name + ".json")

    # Rows are written deal by deal (a long run keeps what it has); all are kept for the checks.
    start = time.perf_counter()
    all_rows = []
    with open(table_path, "w") as table_file:
        for deal_index in range(len(deck_orders)):
            for rotation, seat_agents, net_seats in games:
                rows, _seat_points = move_playout_values(
                    deck_orders[deal_index], deal_index, FOUR_PLAYERS, seat_agents, net_seats, q_scorer,
                    args.seed, rotation,
                )
                for row in rows:
                    row["field"] = args.field
                    table_file.write(json.dumps(row) + "\n")
                    all_rows.append(row)
    play_seconds = time.perf_counter() - start

    chosen_matches = chosen_playout_matches(all_rows)
    # Only the self field replays the stage 1 games.
    stage_one = None
    if args.field == SELF:
        stage_one = stage_one_matches(all_rows, DEV_NET_TABLE)

    commit, uncommitted_code = git_state(REPO_ROOT)
    summary = {
        "net": DEV_NET_RUN,
        "field": args.field,
        "deals": args.deals,
        "seed": args.seed,
        "rows": len(all_rows),
        "chosen_playout_matches": chosen_matches,
        "stage_one_matches": stage_one,
        "play_seconds": play_seconds,
        "seconds_per_deal": play_seconds / args.deals,
        "git_commit": commit,
        "uncommitted_code": uncommitted_code,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{run_name}: {args.deals} deals, {len(all_rows)} net choices, {play_seconds:.1f} s "
          f"({play_seconds / args.deals:.2f} s per deal)")
    print(f"chosen playout = final points: {chosen_matches[0]} of {chosen_matches[1]}")
    print(f"moves equal to the stage 1 dev-net table: {stage_one}")
    return table_path


if __name__ == "__main__":
    main()
