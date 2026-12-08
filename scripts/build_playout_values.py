"""
Builds the real-deal playout table on dev deals (stage plan `specialist_analysis`, stage 3, piece 3).

At every choice the dev net (seed 20, W1024) makes, every legal move is played out on the real
deal (stacker.decision_table.move_playout_values), so A2 and A3 can compare, on average, what each
move scored against what the net thought of it (decision log 2026-12-07). Three opponent fields:
  self       the dev net in all four seats, one game per deal (the stage 1 dev-net games);
  heuristic  the net in one seat and the heuristic in the other three, one game per rotation
             (4 per deal), the agent rng named per rotation as evaluate.rotation_scores names it;
  styles     the net in one seat and the styles table in the other three (heuristic, greedy and
             the 60M seed-20 net, evaluate_checkpoints.MIXED_TABLES), one game per net seat (4 per
             deal). The table has 3 seatings per net seat (shifts); a deal plays one per net seat,
             shift = (deal + net seat) mod 3, so over deals each style sits in each seat equally
             often at the cost of the heuristic field. The agent rng is named as
             evaluate.mixed_table_differences names that seating's game.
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
from evaluate_checkpoints import mixed_table_field
from train_dmc import slug_runs_dir

from stacker.decision_table import move_playout_values, net_q_values
from stacker.dmc import checkpoint_agent, load_checkpoint_net
from stacker.evaluate import mixed_table_agents, rotated_seats
from stacker.heuristic import heuristic_agent

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "runs" / "specialist_analysis"
# Every net here is a 4p1d specialist.
FOUR_PLAYERS = 4
# The stage's dev deal seed (stage plan specialist_analysis).
DEV_DEAL_SEED = 22
# The opponent fields (decision log 2026-12-07; styles added 2026-12-08).
SELF = "self"
HEURISTIC = "heuristic"
STYLES = "styles"
# In the heuristic field the net holds one seat (1 vs 3), seat 0 at rotation 0.
NET_FORMAT = (0,)
# The styles table's own net: the 60M seed-20 net, as the specialist_explore evaluations seated it.
STYLES_TABLE = "styles"
STYLES_NET_SLUG = "specialist_explore"
STYLES_NET_RUN = "4p1d_dmc_teapot_a24_u18750_seed20"
STYLES_NET_CHECKPOINT = "checkpoint_018750.pt"


def deal_games(field, deal_index, net_agent, field_agents):
    """
    The games one deal is played as in a field, each (rng label, seat agents, net seats).
    field: SELF, HEURISTIC or STYLES. deal_index: the deal's position among the dev deals.
    net_agent: the dev net as an agent. field_agents: the styles table's 3 agents in table order
      (mixed_table_field); ignored for the other fields.
    The rng label is what move_playout_values puts after "{seed}:{deal}:" in the agent rng's name:
    the rotation for HEURISTIC (as evaluate.rotation_scores), "{net seat}:mixed{shift}" for STYLES
    (as evaluate.mixed_table_differences), 0 for SELF (the stage 1 game).
    """
    games = []
    if field == SELF:
        games.append((0, [net_agent] * FOUR_PLAYERS, tuple(range(FOUR_PLAYERS))))
    elif field == HEURISTIC:
        for rotation in range(FOUR_PLAYERS):
            net_seats = rotated_seats(NET_FORMAT, rotation, FOUR_PLAYERS)
            seat_agents = []
            for seat in range(FOUR_PLAYERS):
                if seat in net_seats:
                    seat_agents.append(net_agent)
                else:
                    seat_agents.append(heuristic_agent)
            games.append((rotation, seat_agents, net_seats))
    else:
        # One seating per net seat; the shift moves on with the deal so each style meets each seat.
        for net_seat in range(FOUR_PLAYERS):
            shift = (deal_index + net_seat) % len(field_agents)
            seat_agents = mixed_table_agents(net_agent, field_agents, net_seat, shift)
            games.append((f"{net_seat}:mixed{shift}", seat_agents, (net_seat,)))
    return games


def styles_field_agents():
    """The styles table's 3 agents in table order: the 60M seed-20 net beside the two scripted styles."""
    styles_run_dir = slug_runs_dir(STYLES_NET_SLUG) / STYLES_NET_RUN
    styles_config = json.loads((styles_run_dir / "config.json").read_text())
    styles_net, styles_window = load_checkpoint_net(styles_run_dir / STYLES_NET_CHECKPOINT, styles_config)
    styles_net_agent = functools.partial(checkpoint_agent, styles_net, styles_window)
    return mixed_table_field(STYLES_TABLE, styles_net_agent, [])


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
    parser.add_argument("--field", choices=[SELF, HEURISTIC, STYLES], required=True, help="who sits in the other seats")
    parser.add_argument("--deals", type=int, required=True, help="number of dev deals N")
    parser.add_argument("--seed", type=int, default=DEV_DEAL_SEED, help="dev deal seed, ≥ 10")
    args = parser.parse_args(argv)

    # The net plays its seats and scores its own choices with the same weights.
    net, history_window = load_net(DEV_NET_RUN)
    net_agent = functools.partial(checkpoint_agent, net, history_window)
    q_scorer = functools.partial(net_q_values, net, history_window)

    # confirm=False: dev shuffles from the seed; select_deals refuses a test seed (0–2).
    deck_orders = select_deals(FOUR_PLAYERS, args.deals, args.seed, confirm=False)

    # The styles field seats the styles table's own net beside the two scripted styles.
    field_agents = []
    if args.field == STYLES:
        field_agents = styles_field_agents()

    run_name = f"playouts_{args.field}_dev_n{args.deals}_seed{args.seed}"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table_path = OUTPUT_DIR / (run_name + ".jsonl")
    summary_path = OUTPUT_DIR / (run_name + ".json")

    # Rows are written deal by deal (a long run keeps what it has); all are kept for the checks.
    start = time.perf_counter()
    all_rows = []
    with open(table_path, "w") as table_file:
        for deal_index in range(len(deck_orders)):
            for rng_label, seat_agents, net_seats in deal_games(args.field, deal_index, net_agent, field_agents):
                rows, _seat_points = move_playout_values(
                    deck_orders[deal_index], deal_index, FOUR_PLAYERS, seat_agents, net_seats, q_scorer,
                    args.seed, rng_label,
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
