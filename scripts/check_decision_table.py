"""
Stage 1 check of the `specialist_analysis` stage plan: does one built decision table match the game?

Replays every dev deal in the table with plain game.play_out (no recording wrapper) and the same
agent and rng the build used, then compares row by row: same number of decisions, same seat and
action at each turn, and final points equal to play_out's for that seat. For a net, every turn with a
choice must also have chosen_q equal to best_q, so the recorded Q agrees with the move the net played.
Exits non-zero on the first mismatch, so a wrong table cannot pass silently.
Run from the repo root, e.g.:
    PYTHONPATH=src .venv/bin/python scripts/check_decision_table.py --agent heuristic --deals 1000
"""

import argparse
import functools
import json
import random
from pathlib import Path

from evaluate_agents import select_deals

from stacker.cards import deal_from_order
from stacker.dmc import checkpoint_agent, load_checkpoint_net
from stacker.game import PASS, HandState, play_out
from stacker.heuristic import heuristic_agent

REPO_ROOT = Path(__file__).resolve().parents[1]
NETS_DIR = REPO_ROOT / "runs" / "specialist"
TABLES_DIR = REPO_ROOT / "runs" / "specialist_analysis"
FOUR_PLAYERS = 4
ONE_DECK = 1
DEV_DEAL_SEED = 22
HEURISTIC = "heuristic"
CHECKPOINT_FILE = "checkpoint_093750.pt"


def action_text(action):
    """An action written the way decision_row writes it: "pass", or the card names space-joined."""
    if action == PASS:
        return PASS
    card_names = []
    for card in action.cards:
        card_names.append(str(card))
    return " ".join(card_names)


def main():
    """Loads the table and the agent, replays each deal, and raises on the first mismatch."""
    parser = argparse.ArgumentParser(description="Check one decision table against play_out.")
    parser.add_argument("--agent", required=True, help=f"a run folder in {NETS_DIR}, or heuristic")
    parser.add_argument("--deals", type=int, required=True)
    parser.add_argument("--seed", type=int, default=DEV_DEAL_SEED)
    args = parser.parse_args()

    is_net = args.agent != HEURISTIC
    if is_net:
        run_dir = NETS_DIR / args.agent
        config = json.loads((run_dir / "config.json").read_text())
        net, history_window = load_checkpoint_net(run_dir / CHECKPOINT_FILE, config)
        agent = functools.partial(checkpoint_agent, net, history_window)
    else:
        agent = heuristic_agent

    # The table's rows, grouped by deal, in the order they were written (play order).
    table_path = TABLES_DIR / f"{args.agent}_dev_n{args.deals}_seed{args.seed}.jsonl"
    rows_by_deal = []
    for _deal in range(args.deals):
        rows_by_deal.append([])
    with open(table_path) as table_file:
        for line in table_file:
            row = json.loads(line)
            rows_by_deal[row["deal"]].append(row)

    deck_orders = select_deals(FOUR_PLAYERS, args.deals, args.seed, confirm=False)
    checked_rows = 0
    for deal_index in range(args.deals):
        dealt = deal_from_order(deck_orders[deal_index], FOUR_PLAYERS)
        state = HandState(dealt.hands, ONE_DECK, dealt.leader_seat, dealt.opening_card, dealt.aside)
        seats = []
        for _seat in range(FOUR_PLAYERS):
            seats.append(agent)
        # Evaluation's rotation-0 rng, as the build used.
        trace, seat_points = play_out(state, seats, random.Random(f"{args.seed}:{deal_index}:0"))

        rows = rows_by_deal[deal_index]
        if len(rows) != len(trace):
            raise SystemExit(f"deal {deal_index}: {len(rows)} rows, play_out made {len(trace)} moves")
        for turn in range(len(trace)):
            seat, action = trace[turn]
            row = rows[turn]
            if row["seat"] != seat or row["action"] != action_text(action):
                raise SystemExit(f"deal {deal_index} turn {turn}: table {row['seat']} {row['action']}, "
                                 f"play_out {seat} {action_text(action)}")
            if row["final_points"] != seat_points[seat]:
                raise SystemExit(f"deal {deal_index} turn {turn}: final points differ")
            if is_net and not row["forced"] and row["chosen_q"] != row["best_q"]:
                raise SystemExit(f"deal {deal_index} turn {turn}: chosen_q is not best_q")
            checked_rows += 1

    print(f"{args.agent}: {args.deals} deals, {checked_rows} rows match play_out")


if __name__ == "__main__":
    main()
