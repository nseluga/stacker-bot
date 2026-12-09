"""
Two checks on the dev net's move ranking, per field (stage plan `specialist_analysis`, stage 4;
review Q2, 2026-12-08). Dev deals only; diagnostic, not evidence.

1. Seed disagreement. Where a W1024 confirm-seed net (seeds 0, 1, 2) would play a different move
   than the dev net, does its move score more? The dev net plays every game (the same games as the
   playout run); at each of its choices the seed nets name their top move, scoring only, so the game
   is unchanged. Gap = the seed's move's playout minus the dev net's move's playout. Above 0 = the
   other seeds know something the dev net does not, a sign its ranking is noisy where they disagree.
2. Q-margin calibration. Binned by the dev net's top-1 minus top-2 Q margin: the playout of its
   second-ranked move minus its first-ranked move, beside the mean minus-margin Q predicts. If Q is
   calibrated the two agree in every bin; a near-zero margin should mean a near-zero real gap.

Both gaps use the real-deal playouts (build_playout_values): one move changed, every seat then plays
on with its own policy. Seed nets only score positions; their training runs are read, never touched.

Run from the repo root, a probe first, then each field in full:
    PYTHONPATH=src:scripts .venv/bin/python scripts/error_tests/seed_checks.py --field self --deals 20
    PYTHONPATH=src:scripts .venv/bin/python scripts/error_tests/seed_checks.py --field self
    PYTHONPATH=src:scripts .venv/bin/python scripts/error_tests/seed_checks.py --table
Output: runs/specialist_analysis/seed_tops_<field>_dev_n<N>_seed22.{jsonl,json} and
results/specialist_analysis/error_tests/seed_checks/seed_checks.{csv,json}.
"""

import argparse
import csv
import functools
import json
import time

import numpy as np
from build_headroom import BOOTSTRAP_SEED, PLAYOUTS_DIR
from build_headroom import RESULTS_DIR as ANALYSIS_RESULTS_DIR
from build_playout_values import DEV_DEAL_SEED, FOUR_PLAYERS, STYLES, deal_games, styles_field_agents
from build_seed_agreement import DEV_NET_RUN, SCORER_RUNS, load_net
from error_tests.common import FIELDS, GAP, NET, RATE, keep_row, mean_row
from error_tests.replay import deal_decision_details, join_playouts, playout_path, replay_path, seat_names_of
from error_tests.sure_wins import PLAYOUT_DEALS
from evaluate_agents import git_state, select_deals
from plot_value_profiles import read_all_rows

from stacker.decision_table import action_text, net_q_values, top_move_and_margin
from stacker.dmc import checkpoint_agent

RESULTS_DIR = ANALYSIS_RESULTS_DIR / "error_tests" / "seed_checks"
# The confirm-seed nets asked for their top move (build_seed_agreement names them).
SEED_NAMES = ["seed0", "seed1", "seed2"]
# Bins of the dev net's top-1 minus top-2 Q margin, (low, high, label), low inclusive.
MARGIN_BINS = [(0.0, 0.01, "0-0.01"), (0.01, 0.03, "0.01-0.03"), (0.03, 0.1, "0.03-0.1"),
               (0.1, 0.3, "0.1-0.3"), (0.3, float("inf"), "0.3+")]
# Row type of the minus-margin rows: the gap Q predicts, beside the playout gap.
PREDICTED = "predicted by Q"
TABLE_COLUMNS = ["test", "subset", "field", "type", "x", "y", "mean", "low", "high"]


def seed_scoring_agent(net_agent, seed_scorers, seed_tops):
    """
    The dev net as an agent that also asks each seed net for its top move.
    net_agent: the dev net, agent(observation, actions, rng). seed_scorers: {seed name: scorer
    (observation, actions) -> K Q values}. seed_tops: a list the agent appends to, one dict
    {seed name: top move text} per turn with more than one legal move (the turns that get a replay
    row), in play order. The seed nets never see the rng, so the game is the dev net's own.
    """
    def agent(observation, actions, rng):
        if len(actions) > 1:
            tops = {}
            for name, scorer in seed_scorers.items():
                top_index, _margin = top_move_and_margin(scorer(observation, actions))
                tops[name] = action_text(actions[top_index])
            seed_tops.append(tops)
        return net_agent(observation, actions, rng)
    return agent


def run_seed_tops(field, deals):
    """
    Plays the first `deals` dev deals of one field with the scoring dev net and writes one row per
    dev-net choice: deal, seat, turn_index, rng_label, top_action_<seed> for each seed.
    Check: the dev net's moves equal the behavior replay's at the same turns (must be 100%).
    """
    started = time.time()
    net, history_window = load_net(DEV_NET_RUN)
    net_agent = functools.partial(checkpoint_agent, net, history_window)
    seed_scorers = {}
    for name in SEED_NAMES:
        seed_net, seed_window = load_net(SCORER_RUNS[name])
        seed_scorers[name] = functools.partial(net_q_values, seed_net, seed_window)
    seed_tops = []
    scoring_agent = seed_scoring_agent(net_agent, seed_scorers, seed_tops)
    field_agents = []
    if field == STYLES:
        field_agents = styles_field_agents()
    deck_orders = select_deals(FOUR_PLAYERS, deals, DEV_DEAL_SEED, confirm=False)

    rows = []
    for deal_index, deck_order in enumerate(deck_orders):
        for rng_label, seat_agents, net_seats in deal_games(field, deal_index, scoring_agent, field_agents):
            seed_tops.clear()
            seat_names = seat_names_of(field, seat_agents, scoring_agent, field_agents)
            game_rows = deal_decision_details(deck_order, deal_index, FOUR_PLAYERS, seat_agents, seat_names,
                                              net_seats, DEV_DEAL_SEED, rng_label)
            net_rows = []
            for row in game_rows:
                if row["agent"] == NET:
                    net_rows.append(row)
            # One seed verdict per net row: both grow once per net turn with a choice, in play order.
            if len(net_rows) != len(seed_tops):
                raise SystemExit(f"deal {deal_index} {rng_label}: {len(net_rows)} net rows, {len(seed_tops)} verdicts")
            for row, tops in zip(net_rows, seed_tops):
                out_row = {"deal": row["deal"], "seat": row["seat"], "turn_index": row["turn_index"],
                           "rng_label": row["rng_label"], "action": row["action"]}
                for name in SEED_NAMES:
                    out_row[f"top_action_{name}"] = tops[name]
                rows.append(out_row)

    # The game must be the replay's: same move at every dev-net turn.
    replay_moves = {}
    for row in read_all_rows(replay_path(field, PLAYOUT_DEALS[field])):
        if row["agent"] == NET:
            replay_moves[(row["deal"], row["seat"], row["turn_index"], str(row["rng_label"]))] = row["action"]
    matching = 0
    for row in rows:
        if replay_moves.get((row["deal"], row["seat"], row["turn_index"], str(row["rng_label"]))) == row["action"]:
            matching += 1
    seconds = time.time() - started
    print(f"{field}: {len(rows)} net choices in {seconds:.0f} s; replay check {matching} of {len(rows)}")

    path = seed_tops_path(field, deals)
    with open(path, "w") as table_file:
        for row in rows:
            table_file.write(json.dumps(row) + "\n")
    path.with_suffix(".json").write_text(json.dumps(
        {"field": field, "deals": deals, "rows": len(rows), "replay_matching": matching, "seconds": seconds,
         "git": git_state()}, indent=2))
    if matching != len(rows):
        raise SystemExit(f"replay check failed: {matching} of {len(rows)}")


def seed_tops_path(field, deals):
    """The seed-tops table of one field."""
    return PLAYOUTS_DIR / f"seed_tops_{field}_dev_n{deals}_seed{DEV_DEAL_SEED}.jsonl"


def disagreement_rows(field, joined_rows, top_rows, rng):
    """
    Per seed net: the share of dev-net choices where it would play another move (RATE), and on those
    spots the gap, its move's playout minus the dev net's move's playout (GAP).
    joined_rows: the field's playout rows (q_values, move_texts, playout_values, chosen_index).
    top_rows: run_seed_tops rows of the same field, matched on (deal, seat, turn_index, rng label).
    """
    tops_by_turn = {}
    for row in top_rows:
        tops_by_turn[(row["deal"], row["seat"], row["turn_index"], str(row["rng_label"]))] = row

    table_rows = []
    for name in SEED_NAMES:
        choices = []
        disagreements = []
        for row in joined_rows:
            key = (row["deal"], row["seat"], row["turn_index"], str(row["rotation"]))
            if key not in tops_by_turn:
                continue
            seed_move = tops_by_turn[key][f"top_action_{name}"]
            spot = dict(row)
            spot["seed_index"] = row["move_texts"].index(seed_move)
            choices.append(spot)
            if spot["seed_index"] != row["chosen_index"]:
                disagreements.append(spot)

        def disagrees(row):
            return int(row["seed_index"] != row["chosen_index"])

        def seed_gap(row):
            return row["playout_values"][row["seed_index"]] - row["playout_values"][row["chosen_index"]]

        keep_row(table_rows, mean_row("seed disagreement", name, field, RATE, choices, disagrees, rng))
        keep_row(table_rows, mean_row("seed disagreement", name, field, GAP, disagreements, seed_gap, rng))
    return table_rows


def ranked_pair(row):
    """The indices of the dev net's first- and second-highest Q moves (a tie goes to the lower index)."""
    first = None
    second = None
    for index in range(len(row["q_values"])):
        if first is None or row["q_values"][index] > row["q_values"][first]:
            second = first
            first = index
        elif second is None or row["q_values"][index] > row["q_values"][second]:
            second = index
    return first, second


def margin_calibration_rows(field, joined_rows, rng):
    """
    Per Q-margin bin, on choices with at least two moves: the playout of the second-ranked move minus
    the first-ranked (GAP), and the minus-margin Q predicts for it (PREDICTED). Agreement = calibrated.
    """
    table_rows = []
    for low, high, label in MARGIN_BINS:
        spots = []
        for row in joined_rows:
            if len(row["q_values"]) < 2:
                continue
            first, second = ranked_pair(row)
            margin = row["q_values"][first] - row["q_values"][second]
            if low <= margin < high:
                spot = dict(row)
                spot["first"] = first
                spot["second"] = second
                spot["margin"] = margin
                spots.append(spot)

        def real_gap(row):
            return row["playout_values"][row["second"]] - row["playout_values"][row["first"]]

        def predicted_gap(row):
            return -row["margin"]

        keep_row(table_rows, mean_row("q margin calibration", label, field, GAP, spots, real_gap, rng))
        predicted = mean_row("q margin calibration", label, field, GAP, spots, predicted_gap, rng)
        if predicted is not None:
            predicted["type"] = PREDICTED
        keep_row(table_rows, predicted)
    return table_rows


def build_table():
    """Reads each field's playouts and seed tops, builds both checks, writes the results."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    table_rows = []
    for field in FIELDS:
        replay_rows = read_all_rows(replay_path(field, PLAYOUT_DEALS[field]))
        joined_rows = join_playouts(replay_rows, read_all_rows(playout_path(field)))
        top_rows = read_all_rows(seed_tops_path(field, PLAYOUT_DEALS[field]))
        table_rows.extend(disagreement_rows(field, joined_rows, top_rows, rng))
        table_rows.extend(margin_calibration_rows(field, joined_rows, rng))
    for row in table_rows:
        row.pop("spot_values", None)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "seed_checks.csv", "w", newline="") as table_file:
        writer = csv.DictWriter(table_file, fieldnames=TABLE_COLUMNS)
        writer.writeheader()
        for row in table_rows:
            writer.writerow(row)
    (RESULTS_DIR / "seed_checks.json").write_text(json.dumps({"rows": table_rows, "git": git_state()}, indent=2))
    for row in table_rows:
        print(f"{row['test']} | {row['subset']} | {row['field']} | {row['type']}: {row['mean']:+.4f} "
              f"[{row['low']:+.4f}, {row['high']:+.4f}] n={row['y']}")


def main(argv=None):
    """Parses the command line: --field F [--deals N] scores one field; --table builds the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--field", choices=FIELDS)
    parser.add_argument("--deals", type=int)
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args(argv)
    if args.table:
        build_table()
    else:
        deals = args.deals
        if deals is None:
            deals = PLAYOUT_DEALS[args.field]
        run_seed_tops(args.field, deals)


if __name__ == "__main__":
    main()
