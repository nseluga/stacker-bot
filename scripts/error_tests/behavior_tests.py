"""
Behavior tests T1-T5 on dev deals (stage plan `specialist_analysis`, stage 4, the behavior tests).

Each test asks two things about one habit of the dev net:
- a rate, "does it do it?": X of Y spots, reported only;
- a gap, "does it cost points?": the verdict. The gap compares the chosen move's playout with the
  net's own top-Q alternative's playout at the same decision (build_playout_values rows), never a
  hindsight best move, so luck does not inflate it. A gap whose 95% deal-bootstrap CI is above 0 in
  all three fields (self, heuristic, styles) is an error; above 0 in some fields is field-specific.

The tests, one module each in scripts/error_tests/:
- T1 risky_leads: the net leads a play the unseen cards can beat while a safe lead exists.
- T2 blocking: how often a seat passes when a rival is close to going out, net vs other players.
- T3 bomb_use: bombs held back and bombs spent, what is bombed, and quads broken up.
- T4 bomb_hand_value: whether Q underrates hands that hold a bomb (points - Q, with vs without).
- T5 pattern_bias: whether the Q ranking of move types shifts against weaker fields.
The games come from one replay per field (replay.py); report.py writes the verdicts and figures.

Run from the repo root, one field at a time, then the table:
    PYTHONPATH=src:scripts .venv/bin/python scripts/error_tests/behavior_tests.py --field self
    PYTHONPATH=src:scripts .venv/bin/python scripts/error_tests/behavior_tests.py --table
Output: runs/specialist_analysis/behavior_replay_<field>_dev_n<N>_seed22.{jsonl,json} and
results/specialist_analysis/error_tests/behavior_tests/ (behavior_tests.{csv,json}, one png per
test). Dev deals only; diagnostic, not evidence.
"""

import argparse

import numpy as np
from build_headroom import BOOTSTRAP_SEED
from error_tests.blocking import HEURISTIC_GROUP, SITE_GROUPS, blocking_rows
from error_tests.bomb_hand_value import bomb_hand_rows
from error_tests.bomb_use import bomb_use_rows
from error_tests.common import FIELDS, NET, NET_60M, POOLED, STYLES, add_per_hand_columns, pooled_gap_rows
from error_tests.pattern_bias import pattern_bias_rows
from error_tests.replay import join_playouts, playout_path, replay_path, run_replay
from error_tests.report import verdicts, write_behavior_tests
from error_tests.risky_leads import risky_lead_rows
from error_tests.sure_wins import PLAYOUT_DEALS
from evaluate_agents import git_state
from plot_style_profiles import HEURISTIC_TABLE, TABLES_DIR, load_style_groups, read_choice_rows
from plot_value_profiles import read_all_rows


def net_seat_hands(joined_rows):
    """
    The net's seat-hands in one field's games: distinct (deal, game, seat) among its choice rows.
    A seat-hand with no choice at all (every turn forced) is missed; with 13 cards that is rare.
    """
    seat_hands = set()
    for row in joined_rows:
        seat_hands.add((row["deal"], str(row["rotation"]), row["seat"]))
    return len(seat_hands)


def build_table():
    """Reads every field's replay and playouts, runs T1-T5, writes the results."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    replay_by_field = {}
    joined_by_field = {}
    for field in FIELDS:
        replay_by_field[field] = read_all_rows(replay_path(field, PLAYOUT_DEALS[field]))
        joined_by_field[field] = join_playouts(replay_by_field[field], read_all_rows(playout_path(field)))

    # T2's players: the net per field (its playout rows), the bots from the replays, the site.
    pass_groups = {}
    for field in FIELDS:
        pass_groups[f"{NET} ({field})"] = joined_by_field[field]
    pass_groups[HEURISTIC_GROUP] = read_choice_rows(TABLES_DIR / HEURISTIC_TABLE)
    styles_net_rows = []
    for row in replay_by_field[STYLES]:
        if row["agent"] == NET_60M:
            row["forced"] = False
            styles_net_rows.append(row)
    pass_groups[NET_60M] = styles_net_rows
    style_groups = load_style_groups()
    for group in SITE_GROUPS:
        pass_groups[group] = style_groups[group]

    table_rows = []
    table_rows.extend(risky_lead_rows(joined_by_field, rng))
    table_rows.extend(blocking_rows(pass_groups, joined_by_field, rng))
    table_rows.extend(bomb_use_rows(joined_by_field, replay_by_field, rng))
    table_rows.extend(bomb_hand_rows(joined_by_field, rng))
    table_rows.extend(pattern_bias_rows(joined_by_field, rng))

    # Pooled gaps draw from their own rng, so the per-field CIs above stay the ones built before
    # pooling was added.
    table_rows.extend(pooled_gap_rows(table_rows, np.random.default_rng(BOOTSTRAP_SEED)))
    seat_hands_by_field = {}
    for field in FIELDS:
        seat_hands_by_field[field] = net_seat_hands(joined_by_field[field])
    seat_hands_by_field[POOLED] = sum(seat_hands_by_field.values())
    add_per_hand_columns(table_rows, seat_hands_by_field)
    # The spots were kept only for pooling; the files hold the summaries.
    for row in table_rows:
        row.pop("spot_values", None)
    print(f"net seat-hands per field: {seat_hands_by_field}")

    verdict_rows = verdicts(table_rows)
    write_behavior_tests(table_rows, verdict_rows, git_state())
    for verdict in verdict_rows:
        print(f"{verdict['test']} | {verdict['subset']}: {verdict['verdict']} {verdict['fields_above_zero']}"
              f" pooled {verdict.get('pooled')}")


def main(argv=None):
    """Parses the command line: --field F [--deals N] replays one field; --table builds the results."""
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
        run_replay(args.field, deals)


if __name__ == "__main__":
    main()
