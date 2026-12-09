"""
The all-seat replay behind T1-T5 (stage plan `specialist_analysis`, stage 4).

The playout rows (build_playout_values) hold no hands and no table play, so one replay per field
plays the same games again (same deals, same agent rng names) and records every seat's choices:
agent, hand, table play, move, bomb facts, and for net leads which leads are safe. A check confirms
the replay is the playout run's game: each net move equals the playout row's move at the same turn.
"""

import functools
import json
import random
import time

from build_headroom import PLAYOUTS_DIR
from build_playout_values import DEV_DEAL_SEED, FOUR_PLAYERS, STYLES, deal_games, styles_field_agents
from build_seed_agreement import DEV_NET_RUN, load_net
from error_tests.bomb_use import bombed_target
from error_tests.common import GREEDY_AGENT, HEURISTIC_AGENT, NET, NET_60M, move_label, quad_ranks
from error_tests.risky_leads import lead_safety
from error_tests.sure_wins import PLAYOUT_DEALS, replay_matches, unseen_cards_of
from evaluate_agents import git_state, select_deals
from evaluate_checkpoints import MIXED_TABLE_NET, MIXED_TABLES
from plot_value_profiles import read_all_rows

from stacker.cards import CONFIGS, deal_from_order
from stacker.decision_table import action_text
from stacker.dmc import checkpoint_agent
from stacker.game import PASS, HandState, apply_action, legal_actions, observe, points
from stacker.heuristic import heuristic_agent
from stacker.patterns import BOMB


def deal_decision_details(deck_order, deal_index, num_players, seat_agents, seat_names, net_seats, seed, rng_label):
    """
    Replays one dev game and records every choice of every seat.
    deck_order, deal_index, num_players, seed: as decision_table.move_playout_values takes them.
    seat_agents: seat_agents[seat] acts for that seat. seat_names: the agent name per seat (NET ...).
    net_seats: the dev net's seats; their leads also get lead_safety. rng_label: names the agent
      rng f"{seed}:{deal_index}:{rng_label}", so this is the game the playout run played.
    Returns one dict per turn with more than one legal move, in play order: deal, seat, agent,
      rng_label, turn_index, leading, cards_left_0 .. 3, own_cards_left, hand, action, label,
      table_target (bombed_target of the play on the table, None on a lead), bomb_legal, quad_held,
      broke_quad, after_bomb, a net lead's lead_safety fields, and on a follow bomb won_lead
      (True/False, None if the bomb went out) and next_lead (the label it led next, or None).

    How: one game, no branching. After a follow bomb the bomber is "pending": any other seat's play
    means it lost the lead; its own next turn as a lead means it won it.
    """
    num_decks = CONFIGS[num_players].num_decks
    dealt = deal_from_order(deck_order, num_players)
    state = HandState(dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)
    agent_rng = random.Random(f"{seed}:{deal_index}:{rng_label}")

    rows = []
    trace = []
    # Seat -> its follow-bomb row (None if that bomb was a forced turn with no row), until resolved.
    pending_bombs = {}
    while state.turn is not None:
        acting_seat = state.turn
        actions = legal_actions(state)
        observation = observe(state, trace)
        action = seat_agents[acting_seat](observation, actions, agent_rng)
        hand = state.hands[acting_seat]
        leading = state.table is None

        # A pending bomber acting again: on a lead it won the lead with its bomb.
        after_bomb = False
        if acting_seat in pending_bombs:
            bomb_row = pending_bombs.pop(acting_seat)
            if bomb_row is not None:
                bomb_row["won_lead"] = leading
                if leading:
                    bomb_row["next_lead"] = move_label(action)
            after_bomb = leading

        row = None
        if len(actions) > 1:
            row = {"deal": deal_index, "seat": acting_seat, "agent": seat_names[acting_seat],
                   "rng_label": rng_label, "turn_index": len(trace), "leading": leading}
            for seat in range(num_players):
                row[f"cards_left_{seat}"] = len(state.hands[seat])
            row["own_cards_left"] = len(hand)
            hand_texts = []
            for card in hand:
                hand_texts.append(str(card))
            row["hand"] = hand_texts
            row["action"] = action_text(action)
            row["label"] = move_label(action)
            row["table_target"] = None
            if not leading:
                row["table_target"] = bombed_target(state.table)

            # Bombs: one among the legal moves, held as a quad, or a quad broken by a smaller play.
            row["bomb_legal"] = False
            for candidate in actions:
                if candidate != PASS and candidate.pattern.kind == BOMB:
                    row["bomb_legal"] = True
            held_quads = quad_ranks(hand)
            row["quad_held"] = len(held_quads) > 0
            row["broke_quad"] = False
            if action != PASS and action.pattern.kind != BOMB:
                for card in action.cards:
                    if card.rank in held_quads:
                        row["broke_quad"] = True
            row["after_bomb"] = after_bomb
            row["won_lead"] = None
            row["next_lead"] = None

            if acting_seat in net_seats and leading:
                row.update(lead_safety(hand, unseen_cards_of(state, acting_seat), num_decks, actions, action))
            rows.append(row)

        trace.append((acting_seat, action))
        apply_action(state, action)

        # Any play ends other seats' hope of keeping the lead with their bomb.
        if action != PASS:
            for seat in list(pending_bombs):
                if seat != acting_seat:
                    bomb_row = pending_bombs.pop(seat)
                    if bomb_row is not None:
                        bomb_row["won_lead"] = False
        # A follow bomb waits to see whether the bomber leads next, unless it emptied the hand.
        if action != PASS and action.pattern.kind == BOMB and not leading and len(state.hands[acting_seat]) > 0:
            pending_bombs[acting_seat] = row

    # Every row gets its seat's points, for the record.
    seat_points = points(state)
    for row in rows:
        row["final_points"] = seat_points[row["seat"]]
    return rows


def seat_names_of(field, seat_agents, net_agent, field_agents):
    """
    The agent name of each seat in one game of deal_games.
    The styles table's agents are named in MIXED_TABLES order; its net seat is the 60M net.
    """
    names_by_agent = {id(net_agent): NET, id(heuristic_agent): HEURISTIC_AGENT}
    if field == STYLES:
        for table_name, agent in zip(MIXED_TABLES["styles"], field_agents):
            if table_name == MIXED_TABLE_NET:
                names_by_agent[id(agent)] = NET_60M
            else:
                names_by_agent[id(agent)] = table_name
    names = []
    for agent in seat_agents:
        names.append(names_by_agent[id(agent)])
    return names


def join_playouts(replay_rows, playout_rows):
    """
    The playout rows with the replay's facts added (after_bomb and a lead's lead_safety fields).
    Matches on (deal, seat, turn_index, rng label); only net rows of the replay can match.
    Returns the matched playout rows (copies), in playout order.
    """
    replay_by_turn = {}
    for row in replay_rows:
        if row["agent"] == NET:
            replay_by_turn[(row["deal"], row["seat"], row["turn_index"], str(row["rng_label"]))] = row

    joined = []
    for row in playout_rows:
        key = (row["deal"], row["seat"], row["turn_index"], str(row["rotation"]))
        if key not in replay_by_turn:
            continue
        replay_row = replay_by_turn[key]
        joined_row = dict(row)
        joined_row["after_bomb"] = replay_row["after_bomb"]
        for name in ("safe_leads", "single_beaters", "unseen_quad"):
            if name in replay_row:
                joined_row[name] = replay_row[name]
        joined.append(joined_row)
    return joined


def replay_path(field, deals):
    """The replay table of one field."""
    return PLAYOUTS_DIR / f"behavior_replay_{field}_dev_n{deals}_seed{DEV_DEAL_SEED}.jsonl"


def playout_path(field):
    """The playout run's table of one field."""
    return PLAYOUTS_DIR / f"playouts_{field}_dev_n{PLAYOUT_DEALS[field]}_seed{DEV_DEAL_SEED}.jsonl"


def run_replay(field, deals):
    """
    Replays the first `deals` dev deals of one field, writes the rows and a summary with the replay
    check (each net move equals the playout run's move at the same turn; must be 100%).
    """
    started = time.time()
    net, history_window = load_net(DEV_NET_RUN)
    net_agent = functools.partial(checkpoint_agent, net, history_window)
    field_agents = []
    if field == STYLES:
        field_agents = styles_field_agents()
    deck_orders = select_deals(FOUR_PLAYERS, deals, DEV_DEAL_SEED, confirm=False)

    rows = []
    for deal_index, deck_order in enumerate(deck_orders):
        for rng_label, seat_agents, net_seats in deal_games(field, deal_index, net_agent, field_agents):
            seat_names = seat_names_of(field, seat_agents, net_agent, field_agents)
            rows.extend(deal_decision_details(deck_order, deal_index, FOUR_PLAYERS, seat_agents, seat_names,
                                              net_seats, DEV_DEAL_SEED, rng_label))

    net_rows = []
    for row in rows:
        if row["agent"] == NET:
            net_rows.append(row)
    matching, checked = replay_matches(net_rows, read_all_rows(playout_path(field)))
    seconds = time.time() - started
    print(f"{field}: {len(rows)} choice rows in {seconds:.0f} s; replay check {matching} of {checked}")

    path = replay_path(field, deals)
    with open(path, "w") as table_file:
        for row in rows:
            table_file.write(json.dumps(row) + "\n")
    path.with_suffix(".json").write_text(json.dumps(
        {"field": field, "deals": deals, "rows": len(rows), "replay_matching": matching, "replay_checked": checked,
         "seconds": seconds, "git": git_state()}, indent=2))
    if matching != checked:
        raise SystemExit(f"replay check failed: {matching} of {checked}")
