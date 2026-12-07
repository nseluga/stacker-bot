"""
The decision table for the `specialist_analysis` stage: one flat row per decision an agent makes.

Stage plan `specialist_analysis`, stage 1. Each row records who acted and when, the public
position they faced (cards left per seat, lead or follow, passes this round, how many legal
moves), what they chose and its pattern, and for a net seat the Q it gave every legal move.
Later stages group and filter these rows (by phase, lead or follow, legal-move count, pattern)
to see what the nets like to play and how honest their Q is. Diagnostic only: dev deals, no claims.
"""

import random

import torch

from stacker.cards import CONFIGS, Card, deal_from_order
from stacker.encode import encode_decision
from stacker.game import PASS, HandState, apply_action, legal_actions, observe, play_out, points
from stacker.net import collate_decisions

# The pattern kind written for a pass, so every row has a kind and passes can be counted with plays.
PASS_KIND = "pass"

# The census rule for a seat that looked away all hand: at least this many choices (turns with more
# than one legal move), every one equal to the server's automatic move.
MIN_CHOICES_TO_CALL_AWAY = 3


def net_q_values(net, history_window, observation, actions):
    """
    The net's Q for every legal action of one decision: its predicted final points for the
    acting seat if that action is played.
    net, history_window: as dmc.load_checkpoint_net returns them.
    observation, actions: as play_out passes them to an agent.
    Returns a list of K floats, entry i scoring actions[i].
    Encoded the same way dmc.checkpoint_agent encodes a decision, so the argmax here is the move
    that agent plays. Unlike that agent, a forced turn (K = 1) is scored too, so the table
    has the net's value estimate at every position.
    """
    decision = encode_decision(observation, actions, history_window)
    # A batch of one decision has no padded action rows, so every output is a real action's Q.
    batch = collate_decisions([decision])
    # no_grad: scoring never trains, so torch keeps no record for gradients.
    with torch.no_grad():
        q_values = net(*batch)  # [1, K]
    return q_values[0].tolist()


def decision_row(deal_index, observation, actions, chosen_index, q_values=None):
    """
    Turns one decision into one flat table row (a dict).
    deal_index: which dev deal the hand came from.
    observation: the game.Observation the acting seat saw.
    actions: the legal actions it chose from, in the order the agent was given them.
    chosen_index: index into actions of the action it played.
    q_values: for a net seat, one Q per action in the same order; None for any other agent.
    Final points are not known yet at this point; play_deal_recording_decisions adds them.
    """
    chosen_action = actions[chosen_index]

    # Count the seats that have passed this round (a pass locks the seat until the round ends).
    passed_seats = 0
    for has_passed in observation.passed:
        if has_passed:
            passed_seats += 1

    row = {
        "deal": deal_index,
        "seat": observation.seat,
        # The history holds every move so far this hand, so its length is this move's index.
        "turn_index": len(observation.history),
        "own_cards_left": observation.cards_left[observation.seat],
        # Nothing on the table means this seat leads the round; otherwise it must beat the table.
        "leading": observation.table is None,
        "passed_seats": passed_seats,
        "legal_moves": len(actions),
        "forced": len(actions) == 1,
    }

    # Cards left in absolute seat order; a view relative to the acting seat can be derived later.
    for seat, count in enumerate(observation.cards_left):
        row[f"cards_left_{seat}"] = count

    # The chosen action and its shape. A play already carries its Pattern from the engine, so
    # nothing is classified again; a pass is the PASS string and has no pattern.
    if chosen_action == PASS:
        row["action"] = PASS
        row["kind"] = PASS_KIND
        row["group_size"] = None
        row["num_ranks"] = None
        row["num_cards"] = 0
    else:
        card_names = []
        for card in chosen_action.cards:
            card_names.append(str(card))
        row["action"] = " ".join(card_names)
        row["kind"] = chosen_action.pattern.kind
        row["group_size"] = chosen_action.pattern.group_size
        row["num_ranks"] = chosen_action.pattern.num_ranks
        row["num_cards"] = len(chosen_action.cards)

    # Q fields: blank for a seat without a net.
    row["q_values"] = None
    row["chosen_q"] = None
    row["best_q"] = None
    row["q_gap"] = None
    if q_values is not None:
        row["q_values"] = list(q_values)
        row["chosen_q"] = q_values[chosen_index]
        # Highest first, so the first two entries are the net's top-1 and top-2 scores.
        ranked_q = sorted(q_values, reverse=True)
        row["best_q"] = ranked_q[0]
        # The gap says how close a call the net thought it was; it needs at least two moves.
        if len(ranked_q) >= 2:
            row["q_gap"] = ranked_q[0] - ranked_q[1]

    return row


def play_deal_recording_decisions(deck_order, deal_index, num_players, agent, q_scorer, seed):
    """
    Plays one deal once with the same agent in every seat, recording a table row per decision.
    deck_order: list of Cards, the deal (a dev shuffle from evaluate_agents.select_deals).
    deal_index: its index in the deal list; goes in each row and names the agent rng.
    agent: agent(observation, actions, rng) -> one of actions; it alone decides every move.
    q_scorer: q_scorer(observation, actions) -> one Q per action (net_q_values with the net bound),
      or None for an agent without a net. It only records; it never changes a move.
    seed: the run seed; with deal_index it names the agent rng.
    Returns (rows, seat_points): rows in play order, each with final_points for its own seat;
      seat_points as play_out returns them.
    With one agent in all seats the four seat rotations would replay the same game, so one play
    covers every seat. The agent rng is evaluate.rotation_scores' rotation-0 rng, so this is the
    same game evaluation plays.
    """
    num_decks = CONFIGS[num_players].num_decks
    dealt = deal_from_order(deck_order, num_players)
    state = HandState(dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)
    agent_rng = random.Random(f"{seed}:{deal_index}:0")

    rows = []

    # Stands in for the agent in every seat: the real agent chooses, then the decision is
    # recorded. Q is scored after the choice, so scoring cannot touch the rng the agent uses.
    def recording_agent(observation, actions, rng):
        action = agent(observation, actions, rng)
        q_values = None
        if q_scorer is not None:
            q_values = q_scorer(observation, actions)
        rows.append(decision_row(deal_index, observation, actions, actions.index(action), q_values))
        return action

    seats = []
    for _seat in range(num_players):
        seats.append(recording_agent)
    _trace, seat_points = play_out(state, seats, agent_rng)

    # Points are known only once the hand ends; each row gets its own seat's.
    for row in rows:
        row["final_points"] = seat_points[row["seat"]]
    return rows, seat_points


def card_from_web(web_card):
    """
    One web-engine card integer (rank * 8 + suit * 2 + deck, web/engine/cards.js) as a Card.
    Both engines order ranks, suits and the bad copy the same way, so the fields map one to one.
    """
    return Card(web_card >> 3, (web_card >> 1) & 3, web_card & 1)


def site_hand_rows(site_hand, deal_index):
    """
    Replays one hand from the site export with the Python engine and returns a row per human decision.
    site_hand: one parsed line of the export: {"match", "hand", "people", "record", "points"}; record
      holds the dealt hands, aside, start position and history in web card integers. people[seat] is
      an anonymous person id, or None for a bot seat.
    deal_index: the line's index in the export; goes in each row's deal field.
    Returns the rows in play order, or None for a hand that starts mid-game (a set-up position, not a
    deal). Rows are only for human seats, with no Q, and carry person, match and hand.
    A seat that looked away all hand is dropped: MIN_CHOICES_TO_CALL_AWAY or more choices, each equal to
    the server's automatic move (pass when legal, else the first legal play).
    Raises ValueError if a move is out of turn or illegal in the Python engine, or if the replayed points
    differ from the recorded ones. Either means the card mapping or the engines disagree.
    """
    record = site_hand["record"]
    start = record["start"]
    if start["table"] is not None or len(start["finishOrder"]) > 0:
        return None

    hands = []
    for web_hand in record["hands"]:
        hand = []
        for web_card in web_hand:
            hand.append(card_from_web(web_card))
        hands.append(hand)
    aside = []
    for web_card in record["aside"]:
        aside.append(card_from_web(web_card))
    state = HandState(
        hands, record["numDecks"], start["turn"], card_from_web(start["openingCard"]), aside
    )

    # Rows and the away tally are kept per seat, so a seat that looked away can be dropped whole.
    num_seats = len(hands)
    rows_by_seat = []
    choices_by_seat = []
    automatic_by_seat = []
    for _seat in range(num_seats):
        rows_by_seat.append([])
        choices_by_seat.append(0)
        automatic_by_seat.append(0)

    history = []
    for entry in record["history"]:
        seat = entry["seat"]
        if state.turn != seat:
            raise ValueError(f"match {site_hand['match']} hand {site_hand['hand']}: seat {seat} out of turn")
        actions = legal_actions(state)

        # Find the legal action the site move is. A play matches on its card set; order within a
        # play does not matter, so both sides are sorted first.
        taken_index = None
        for action_index in range(len(actions)):
            action = actions[action_index]
            if entry["action"] == PASS:
                if action == PASS:
                    taken_index = action_index
            elif action != PASS:
                site_cards = []
                for web_card in entry["action"]:
                    site_cards.append(card_from_web(web_card))
                if sorted(site_cards) == sorted(action.cards):
                    taken_index = action_index
        if taken_index is None:
            raise ValueError(f"match {site_hand['match']} hand {site_hand['hand']}: illegal move {entry['action']}")

        person = site_hand["people"][seat]
        if person is not None:
            row = decision_row(deal_index, observe(state, history), actions, taken_index)
            row["person"] = person
            row["match"] = site_hand["match"]
            row["hand"] = site_hand["hand"]
            rows_by_seat[seat].append(row)

            # The server's automatic move: pass when legal, else the first legal play.
            if len(actions) > 1:
                if PASS in actions:
                    automatic_action = PASS
                else:
                    automatic_action = actions[0]
                choices_by_seat[seat] += 1
                if actions[taken_index] == automatic_action:
                    automatic_by_seat[seat] += 1

        history.append((seat, actions[taken_index]))
        apply_action(state, actions[taken_index])

    seat_points = points(state)
    if list(seat_points) != list(site_hand["points"]):
        raise ValueError(
            f"match {site_hand['match']} hand {site_hand['hand']}: replayed points {seat_points}, "
            f"recorded {site_hand['points']}"
        )

    # Rows back in play order, without away seats, each with its own seat's final points.
    kept_rows = []
    for seat in range(num_seats):
        looked_away = (
            choices_by_seat[seat] >= MIN_CHOICES_TO_CALL_AWAY
            and automatic_by_seat[seat] == choices_by_seat[seat]
        )
        if not looked_away:
            for row in rows_by_seat[seat]:
                row["final_points"] = seat_points[seat]
                kept_rows.append(row)
    kept_rows.sort(key=turn_index_of_row)
    return kept_rows


def turn_index_of_row(row):
    """Sort key: a row's position in the hand's play order."""
    return row["turn_index"]
