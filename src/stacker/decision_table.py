"""
The decision table for the `specialist_analysis` stage: one flat row per decision an agent makes.

Stage plan `specialist_analysis`, stage 1. Each row records who acted and when, the public
position they faced (cards left per seat, lead or follow, passes this round, how many legal
moves), what they chose and its pattern, and for a net seat the Q it gave every legal move.
Later stages group and filter these rows (by phase, lead or follow, legal-move count, pattern)
to see what the nets like to play and how honest their Q is. Diagnostic only: dev deals, no claims.
"""

import copy
import random

import torch

from stacker.cards import CONFIGS, Card, deal_from_order
from stacker.encode import encode_decision
from stacker.game import PASS, HandState, apply_action, legal_actions, observe, play_out, points
from stacker.net import HEAD_MATCH, collate_decisions
from stacker.style_profiles import pattern_label

# The pattern kind written for a pass, so every row has a kind and passes can be counted with plays.
PASS_KIND = "pass"

# The census rule for a seat that looked away all hand: at least this many choices (turns with more
# than one legal move), every one equal to the server's automatic move.
MIN_CHOICES_TO_CALL_AWAY = 3


def action_text(action):
    """An action as the table writes it: PASS, or its cards' names joined by spaces ("10♥ 10♠")."""
    if action == PASS:
        return PASS
    card_names = []
    for card in action.cards:
        card_names.append(str(card))
    return " ".join(card_names)


def net_q_values(net, history_window, observation, actions):
    """
    The net's Q for every legal action of one decision: its predicted final points for the
    acting seat if that action is played. For a net with the match head, the blend of its outputs.
    net, history_window: as dmc.load_checkpoint_net returns them.
    observation, actions: as play_out passes them to an agent.
    Returns a list of K floats, entry i scoring actions[i].
    Encoded the same way dmc.checkpoint_agent encodes a decision, so the argmax here is the move
    that agent plays. Unlike that agent, a forced turn (K = 1) is scored too, so the table
    has the net's value estimate at every position.
    """
    # A net with the match head also reads the match scores, as it does when it plays.
    with_match_scores = net.head == HEAD_MATCH
    decision = encode_decision(
        observation, actions, history_window, with_match_scores=with_match_scores
    )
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
        # Index of the move played in actions, so a row's q_values can be read at the played move.
        "chosen_index": chosen_index,
    }

    # Cards left in absolute seat order; a view relative to the acting seat can be derived later.
    for seat, count in enumerate(observation.cards_left):
        row[f"cards_left_{seat}"] = count

    # The chosen action and its shape. A play already carries its Pattern from the engine, so
    # nothing is classified again; a pass is the PASS string and has no pattern.
    row["action"] = action_text(chosen_action)
    if chosen_action == PASS:
        row["kind"] = PASS_KIND
        row["group_size"] = None
        row["num_ranks"] = None
        row["num_cards"] = 0
    else:
        row["kind"] = chosen_action.pattern.kind
        row["group_size"] = chosen_action.pattern.group_size
        row["num_ranks"] = chosen_action.pattern.num_ranks
        row["num_cards"] = len(chosen_action.cards)

    # Q fields: blank for a seat without a net.
    row["q_values"] = None
    row["chosen_q"] = None
    row["best_q"] = None
    row["q_gap"] = None
    row["chosen_rank"] = None
    if q_values is not None:
        row["q_values"] = list(q_values)
        row["chosen_q"] = q_values[chosen_index]
        # Where the move played sits in the net's ranking: 1 = the net's own pick (net_ranks).
        row["chosen_rank"] = net_ranks(q_values)[chosen_index]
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


def top_move_and_margin(q_values):
    """
    One scorer's verdict on one decision. q_values: K floats, one per legal action.
    Returns (top index, margin): the index of the highest Q (the first one on a tie, as argmax
    picks) and how far it beats the second highest; margin is None when K = 1.
    """
    top_index = 0
    for action_index in range(1, len(q_values)):
        if q_values[action_index] > q_values[top_index]:
            top_index = action_index
    if len(q_values) < 2:
        return top_index, None
    ranked_q = sorted(q_values, reverse=True)
    return top_index, ranked_q[0] - ranked_q[1]


def seed_agreement_rows(deck_order, deal_index, num_players, agent, scorers_by_name, seed):
    """
    Plays one deal with one chooser in every seat and asks several nets what they would play at
    each decision the chooser faced (N5: do the confirm seeds pick the same move?).
    deck_order, deal_index, num_players, seed: as play_deal_recording_decisions takes them.
    agent: the chooser, agent(observation, actions, rng) -> one of actions; it alone decides.
    scorers_by_name: {name: scorer(observation, actions) -> K Q values} (net_q_values, net bound).
    Returns the decision rows in play order, each with, for every scorer: top_<name> (index into
    the row's legal actions of its best move), top_action_<name> (that move, written as the row's
    action is) and margin_<name> (its top-1 minus top-2 Q; None if forced). The rows' own q fields stay blank: the scorers' verdicts replace them.
    One chooser fixes the path, so every scorer judges the exact same positions; scorers run after
    the choice and never touch the agent rng, so the game is the one the chooser plays alone.
    """
    # One entry per decision, in the order play_deal_recording_decisions appends its rows.
    verdicts_per_decision = []

    # Stands in as the q_scorer: records every scorer's verdict on the position the chooser saw,
    # and returns None so the rows' q fields stay blank.
    def score_with_every_net(observation, actions):
        verdicts = {}
        for name, scorer in scorers_by_name.items():
            top_index, margin = top_move_and_margin(scorer(observation, actions))
            verdicts[name] = (top_index, action_text(actions[top_index]), margin)
        verdicts_per_decision.append(verdicts)
        return None

    rows, _seat_points = play_deal_recording_decisions(
        deck_order, deal_index, num_players, agent, score_with_every_net, seed
    )

    # Row i is decision i: both lists grow once per decision, in play order.
    for row, verdicts in zip(rows, verdicts_per_decision):
        for name, (top_index, top_action, margin) in verdicts.items():
            row[f"top_{name}"] = top_index
            row[f"top_action_{name}"] = top_action
            row[f"margin_{name}"] = margin
    return rows


def card_from_web(web_card):
    """
    One web-engine card integer (rank * 8 + suit * 2 + deck, web/engine/cards.js) as a Card.
    Both engines order ranks, suits and the bad copy the same way, so the fields map one to one.
    """
    return Card(web_card >> 3, (web_card >> 1) & 3, web_card & 1)


def site_hand_rows(site_hand, deal_index, q_scorer=None):
    """
    Replays one hand from the site export with the Python engine and returns a row per human decision.
    site_hand: one parsed line of the export: {"match", "hand", "people", "record", "points"}; record
      holds the dealt hands, aside, start position and history in web card integers. people[seat] is
      an anonymous person id, or None for a bot seat.
    deal_index: the line's index in the export; goes in each row's deal field.
    q_scorer: None, or q_scorer(observation, actions) -> one Q per action (net_q_values with a net
      bound); then each row carries that net's Q of every legal move and the chosen move's rank.
    Returns the rows in play order, or None for a hand that starts mid-game or with no opening card (a
    set-up position, not a deal). Rows are only for human seats, with no Q, and carry person, match and hand.
    A seat that looked away all hand is dropped: MIN_CHOICES_TO_CALL_AWAY or more choices, each equal to
    the server's automatic move (pass when legal, else the first legal play).
    Raises ValueError if a move is out of turn or illegal in the Python engine, or if the replayed points
    differ from the recorded ones. Either means the card mapping or the engines disagree.
    """
    record = site_hand["record"]
    start = record["start"]
    if start["table"] is not None or len(start["finishOrder"]) > 0:
        return None
    # Every dealt hand opens with the lowest card's holder playing it; no opening card means the
    # position was set up by hand.
    if start["openingCard"] is None:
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
            observation = observe(state, history)
            q_values = None
            if q_scorer is not None:
                q_values = q_scorer(observation, actions)
            row = decision_row(deal_index, observation, actions, taken_index, q_values)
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


def net_ranks(q_values):
    """
    The net's rank of each move: 1 for the highest Q, 2 for the next, ...; tied Q share a rank.
    q_values: K floats. Returns K ints, entry i ranking move i.
    """
    ranks = []
    for q_value in q_values:
        higher = 0
        for other_q in q_values:
            if other_q > q_value:
                higher += 1
        ranks.append(higher + 1)
    return ranks


def replay_moves(state, trace, moves, seat_agents, rng):
    """
    Tries each move at one choice on one deal and plays the hand to its end.
    state: HandState at the choice, with every hand known; not changed. The seat to act is the one tested.
    trace: list of (seat, action) made before the choice; not changed.
    moves: the legal actions to try. seat_agents: seat_agents[seat] finishes the hand for that seat;
      they need not be the agents that made the moves in trace. rng: random.Random; not changed.
    Returns a list of len(moves) points, entry i what the acting seat scored after moves[i].

    Every move starts from its own copy of the deal, the history and the rng, so two scores differ
    only by the move (common random numbers, Long et al. 2010). play_out is not used here because it
    restarts the history at empty, and the net reads the history.
    """
    acting_seat = state.turn
    values = []
    for move in moves:
        branch_state = copy.deepcopy(state)
        branch_rng = copy.deepcopy(rng)
        branch_trace = list(trace)
        branch_trace.append((acting_seat, move))
        apply_action(branch_state, move)

        # Every seat, the tested one included, now plays from its own view until the hand is over.
        while branch_state.turn is not None:
            seat = branch_state.turn
            action = seat_agents[seat](observe(branch_state, branch_trace), legal_actions(branch_state), branch_rng)
            branch_trace.append((seat, action))
            apply_action(branch_state, action)
        values.append(points(branch_state)[acting_seat])
    return values


def move_playout_values(deck_order, deal_index, num_players, seat_agents, net_seats, q_scorer, seed, rotation=0,
                        top_moves=None):
    """
    Plays one deal and, at every choice a net seat makes, plays out every legal move on the real deal
    (stage plan `specialist_analysis`, stage 3, the A2/A3 oracle; decision log 2026-12-07).
    deck_order, deal_index, num_players, seed: as play_deal_recording_decisions takes them.
    seat_agents: list, seat_agents[seat] acts for that seat in the game and in every playout.
    net_seats: the seats whose choices are branched (all seats for self-play, one for 1 vs 3).
    q_scorer: q_scorer(observation, actions) -> one Q per action, the net in net_seats.
    rotation: names the agent rng as evaluate.rotation_scores does, f"{seed}:{deal_index}:{rotation}",
      so the game is the one evaluation plays for this rotation.
    top_moves: play out only the moves the net ranks 1 to top_moves (stage plan `mistake_replay`);
      None plays out every legal move. Tied Q share a rank, so an exact tie can add a move.
    Returns (rows, seat_points): one row per net choice (2 or more legal moves), in play order:
      decision_row's fields plus final_points, rotation, chosen_index, net_rank (K ints, 1 = top Q)
      playout_values (K points, entry i what the seat scored after playing move i, None for a move
      top_moves left out), move_texts and
      move_patterns (each legal move as text and as its pattern_label).

    Mechanism. At a net choice the agent picks first (as in the real game); then each legal move
    is applied to a deep copy of the state, the public history and the agent rng as they stand,
    and the hand is played to its end with every seat acting from its own observation. Every
    branch starts from the same rng copy (common random numbers, Long et al. 2010), so moves
    differ only by the move. A greedy agent makes one playout per move exact for this deal; the
    values are read only as averages over many decisions, never one decision's verdict.
    """
    num_decks = CONFIGS[num_players].num_decks
    dealt = deal_from_order(deck_order, num_players)
    state = HandState(dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)
    agent_rng = random.Random(f"{seed}:{deal_index}:{rotation}")

    rows = []
    trace = []
    while state.turn is not None:
        acting_seat = state.turn
        actions = legal_actions(state)
        observation = observe(state, trace)
        action = seat_agents[acting_seat](observation, actions, agent_rng)

        # Branch only a net seat's real choices: a forced turn has one move and nothing to compare.
        if acting_seat in net_seats and len(actions) >= 2:
            q_values = q_scorer(observation, actions)
            ranks = net_ranks(q_values)
            playout_values = []
            for candidate, rank in zip(actions, ranks):
                # A move below the cut keeps its place as None, so entry i still belongs to move i.
                if top_moves is not None and rank > top_moves:
                    playout_values.append(None)
                else:
                    playout_values.extend(replay_moves(state, trace, [candidate], seat_agents, agent_rng))

            chosen_index = actions.index(action)
            row = decision_row(deal_index, observation, actions, chosen_index, q_values)
            row["rotation"] = rotation
            row["chosen_index"] = chosen_index
            row["net_rank"] = ranks
            row["playout_values"] = playout_values

            # Every legal move as text and as its pattern (pass, single, pair, ... bomb), so A3 can
            # name the move the net passed over, not only the one it played.
            move_texts = []
            move_patterns = []
            for candidate in actions:
                move_texts.append(action_text(candidate))
                if candidate == PASS:
                    move_patterns.append(pattern_label({"kind": PASS_KIND, "group_size": None, "num_ranks": None}))
                else:
                    move_patterns.append(pattern_label({"kind": candidate.pattern.kind,
                                                        "group_size": candidate.pattern.group_size,
                                                        "num_ranks": candidate.pattern.num_ranks}))
            row["move_texts"] = move_texts
            row["move_patterns"] = move_patterns
            rows.append(row)

        # The real game goes on with the move the agent chose.
        trace.append((acting_seat, action))
        apply_action(state, action)

    seat_points = points(state)
    for row in rows:
        row["final_points"] = seat_points[row["seat"]]
    return rows, seat_points
