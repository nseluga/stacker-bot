"""
The weighted-guess ceiling (stage plan `specialist_levers`, stage 2c piece 12; decision log
2026-12-12, "Pre-registered: reading rule for the weighted-guess ceiling").

How good can a guess about the rivals' hands get? The weighted guess is the best one possible
when the rivals' policy is known exactly: sample deals that fit everything the deciding seat has
seen, weight each by the product of the field's odds of every move the rivals actually made in it
(Policy Inference, Rebstock et al. 2019 §III), and read each card's owner odds as the weighted
share of deals that put it there. The field here is noisy_specialist at epsilon 0.25, the field
the honest search curve was run against, so the ceiling is generous: real opponents are never
known this well.

field_game_decisions (piece 12b) plays the games the ceiling is read on and snapshots every turn
with a choice.
"""

import random

from oracle_arms.cheating_search import noisy_specialist

from stacker.cards import CONFIGS, deal_from_order
from stacker.encode import STATE_UNSEEN, encode_decision
from stacker.game import HandState, apply_action, legal_actions, observe
from stacker.oracle import NOT_UNSEEN, owner_labels

FOUR_PLAYERS = 4
# The field's noise level: the honest search curve was run against epsilon 0.25 (piece 9).
FIELD_EPSILON = 0.25
# The game rng's label for these games, so a deal replays the same game and never shares draws
# with the self-field (label 0) or the search runs' games.
FIELD_GAME_LABEL = "weighted-guess-field"
# A turn with one legal move is forced: the seat does not choose, so it gives no snapshot.
MIN_CHOICES = 2


def field_game_decisions(net, history_window, deck_order, deal_index, seed, epsilon):
    """
    Plays one dev game with noisy_specialist(net, history_window, epsilon) in all four seats, so
    every seat's rivals are exactly the field, and snapshots each turn with a choice.
    net, history_window: as dmc.load_checkpoint_net returns them.
    deck_order, deal_index, seed: the dev deal, as select_deals gives it.
    Returns a list of dicts, one per turn with at least MIN_CHOICES legal moves, in play order:
      seat: int, the acting seat;
      trace: list of (seat, action), every move before this turn (the public history);
      labels: int64 numpy [CARD_GRID_SIZE] from owner_labels, the true owner of each unseen card;
      cards_left: list of ints, cards held per owner label (rivals in label order, then the aside).
    Raises AssertionError if the labelled cells are not exactly the cells the seat cannot see.
    """
    field_agent = noisy_specialist(net, history_window, epsilon)

    num_decks = CONFIGS[FOUR_PLAYERS].num_decks
    dealt = deal_from_order(deck_order, FOUR_PLAYERS)
    state = HandState(dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)
    game_rng = random.Random(f"{seed}:{deal_index}:{FIELD_GAME_LABEL}")

    snapshots = []
    trace = []
    while state.turn is not None:
        acting_seat = state.turn
        actions = legal_actions(state)
        observation = observe(state, trace)

        # The snapshot is taken before the move is chosen or applied, so its trace and labels
        # describe the moment the seat decides.
        if len(actions) >= MIN_CHOICES:
            labels = owner_labels(state, acting_seat)

            # Self-check: the labelled cells are exactly the cells this seat's view marks unseen.
            encoded_state, unused_history, unused_mask, unused_actions = encode_decision(
                observation, actions, history_window)
            unseen_cells = encoded_state[STATE_UNSEEN] == 1.0
            assert (labels != NOT_UNSEEN).tolist() == unseen_cells.tolist()

            # Rival label j is the seat j + 1 places after the acting seat; the aside comes last.
            cards_left = []
            for rival_label in range(FOUR_PLAYERS - 1):
                rival_seat = (acting_seat + rival_label + 1) % FOUR_PLAYERS
                cards_left.append(len(state.hands[rival_seat]))
            cards_left.append(len(state.aside))

            snapshots.append({
                "seat": acting_seat,
                "trace": list(trace),
                "labels": labels,
                "cards_left": cards_left,
            })

        # The real game goes on with the field's move, drawn from the game rng.
        action = field_agent(observation, actions, game_rng)
        trace.append((acting_seat, action))
        apply_action(state, action)
    return snapshots
