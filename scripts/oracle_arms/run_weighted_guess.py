"""
Reads the weighted-guess ceiling on the keep_true ruler (stage plan `specialist_levers`, stage 2c
piece 12d; decision log 2026-12-12, "Pre-registered: reading rule for the weighted-guess ceiling").

The honest search curve says how good a guess about the rival hands must be before search beats
the specialist (keep_true ≳ 0.75). The weighted guess (weighted_guess.py) is the best guess
possible when the rivals' policy is known exactly. This script plays dev games with the epsilon
0.25 field in every seat, runs the weighted guess at the field's decisions, and scores its owner
odds the same way the owner probe was scored, so keep_true_scale.keep_true_with_ci converts them
to an equivalent keep_true p_eq unchanged.

The field net is the curve's specialist (run_cheating_search BASE_RUN, checkpoint 37500), so the
weighted guess's likelihood is exactly the field the curve was run against.
"""

import random

import numpy as np

from oracle_arms.weighted_guess import FIELD_EPSILON, FOUR_PLAYERS, field_game_decisions, weighted_owner_odds
from owner_probe.fit import floor_card_scores

from stacker.cards import CONFIGS, deal_from_order
from stacker.encode import CARD_GRID_SIZE
from stacker.game import HandState, apply_action
from stacker.oracle import NOT_UNSEEN, owner_labels

# The loss of a card whose true owner got odds 0: -log 0. keep_true_scale reads exp(-loss) = 0.
RULED_OUT_LOSS = np.inf
# Label of each decision's guess rng, so guesses never share draws with the game's own rng.
GUESS_LABEL = "weighted-guess-guesses"


def ceiling_deal_rows(net, history_window, deck_order, deal_index, seed, samples, stride):
    """
    The weighted guess at every `stride`-th field decision of one dev game, scored like the probe.
    net, history_window: the field net. deck_order, deal_index, seed: the dev deal.
    samples: K guesses per decision. stride: keep decisions 0, stride, 2 * stride, ...
    Raises AssertionError if a rebuilt state does not match its snapshot.
    Returns a dict of arrays, one row per kept decision (D rows):
      card_losses float64 [D, CARD_GRID_SIZE]: -log of the weighted guess's odds on the true owner,
        0 on cells the seat can see, RULED_OUT_LOSS where the true owner got odds 0;
      floor_losses float64 [D, CARD_GRID_SIZE]: the same for the card-count floor;
      labels int64 [D, CARD_GRID_SIZE] and cards_left int64 [D, num_players], as the probe rows;
      odds float64 [D, CARD_GRID_SIZE, num_players]: the weighted guess's owner odds;
      ess float64 [D]; deal int64 [D]; decision int64 [D], the snapshot's index in the game.
    """
    snapshots = field_game_decisions(net, history_window, deck_order, deal_index, seed, FIELD_EPSILON)
    num_decks = CONFIGS[FOUR_PLAYERS].num_decks

    card_losses = []
    labels = []
    cards_left = []
    odds = []
    ess = []
    decisions = []
    for decision in range(0, len(snapshots), stride):
        snapshot = snapshots[decision]

        # The real state at the decision: the fresh deal with the move list replayed.
        dealt = deal_from_order(deck_order, FOUR_PLAYERS)
        state = HandState(dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)
        for unused_seat, action in snapshot["trace"]:
            apply_action(state, action)
        # Self-check: the rebuilt state is the snapshot's, so the guesses re-deal the right cards.
        assert owner_labels(state, snapshot["seat"]).tolist() == snapshot["labels"].tolist()

        guess_rng = random.Random(f"{seed}:{deal_index}:{decision}:{GUESS_LABEL}")
        decision_odds, decision_ess = weighted_owner_odds(
            net, history_window, state, snapshot["trace"], snapshot["seat"], FIELD_EPSILON, samples, guess_rng)

        # Score each unseen card by the odds given to its true owner, as the probe's card losses.
        decision_labels = snapshot["labels"]
        decision_losses = np.zeros(CARD_GRID_SIZE, dtype=np.float64)
        for cell in range(CARD_GRID_SIZE):
            owner = decision_labels[cell]
            if owner != NOT_UNSEEN:
                true_owner_odds = decision_odds[cell, owner]
                if true_owner_odds > 0.0:
                    decision_losses[cell] = -np.log(true_owner_odds)
                else:
                    decision_losses[cell] = RULED_OUT_LOSS

        card_losses.append(decision_losses)
        labels.append(decision_labels)
        cards_left.append(snapshot["cards_left"])
        odds.append(decision_odds)
        ess.append(decision_ess)
        decisions.append(decision)

    labels = np.array(labels, dtype=np.int64)
    cards_left = np.array(cards_left, dtype=np.int64)
    floor_losses, unused_floor_correct = floor_card_scores(cards_left, labels)

    deal = []
    for unused_decision in decisions:
        deal.append(deal_index)
    return {
        "card_losses": np.array(card_losses, dtype=np.float64),
        "floor_losses": floor_losses,
        "labels": labels,
        "cards_left": cards_left,
        "odds": np.array(odds, dtype=np.float64),
        "ess": np.array(ess, dtype=np.float64),
        "deal": np.array(deal, dtype=np.int64),
        "decision": np.array(decisions, dtype=np.int64),
    }
