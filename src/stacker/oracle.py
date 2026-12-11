"""
True owners of the cards a seat cannot see (stage plan `specialist_levers`, stages 2b and 2c).

The net's state marks which cards the seat to act cannot see (the unseen block), but not who
holds each one. This module reads the answer from the real deal. Two uses:
- owner_labels grades the owner probe (stage 2b); it never enters the net.
- oracle_owner_block is the oracle input of the oracle-input arms (stage 2c, decision log
  2026-12-10): a cheat block that tells the net who holds each unseen card of a chosen rank
  group R, to measure how much that knowledge is worth to its decisions.

Owners are numbered as the net sees seats: relative to the seat to act, so owner 0 is the next
seat after it (relative slot 1), owner 1 the seat after that, and so on. The aside, if the config
has one, is the owner after the last rival. The block always has MAX_PLAYERS owner columns, so
its width is the same in every config; columns past the aside stay 0.
"""

import numpy as np

from stacker.encode import (
    CARD_GRID_SHAPE,
    CARD_GRID_SIZE,
    DECK_CHANNEL,
    MAX_PLAYERS,
    NUM_DECK_CHANNELS,
    NUM_SUITS,
    relative_slot,
)

# Label of a grid cell that is not an unseen card: seen by the seat, or not in this game's deck.
NOT_UNSEEN = -1

# Owner columns of the oracle block: up to MAX_PLAYERS − 1 rivals plus the aside.
ORACLE_OWNERS = MAX_PLAYERS
# Numbers the oracle block adds to the state: one owner one-hot per card cell, 104 x 8 = 832.
ORACLE_DIM = CARD_GRID_SIZE * ORACLE_OWNERS

# The rank groups the oracle arms reveal (decision log 2026-12-10), as rank indices: 0 is a 3,
# 9 a Q, 10 a K, 11 an A, 12 a 2. Each name is the --oracle-group flag value and arm suffix.
TWOS = (12,)
ACES_KINGS = (10, 11)
LOW_RANKS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
ALL_RANKS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
ORACLE_GROUPS = {"2s": TWOS, "ak": ACES_KINGS, "low": LOW_RANKS, "all": ALL_RANKS}

# A run without the oracle: no ranks revealed, nothing appended. Every run before the oracle
# arms is one, and its config.json has no oracle_ranks key.
NO_ORACLE = ()


def owner_labels(state, seat):
    """
    The true owner of every card `seat` cannot see, laid out like the net's unseen block.
    state: HandState of a real game in progress; its hands and aside are the real deal.
    seat: the seat to act, whose view the labels follow.
    Returns int64 [CARD_GRID_SIZE], the [deck, suit, rank] card grid flattened as encode_state
    flattens it. A cell holds the owner label (0 = next seat after `seat`, up to num_players − 2
    for the seat just before it; num_players − 1 = the aside), or NOT_UNSEEN.
    """
    num_players = len(state.hands)
    labels = np.full(CARD_GRID_SHAPE, NOT_UNSEEN, dtype=np.int64)

    # Each rival's cards get that rival's relative slot, shifted down by one so the labels start
    # at 0 (slot 0 is the seat itself, which owns no unseen card).
    for other_seat in range(num_players):
        if other_seat != seat:
            owner = relative_slot(other_seat, seat, num_players) - 1
            for card in state.hands[other_seat]:
                labels[DECK_CHANNEL[card.deck], card.suit, card.rank] = owner

    # Cards dealt to no one are unseen too; they get the label after the last rival.
    aside_owner = num_players - 1
    for card in state.aside:
        labels[DECK_CHANNEL[card.deck], card.suit, card.rank] = aside_owner

    return labels.reshape(CARD_GRID_SIZE)


def oracle_owner_block(state, seat, ranks):
    """
    The oracle input: who holds each unseen card whose rank is in `ranks`, as one-hot rows.
    state: HandState of a real game in progress; its hands and aside are the real deal.
    seat: the seat to act; owners are counted from it, as in owner_labels.
    ranks: iterable of rank indices (0 = 3 … 12 = 2), the arm's rank group R.
    Returns float32 [CARD_GRID_SIZE, ORACLE_OWNERS]. Row c is card cell c of the flattened grid;
    it has a single 1 in its owner's column when that card is unseen and its rank is in R, and
    is all 0 otherwise (own cards, played cards, ranks outside R, cells not in this deck).
    """
    labels = owner_labels(state, seat).reshape(CARD_GRID_SHAPE)
    block = np.zeros(CARD_GRID_SHAPE + (ORACLE_OWNERS,), dtype=np.float32)

    # Only cells of the chosen ranks are copied, so the net learns nothing about other ranks.
    for rank in ranks:
        for channel in range(NUM_DECK_CHANNELS):
            for suit in range(NUM_SUITS):
                owner = labels[channel, suit, rank]
                if owner != NOT_UNSEEN:
                    block[channel, suit, rank, owner] = 1.0

    # Flatten the grid axes in encode_state's order, keeping the owner axis last.
    return block.reshape(CARD_GRID_SIZE, ORACLE_OWNERS)


def oracle_ranks_of(config):
    """The ranks a run revealed: its config.json's oracle_ranks as a tuple, NO_ORACLE if absent."""
    return tuple(config.get("oracle_ranks", NO_ORACLE))


def oracle_dim_of(oracle_ranks):
    """Numbers the oracle block adds to the state for these ranks: ORACLE_DIM, or 0 with none."""
    if len(oracle_ranks) == 0:
        return 0
    else:
        return ORACLE_DIM
