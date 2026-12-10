"""
Owner labels for the owner probe (stage plan `specialist_levers`, stage 2b).

The net's state marks which cards the seat to act cannot see (the unseen block), but not who
holds each one. The probe asks whether the net's hidden layers carry that answer anyway. To grade
it, every unseen card gets its true owner, read from the real deal. These labels only grade the
probe; they never enter the net.

Owners are numbered as the net sees seats: relative to the seat to act, so label 0 is the next
seat after it (relative slot 1), label 1 the seat after that, and so on. The aside, if the config
has one, takes the label after the last rival. Every card the seat can see (its own hand, cards
played) and every grid cell with no card in this game gets NOT_UNSEEN.
"""

import numpy as np

from stacker.encode import CARD_GRID_SHAPE, CARD_GRID_SIZE, DECK_CHANNEL, relative_slot

# Label of a grid cell that is not an unseen card: seen by the seat, or not in this game's deck.
NOT_UNSEEN = -1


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
