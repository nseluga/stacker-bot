"""
The transformer generalist (spec: docs/stage-plans/generalist_explore.md, section 3).

The MLP reads a decision as one long row of numbers. The transformer reads it as a set of tokens:
one short vector per card, per seat, per recent move, and one for the whole table. It gets the
same encoded state as the MLP (encode.py), so both nets can use the same training loop.

The pieces, in build order:

- Card facts: sort_cards works out, for every card in the game, where it is (my hand, played, or
  not seen yet), who had it, and whether it is on the table now.
- Seat and table facts: sort_seats_and_table collects what belongs to one player (cards left,
  passed, finished, owns the table) and what belongs to the whole table (players, decks, bombs,
  who leads, the type of play to beat).
"""

import torch

from stacker.encode import (
    ACTION_CARDS,
    ACTION_GROUP,
    ACTION_KIND,
    ACTION_SPAN,
    BAD_CHANNEL,
    BOMB_BITS,
    CARD_GRID_SHAPE,
    CARD_GRID_SIZE,
    CARDS_LEFT_BITS,
    GOOD_CHANNEL,
    MAX_GROUP_SIZE,
    MAX_PLAYERS,
    MAX_SPAN,
    MIN_PLAYERS,
    NUM_DECK_COUNTS,
    NUM_OPPONENT_SLOTS,
    NUM_PLAYER_COUNTS,
    PATTERN_KINDS,
    STATE_BOMBS,
    STATE_CARDS_LEFT,
    STATE_DECKS,
    STATE_FINISHED,
    STATE_HAND,
    STATE_LEADING,
    STATE_PASSED,
    STATE_PLAYED,
    STATE_PLAYERS,
    STATE_TABLE,
    STATE_TABLE_SEAT,
    STATE_UNSEEN,
)

# Where a card is, as seen by the seat to act. Each value is a row in the card-kind embedding.
CARD_MINE = 0
CARD_UNSEEN = 1
CARD_PLAYED = 2

# Owner of a card I have not seen. It is not a real slot, so using it to look up a slot vector
# raises an error instead of quietly naming the wrong seat.
NO_OWNER = -1

# Cards in one deck: 4 suits × 13 ranks. The card grid is the good deck, then the bad deck.
CARDS_PER_DECK = CARD_GRID_SHAPE[1] * CARD_GRID_SHAPE[2]
GOOD_DECK_CARDS = slice(GOOD_CHANNEL * CARDS_PER_DECK, (GOOD_CHANNEL + 1) * CARDS_PER_DECK)
BAD_DECK_CARDS = slice(BAD_CHANNEL * CARDS_PER_DECK, (BAD_CHANNEL + 1) * CARDS_PER_DECK)

# STATE_DECKS is a one-hot over (1 deck, 2 decks), so its second number is 1 in a 2-deck game.
STATE_HAS_TWO_DECKS = STATE_DECKS.start + 1

# Numbers per seat: cards left (one-hot 18), then passed, finished, and owns the table (1 each).
SEAT_FACTS_DIM = CARDS_LEFT_BITS + 3

# Numbers for the whole table: player count (one-hot 6), deck count (one-hot 2), bombs played so
# far (one-hot 7), I am leading (1), then the play to beat: its kind (one-hot 3), cards per rank
# (one-hot 8) and ranks in a row (one-hot 13).
TABLE_FACTS_DIM = (
    NUM_PLAYER_COUNTS
    + NUM_DECK_COUNTS
    + BOMB_BITS
    + 1
    + len(PATTERN_KINDS)
    + MAX_GROUP_SIZE
    + MAX_SPAN
)


def sort_cards(state):
    """
    Works out where every card is, from the encoded state.
    state float [B, S]: B decisions, S state features (encode_state's layout, S >= STATE_DIM).
    Returns four tensors [B, CARD_GRID_SIZE], one number per card, cards in card_grid order (good
    deck then bad deck, suit by suit, rank 3 to 2 within a suit):
      exists, bool: the card is in this game. The bad deck is False in 1-deck games.
      kind, int64: CARD_MINE, CARD_UNSEEN or CARD_PLAYED.
      owner, int64: the slot of the seat that holds or played it (0 = me), NO_OWNER if unseen.
      on_table, bool: the card is part of the play to beat.
    Where exists is False, the other three mean nothing.
    """
    in_my_hand = state[:, STATE_HAND] == 1.0
    unseen = state[:, STATE_UNSEEN] == 1.0
    # The table block is a whole encoded action; only its card part is needed here.
    on_table = state[:, STATE_TABLE][:, ACTION_CARDS] == 1.0

    # Every game uses the good deck; only 2-deck games also use the bad deck.
    has_two_decks = state[:, STATE_HAS_TWO_DECKS] == 1.0
    exists = torch.zeros_like(in_my_hand)
    exists[:, GOOD_DECK_CARDS] = True
    exists[:, BAD_DECK_CARDS] = has_two_decks.unsqueeze(1)

    # A card I neither hold nor miss must have been played, so "played" is the starting value.
    # This also finds my own played cards, which the state does not list.
    kind = torch.full_like(in_my_hand, CARD_PLAYED, dtype=torch.int64)
    kind = kind.masked_fill(in_my_hand, CARD_MINE)
    kind = kind.masked_fill(unseen, CARD_UNSEEN)

    # Row k of the played block is opponent slot k + 1. At most one opponent played each card, so
    # multiplying each row by its slot number and adding the rows gives that opponent's slot. The
    # sum is 0, which is my slot, for cards no opponent played: those in my hand or played by me.
    opponents_played = state[:, STATE_PLAYED].reshape(-1, NUM_OPPONENT_SLOTS, CARD_GRID_SIZE)
    opponent_slots = torch.arange(1, MAX_PLAYERS, device=state.device).reshape(1, -1, 1)
    owner = (opponents_played.long() * opponent_slots).sum(dim=1)
    owner = owner.masked_fill(unseen, NO_OWNER)
    return exists, kind, owner, on_table


def sort_seats_and_table(state):
    """
    Collects the facts that belong to one player, and those that belong to the whole table.
    state float [B, S]: B decisions, S state features (encode_state's layout, S >= STATE_DIM).
    Returns three tensors. Seats are in slot order: slot 0 = me, then in turn order after me.
      seat_facts float [B, MAX_PLAYERS, SEAT_FACTS_DIM]: one row per slot, laid out as listed at
        SEAT_FACTS_DIM. Rows of empty slots are all 0.
      is_real_seat, bool [B, MAX_PLAYERS]: the slot has a player. A player who is already out
        still counts, because the cards they played still point to that slot.
      table_facts float [B, TABLE_FACTS_DIM]: laid out as listed at TABLE_FACTS_DIM. The play to
        beat is all 0 when I am leading. Its cards are not here: sort_cards marks them.
    """
    # The state keeps each fact as its own block over the 8 slots. Turning every block into one
    # column per number and joining the columns gives one row per slot.
    cards_left = state[:, STATE_CARDS_LEFT].reshape(-1, MAX_PLAYERS, CARDS_LEFT_BITS)
    passed = state[:, STATE_PASSED].unsqueeze(2)
    finished = state[:, STATE_FINISHED].unsqueeze(2)
    owns_table = state[:, STATE_TABLE_SEAT].unsqueeze(2)
    seat_facts = torch.cat([cards_left, passed, finished, owns_table], dim=2)

    # The player count is a one-hot that starts at 3 players. Slots fill from 0 up, so the real
    # ones are those below the count.
    num_players = state[:, STATE_PLAYERS].argmax(dim=1, keepdim=True) + MIN_PLAYERS
    slot_numbers = torch.arange(MAX_PLAYERS, device=state.device)
    is_real_seat = slot_numbers < num_players

    # The table block is a whole encoded action. Only its kind, group and span are needed here.
    table_play = state[:, STATE_TABLE]
    table_facts = torch.cat(
        [
            state[:, STATE_PLAYERS],
            state[:, STATE_DECKS],
            state[:, STATE_BOMBS],
            state[:, STATE_LEADING].unsqueeze(1),
            table_play[:, ACTION_KIND],
            table_play[:, ACTION_GROUP],
            table_play[:, ACTION_SPAN],
        ],
        dim=1,
    )
    return seat_facts, is_real_seat, table_facts
