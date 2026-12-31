"""
Tests for the transformer generalist (stage plan generalist_explore, section 3).

Every test runs on decisions from real dealt hands in all six configs, because table size, deck
count and hand length change which parts of the state are used.

Card facts: sort_cards' answer, turned back into cards, equals what the game itself says.
Seat and table facts: sort_seats_and_table's numbers equal the game's own records, seat by seat.
Tokens: every token TokenBuilder makes equals its parts added by hand, and the mask keeps exactly
the tokens each decision should have.
One layer: TransformerBlock gives the same output as PyTorch's own pre-LN layer with equal weights.
The whole net: TransformerNet has the spec's weight count, and its weights start at the planned
size.
"""

import math
import random

import pytest
import torch
from torch import nn

from stacker.cards import CONFIGS, GOOD_DECK, build_deck
from stacker.encode import encode_history, encode_state
from stacker.game import PASS, new_hand, play_out
from stacker.patterns import BOMB, RUN, SET
from stacker.transformer_net import (
    CARD_MINE,
    CARD_PLAYED,
    CARD_UNSEEN,
    NO_OWNER,
    TokenBuilder,
    TransformerBlock,
    TransformerNet,
    sort_cards,
    sort_seats_and_table,
)

# Dev seed for dealing hands and creating nets (rule 2: seeds >= 10 outside confirm runs).
DEV_SEED = 10
# Card grid sizes, written out here so a wrong layout in the code cannot also be in the test.
CARDS_PER_DECK = 52
CARDS_PER_SUIT = 13

# Hands dealt per config for the seat and table test. Random play makes few bombs: with this seed
# the first one in 8p2d comes in hand 29.
SEAT_TEST_HANDS = 30
# Where each fact starts in a seat row (21 numbers) and in the table row (40 numbers), written
# out from the spec for the same reason as the card grid sizes.
SEAT_SLOTS = 8
SEAT_ROW_SIZE = 21
SEAT_PASSED_COLUMN = 18
SEAT_FINISHED_COLUMN = 19
SEAT_OWNS_TABLE_COLUMN = 20
TABLE_ROW_SIZE = 40
TABLE_DECKS_START = 6
TABLE_BOMBS_START = 8
TABLE_LEADING_COLUMN = 15
TABLE_KIND_START = 16
TABLE_GROUP_START = 19
TABLE_SPAN_START = 27
FEWEST_PLAYERS = 3
MOST_BOMBS_COUNTED = 6
# Where each fact starts in a history row (113 numbers).
MOVE_CARDS_START = 8
MOVE_PASS_COLUMN = 112
MOVE_ROW_SIZE = 113
MOVES_KEPT = 15
# A small token width keeps the token tests fast; the sums are the same at any width.
TEST_WIDTH = 16
# Sizes for the layer test. Heads (4) and numbers per head (8) differ, so swapping them shows.
BLOCK_WIDTH = 32
BLOCK_HEADS = 4
BLOCK_FEED_FORWARD = 64
# The spec's default number of heads, and the spread of its starting weights.
SPEC_HEADS = 4
SPEC_WEIGHT_STD = 0.02


def real_observations(num_players, num_hands=1):
    """
    Plays num_hands dev hands with random legal actions.
    Returns the Observation of every decision, in play order.
    """
    observations = []

    def recording_agent(observation, actions, rng):
        observations.append(observation)
        return rng.choice(actions)

    rng = random.Random(DEV_SEED)
    for _ in range(num_hands):
        state = new_hand(num_players, rng)
        play_out(state, [recording_agent] * num_players, rng)
    return observations


def card_facts_from_game(observation):
    """
    Works out every card's facts from the game's own records, without encode.py.
    Returns a dict: Card -> (kind, owner slot, on the table now), one entry per card in the game.
    """
    num_players = len(observation.cards_left)

    # Start with every card unseen, then overwrite the ones I hold and the ones I saw played.
    facts = {}
    for card in build_deck(observation.num_decks):
        facts[card] = (CARD_UNSEEN, NO_OWNER, False)
    for card in observation.hand:
        facts[card] = (CARD_MINE, 0, False)
    for seat, action in observation.history:
        if action != PASS:
            for card in action.cards:
                slot = (seat - observation.seat) % num_players
                facts[card] = (CARD_PLAYED, slot, False)

    # The cards on the table were played too, so only their last fact changes.
    if observation.table is not None:
        for card in observation.table.cards:
            kind, slot, _ = facts[card]
            facts[card] = (kind, slot, True)
    return facts


def card_position(card):
    """Returns the card's column in the encoded card grid: good deck first, then suit, then rank."""
    position = card.suit * CARDS_PER_SUIT + card.rank
    if card.deck == GOOD_DECK:
        return position
    else:
        return CARDS_PER_DECK + position


@pytest.mark.parametrize("num_players", sorted(CONFIGS))
def test_sort_cards_matches_the_real_game(num_players):
    """
    catches: a wrong slice of the state, swapped decks, an owner off by one slot, my own played
    cards missing or given to someone else, bad-deck cards marked real in a 1-deck game.
    """
    observations = real_observations(num_players)
    states = []
    for observation in observations:
        states.append(torch.from_numpy(encode_state(observation)))
    exists, kind, owner, on_table = sort_cards(torch.stack(states))

    for row, observation in enumerate(observations):
        expected_facts = card_facts_from_game(observation)
        # Same number of real cards, so together with the loop below no extra card is marked real.
        assert exists[row].sum() == len(expected_facts)
        for card, expected in expected_facts.items():
            column = card_position(card)
            assert exists[row, column]
            found = (
                kind[row, column].item(),
                owner[row, column].item(),
                on_table[row, column].item(),
            )
            assert found == expected, f"decision {row}, card {card}"


def seat_facts_from_game(observation):
    """
    Writes the seat rows by hand from the game's own records.
    Returns (rows float [8, 21], real bool [8]); row k is the player k turns after me.
    """
    num_players = len(observation.cards_left)
    rows = torch.zeros(SEAT_SLOTS, SEAT_ROW_SIZE)
    real = torch.zeros(SEAT_SLOTS, dtype=torch.bool)
    for slot in range(num_players):
        seat = (observation.seat + slot) % num_players
        real[slot] = True
        rows[slot, observation.cards_left[seat]] = 1.0
        rows[slot, SEAT_PASSED_COLUMN] = float(observation.passed[seat])
        rows[slot, SEAT_FINISHED_COLUMN] = float(seat in observation.finish_order)
        rows[slot, SEAT_OWNS_TABLE_COLUMN] = float(seat == observation.table_seat)
    return rows, real


def table_facts_from_game(observation):
    """Writes the table row, float [40], by hand from the game's own records."""
    row = torch.zeros(TABLE_ROW_SIZE)
    row[len(observation.cards_left) - FEWEST_PLAYERS] = 1.0
    row[TABLE_DECKS_START + observation.num_decks - 1] = 1.0
    row[TABLE_BOMBS_START + min(bombs_played(observation), MOST_BOMBS_COUNTED)] = 1.0

    # With nothing on the table I lead, and there is no play to describe.
    if observation.table is None:
        row[TABLE_LEADING_COLUMN] = 1.0
    else:
        pattern = observation.table.pattern
        row[TABLE_KIND_START + (SET, RUN, BOMB).index(pattern.kind)] = 1.0
        row[TABLE_GROUP_START + pattern.group_size - 1] = 1.0
        row[TABLE_SPAN_START + pattern.num_ranks - 1] = 1.0
    return row


def bombs_played(observation):
    """Returns how many bombs have been played so far this hand."""
    count = 0
    for _, action in observation.history:
        if action != PASS and action.pattern.kind == BOMB:
            count += 1
    return count


@pytest.mark.parametrize("num_players", sorted(CONFIGS))
def test_sort_seats_and_table_matches_the_real_game(num_players):
    """
    catches: a wrong slice of the state, facts joined in the wrong order, seats in the wrong
    order, an empty seat marked real, a finished player marked empty.
    """
    observations = real_observations(num_players, SEAT_TEST_HANDS)
    states = []
    for observation in observations:
        states.append(torch.from_numpy(encode_state(observation)))
    seat_facts, is_real_seat, table_facts = sort_seats_and_table(torch.stack(states))

    # Which facts came up in these hands. One that never came up would be all 0 and untested.
    seen = set()
    for row, observation in enumerate(observations):
        expected_seats, expected_real = seat_facts_from_game(observation)
        assert torch.equal(seat_facts[row], expected_seats), f"decision {row}"
        assert torch.equal(is_real_seat[row], expected_real), f"decision {row}"
        assert torch.equal(table_facts[row], table_facts_from_game(observation)), f"decision {row}"

        if any(observation.passed):
            seen.add("pass")
        if len(observation.finish_order) > 0:
            seen.add("finished player")
        if bombs_played(observation) > 0:
            seen.add("bomb")
        if observation.table is None:
            seen.add("lead")
    assert seen == {"pass", "finished player", "bomb", "lead"}


def encoded_batch(observations):
    """
    Encodes the observations as one batch.
    Returns (state [B, S], history [B, 15, 113], history_mask bool [B, 15]).
    """
    states = []
    histories = []
    masks = []
    for observation in observations:
        history, history_mask = encode_history(observation)
        states.append(torch.from_numpy(encode_state(observation)))
        histories.append(torch.from_numpy(history))
        masks.append(torch.from_numpy(history_mask))
    return torch.stack(states), torch.stack(histories), torch.stack(masks)


def seeded_token_builder():
    """Returns a TokenBuilder whose random starting vectors are the same on every run."""
    torch.manual_seed(DEV_SEED)
    return TokenBuilder(TEST_WIDTH)


def move_facts_from_game(observation, seat, action):
    """Writes one history row by hand. Returns (mover's slot, row float [113])."""
    slot = (seat - observation.seat) % len(observation.cards_left)
    row = torch.zeros(MOVE_ROW_SIZE)
    row[slot] = 1.0
    if action == PASS:
        row[MOVE_PASS_COLUMN] = 1.0
    else:
        for card in action.cards:
            row[MOVE_CARDS_START + card_position(card)] = 1.0
    return slot, row


def tokens_from_game(builder, observation):
    """
    Adds up every token by hand: the builder's own vectors, chosen from the game's records.
    Returns [tokens, width]: cards by grid position, seats, table, moves oldest first, summary.
    """
    tokens = []
    facts = card_facts_from_game(observation)
    for card in sorted(facts, key=card_position):
        kind, slot, on_table = facts[card]
        token = builder.rank_vectors.weight[card.rank] + builder.suit_vectors.weight[card.suit]
        # The good deck is copy 0 and the bad deck is copy 1.
        token = token + builder.copy_vectors.weight[int(card.deck != GOOD_DECK)]
        token = token + builder.kind_vectors.weight[kind]
        if kind != CARD_UNSEEN:
            token = token + builder.slot_vectors.weight[slot]
        if on_table:
            token = token + builder.on_table_vector
        tokens.append(token)

    seat_rows, _ = seat_facts_from_game(observation)
    for slot in range(len(observation.cards_left)):
        tokens.append(builder.slot_vectors.weight[slot] + builder.seat_layer(seat_rows[slot]))

    tokens.append(builder.table_layer(table_facts_from_game(observation)))

    recent_moves = observation.history[-MOVES_KEPT:]
    for index, (seat, action) in enumerate(recent_moves):
        slot, row = move_facts_from_game(observation, seat, action)
        moves_ago = len(recent_moves) - 1 - index
        token = builder.move_layer(row) + builder.slot_vectors.weight[slot]
        tokens.append(token + builder.age_vectors.weight[moves_ago])

    tokens.append(builder.summary_vector)
    return torch.stack(tokens)


@pytest.mark.parametrize("num_players", sorted(CONFIGS))
def test_every_token_is_the_sum_of_its_parts(num_players):
    """
    catches: a missing or extra part, an unseen card given an owner, reversed move ages, the
    wrong mover, vectors matched to the wrong card.
    """
    observations = real_observations(num_players)
    builder = seeded_token_builder()
    with torch.no_grad():
        tokens, is_real = builder(*encoded_batch(observations))
        for row, observation in enumerate(observations):
            found = tokens[row][is_real[row]]
            expected = tokens_from_game(builder, observation)
            assert found.shape == expected.shape, f"decision {row}"
            # The two sides add in a different order, so they agree only up to float rounding.
            assert torch.allclose(found, expected, atol=1e-5), f"decision {row}"


def test_mask_and_cut_keep_exactly_the_tokens_in_use():
    """catches: a wrong mask, a cut that removes a real token, empty positions left in."""
    # The last decision of a hand in each config: every one has at least 15 moves behind it.
    observations = []
    for num_players in sorted(CONFIGS):
        observations.append(real_observations(num_players)[-1])
    builder = seeded_token_builder()

    # cards + seats + table + moves + summary, for 3p1d up to 8p2d.
    expected_counts = [
        52 + 3 + 1 + 15 + 1,
        52 + 4 + 1 + 15 + 1,
        52 + 5 + 1 + 15 + 1,
        104 + 6 + 1 + 15 + 1,
        104 + 7 + 1 + 15 + 1,
        104 + 8 + 1 + 15 + 1,
    ]
    tokens, is_real = builder(*encoded_batch(observations))
    assert is_real.sum(dim=1).tolist() == expected_counts
    # 8p2d uses every position, so the mixed batch is as long as its longest decision.
    assert tokens.shape == (len(CONFIGS), max(expected_counts), TEST_WIDTH)

    # Alone, each decision is cut down to its own tokens and nothing is left to skip.
    for observation, expected_count in zip(observations, expected_counts):
        tokens, is_real = builder(*encoded_batch([observation]))
        assert tokens.shape == (1, expected_count, TEST_WIDTH)
        assert is_real.all()

    # The first decision of a hand has no moves behind it.
    tokens, _ = builder(*encoded_batch(real_observations(4)[:1]))
    assert tokens.shape == (1, 52 + 4 + 1 + 0 + 1, TEST_WIDTH)


def pytorch_layer_like(block):
    """
    Builds PyTorch's own pre-LN transformer layer and copies the block's weights into it.
    block: TransformerBlock with the BLOCK_ sizes.
    """
    layer = nn.TransformerEncoderLayer(
        d_model=BLOCK_WIDTH,
        nhead=BLOCK_HEADS,
        dim_feedforward=BLOCK_FEED_FORWARD,
        dropout=0.0,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    # PyTorch keeps Q, K and V stacked in one matrix too, in that order.
    with torch.no_grad():
        layer.self_attn.in_proj_weight.copy_(block.query_key_value.weight)
        layer.self_attn.in_proj_bias.copy_(block.query_key_value.bias)
    layer.self_attn.out_proj.load_state_dict(block.attention_output.state_dict())
    layer.norm1.load_state_dict(block.attention_norm.state_dict())
    layer.norm2.load_state_dict(block.feed_forward_norm.state_dict())
    layer.linear1.load_state_dict(block.feed_forward[0].state_dict())
    layer.linear2.load_state_dict(block.feed_forward[2].state_dict())
    return layer


def test_block_matches_pytorchs_own_layer():
    """
    catches: LayerNorm in the wrong place, a missing add, wrong attention scaling, a flipped or
    missing mask, mixed-up heads, Q K V in the wrong order, the wrong activation.
    """
    # The last decision of a hand in each config. 3p1d has 72 tokens and 8p2d has 129, so all but
    # the longest have empty tokens that attention must skip.
    observations = []
    for num_players in sorted(CONFIGS):
        observations.append(real_observations(num_players)[-1])

    torch.manual_seed(DEV_SEED)
    tokens, is_real = TokenBuilder(BLOCK_WIDTH)(*encoded_batch(observations))
    block = TransformerBlock(BLOCK_WIDTH, BLOCK_HEADS, BLOCK_FEED_FORWARD)
    layer = pytorch_layer_like(block)

    found = block(tokens, is_real)
    # PyTorch's mask is the other way round: True means skip this token.
    expected = layer(tokens, src_key_padding_mask=~is_real)

    # Output at empty tokens is meaningless, so only the real ones are compared.
    assert found.shape == tokens.shape
    assert torch.allclose(found[is_real], expected[is_real], atol=1e-5)


@pytest.mark.parametrize(
    "settings, expected_weights",
    [
        ({"num_layers": 2}, 1_608_705),
        ({"num_layers": 4}, 2_005_249),
        ({"num_layers": 8}, 2_798_337),
        ({"width": 256, "num_heads": 8, "feed_forward_width": 1024}, 4_465_665),
        # Every setting away from its default, so one that is ignored gives another count.
        (
            {
                "width": 256,
                "num_layers": 2,
                "num_heads": 8,
                "feed_forward_width": 768,
                "q_head_width": 1024,
                "window": 20,
            },
            5_970_689,
        ),
    ],
)
def test_net_has_the_weight_count_of_the_spec(settings, expected_weights):
    """
    catches: an extra, missing or wrongly sized layer, one block reused for every layer, a
    setting that is ignored. The counts were worked out by hand from the spec's formulas.
    """
    net = TransformerNet(**settings)
    num_weights = 0
    for weight in net.parameters():
        num_weights += weight.numel()
    assert num_weights == expected_weights

    # The number of heads does not change the weight count, so it is checked by itself.
    for block in net.blocks:
        assert block.num_heads == settings.get("num_heads", SPEC_HEADS)


def test_starting_weights_have_the_planned_size():
    """
    catches: a transformer weight left at PyTorch's start (the summary and on-table vectors are
    not in a layer, so they are easy to miss), a LayerNorm redrawn, the Q head redrawn.
    """
    torch.manual_seed(DEV_SEED)
    net = TransformerNet()

    for name, weight in net.named_parameters():
        if name.startswith("q_head"):
            continue
        if name.endswith("bias"):
            assert torch.all(weight == 0), name
        elif "norm" in name:
            assert torch.all(weight == 1), name
        else:
            # The smallest of these has 128 numbers, so its measured spread is off by about 6%.
            assert weight.std().item() == pytest.approx(SPEC_WEIGHT_STD, rel=0.2), name

    # PyTorch draws a linear layer evenly from ±1/√inputs, which has spread 1/√(3 · inputs). For
    # 512 inputs that is 0.0255, close to 0.02, so the allowed error is smaller here.
    for layer in net.q_head:
        if isinstance(layer, nn.Linear):
            pytorch_std = 1 / math.sqrt(3 * layer.in_features)
            assert layer.weight.std().item() == pytest.approx(pytorch_std, rel=0.1)
            assert torch.all(layer.bias != 0)
