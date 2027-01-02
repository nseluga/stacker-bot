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
Scores: a decision's Q does not depend on padding or on the rest of the batch, and the Q head reads
the summary token.
Training: the loss starts where it should, every weight gets a gradient, the same seed gives the
same losses, and the net can memorize a batch of all six configs.
"""

import math
import random

import pytest
import torch
from torch import nn

from stacker.cards import CONFIGS, GOOD_DECK, build_deck
from stacker.encode import encode_history, encode_state
from stacker.game import PASS, new_hand, play_out
from stacker.net import collate_decisions, q_loss
from stacker.patterns import BOMB, RUN, SET
from stacker.transformer_net import (
    CARD_MINE,
    CARD_PLAYED,
    CARD_UNSEEN,
    NO_OWNER,
    MoveCrossAttention,
    TokenBuilder,
    TransformerBlock,
    TransformerNet,
    sort_cards,
    sort_seats_and_table,
)
from test_net import real_decisions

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
# The mixed batch: which decisions of each config's hand it takes. The first has no history yet;
# by the other, every seat has had a turn.
MIXED_DECISIONS = (0, 12)
# Made-up returns for its 12 decisions, dealt out in turn.
MIXED_RETURNS = (2.0, 0.0, 1.0)
# Largest allowed gap between a decision's Q alone and in a batch. Another batch shape adds floats
# in another order, so the two differ by rounding.
BATCH_TOLERANCE = 1e-6
# Largest allowed relative gap between the gradient with 16-bit blocks and the full-precision one. On
# a real batch it is about 0.01; training on half the batch instead moves the gradient by 0.04 to 0.12.
HALF_PRECISION_TOLERANCE = 0.03
# An untrained net's Q is near 0, so its loss is near mean(return^2); this is how near.
STARTING_LOSS_TOLERANCE = 0.1
# A small net for the tests that train, to keep them fast.
SMALL_NET = {
    "width": 32,
    "num_layers": 2,
    "num_heads": 4,
    "feed_forward_width": 64,
    "q_head_width": 128,
}
TRAINING_RATE = 1e-3
REPEAT_STEPS = 5
MEMORIZE_STEPS = 300
# How near each decision's Q must come to its own return after memorizing.
MEMORIZED_TOLERANCE = 0.05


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

    # catches: the short form updating another token than the summary, or not letting it read the
    # others. The summary is the last token of every decision.
    summary = block(tokens, is_real, summary_only=True)
    assert summary.shape == (len(observations), 1, BLOCK_WIDTH)
    assert torch.allclose(summary, expected[:, -1:], atol=1e-5)


def test_move_attention_matches_pytorchs_own_attention():
    """
    catches: queries taken from the tokens or keys from the moves, wrong scaling, a flipped or
    missing mask, mixed-up heads, keys and values swapped, a skipped norm.
    """
    observations = []
    for num_players in sorted(CONFIGS):
        observations.append(real_observations(num_players)[-1])
    _, batch, _, _ = mixed_batch()
    actions = batch[3][::2]

    torch.manual_seed(DEV_SEED)
    tokens, is_real = TokenBuilder(BLOCK_WIDTH)(*encoded_batch(observations))
    part = MoveCrossAttention(BLOCK_WIDTH, BLOCK_HEADS)
    pytorch_part = nn.MultiheadAttention(BLOCK_WIDTH, BLOCK_HEADS, batch_first=True)
    # PyTorch keeps Q, K and V stacked in one matrix, in that order.
    stacked_weights = torch.cat([part.query.weight, part.key_value.weight])
    stacked_biases = torch.cat([part.query.bias, part.key_value.bias])
    with torch.no_grad():
        pytorch_part.in_proj_weight.copy_(stacked_weights)
        pytorch_part.in_proj_bias.copy_(stacked_biases)
    pytorch_part.out_proj.load_state_dict(part.attention_output.state_dict())

    found = part(actions, tokens, is_real)
    moves = part.move_norm(part.move_projection(actions))
    # PyTorch's mask is the other way round: True means skip this token.
    expected, _ = pytorch_part(moves, tokens, tokens, key_padding_mask=~is_real)
    assert found.shape == (len(observations), actions.shape[1], BLOCK_WIDTH)
    assert torch.allclose(found, expected, atol=1e-5)


@pytest.mark.parametrize(
    "settings, expected_weights",
    [
        ({"num_layers": 2}, 1_608_705),
        ({"num_layers": 4}, 2_005_249),
        ({"num_layers": 8}, 2_798_337),
        # 148,480 more: 16,640 to project a move, 256 in its norm, 66,048 in the attention, and
        # 65,536 for the 128 more numbers the Q head reads.
        ({"move_attention": True}, 2_153_729),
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


@pytest.mark.parametrize("move_attention", [False, True])
def test_starting_weights_have_the_planned_size(move_attention):
    """
    catches: a transformer weight left at PyTorch's start (the summary and on-table vectors are
    not in a layer, so they are easy to miss), a LayerNorm redrawn, the Q head redrawn.
    """
    torch.manual_seed(DEV_SEED)
    net = TransformerNet(move_attention=move_attention)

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


def mixed_batch():
    """
    Builds one batch with two decisions from each of the six configs.
    Returns (decisions, batch, taken_index, returns): decisions is the list of 12 encoded
    decisions; batch is collate_decisions' 5 tensors, the net's inputs; taken_index int64 [12] is
    each decision's last legal move, so it differs between rows; returns float32 [12].
    """
    decisions = []
    returns = []
    for num_players in sorted(CONFIGS):
        hand_decisions = real_decisions(num_players)
        for decision_index in MIXED_DECISIONS:
            decisions.append(hand_decisions[decision_index])
            returns.append(MIXED_RETURNS[len(returns) % len(MIXED_RETURNS)])
    batch = collate_decisions(decisions)
    action_mask = batch[4]
    taken_index = action_mask.sum(dim=1) - 1
    return decisions, batch, taken_index, torch.tensor(returns)


def seeded_net(**settings):
    """Returns a TransformerNet whose starting weights are the same on every run."""
    torch.manual_seed(DEV_SEED)
    return TransformerNet(**settings)


def train_small_net(steps, move_attention=False):
    """
    Trains a small seeded net on the mixed batch.
    Returns (net, losses): losses holds one float per step, measured before that step's update.
    """
    _, batch, taken_index, returns = mixed_batch()
    net = seeded_net(**SMALL_NET, move_attention=move_attention)
    optimizer = torch.optim.Adam(net.parameters(), lr=TRAINING_RATE)
    losses = []
    for _ in range(steps):
        loss = q_loss(net(*batch), taken_index, returns)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return net, losses


@pytest.mark.parametrize("move_attention", [False, True])
def test_q_is_the_same_alone_and_beside_a_longer_decision(move_attention):
    """
    catches: empty tokens read by real ones, or the summary read from the wrong place when a
    decision has empty tokens.
    """
    # Alone, the 4p1d decision has 73 tokens. Beside the 8p2d one it is padded to 129.
    short_decision = real_decisions(4)[-1]
    long_decision = real_decisions(8)[-1]
    net = seeded_net(move_attention=move_attention)

    with torch.no_grad():
        q_alone = net(*collate_decisions([short_decision]))[0]
        q_beside = net(*collate_decisions([short_decision, long_decision]))[0]
    num_actions = len(q_alone)
    assert torch.allclose(q_alone, q_beside[:num_actions], rtol=0, atol=BATCH_TOLERANCE)


@pytest.mark.parametrize("move_attention", [False, True])
def test_padding_cannot_change_q(move_attention):
    """catches: a missing action mask or history mask, or an input that is never read."""
    _, batch, _, _ = mixed_batch()
    state, history, history_mask, actions, action_mask = batch
    # There must be padding to fill with junk.
    assert not action_mask.all()
    assert not history_mask.all()
    net = seeded_net(move_attention=move_attention)

    with torch.no_grad():
        q_before = net(*batch)
        assert torch.all(q_before[~action_mask] == 0)

        # Junk in the padded rows changes nothing, not even by rounding.
        junk_actions = actions.clone()
        junk_actions[~action_mask] = 1.0
        junk_history = history.clone()
        junk_history[~history_mask] = 1.0
        q_junk = net(state, junk_history, history_mask, junk_actions, action_mask)
        assert torch.equal(q_before, q_junk)

        # The same change in the real rows does change Q, so the net reads both inputs.
        changed_actions = actions.clone()
        changed_actions[action_mask] += 1.0
        q_changed = net(state, history, history_mask, changed_actions, action_mask)
        assert not torch.equal(q_before, q_changed)

        changed_history = history.clone()
        changed_history[history_mask] += 1.0
        q_changed = net(state, changed_history, history_mask, actions, action_mask)
        assert not torch.equal(q_before, q_changed)


def test_q_head_reads_the_summary_token_and_the_move():
    """
    catches: reading a token other than the summary, a skipped final LayerNorm, summary and move
    joined in the wrong order. With 0 layers nothing has been added to the summary token yet, so
    the Q head's input can be written by hand.
    """
    decisions, batch, _, _ = mixed_batch()
    net = seeded_net(num_layers=0)

    with torch.no_grad():
        q_values = net(*batch)
        summary = net.final_norm(net.token_builder.summary_vector)
        for row, decision in enumerate(decisions):
            action_matrix = torch.from_numpy(decision[3])
            for column, move in enumerate(action_matrix):
                expected = net.q_head(torch.cat([summary, move])).item()
                found = q_values[row, column].item()
                assert found == pytest.approx(expected, abs=BATCH_TOLERANCE)


def test_each_move_is_scored_by_itself_with_move_attention():
    """catches: a move whose score depends on the other legal moves, which training never stores."""
    state, history, history_mask, action_matrix = real_decisions(4)[0]
    assert len(action_matrix) > 1
    net = seeded_net(move_attention=True)
    with torch.no_grad():
        q_together = net(*collate_decisions([(state, history, history_mask, action_matrix)]))[0]
        for row in range(len(action_matrix)):
            one_move = action_matrix[row : row + 1]
            q_alone = net(*collate_decisions([(state, history, history_mask, one_move)]))[0]
            assert q_alone[0].item() == pytest.approx(q_together[row].item(), abs=BATCH_TOLERANCE)


def test_q_head_reads_summary_then_what_the_move_read_then_the_move():
    """
    catches: the three parts joined in another order; the move reading tokens that the last block
    left out or that were not normalized.
    """
    decisions, batch, _, _ = mixed_batch()
    net = seeded_net(move_attention=True)
    with torch.no_grad():
        q_values = net(*batch)
        for row, decision in enumerate(decisions):
            one_batch = collate_decisions([decision])
            tokens, is_real = net.token_builder(*one_batch[:3])
            for block in net.blocks:
                tokens = block(tokens, is_real)
            tokens = net.final_norm(tokens)
            actions = one_batch[3]
            read_by_move = net.move_attention(actions, tokens, is_real)
            for column in range(actions.shape[1]):
                joined = torch.cat([tokens[0, -1], read_by_move[0, column], actions[0, column]])
                expected = net.q_head(joined).item()
                assert q_values[row, column].item() == pytest.approx(expected, abs=BATCH_TOLERANCE)


def test_starting_loss_is_near_the_mean_squared_return():
    """catches: a wrong starting scale, which would make the first Q values far from 0."""
    _, batch, taken_index, returns = mixed_batch()
    net = seeded_net()
    with torch.no_grad():
        loss = q_loss(net(*batch), taken_index, returns).item()
    assert loss == pytest.approx((returns**2).mean().item(), abs=STARTING_LOSS_TOLERANCE)


@pytest.mark.parametrize("move_attention", [False, True])
def test_every_weight_gets_a_gradient(move_attention):
    """catches: a block that is built but skipped, a token part that never reaches Q."""
    _, batch, taken_index, returns = mixed_batch()
    net = seeded_net(move_attention=move_attention)
    q_loss(net(*batch), taken_index, returns).backward()
    for name, weight in net.named_parameters():
        assert weight.grad is not None, name
        assert weight.grad.abs().sum() > 0, name


@pytest.mark.parametrize("move_attention", [False, True])
def test_half_precision_blocks_round_only_the_blocks(move_attention):
    # catches: a switch that does nothing; 16-bit numbers reaching the Q head, where they would
    # round scores to steps of about 0.01; a wrong format that changes the update, not just rounds it.
    _, batch, taken_index, returns = mixed_batch()
    torch.manual_seed(DEV_SEED)
    net = TransformerNet(move_attention=move_attention)
    q_loss(net(*batch), taken_index, returns).backward()
    full_gradients = []
    for weights in net.parameters():
        full_gradients.append(weights.grad.flatten())
    full_gradient = torch.cat(full_gradients)
    net.zero_grad()

    formats = {}

    def note_block_format(module, inputs, output):
        formats["block product"] = output.dtype

    def note_q_head_format(module, inputs, output):
        formats["Q head input"] = inputs[0].dtype
        formats["Q head output"] = output.dtype

    net.blocks[0].query_key_value.register_forward_hook(note_block_format)
    net.q_head.register_forward_hook(note_q_head_format)
    net.half_precision_blocks = True
    q_loss(net(*batch), taken_index, returns).backward()

    assert formats == {
        "block product": torch.bfloat16,
        "Q head input": torch.float32,
        "Q head output": torch.float32,
    }
    rounded_gradients = []
    for weights in net.parameters():
        rounded_gradients.append(weights.grad.flatten())
    gap = (torch.cat(rounded_gradients) - full_gradient).norm() / full_gradient.norm()
    assert gap < HALF_PRECISION_TOLERANCE


def test_same_seed_and_same_input_give_the_same_numbers():
    """catches: hidden randomness, such as dropout left on."""
    _, first_losses = train_small_net(REPEAT_STEPS)
    _, second_losses = train_small_net(REPEAT_STEPS)
    assert first_losses == second_losses

    # The net has no dropout, so scoring in training mode gives the same numbers too.
    _, batch, _, _ = mixed_batch()
    net = seeded_net()
    with torch.no_grad():
        q_training_mode = net(*batch)
        net.eval()
        assert torch.equal(net(*batch), q_training_mode)
        assert torch.equal(net(*batch), q_training_mode)


@pytest.mark.parametrize("move_attention", [False, True])
def test_net_can_memorize_a_batch_of_all_six_configs(move_attention):
    """
    catches: a net that cannot learn, or that cannot tell decisions apart, such as rows mixed up
    between the summary and the moves.
    """
    net, _ = train_small_net(MEMORIZE_STEPS, move_attention)
    decisions, _, taken_index, returns = mixed_batch()

    # Each decision is scored alone, so its answer cannot come from another row of the batch.
    with torch.no_grad():
        for row, decision in enumerate(decisions):
            q_alone = net(*collate_decisions([decision]))[0]
            found = q_alone[taken_index[row]].item()
            assert found == pytest.approx(returns[row].item(), abs=MEMORIZED_TOLERANCE)
