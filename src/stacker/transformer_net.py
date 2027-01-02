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
- Tokens: TokenBuilder turns all of that, plus the recent moves, into one vector per card, seat,
  move and table, with a mask saying which ones are real.
- One layer: TransformerBlock lets every token attend to the real tokens, then runs a small MLP on
  each token by itself.
- Move attention, an arm's extra part: MoveCrossAttention lets each legal move read all tokens.
- The whole net: TransformerNet stacks the layers and ends in a Q head, an MLP that reads the
  summary token and one move, and gives that move's score.
"""

import torch
from torch import nn
from torch.nn import functional

from stacker.encode import (
    ACTION_CARDS,
    ACTION_DIM,
    ACTION_GROUP,
    ACTION_KIND,
    ACTION_SPAN,
    BAD_CHANNEL,
    BOMB_BITS,
    CARD_GRID_SHAPE,
    CARD_GRID_SIZE,
    CARDS_LEFT_BITS,
    GOOD_CHANNEL,
    HISTORY_WINDOW,
    MAX_GROUP_SIZE,
    MAX_PLAYERS,
    MAX_SPAN,
    MIN_PLAYERS,
    MOVE_DIM,
    MOVE_SEAT,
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
from stacker.net import HEAD_MSE

# Where a card is, as seen by the seat to act. Each value is a row in the card-kind embedding.
CARD_MINE = 0
CARD_UNSEEN = 1
CARD_PLAYED = 2
NUM_CARD_KINDS = 3

# Owner of a card I have not seen. It is not a real slot, so using it to look up a slot vector
# raises an error instead of quietly naming the wrong seat.
NO_OWNER = -1

# Cards in one deck: 4 suits × 13 ranks. The card grid is the good deck, then the bad deck.
NUM_DECK_COPIES, NUM_SUITS, NUM_RANKS = CARD_GRID_SHAPE
CARDS_PER_DECK = NUM_SUITS * NUM_RANKS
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

# Starting sizes of the net (decision log 2026-12-30). The search varies them.
DEFAULT_WIDTH = 128
DEFAULT_NUM_LAYERS = 4
DEFAULT_NUM_HEADS = 4
DEFAULT_FEED_FORWARD_WIDTH = 512
DEFAULT_Q_HEAD_WIDTH = 512
# Hidden layers in the Q head, the same number as in the MLP net.
Q_HEAD_HIDDEN_LAYERS = 5

# Spread of the transformer part's starting weights, the GPT-1 value (decision log 2026-12-30).
STARTING_WEIGHT_STD = 0.02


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


class TokenBuilder(nn.Module):
    """
    Turns one encoded decision into tokens: one vector of `width` numbers per card, seat and
    recent move, one for the whole table, and one summary token (CLS) that attention later fills
    with what it learned from the rest.

    Each token is a sum of learned vectors, one per fact. A fact that is one of a few choices (a
    suit, a slot) looks up its own vector in an nn.Embedding. A row of numbers (the seat facts)
    goes through a linear layer. The slot vectors are shared by cards, seats and moves, so
    attention can match a card to the seat that played it.
    """

    def __init__(self, width, window=HISTORY_WINDOW):
        """
        width: int, numbers per token (d in the plan).
        window: int, the most moves a history can hold; each age in it gets its own vector.
        """
        super().__init__()
        self.rank_vectors = nn.Embedding(NUM_RANKS, width)
        self.suit_vectors = nn.Embedding(NUM_SUITS, width)
        self.copy_vectors = nn.Embedding(NUM_DECK_COPIES, width)
        self.kind_vectors = nn.Embedding(NUM_CARD_KINDS, width)
        self.slot_vectors = nn.Embedding(MAX_PLAYERS, width)
        self.age_vectors = nn.Embedding(window, width)
        # These two are single vectors, so there is nothing to look up.
        self.on_table_vector = nn.Parameter(torch.randn(width))
        self.summary_vector = nn.Parameter(torch.randn(width))

        self.seat_layer = nn.Linear(SEAT_FACTS_DIM, width)
        self.table_layer = nn.Linear(TABLE_FACTS_DIM, width)
        self.move_layer = nn.Linear(MOVE_DIM, width)

    def forward(self, state, history, history_mask):
        """
        Builds the tokens of each decision.
        state [B, S]: B decisions, S state features (encode_state's layout, S >= STATE_DIM).
        history [B, H, MOVE_DIM]: the last H moves, oldest first, H <= window.
        history_mask bool [B, H]: True for a real move, False for padding.
        Returns (tokens, is_real):
          tokens [B, T, width]: cards, then seats, the table, moves (oldest first), and the
            summary token, which is always last.
          is_real bool [B, T]: False where this decision has no such token. Those vectors are
            meaningless, and attention must skip them.
        T is at most 104 + 8 + 1 + H + 1. A position that no decision in the batch uses is cut.
        """
        batch_size = state.shape[0]
        card_exists, card_tokens = self.build_card_tokens(state)

        seat_facts, is_real_seat, table_facts = sort_seats_and_table(state)
        seat_tokens = self.slot_vectors.weight + self.seat_layer(seat_facts)
        table_token = self.table_layer(table_facts).unsqueeze(1)

        # The newest move is the last row and has age 0, so an age means "this many moves ago"
        # however many moves have been played.
        window = history.shape[1]
        ages = torch.arange(window - 1, -1, -1, device=state.device)
        movers = history[:, :, MOVE_SEAT].argmax(dim=2)
        move_tokens = (
            self.move_layer(history) + self.slot_vectors(movers) + self.age_vectors(ages)
        )

        # The summary token starts the same in every decision.
        summary_token = self.summary_vector.expand(batch_size, 1, -1)

        # The table and the summary are in every decision, so they are always real.
        always_real = torch.ones(batch_size, 1, dtype=torch.bool, device=state.device)
        tokens = torch.cat(
            [card_tokens, seat_tokens, table_token, move_tokens, summary_token], dim=1
        )
        is_real = torch.cat(
            [card_exists, is_real_seat, always_real, history_mask, always_real], dim=1
        )

        # Attention's cost grows with the square of the token count, so drop the positions that
        # are empty in the whole batch, such as the second deck when every game has one deck.
        in_use = is_real.any(dim=0)
        return tokens[:, in_use], is_real[:, in_use]

    def build_card_tokens(self, state):
        """
        Builds one token per card in card_grid order.
        state [B, S]: as in forward.
        Returns (exists bool [B, CARD_GRID_SIZE], tokens [B, CARD_GRID_SIZE, width]).
        """
        exists, kind, owner, on_table = sort_cards(state)

        # Which card it is never changes, so this part is the same for every decision. Lining the
        # vectors up as [copy, suit, rank, width] adds every combination in card_grid order.
        card_names = (
            self.copy_vectors.weight.reshape(NUM_DECK_COPIES, 1, 1, -1)
            + self.suit_vectors.weight.reshape(1, NUM_SUITS, 1, -1)
            + self.rank_vectors.weight.reshape(1, 1, NUM_RANKS, -1)
        )
        card_names = card_names.reshape(CARD_GRID_SIZE, -1)

        # An unseen card has no owner to look up. It borrows slot 0 for the lookup, and the
        # multiplication by 0 then removes that vector.
        has_owner = (owner != NO_OWNER).unsqueeze(2)
        owner_vectors = self.slot_vectors(owner.clamp(min=0)) * has_owner

        # The on-table vector is added only to the cards of the play to beat.
        table_marks = on_table.unsqueeze(2) * self.on_table_vector
        return exists, card_names + self.kind_vectors(kind) + owner_vectors + table_marks


class TransformerBlock(nn.Module):
    """
    One transformer layer in pre-LN form: self-attention, where tokens read each other, then a
    feed-forward MLP that works on each token by itself.

        x = x + Attention(LayerNorm(x))
        x = x + FeedForward(LayerNorm(x))

    Pre-LN means each step normalizes its own input and adds its output to the untouched x. So x
    has a direct path from the first layer to the last, which keeps gradients steady.
    """

    def __init__(self, width, num_heads, feed_forward_width):
        """
        width: int, numbers per token (d in the plan). num_heads must divide it.
        num_heads: int, attention heads; each works with width / num_heads numbers.
        feed_forward_width: int, hidden size of the feed-forward MLP.
        """
        super().__init__()
        self.num_heads = num_heads

        self.attention_norm = nn.LayerNorm(width)
        # One layer makes the queries, keys and values of all heads at once, side by side.
        self.query_key_value = nn.Linear(width, 3 * width)
        # Mixes the heads' answers after they are joined back into one vector.
        self.attention_output = nn.Linear(width, width)

        self.feed_forward_norm = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, feed_forward_width),
            nn.GELU(),
            nn.Linear(feed_forward_width, width),
        )

    def forward(self, tokens, is_real, summary_only=False):
        """
        Runs one layer.
        tokens [B, T, width]: B decisions, T tokens each.
        is_real bool [B, T]: True for a real token, False for an empty one. No token reads an
          empty one. Empty tokens still get output, but it is meaningless.
        summary_only: True updates just the last token, the summary. It still reads all the others.
        Returns the updated tokens [B, T, width], or [B, 1, width] with summary_only.
        """
        attended = self.attend(self.attention_norm(tokens), is_real, summary_only)
        if summary_only:
            tokens = tokens[:, -1:]
        tokens = tokens + attended
        tokens = tokens + self.feed_forward(self.feed_forward_norm(tokens))
        return tokens

    def attend(self, tokens, is_real, summary_only):
        """
        Multi-head self-attention: softmax(Q·Kᵀ / √head_size) · V in each head.
        tokens [B, T, width], is_real bool [B, T], summary_only: as in forward, tokens already
          normalized.
        Returns [B, T, width], or [B, 1, width] with summary_only.
        """
        batch_size, num_tokens, width = tokens.shape
        head_size = width // self.num_heads

        # Split the big row into Q, K and V, and each of those into heads. Attention works on the
        # last two axes, so the heads move in front of the tokens: [B, heads, T, head_size].
        projected = self.query_key_value(tokens)
        projected = projected.reshape(batch_size, num_tokens, 3, self.num_heads, head_size)
        queries, keys, values = projected.permute(2, 0, 3, 1, 4)
        # A query is a token that reads; keys and values are what it reads.
        if summary_only:
            queries = queries[:, :, -1:]

        # The mask says which keys may be read. It is the same for every head and every query, so
        # those two axes have size 1: [B, 1, 1, T].
        readable = is_real.reshape(batch_size, 1, 1, num_tokens)

        # PyTorch's function computes the formula above. It can avoid storing the T × T weights,
        # which would be the largest thing in GPU memory.
        head_answers = functional.scaled_dot_product_attention(
            queries, keys, values, attn_mask=readable
        )

        # Put each token's heads back side by side, then mix them.
        joined = head_answers.transpose(1, 2).reshape(batch_size, -1, width)
        return self.attention_output(joined)


def set_starting_weights(part):
    """
    Redraws a transformer part's weights from a normal distribution with mean 0 and standard
    deviation STARTING_WEIGHT_STD, and sets its biases to 0. LayerNorms are left as they are.
    part: nn.Module; its weights are changed in place, including those of the modules inside it.
    """
    for module in part.modules():
        # A LayerNorm starts at scale 1 and shift 0, so at first it only normalizes.
        if isinstance(module, nn.LayerNorm):
            continue
        # recurse=False gives only the weights this module holds itself; the modules inside it
        # get their own turn. This also reaches single vectors such as the summary vector.
        for name, weight in module.named_parameters(recurse=False):
            if name == "bias":
                nn.init.zeros_(weight)
            else:
                nn.init.normal_(weight, std=STARTING_WEIGHT_STD)


class MoveCrossAttention(nn.Module):
    """
    Lets each legal move read the decision's tokens, so each move gets its own summary of them.
    Self-attention takes queries, keys and values from the same tokens. Here the queries come from
    the legal moves, and the keys and values from the tokens (Vaswani 2017, section 3.2.3, calls it
    encoder-decoder attention).

        u = LayerNorm(W · move)
        c = Attention(queries from u, keys and values from the tokens)

    The moves do not read each other. Training stores only the move that was played, so a net that
    compared moves would see lists in play that it never trained on.
    """

    def __init__(self, width, num_heads):
        """
        width: int, numbers per token, and per move in the answer. num_heads must divide it.
        num_heads: int, attention heads; each works with width / num_heads numbers.
        """
        super().__init__()
        self.num_heads = num_heads
        # A move has 129 numbers, so it is first brought to the width of a token.
        self.move_projection = nn.Linear(ACTION_DIM, width)
        self.move_norm = nn.LayerNorm(width)
        self.query = nn.Linear(width, width)
        # One layer makes the keys and values of all heads at once, side by side.
        self.key_value = nn.Linear(width, 2 * width)
        # Mixes the heads' answers after they are joined back into one vector.
        self.attention_output = nn.Linear(width, width)

    def forward(self, actions, tokens, is_real):
        """
        Multi-head attention from moves to tokens: softmax(Q·Kᵀ / √head_size) · V in each head.
        actions [B, K, ACTION_DIM]: K legal moves of each of B decisions.
        tokens [B, T, width]: the decision's T tokens, already normalized.
        is_real bool [B, T]: True for a real token, False for an empty one, which no move reads.
        Returns c [B, K, width]: what each move read. At a padded move it is meaningless.
        """
        batch_size, num_actions, _ = actions.shape
        num_tokens, width = tokens.shape[1:]
        head_size = width // self.num_heads

        # As in TransformerBlock, the heads move in front: [B, heads, K or T, head_size].
        queries = self.query(self.move_norm(self.move_projection(actions)))
        queries = queries.reshape(batch_size, num_actions, self.num_heads, head_size)
        queries = queries.transpose(1, 2)
        projected = self.key_value(tokens)
        projected = projected.reshape(batch_size, num_tokens, 2, self.num_heads, head_size)
        keys, values = projected.permute(2, 0, 3, 1, 4)

        # The same tokens may be read by every head and every move: [B, 1, 1, T].
        readable = is_real.reshape(batch_size, 1, 1, num_tokens)
        head_answers = functional.scaled_dot_product_attention(
            queries, keys, values, attn_mask=readable
        )

        # Put each move's heads back side by side, then mix them.
        joined = head_answers.transpose(1, 2).reshape(batch_size, num_actions, width)
        return self.attention_output(joined)


class TransformerNet(nn.Module):
    """
    Scores each legal move of a decision with one Q value: the predicted final score of the hand
    if that move is played. The same weights read every config.

        tokens = TokenBuilder(decision)
        tokens = each TransformerBlock in turn
        h      = LayerNorm(tokens)[summary token]
        Q(move) = MLP([h ; move])

    With move attention, each move also reads all the tokens by itself:

        c       = MoveCrossAttention(move, LayerNorm(tokens))
        Q(move) = MLP([h ; c ; move])
    """

    def __init__(
        self,
        width=DEFAULT_WIDTH,
        num_layers=DEFAULT_NUM_LAYERS,
        num_heads=DEFAULT_NUM_HEADS,
        feed_forward_width=DEFAULT_FEED_FORWARD_WIDTH,
        q_head_width=DEFAULT_Q_HEAD_WIDTH,
        window=HISTORY_WINDOW,
        move_attention=False,
    ):
        """
        Creates the parts and their starting weights; nothing is computed here.
        width: int, numbers per token (d in the plan). num_heads must divide it.
        num_layers: int, TransformerBlocks run one after the other (L).
        num_heads: int, attention heads in each block.
        feed_forward_width: int, hidden size of the feed-forward MLP in each block.
        q_head_width: int, units in every hidden layer of the Q head.
        window: int, the most moves a history can hold.
        move_attention: bool, True adds MoveCrossAttention between the blocks and the Q head, with
          num_heads heads.
        The defaults give 2,005,249 weights, and 2,153,729 with move attention.
        """
        super().__init__()
        # True runs the blocks' matrix products in 16-bit numbers (bfloat16), which a GPU does much
        # faster. It is a way of computing, not a size: the weights are the same either way.
        self.half_precision_blocks = False
        # The training loop reads this to pick the loss: one Q per move, squared error.
        self.head = HEAD_MSE

        self.token_builder = TokenBuilder(width, window)
        blocks = []
        for _ in range(num_layers):
            blocks.append(TransformerBlock(width, num_heads, feed_forward_width))
        self.blocks = nn.ModuleList(blocks)
        # A pre-LN block adds to its tokens without normalizing the sum, so the last block's
        # output needs one more LayerNorm before the Q head reads it.
        self.final_norm = nn.LayerNorm(width)

        # The Q head has the MLP net's form: hidden (Linear, ReLU) layers, then one number. Its
        # first layer reads the summary token and one move joined end to end. With move attention,
        # what the move read stands between the two.
        self.move_attention = None
        q_head_layers = []
        layer_input_size = width + ACTION_DIM
        if move_attention:
            self.move_attention = MoveCrossAttention(width, num_heads)
            layer_input_size += width
        for _ in range(Q_HEAD_HIDDEN_LAYERS):
            q_head_layers.append(nn.Linear(layer_input_size, q_head_width))
            q_head_layers.append(nn.ReLU())
            layer_input_size = q_head_width
        q_head_layers.append(nn.Linear(q_head_width, 1))
        self.q_head = nn.Sequential(*q_head_layers)

        # PyTorch starts embedding vectors about 50 times larger than this. The tokens would then
        # be so large that what the blocks add hardly changes them. The Q head is not redrawn: it
        # keeps PyTorch's start, like the MLP net.
        set_starting_weights(self.token_builder)
        set_starting_weights(self.blocks)
        if move_attention:
            set_starting_weights(self.move_attention)

    def forward(self, state, history, history_mask, actions, action_mask):
        """
        Scores every legal move of each decision. Same inputs and output as QNet.forward, so the
        training loop can call either net.
        state [B, S]: B decisions, S state features (encode_state's layout, S >= STATE_DIM).
        history [B, H, MOVE_DIM]: the last H moves, oldest first, H <= window.
        history_mask bool [B, H]: True for a real move, False for padding.
        actions [B, K, ACTION_DIM]: K legal moves, padded to the longest list in the batch.
        action_mask bool [B, K]: True for a real legal move, False for padding.
        Returns Q [B, K]. A padded slot holds exactly 0, which is not a score: code that picks
        the best move must apply action_mask itself.
        """
        tokens, is_real = self.token_builder(state, history, history_mask)
        # autocast picks the number format of each operation: with it on, the matrix products of
        # the blocks round to 16 bits. The weights, the running sum of tokens, the LayerNorms and the
        # Q head below stay in 32 bits (Kalamkar 2019, section 3, keeps weights and updates so too).
        with torch.autocast(
            tokens.device.type, dtype=torch.bfloat16, enabled=self.half_precision_blocks
        ):
            # Without move attention only the summary token is read after the last block, so that
            # block updates no other token. The scores are the same, for less work.
            last_layer = len(self.blocks) - 1
            for layer, block in enumerate(self.blocks):
                summary_only = layer == last_layer and self.move_attention is None
                tokens = block(tokens, is_real, summary_only=summary_only)

        # The summary token is always last. By now it has read the other tokens, so it stands for
        # the whole decision.
        summary = self.final_norm(tokens[:, -1])  # [B, width]

        # Every move of a decision is scored against the same summary, so the blocks run once per
        # decision however many legal moves it has.
        num_actions = actions.shape[1]
        summary_per_action = summary.unsqueeze(1).expand(-1, num_actions, -1)  # [B, K, width]
        if self.move_attention is None:
            q_head_input = torch.cat([summary_per_action, actions], dim=-1)
        else:
            with torch.autocast(
                tokens.device.type, dtype=torch.bfloat16, enabled=self.half_precision_blocks
            ):
                read_by_move = self.move_attention(actions, self.final_norm(tokens), is_real)
            # Back to 32 bits, like everything else the Q head reads.
            read_by_move = read_by_move.to(summary.dtype)  # [B, K, width]
            q_head_input = torch.cat([summary_per_action, read_by_move, actions], dim=-1)

        # The Q head works on the last axis, so it scores each move by itself.
        q_values = self.q_head(q_head_input).squeeze(-1)  # [B, K, 1] -> [B, K]
        return q_values * action_mask
