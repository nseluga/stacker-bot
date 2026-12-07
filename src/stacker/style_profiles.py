"""
Style profiles for the `specialist_analysis` stage: what an agent plays, and when.

Stage plan `specialist_analysis`, stage 2 (N1 patterns, N2 card timing, N5 seed agreement,
N6 widths). Every function here reads rows of the stage 1 decision tables
(stacker.decision_table) and turns them into the groups and shares the style plots draw.
Diagnostic only: dev deals and the site copy, no claims about the confirm nets.
"""

from stacker.cards import RANK_NAMES

# The action text a pass is written as in the decision table.
PASS_TEXT = "pass"

# The labels a decision can get, one per pattern shape (engine names: a run of pairs or
# larger groups is a multi-run, as in stacker.moves and the engine_rules stage plan).
PASS_LABEL = "pass"
SINGLE = "single"
PAIR = "pair"
TRIPLE = "triple"
RUN = "run"
MULTI_RUN = "multi-run"
BOMB = "bomb"

# A set's label by its group size (cards of the one rank it holds).
SET_LABEL_BY_GROUP_SIZE = {1: SINGLE, 2: PAIR, 3: TRIPLE}

# A run has one card per rank; a multi-run has this many or more per rank.
MULTI_RUN_MIN_GROUP_SIZE = 2

# Every table here is 4p1d, so a row has cards_left_0 .. cards_left_3.
SEATS = 4

# Phase bins, each (fewest cards, most cards, label), inclusive (stage plan, stage 2 piece 2).
# Opponent danger: the fewest cards of any other seat still playing; 1 means a rival can go out next.
OPPONENT_DANGER_BINS = [(9, 13, "9-13"), (4, 8, "4-8"), (2, 3, "2-3"), (1, 1, "1")]
# Own cards: the same edges, but 1 is merged into 1-3. With one card left nearly every turn is
# forced (a lead always is), so a bin of its own would hold almost no choices.
OWN_CARDS_BINS = [(9, 13, "9-13"), (4, 8, "4-8"), (1, 3, "1-3")]


def pattern_label(row):
    """
    Names the pattern of one decision-table row: pass, single, pair, triple, run, multi-run or bomb.
    row: a decision-table dict with kind ("pass", "set", "run", "bomb"), group_size and num_ranks.
    Raises ValueError on any other shape, so an odd row cannot slip into the wrong bar of a plot.
    """
    kind = row["kind"]
    group_size = row["group_size"]
    num_ranks = row["num_ranks"]

    if kind == "pass":
        return PASS_LABEL

    # A set is one rank; its group size says single, pair or triple (4 of a rank is a bomb).
    if kind == "set" and num_ranks == 1 and group_size in SET_LABEL_BY_GROUP_SIZE:
        return SET_LABEL_BY_GROUP_SIZE[group_size]

    # A run is 3 or more consecutive ranks; one card each is a run, more is a multi-run.
    if kind == "run":
        if group_size == 1:
            return RUN
        if group_size >= MULTI_RUN_MIN_GROUP_SIZE:
            return MULTI_RUN

    if kind == "bomb":
        return BOMB

    raise ValueError(f"unknown pattern shape: kind {kind}, group_size {group_size}, num_ranks {num_ranks}")


def bin_label(count, bins):
    """The label of the (low, high, label) bin holding count; raises ValueError if none does."""
    for low, high, label in bins:
        if low <= count <= high:
            return label
    raise ValueError(f"count {count} is outside every bin")


def phase_cells(row):
    """
    Places one decision in the pressure map's grid: (own-cards bin, opponent-danger bin).
    row: a decision-table dict with seat, own_cards_left and cards_left_0 .. cards_left_3, all
    counted before the move. Seats that have gone out (0 cards) are skipped: a finished player
    can no longer win the round or beat the acting seat out.
    Returns (own label from OWN_CARDS_BINS, danger label from OPPONENT_DANGER_BINS), e.g. ("4-8", "2-3").
    """
    own_label = bin_label(row["own_cards_left"], OWN_CARDS_BINS)

    # The fewest cards among the other seats still holding cards.
    fewest_opponent_cards = None
    for seat in range(SEATS):
        if seat == row["seat"]:
            continue
        cards_left = row[f"cards_left_{seat}"]
        if cards_left == 0:
            continue
        if fewest_opponent_cards is None or cards_left < fewest_opponent_cards:
            fewest_opponent_cards = cards_left
    if fewest_opponent_cards is None:
        raise ValueError(f"no opponent holds cards: deal {row['deal']}, turn {row['turn_index']}")

    danger_label = bin_label(fewest_opponent_cards, OPPONENT_DANGER_BINS)
    return own_label, danger_label


def ranks_played(action_text):
    """
    The rank of every card in one decision-table action, in the order written.
    action_text: the row's action, card names space-joined ("10♥ 10♠") or "pass".
    Returns rank indices into stacker.cards.RANK_NAMES (0 = 3, 12 = 2); a pass gives [].
    Raises ValueError on a rank name the engine does not have.
    """
    if action_text == PASS_TEXT:
        return []

    ranks = []
    for card_name in action_text.split(" "):
        # A card name is the rank name then one suit symbol, so the rank is all but the last character
        # (two characters for "10").
        rank_name = card_name[:-1]
        if rank_name not in RANK_NAMES:
            raise ValueError(f"unknown rank in card {card_name!r}")
        ranks.append(RANK_NAMES.index(rank_name))
    return ranks
