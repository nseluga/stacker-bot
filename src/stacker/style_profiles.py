"""
Style profiles for the `specialist_analysis` stage: what an agent plays, and when.

Stage plan `specialist_analysis`, stage 2 (N1 patterns, N2 card timing, N5 seed agreement,
N6 widths). Every function here reads rows of the stage 1 decision tables
(stacker.decision_table) and turns them into the groups and shares the style plots draw.
Diagnostic only: dev deals and the site copy, no claims about the confirm nets.
"""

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
