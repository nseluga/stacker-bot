"""
Style profiles for the `specialist_analysis` stage: what an agent plays, and when.

Stage plan `specialist_analysis`, stage 2 (N1 patterns, N2 card timing, N5 seed agreement,
N6 widths). Every function here reads rows of the stage 1 decision tables
(stacker.decision_table) and turns them into the groups and shares the style plots draw.
Diagnostic only: dev deals and the site copy, no claims about the confirm nets.
"""

import numpy as np

from stacker.cards import RANK_NAMES
from stacker.evaluate import BOOTSTRAP_RESAMPLES

# The 95% CI's edges, as percentiles of the bootstrap shares (the same cut as evaluate.bootstrap_ci).
CI_LOW_PERCENT = 2.5
CI_HIGH_PERCENT = 97.5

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

# N2 rank groups, lowest and highest rank name of each (RANK_NAMES runs 3 ... A, 2).
RANK_GROUPS = [("3", "5"), ("6", "7"), ("8", "9"), ("10", "J"), ("Q", "K"), ("A", "2")]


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



def card_departures(rows):
    """
    One record per card played, for N2 card timing: when each rank leaves the hand.
    rows: decision-table dicts (deal, own_cards_left, action).
    Returns a list of dicts with deal, rank (index into RANK_NAMES, 0 = 3, 12 = 2) and
    own_cards_left (cards in hand before the play); a pass gives no records, a pair gives two.
    """
    records = []
    for row in rows:
        for rank in ranks_played(row["action"]):
            records.append({"deal": row["deal"], "rank": rank, "own_cards_left": row["own_cards_left"]})
    return records


def plays_rank_in(lowest_rank_name, highest_rank_name, row):
    """
    True if the row's move spends at least one card ranked lowest_rank_name to highest_rank_name,
    both included (N2 pressure view: when does an agent spend each band of ranks?). A pass spends
    nothing. A play can count for more than one band (a run of 9-10-J counts for 8-9 and 10-J).
    """
    lowest_rank = RANK_NAMES.index(lowest_rank_name)
    highest_rank = RANK_NAMES.index(highest_rank_name)
    for rank in ranks_played(row["action"]):
        if lowest_rank <= rank <= highest_rank:
            return True
    return False


def number_grouped_rows(rows, group_of_row, counts_toward_share, deal_number, group_number):
    """
    Numbers deals and groups as they first appear, and lists each grouped row as numbers.
    deal_number, group_number: dicts filled in place (shared when two sides must line up). Every
    deal is numbered, skipped rows too: a deal with no rows in a group still takes part in a draw.
    Returns a list of (deal number, group number, counts) per grouped row.
    """
    grouped_rows = []
    for row in rows:
        if row["deal"] not in deal_number:
            deal_number[row["deal"]] = len(deal_number)
        group = group_of_row(row)
        if group is None:
            continue
        if group not in group_number:
            group_number[group] = len(group_number)
        grouped_rows.append((deal_number[row["deal"]], group_number[group], counts_toward_share(row)))
    return grouped_rows


def per_deal_counts(grouped_rows, deal_count, group_count):
    """
    Per deal and group: the sum of counts (rows that count, or a number's total), and all rows.
    Returns two arrays, each [deals, groups].
    """
    counting_rows = np.zeros((deal_count, group_count))
    all_rows = np.zeros((deal_count, group_count))
    for deal, group, counts in grouped_rows:
        all_rows[deal, group] += 1
        # True adds 1 and False 0 (a share); a number adds itself (its mean, e.g. cards left).
        counting_rows[deal, group] += counts
    return counting_rows, all_rows


def resampled_shares(times_picked, counting_rows, all_rows):
    """
    Each draw's share per group, [resamples, groups], from how often each deal was picked
    ([resamples, deals]) and the per-deal counts ([deals, groups]). A draw that picked no rows of a
    group has no share for it (NaN), so it is left out of that group's percentiles only.
    """
    resampled_counting = times_picked @ counting_rows
    resampled_all = times_picked @ all_rows
    shares = np.full(resampled_all.shape, np.nan)
    np.divide(resampled_counting, resampled_all, out=shares, where=resampled_all > 0)
    return shares


def draw_deals(deal_count, rng):
    """
    BOOTSTRAP_RESAMPLES draws, each picking deal_count deals with replacement, as how often each deal
    was picked: [resamples, deals]. A multinomial with equal odds is the same as picking one at a time.
    """
    return rng.multinomial(deal_count, np.full(deal_count, 1 / deal_count), size=BOOTSTRAP_RESAMPLES)


def share_with_bootstrap_ci(rows, group_of_row, counts_toward_share, rng):
    """
    The share of rows that count, per group, with a 95% CI from resampling whole deals.
    rows: decision-table dicts, each with a deal field (a hand, for the site).
    group_of_row: row -> the row's group (any hashable, e.g. a cell label), or None to skip it.
    counts_toward_share: row -> True if the row counts toward its group's share (e.g. is a pass), or
    a number, which makes the "share" that number's mean per group (e.g. cards left when played).
    rng: a numpy Generator, so a seed replays the CI.
    Returns {group: (n, share, low, high)}, groups in first-seen order; n is the group's row count.

    How: the share is a ratio of sums (counting rows over all rows of the group), so a long deal
    weighs more than a short one, as its rows do. The CI resamples deals, not rows, because one
    hand's cards shape all of its choices: rows of one deal are not independent draws. Each of
    BOOTSTRAP_RESAMPLES draws picks as many deals as the table has, with replacement, and recomputes
    every group's ratio; the 2.5th and 97.5th percentiles of those ratios are the CI.
    """
    deal_number = {}
    group_number = {}
    grouped_rows = number_grouped_rows(rows, group_of_row, counts_toward_share, deal_number, group_number)
    counting_rows, all_rows = per_deal_counts(grouped_rows, len(deal_number), len(group_number))

    draw_shares = resampled_shares(draw_deals(len(deal_number), rng), counting_rows, all_rows)
    lows = np.nanpercentile(draw_shares, CI_LOW_PERCENT, axis=0)
    highs = np.nanpercentile(draw_shares, CI_HIGH_PERCENT, axis=0)

    # The point share is the same ratio of sums over the real deals.
    total_counting = counting_rows.sum(axis=0)
    total_all = all_rows.sum(axis=0)
    shares = {}
    for group, number in group_number.items():
        n = int(total_all[number])
        shares[group] = (n, total_counting[number] / n, float(lows[number]), float(highs[number]))
    return shares


def share_difference_with_bootstrap_ci(rows_a, rows_b, group_of_row, counts_toward_share, rng):
    """
    Share A minus share B per group, with a 95% CI from resampling deals paired across the two sides.
    rows_a, rows_b: decision-table rows of two agents that played the SAME deals (e.g. a net and the
    heuristic on the dev deals), so a deal number means one deal on both sides. Never pair the site
    with dev deals: their deal numbers name different hands.
    group_of_row, counts_toward_share, rng: as in share_with_bootstrap_ci.
    Returns {group: (n_a, n_b, difference, low, high)} for groups both sides reach.

    How: each draw picks one set of deals and uses it for both sides, so luck of the deal (a hand
    full of pairs) moves both shares together and cancels out of the gap; the CI is the 2.5th and
    97.5th percentiles of share A minus share B over the draws.
    """
    # One numbering for both sides, so row d of each side's arrays is the same deal.
    deal_number = {}
    group_number = {}
    grouped_a = number_grouped_rows(rows_a, group_of_row, counts_toward_share, deal_number, group_number)
    grouped_b = number_grouped_rows(rows_b, group_of_row, counts_toward_share, deal_number, group_number)
    counting_a, all_a = per_deal_counts(grouped_a, len(deal_number), len(group_number))
    counting_b, all_b = per_deal_counts(grouped_b, len(deal_number), len(group_number))

    # The same draws for both sides; a draw missing a group on either side is NaN there.
    times_picked = draw_deals(len(deal_number), rng)
    draw_differences = resampled_shares(times_picked, counting_a, all_a) - resampled_shares(times_picked, counting_b, all_b)
    lows = np.nanpercentile(draw_differences, CI_LOW_PERCENT, axis=0)
    highs = np.nanpercentile(draw_differences, CI_HIGH_PERCENT, axis=0)

    total_counting_a = counting_a.sum(axis=0)
    total_all_a = all_a.sum(axis=0)
    total_counting_b = counting_b.sum(axis=0)
    total_all_b = all_b.sum(axis=0)
    differences = {}
    for group, number in group_number.items():
        n_a = int(total_all_a[number])
        n_b = int(total_all_b[number])
        # A group only one side reaches has no gap to measure.
        if n_a == 0 or n_b == 0:
            continue
        difference = total_counting_a[number] / n_a - total_counting_b[number] / n_b
        differences[group] = (n_a, n_b, difference, float(lows[number]), float(highs[number]))
    return differences
