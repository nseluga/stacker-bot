"""
T4 bomb_hand_value (stage plan `specialist_analysis`, stage 4).

Does Q underrate hands that hold a bomb? Bias = final points - chosen Q. The test compares the
bias with a bomb against without one, within each own-cards bin, paired over the same deals.
"""

from error_tests.common import ALL_SPOTS, FIELDS, OWN_BINS, bin_of, difference_row, keep_row

from stacker.style_profiles import BOMB as BOMB_LABEL


def bomb_hand_rows(joined_by_field, rng):
    """
    T4 bomb_hand_value, on every net choice. Bias = final points - chosen Q; "bomb held" = a bomb
    among the legal moves. Per field: bias with a bomb minus without, within each own-cards bin and
    over all choices. Above 0 in all fields = Q underrates hands that hold a bomb.
    """
    table_rows = []
    for field in FIELDS:
        def bias(row):
            return row["final_points"] - row["chosen_q"]

        def bomb_held(row):
            if BOMB_LABEL in row["move_patterns"]:
                return "bomb"
            else:
                return "no bomb"

        keep_row(table_rows, difference_row("bomb_hand_value", ALL_SPOTS, field, joined_by_field[field], bomb_held, bias,
                                            "bomb", "no bomb", rng))
        for _low, _high, own_label in OWN_BINS:
            def bin_and_bomb(row, own_label=own_label):
                if bin_of(row["own_cards_left"], OWN_BINS) != own_label:
                    return None
                return bomb_held(row)
            keep_row(table_rows, difference_row("bomb_hand_value", own_label, field, joined_by_field[field], bin_and_bomb,
                                                bias, "bomb", "no bomb", rng))
    return table_rows
