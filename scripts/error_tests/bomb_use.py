"""
T3 bomb_use (stage plan `specialist_analysis`, stage 4).

Gaps: bombs held back (top-Q bomb minus the chosen move) and bombs spent (top-Q non-bomb minus the
bomb), and the lead after a won bomb. Rates per agent: how often it bombs, what it bombs, whether
the bomb wins the lead, and how often it breaks up a quad.
"""

from error_tests.common import (ALL_SPOTS, FIELDS, GAP, NEAR_RIVAL_MAX, OWN_BINS, RATE, bin_of, keep_row, mean_row, move_label,
                                nearest_rival_cards, top_move_index)

from stacker.game import PASS
from stacker.style_profiles import BOMB as BOMB_LABEL, MULTI_RUN, RUN as RUN_LABEL, SINGLE

# Subset names for a nearest rival at most NEAR_RIVAL_MAX cards from going out, or farther.
NEAR = "rival near (<=2)"
FAR = "rival far (3+)"
# Rank index of the 2, the top rank (cards.RANK_NAMES).
TWO_RANK = 12
# What a bomb lands on (T3).
BOMBED_SINGLE_TWO = "single 2"
BOMBED_SINGLE_OTHER = "other single"
BOMBED_SET = "pair or more"
BOMBED_RUN = "run"
BOMBED_BOMB = "bomb"
BOMBED_TARGETS = [BOMBED_SINGLE_TWO, BOMBED_SINGLE_OTHER, BOMBED_SET, BOMBED_RUN, BOMBED_BOMB]
# The Q rank of the runner-up move, for the post-bomb lead gap.
RUNNER_UP_RANK = 2


def bombed_target(play):
    """What a bomb landed on: a single 2, another single, a pair or bigger set, a run, or a bomb."""
    label = move_label(play)
    if label == SINGLE:
        if play.cards[0].rank == TWO_RANK:
            return BOMBED_SINGLE_TWO
        else:
            return BOMBED_SINGLE_OTHER
    if label == BOMB_LABEL:
        return BOMBED_BOMB
    if label in (RUN_LABEL, MULTI_RUN):
        return BOMBED_RUN
    return BOMBED_SET


def bomb_use_rows(joined_by_field, replay_by_field, rng):
    """
    T3 bomb_use.
    Gap, per field, on net follows with a bomb among the legal moves: where it did not bomb, the
      top-Q bomb's playout minus the chosen move's; where it bombed (the reverse), the top-Q
      non-bomb's playout minus the bomb's. Subsets: all, rival near/far, own-cards bins.
    Gap after a bomb: on net leads it won with a follow bomb, the runner-up's (Q rank 2) playout minus
      the chosen lead's, next to the same gap on its other leads.
    Rates, per agent in each field's replay: bombs of follows with a bomb legal; leads won of follow
      bombs; quads broken (a smaller play using a quad's cards) of plays made holding a quad; and
      what each bomb landed on (BOMBED_TARGETS) of all its follow bombs.
    """
    table_rows = []
    for field in FIELDS:
        held_back = []
        spent = []
        for row in joined_by_field[field]:
            if row["leading"] or BOMB_LABEL not in row["move_patterns"]:
                continue
            if row["move_patterns"][row["chosen_index"]] == BOMB_LABEL:
                spent.append(row)
            else:
                held_back.append(row)

        def bomb_gap(row):
            def is_bomb(index):
                return row["move_patterns"][index] == BOMB_LABEL
            return row["playout_values"][top_move_index(row, is_bomb)] - row["playout_values"][row["chosen_index"]]

        def non_bomb_gap(row):
            def is_not_bomb(index):
                return row["move_patterns"][index] != BOMB_LABEL
            return row["playout_values"][top_move_index(row, is_not_bomb)] - row["playout_values"][row["chosen_index"]]

        for test, spots, gap_of in (("bomb_use: held back", held_back, bomb_gap), ("bomb_use: spent", spent, non_bomb_gap)):
            keep_row(table_rows, mean_row(test, ALL_SPOTS, field, GAP, spots, gap_of, rng))
            near_spots = []
            far_spots = []
            for row in spots:
                if nearest_rival_cards(row) <= NEAR_RIVAL_MAX:
                    near_spots.append(row)
                else:
                    far_spots.append(row)
            keep_row(table_rows, mean_row(test, NEAR, field, GAP, near_spots, gap_of, rng))
            keep_row(table_rows, mean_row(test, FAR, field, GAP, far_spots, gap_of, rng))
            for _low, _high, own_label in OWN_BINS:
                own_spots = []
                for row in spots:
                    if bin_of(row["own_cards_left"], OWN_BINS) == own_label:
                        own_spots.append(row)
                keep_row(table_rows, mean_row(test, own_label, field, GAP, own_spots, gap_of, rng))

        # The lead after a won bomb, next to the net's other leads.
        def runner_up_gap(row):
            runner_up = row["net_rank"].index(RUNNER_UP_RANK)
            return row["playout_values"][runner_up] - row["playout_values"][row["chosen_index"]]

        after_bomb_leads = []
        other_leads = []
        for row in joined_by_field[field]:
            if not row["leading"]:
                continue
            if row["after_bomb"]:
                after_bomb_leads.append(row)
            else:
                other_leads.append(row)
        keep_row(table_rows, mean_row("bomb_use: next lead", "after a won bomb", field, GAP, after_bomb_leads, runner_up_gap, rng))
        keep_row(table_rows, mean_row("bomb_use: next lead", "other leads", field, GAP, other_leads, runner_up_gap, rng))

        # Rates per agent in this field's replay.
        agents = []
        for row in replay_by_field[field]:
            if row["agent"] not in agents:
                agents.append(row["agent"])
        for agent in agents:
            group = f"{agent} ({field})"
            bomb_follows = []
            bombs = []
            quad_plays = []
            for row in replay_by_field[field]:
                if row["agent"] != agent:
                    continue
                if not row["leading"] and row["bomb_legal"]:
                    bomb_follows.append(row)
                    if row["label"] == BOMB_LABEL:
                        bombs.append(row)
                if row["quad_held"] and row["action"] != PASS:
                    quad_plays.append(row)

            def bombed(row):
                return int(row["label"] == BOMB_LABEL)

            def broke(row):
                return int(row["broke_quad"])

            def won(row):
                return int(row["won_lead"] is True)

            keep_row(table_rows, mean_row("bomb_use: bomb rate", "follows with a bomb legal", group, RATE, bomb_follows, bombed, rng))
            keep_row(table_rows, mean_row("bomb_use: broken quads", "plays holding a quad", group, RATE, quad_plays, broke, rng))
            keep_row(table_rows, mean_row("bomb_use: lead won", "follow bombs", group, RATE, bombs, won, rng))
            for target in BOMBED_TARGETS:
                def on_target(row, target=target):
                    return int(row["table_target"] == target)
                keep_row(table_rows, mean_row("bomb_use: bombed on", target, group, RATE, bombs, on_target, rng))
    return table_rows
