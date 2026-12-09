"""
T1 risky_leads (stage plan `specialist_analysis`, stage 4).

A spot is a net lead where at least one legal lead is safe: the pooled unseen cards cannot beat it
(sure_wins.cannot_be_beaten). Rate: how often the net leads something beatable anyway. Gap: the
playout of its top-Q safe lead minus the chosen lead's. Above 0 would mean the risky leads cost points.
"""

from error_tests.common import ALL_SPOTS, FIELDS, GAP, OWN_BINS, RATE, bin_of, keep_row, mean_row, move_label, quad_ranks, top_move_index
from error_tests.sure_wins import cannot_be_beaten

from stacker.decision_table import action_text
from stacker.patterns import beats, classify
from stacker.style_profiles import SINGLE

# T1's "2♦ case": a single that exactly this many unseen cards beat.
ONE_BEATER = 1


def lead_safety(hand, unseen_cards, num_decks, actions, chosen):
    """
    The T1 facts of one net lead.
    hand: the net's Cards. unseen_cards: what it cannot see (unseen_cards_of). actions: the legal leads.
    chosen: the lead it played.
    Returns a dict: safe_leads (texts of the leads the pooled unseen cards cannot beat, as
      build_sure_wins.cannot_be_beaten judges them), single_beaters (for a chosen single, how many
      unseen cards beat it alone, else None) and unseen_quad (True if some rank's 4 cards are all
      unseen, so a bomb can beat anything).
    """
    safe_leads = []
    for lead in actions:
        if cannot_be_beaten(lead, unseen_cards, num_decks):
            safe_leads.append(action_text(lead))

    # Count the unseen cards that beat a chosen single on their own.
    single_beaters = None
    if move_label(chosen) == SINGLE:
        single_beaters = 0
        for card in unseen_cards:
            if beats(classify([card], num_decks, False), chosen.pattern):
                single_beaters += 1

    unseen_quad = len(quad_ranks(unseen_cards)) > 0
    return {"safe_leads": safe_leads, "single_beaters": single_beaters, "unseen_quad": unseen_quad}


def risky_lead_rows(joined_by_field, rng):
    """
    T1 risky_leads. A spot is a net lead with at least one safe lead (lead_safety); risky = the
    chosen lead is not safe.
    Rate: risky spots of all spots; and the 2♦ case (a single exactly one unseen card beats, no
      unseen quad) of all spots.
    Gap, on risky spots: the top-Q safe lead's playout minus the chosen lead's playout, over all
      risky spots, the 2♦ case, and each own-cards bin.
    Limit: the unseen cards are pooled, so a play whose beaters sit in two rival hands counts as
    risky though no single rival can beat it. The 2♦ case has one beater, so it is not affected.
    """
    table_rows = []
    for field in FIELDS:
        spots = []
        for row in joined_by_field[field]:
            if row["leading"] and len(row.get("safe_leads", [])) > 0:
                spots.append(row)

        def is_risky(row):
            return row["action"] not in row["safe_leads"]

        def is_two_case(row):
            return is_risky(row) and row["single_beaters"] == ONE_BEATER and not row["unseen_quad"]

        def risky_value(row):
            return int(is_risky(row))

        def two_case_value(row):
            return int(is_two_case(row))

        keep_row(table_rows, mean_row("risky_leads", ALL_SPOTS, field, RATE, spots, risky_value, rng))
        keep_row(table_rows, mean_row("risky_leads", "2♦ case", field, RATE, spots, two_case_value, rng))

        def safe_gap(row):
            def is_safe(index):
                return row["move_texts"][index] in row["safe_leads"]
            best_safe = top_move_index(row, is_safe)
            return row["playout_values"][best_safe] - row["playout_values"][row["chosen_index"]]

        risky_spots = []
        two_case_spots = []
        for row in spots:
            if is_risky(row):
                risky_spots.append(row)
                if is_two_case(row):
                    two_case_spots.append(row)
        keep_row(table_rows, mean_row("risky_leads", ALL_SPOTS, field, GAP, risky_spots, safe_gap, rng))
        keep_row(table_rows, mean_row("risky_leads", "2♦ case", field, GAP, two_case_spots, safe_gap, rng))
        for _low, _high, own_label in OWN_BINS:
            own_spots = []
            for row in risky_spots:
                if bin_of(row["own_cards_left"], OWN_BINS) == own_label:
                    own_spots.append(row)
            keep_row(table_rows, mean_row("risky_leads", own_label, field, GAP, own_spots, safe_gap, rng))
    return table_rows
