"""Tests for scripts/error_tests/sure_wins.py (stage plan `specialist_analysis`, stage 4, missed sure wins)."""

import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from error_tests.sure_wins import (MAX_SURE_WIN_CARDS, can_miss, cannot_be_beaten, cannot_be_beaten_by_enumeration,
                             deal_lead_verdicts, lead_verdict, replay_matches, sure_win_line, sure_win_table,
                             sure_win_verdict)
from evaluate_agents import select_deals

from stacker.cards import build_deck, parse_cards
from stacker.heuristic import heuristic_agent
from stacker.moves import Play, legal_plays
from stacker.patterns import classify

ONE_DECK = 1


def lead(text):
    """The Play of leading the cards in text, one deck."""
    cards = parse_cards(text)
    return Play(tuple(cards), classify(cards, ONE_DECK, True))


# catches: bombs left out of what can beat a play. The 2♥ is the top single, so no single beats it;
# only the unseen four 5s (a one-deck bomb) do.
def test_top_single_is_beaten_by_unseen_bomb():
    assert not cannot_be_beaten(lead("2h"), parse_cards("5s 5c 5d 5h 3s"), ONE_DECK)


# catches: a play counted as beatable by a different kind. The unseen 2♥ outranks both of the pair's
# cards (2♠, 2♣) as a single, but a single cannot answer a pair, and the unseen cards hold no pair or bomb.
def test_top_pair_is_not_beaten_by_a_higher_single():
    assert cannot_be_beaten(lead("2s 2c"), parse_cards("2h 3s 5d 9c"), ONE_DECK)


def line_cards(line):
    """A line of Plays as lists of card strings, for comparing to a known answer."""
    if line is None:
        return None
    readable = []
    for play in line:
        cards = []
        for card in play.cards:
            cards.append(str(card))
        readable.append(cards)
    return readable


# catches: the last play also required to be safe. 2♥ cannot be beaten; the 3♠ can (by the 4♦),
# but it empties the hand, so the line still wins.
def test_last_play_need_not_be_safe():
    line = sure_win_line(parse_cards("2h 3s"), parse_cards("4d 9c"), ONE_DECK)
    assert line_cards(line) == [["2♥"], ["3♠"]]


# catches: the safety check skipped on plays before the last. Both singles lose to the unseen 5,
# and the two cards are no pattern, so there is no sure line.
def test_no_line_when_every_lead_is_beatable():
    assert sure_win_line(parse_cards("3s 4s"), parse_cards("5d"), ONE_DECK) is None


# catches: the search stopping at the first safe lead. The engine lists the single 2♥ before the
# pair 2♣ 2♥; the single is safe but strands 2♣ (beaten by 2♦) and the 3s (beaten by the 4s).
# Leading the pair of 2s instead, then the pair of 3s, wins.
def test_search_backtracks_past_a_dead_end():
    line = sure_win_line(parse_cards("2h 2c 3s 3c"), parse_cards("2d 4s 4c"), ONE_DECK)
    assert line_cards(line) == [["2♣", "2♥"], ["3♠", "3♣"]]


# catches: a safe lead that strands the rest counted as a hit. The single 2♥ cannot be beaten, but
# it leaves 2♣ (beaten by 2♦) and the 3s (beaten by the 4s) with no sure line, so it is a miss.
def test_safe_lead_that_strands_the_rest_is_a_miss():
    hand = parse_cards("2h 2c 3s 3c")
    assert lead_verdict(hand, parse_cards("2d 4s 4c"), ONE_DECK, lead("2h")) is True


# catches: a hit defined as matching sure_win_line's first play. sure_win_line leads the single 2♦
# (the engine lists it first); leading the single 2♥ also wins for certain (nothing unseen beats it,
# then 2♦ goes out), so it is a hit too.
def test_other_lead_that_keeps_the_sure_win_is_a_hit():
    hand = parse_cards("2h 2d")
    unseen = parse_cards("3s 4c")
    assert line_cards(sure_win_line(hand, unseen, ONE_DECK)) != [["2♥"], ["2♦"]]
    assert lead_verdict(hand, unseen, ONE_DECK, lead("2h")) is False


# catches: unseen cards built wrong (own cards in it, a rival's hand or the played cards mixed up),
# and spots taken at follows or with too many cards. Three dev games, heuristic in every seat.
def test_spots_are_late_leads_with_every_unplayed_card_unseen():
    num_players = 4
    seed = 22
    deck_orders = select_deals(num_players, 3, seed, confirm=False)
    agents = [heuristic_agent] * num_players
    rows = []
    for deal_index in range(len(deck_orders)):
        for row in deal_lead_verdicts(deck_orders[deal_index], deal_index, num_players, agents,
                                      tuple(range(num_players)), seed, 0):
            rows.append(row)
    assert len(rows) > 0

    for row in rows:
        # A lead late in the hand, by the seat whose hand it is.
        assert len(row["hand"]) == row["cards_left"][row["seat"]]
        assert len(row["hand"]) <= MAX_SURE_WIN_CARDS
        # Unseen = every card another seat still holds: none of the net's own, none already played.
        assert set(row["hand"]).isdisjoint(row["unseen"])
        assert len(row["unseen"]) == sum(row["cards_left"]) - len(row["hand"])
        # The spot rule: one card left always goes out, so no lead can miss and it is no spot.
        assert len(row["hand"]) > 1


# catches: a beater shape left out of the fast check (a multi-run, a bomb against a run, a set of
# the same size). On random spots small enough for the full enumeration, both checks must agree
# on every lead a 6-card hand can make.
def test_fast_check_matches_full_enumeration():
    spots = 200
    max_unseen = 25
    hand_size = 6
    rng = random.Random(0)
    deck = build_deck(ONE_DECK)
    leads_checked = 0
    for _spot in range(spots):
        rng.shuffle(deck)
        hand = deck[:hand_size]
        unseen = deck[hand_size:hand_size + rng.randint(1, max_unseen)]
        for play in legal_plays(hand, ONE_DECK, None, None):
            assert cannot_be_beaten(play, unseen, ONE_DECK) == cannot_be_beaten_by_enumeration(play, unseen, ONE_DECK)
            leads_checked += 1
    assert leads_checked > 0

    # Random 6-card hands almost never hold a multi-run, so one is checked by hand: 33-44-55 is
    # beaten by the unseen 66-77-88.
    multi_run = lead("3s 3c 4s 4c 5s 5c")
    unseen_multi_run = parse_cards("6d 6h 7d 7h 8d 8h")
    assert not cannot_be_beaten_by_enumeration(multi_run, unseen_multi_run, ONE_DECK)
    assert not cannot_be_beaten(multi_run, unseen_multi_run, ONE_DECK)


# catches: spots with no way to lose counted. One card left: every lead goes out, so no spot. The
# 2s-and-3s hand: the single 2♥ strands the rest (a miss is possible), so it is a spot.
def test_spot_needs_a_lead_that_would_miss():
    lone_card = parse_cards("ah")
    assert not can_miss(lone_card, parse_cards("4d 9c"), ONE_DECK, legal_plays(lone_card, ONE_DECK, None, None))
    hand = parse_cards("2h 2c 3s 3c")
    assert can_miss(hand, parse_cards("2d 4s 4c"), ONE_DECK, legal_plays(hand, ONE_DECK, None, None))


def spot(field, deal, missed, points_lost):
    """A minimal deal_lead_verdicts row for the table tests."""
    return {"field": field, "deal": deal, "missed": missed, "points_lost": points_lost}


# catches: the miss rate averaged per deal instead of pooled over spots. Deal 0 has 3 hits, deal 1
# one miss costing 2 points: pooled 1 of 4 = 0.25 (a per-deal average would give 0.5).
def test_miss_rate_pools_spots_across_deals():
    rows = [spot("self", 0, False, 0), spot("self", 0, False, 0), spot("self", 0, False, 0), spot("self", 1, True, 2)]
    table = sure_win_table(rows, {"self": 8}, np.random.default_rng(0))
    assert table[0]["spots"] == 4
    assert table[0]["misses"] == 1
    assert table[0]["miss_rate"] == 0.25
    assert table[0]["points_lost_per_miss"] == 2
    assert table[0]["points_lost_per_1000_games"] == 250


# catches: the verdict passing when only some fields clear 0.
def test_verdict_needs_all_three_fields():
    clear = {"low": 0.01}
    not_clear = {"low": 0.0}
    two_fields = [dict(clear, field="self"), dict(clear, field="heuristic"), dict(not_clear, field="styles")]
    assert not sure_win_verdict(two_fields)
    three_fields = [dict(clear, field="self"), dict(clear, field="heuristic"), dict(clear, field="styles")]
    assert sure_win_verdict(three_fields)


# catches: the replay check keyed on the wrong turn or rng label (it would pass a different game).
def test_replay_check_matches_on_turn_and_rng_label():
    playout_rows = [{"deal": 0, "seat": 1, "turn_index": 30, "rotation": "1:mixed2", "action": "2♦"},
                    {"deal": 0, "seat": 1, "turn_index": 31, "rotation": "1:mixed2", "action": "3♠"}]
    rows = [{"deal": 0, "seat": 1, "turn_index": 30, "rng_label": "1:mixed2", "action": "2♦"},
            {"deal": 0, "seat": 1, "turn_index": 31, "rng_label": "1:mixed2", "action": "2♦"},
            {"deal": 0, "seat": 1, "turn_index": 30, "rng_label": "1:mixed0", "action": "2♦"}]
    assert replay_matches(rows, playout_rows) == (1, 2)
