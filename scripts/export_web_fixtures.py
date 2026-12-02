"""
Exports rule fixtures for the web app's JS copy of the engine (web/engine/).

The web app is a software add-on, not research: nothing here is evidence. The rules exist twice
(Python engine, JS port); these fixtures are the guard. web/test/parity.test.js replays every
hand below through the JS engine and fails on the first difference.

Run from the repo root:
    uv run python scripts/export_web_fixtures.py
Output: web/fixtures/hands_<n>p.json (one per config) and web/fixtures/cases_<d>d.json.
Re-running must produce byte-identical files (CI checks `git diff --exit-code web/fixtures`).

Hands are stored as their shuffled deck order, never as a seed: random.shuffle is not guaranteed
stable across Python versions, and the JS side has no Mersenne Twister. The seeds below only say
how the orders were drawn. They start at 1000: seeds 0-2 are reserved for confirm runs, and the
frozen test deals are never opened here.

A card is written as one integer, rank * 8 + suit * 2 + deck, so integer order is card order.
"""

import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from stacker.agents import greedy_agent  # noqa: E402
from stacker.cards import CONFIGS, build_deck, deal_from_order  # noqa: E402
from stacker.game import PASS, HandState, apply_action, legal_actions, observe, points  # noqa: E402
from stacker.moves import one_rank_plays, run_plays  # noqa: E402
from stacker.patterns import beats, classify  # noqa: E402

OUT_DIR = REPO_ROOT / "web" / "fixtures"

SEED_BASE = 1000
HANDS_PER_AGENT = 30  # per config: 30 all-random hands + 30 all-greedy hands
CASE_HANDS = 150  # hands sampled per deck count for the classify / beats cases
SUBSETS_PER_HAND = 12
BEATS_PAIRS = 4000
BOMB_CASE_RANKS = (0, 5, 12)  # 3, 8 and 2: a low, a middle and the top rank
SMALLEST_BOMB_CASE = 4  # 4 of a kind: a bomb with 1 deck, still a plain set with 2


def card_id(card):
    """A card as one integer; integer order equals the game's card order."""
    return card.rank * 8 + card.suit * 2 + card.deck


def ids(cards):
    """Cards as a list of integer ids, in the order given."""
    card_ids = []
    for card in cards:
        card_ids.append(card_id(card))
    return card_ids


def hands_json(hands):
    """Every seat's cards as integer ids."""
    all_hands = []
    for hand in hands:
        all_hands.append(ids(hand))
    return all_hands


def action_json(action):
    if action == PASS:
        return PASS
    else:
        return ids(action.cards)


def pattern_json(pattern):
    if pattern is None:
        return None
    return {
        "kind": pattern.kind,
        "group_size": pattern.group_size,
        "num_ranks": pattern.num_ranks,
        "top_card": card_id(pattern.top_card),
    }


def state_json(state):
    """
    The public part of a HandState after a move. The cards in each hand are checked through the
    legal lists at every step and through end_hands when the hand is over.
    """
    if state.table is None:
        table = None
    else:
        table = ids(state.table.cards)
    if state.opening_card is None:
        opening_card = None
    else:
        opening_card = card_id(state.opening_card)
    cards_left = []
    for hand in state.hands:
        cards_left.append(len(hand))
    return {
        "turn": state.turn,
        "table": table,
        "table_seat": state.table_seat,
        "passed": list(state.passed),
        "finish_order": list(state.finish_order),
        "cards_left": cards_left,
        "opening_card": opening_card,
    }


def export_hand(num_players, seed, use_greedy):
    """Plays one hand with the same agent in every seat and records every decision."""
    rng = random.Random(seed)
    deck_order = build_deck(CONFIGS[num_players].num_decks)
    rng.shuffle(deck_order)
    dealt = deal_from_order(list(deck_order), num_players)
    state = HandState(
        dealt.hands, CONFIGS[num_players].num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside
    )

    start = state_json(state)
    start["hands"] = hands_json(state.hands)
    start["aside"] = ids(state.aside)

    steps = []
    trace = []
    while state.turn is not None:
        actions = legal_actions(state)
        # Greedy's choice is recorded at every decision, also in the random hands, so the JS
        # greedy bot is checked on far more positions than greedy play alone reaches.
        greedy_index = actions.index(greedy_agent(observe(state, trace), actions, rng))
        if use_greedy:
            pick = greedy_index
        else:
            pick = rng.randrange(len(actions))
        seat = state.turn
        trace.append((seat, actions[pick]))
        apply_action(state, actions[pick])
        legal = []
        for action in actions:
            legal.append(action_json(action))
        steps.append(
            {
                "seat": seat,
                "legal": legal,
                "pick": pick,
                "greedy": greedy_index,
                "after": state_json(state),
            }
        )
    if use_greedy:
        agent_name = "greedy"
    else:
        agent_name = "random"
    return {
        "seed": seed,
        "agent": agent_name,
        "deck_order": ids(deck_order),
        "start": start,
        "steps": steps,
        "end_hands": hands_json(state.hands),
        "points": points(state),
    }


def same_rank_groups(num_decks):
    """
    Hand-built one-rank groups of every size from 4 up to all copies of the rank, at a low, a
    middle and the top rank, each taken from the low end and the high end of the rank's cards.
    Random hands almost never hold these, so without them the bomb rules (2 decks: 5 to 8 of a
    kind, and a bigger bomb beats a smaller one) would go unchecked.
    """
    deck = build_deck(num_decks)
    groups = []
    for rank in BOMB_CASE_RANKS:
        rank_cards = []
        for card in deck:
            if card.rank == rank:
                rank_cards.append(card)
        for size in range(SMALLEST_BOMB_CASE, len(rank_cards) + 1):
            groups.append(rank_cards[:size])
            if size < len(rank_cards):
                groups.append(rank_cards[-size:])
    return groups


def export_cases(num_decks, seed):
    """Classify cases (legal shapes plus random subsets) and beats cases for one deck count."""
    rng = random.Random(seed)
    # The 17-card configs: the most shapes per hand.
    if num_decks == 1:
        num_players = 3
    else:
        num_players = 6
    classify_cases = []
    patterns = []
    # Bomb-sized groups first; every pair of them is also compared below.
    built_patterns = []
    for cards in same_rank_groups(num_decks):
        for leading in (True, False):
            pattern = classify(cards, num_decks, leading)
            classify_cases.append({"cards": ids(cards), "leading": leading, "pattern": pattern_json(pattern)})
        built_patterns.append(pattern)
        patterns.append(pattern)
    for _ in range(CASE_HANDS):
        deck = build_deck(num_decks)
        rng.shuffle(deck)
        hand = deal_from_order(deck, num_players).hands[0]
        candidates = one_rank_plays(hand) + run_plays(hand, True)
        picked = rng.sample(candidates, min(len(candidates), SUBSETS_PER_HAND))
        for _ in range(SUBSETS_PER_HAND):
            picked.append(sorted(rng.sample(hand, rng.randint(1, 6))))
        for cards in picked:
            for leading in (True, False):
                pattern = classify(cards, num_decks, leading)
                classify_cases.append({"cards": ids(cards), "leading": leading, "pattern": pattern_json(pattern)})
                if pattern is not None:
                    patterns.append(pattern)

    # Half the pairs share a shape (so top cards decide), half are any two patterns.
    by_shape = {}
    for pattern in patterns:
        by_shape.setdefault(pattern[:3], []).append(pattern)
    shapes = sorted(by_shape)
    beats_cases = []
    for new in built_patterns:
        for previous in built_patterns:
            beats_cases.append({"new": pattern_json(new), "previous": pattern_json(previous), "beats": beats(new, previous)})
    for index in range(BEATS_PAIRS):
        if index % 2 == 0:
            bucket = by_shape[rng.choice(shapes)]
            new, previous = rng.choice(bucket), rng.choice(bucket)
        else:
            new, previous = rng.choice(patterns), rng.choice(patterns)
        beats_cases.append({"new": pattern_json(new), "previous": pattern_json(previous), "beats": beats(new, previous)})
    # The whole deck with each card's fields and printed name, so the JS card packing, deck
    # builder and card names are checked too (hands only carry the integers).
    deck = []
    for card in build_deck(num_decks):
        deck.append({"id": card_id(card), "rank": card.rank, "suit": card.suit, "deck": card.deck, "text": str(card)})
    return {"num_decks": num_decks, "deck": deck, "classify": classify_cases, "beats": beats_cases}


def write_json(path, data):
    path.write_text(json.dumps(data, separators=(",", ":"), sort_keys=True) + "\n")
    print(f"{path.relative_to(REPO_ROOT)}  {path.stat().st_size / 1e6:.2f} MB")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for num_players in sorted(CONFIGS):
        hands = []
        for index in range(2 * HANDS_PER_AGENT):
            seed = SEED_BASE + num_players * 100 + index
            hands.append(export_hand(num_players, seed, use_greedy=index >= HANDS_PER_AGENT))
        write_json(OUT_DIR / f"hands_{num_players}p.json", {"num_players": num_players, "hands": hands})
    for num_decks in (1, 2):
        write_json(OUT_DIR / f"cases_{num_decks}d.json", export_cases(num_decks, SEED_BASE + 9000 + num_decks))


if __name__ == "__main__":
    main()
