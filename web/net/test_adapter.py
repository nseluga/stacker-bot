"""
Checks that the adapter turns the site's JS positions into the same Python objects the Python
engine builds itself.
"""

import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from adapter import action_from_wire, adapt, card_from_id
from stacker.cards import CONFIGS, Card, SUIT_LETTERS, build_deck, deal_from_order
from stacker.game import PASS, HandState, apply_action, legal_actions, new_hand, observe, play_out
from stacker.patterns import MIN_RUN_RANKS, RUN, SEVEN, SIX

# Two decks hold every card id the site can send: 0 to 103.
ALL_DECKS = 2
# The site offers nets at 4-player, 1-deck tables only.
NUM_PLAYERS = 4
ONE_DECK = 1
# The dev seed; never the test seeds 0-2. Three hands give 215 decisions, 923 legal actions.
DEV_SEED = 10
NUM_HANDS = 3
# The JS card id layout (web/engine/cards.js), written out here independently of the adapter:
# id = rank * 8 + suit * 2 + deck.
IDS_PER_RANK = 8
IDS_PER_SUIT = 2
WIRE_PASS = "pass"
# The Node script that prints the server's sidecar message at each fixture decision, and the
# fixture hands it replays.
WEB_DIR = Path(__file__).resolve().parent.parent
DUMP_SCRIPT = WEB_DIR / "net" / "dump_sidecar_messages.js"
FIXTURE = WEB_DIR / "fixtures" / f"hands_{NUM_PLAYERS}p.json"


def id_from_card(card):
    return card.rank * IDS_PER_RANK + card.suit * IDS_PER_SUIT + card.deck


def wire_from_action(action):
    """
    The wire form JS sends for an engine action: "pass", or the play's card ids, ascending.
    """
    if action == PASS:
        return WIRE_PASS
    card_ids = []
    for card in action.cards:
        card_ids.append(id_from_card(card))
    return sorted(card_ids)


def legal_action_lists(num_hands, seed):
    """
    Plays num_hands 4-player hands with random moves and returns every decision's legal actions,
    as the Python engine built them: a list of lists.
    """
    recorded = []

    # A random agent that also records what it was offered.
    def recording_agent(observation, actions, rng):
        recorded.append(actions)
        return rng.choice(actions)

    rng = random.Random(seed)
    for hand in range(num_hands):
        state = new_hand(NUM_PLAYERS, rng)
        play_out(state, [recording_agent] * NUM_PLAYERS, rng)
    return recorded


def test_card_ids_match_python_card_order():
    """
    Converts ids 0 to 103 in order and compares them with Python's full 2-deck list, which
    build_deck returns in game order.
    catches: a wrong shift or mask, or rank, suit and deck bits swapped; any of these breaks
    either a card's value or the order.
    """
    python_deck = build_deck(ALL_DECKS)

    converted = []
    for card_id in range(len(python_deck)):
        converted.append(card_from_id(card_id))

    assert converted == python_deck


def test_wire_actions_round_trip_on_real_hands():
    """
    Writes every legal action of a few real hands in wire form, converts it back with
    action_from_wire, and checks it equals the engine's own action, pattern included.
    The ids go in highest first, so the check does not lean on the wire arriving sorted.
    catches: cards left unsorted or in a list, classify given the wrong deck count or arguments.
    """
    action_lists = legal_action_lists(NUM_HANDS, DEV_SEED)

    passes_seen = 0
    multi_card_plays_seen = 0
    for actions in action_lists:
        for action in actions:
            if action == PASS:
                wire = WIRE_PASS
            else:
                wire = list(reversed(wire_from_action(action)))
            assert action_from_wire(wire, ONE_DECK) == action
            if action == PASS:
                passes_seen += 1
            elif len(action.cards) > 1:
                multi_card_plays_seen += 1

    # The data must reach the cases the test is for.
    assert passes_seen > 0
    assert multi_card_plays_seen > 0


def test_six_seven_lead_classifies_as_run():
    """
    A 6-7 is a run only when it leads. Random hands may never lead one, so check it directly.
    catches: classify called with leading=False, which returns no pattern for a 6-7.
    """
    six_of_spades = Card(SIX, SUIT_LETTERS.index("s"))
    seven_of_spades = Card(SEVEN, SUIT_LETTERS.index("s"))
    six_seven = [id_from_card(six_of_spades), id_from_card(seven_of_spades)]

    play = action_from_wire(six_seven, ONE_DECK)

    assert play.pattern.kind == RUN
    assert play.pattern.num_ranks == MIN_RUN_RANKS


def node_messages():
    """
    Runs the Node dump script and returns its messages, one dict per fixture decision, in hand
    and step order. Skips the test when node is not installed.
    """
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    output = subprocess.run(
        ["node", str(DUMP_SCRIPT)], capture_output=True, text=True, check=True
    ).stdout

    messages = []
    for line in output.splitlines():
        messages.append(json.loads(line))
    return messages


def test_node_messages_match_python_replay():
    """
    Replays the 4-player fixture hands in Python and checks that, at every decision, the message
    Node builds for the same position adapts to exactly Python's own Observation and legal actions.
    Equal Observations give equal encodings, since encode_decision is a fixed function of them.
    catches: a JS field the adapter reads under the wrong name, null handled wrong, history out of
    order or with wrong seats, a JS wire-format slip, legal actions in a different order (the net's
    index would then point at the wrong move).
    """
    messages = node_messages()
    with open(FIXTURE) as fixture_file:
        hands = json.load(fixture_file)["hands"]
    num_decks = CONFIGS[NUM_PLAYERS].num_decks

    # The fixture stores cards as ids; map them back with the test's own id_from_card, not the
    # adapter's card_from_id, so the replay does not lean on the code under test.
    card_of_id = {}
    for card in build_deck(num_decks):
        card_of_id[id_from_card(card)] = card

    decisions = 0
    empty_tables_seen = 0
    played_tables_seen = 0
    opening_cards_seen = 0
    finishes_seen = 0
    for hand in hands:
        deck_order = []
        for card_id in hand["deck_order"]:
            deck_order.append(card_of_id[card_id])
        dealt = deal_from_order(deck_order, NUM_PLAYERS)
        state = HandState(
            dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside
        )

        # Same order as the Node script: compare before the move, then play the fixture's pick.
        history = []
        for step in hand["steps"]:
            message = messages[decisions]
            observation = observe(state, history)
            actions = legal_actions(state)
            assert adapt(message["observation"], message["actions"]) == (observation, actions)

            if observation.table is None:
                empty_tables_seen += 1
            else:
                played_tables_seen += 1
            if observation.opening_card is not None:
                opening_cards_seen += 1
            if len(observation.finish_order) > 0:
                finishes_seen += 1

            history.append((step["seat"], actions[step["pick"]]))
            apply_action(state, actions[step["pick"]])
            decisions += 1

    # Node sent one message per decision, no more.
    assert len(messages) == decisions
    # The data must reach every kind of field value the adapter converts.
    assert empty_tables_seen > 0
    assert played_tables_seen > 0
    assert opening_cards_seen > 0
    assert finishes_seen > 0
