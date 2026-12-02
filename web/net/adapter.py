"""
Turns a position the site's Node server sends into the Python Observation and legal actions that
encode_decision takes, so a net on the site sees exactly what it saw in training (stage plan
`dashboard`, piece 3).

The JS engine (web/engine) and the Python engine (src/stacker) play the same game but write it
down differently: JS stores a card as one integer id, Python as a Card(rank, suit, deck) tuple;
JS names fields in camelCase, Python in snake_case.

Plays arrive as cards only, the site's wire form: sorted card ids, or "pass" (web/PROTOCOL.md).
The adapter rebuilds each play's pattern with Python's own classify, so the encoder uses the
pattern code the net was trained with (decision log 2026-12-01). classify needs to know whether
a play leads the round, because a 6-7 run is legal only as a lead. Every play the adapter sees
was legal where it stands, and leading=True only adds the 6-7 case, so classifying every play
with leading=True gives the right pattern.
"""

from stacker.cards import Card
from stacker.game import PASS, Observation
from stacker.moves import Play
from stacker.patterns import classify

# A JS card id packs a card into bits: id = rank * 8 + suit * 2 + deck (web/engine/cards.js).
#   bit 0     deck (0 bad copy, 1 good copy)
#   bits 1-2  suit (0-3)
#   bits 3+   rank (0-12)
RANK_SHIFT = 3
SUIT_SHIFT = 1
SUIT_MASK = 3
DECK_MASK = 1


def card_from_id(card_id):
    """
    Returns the Card a JS card id stands for, as rankOf, suitOf and deckOf do in cards.js.
    card_id: int, 0 to 103.
    """
    rank = card_id >> RANK_SHIFT
    suit = (card_id >> SUIT_SHIFT) & SUIT_MASK
    deck = card_id & DECK_MASK
    return Card(rank, suit, deck)


# The wire form of a pass (web/PROTOCOL.md); a play is a list of card ids instead.
WIRE_PASS = "pass"
# Every play the adapter sees was legal where it stands, so it is classified as a lead: that only
# adds the 6-7 case, which is legal only as a lead (module docstring).
CLASSIFY_AS_LEAD = True


def action_from_wire(wire, num_decks):
    """
    Returns the Python engine's action for one play in wire form.
    wire: "pass", or a list of JS card ids. num_decks: 1 or 2, which classify needs (in 1 deck a
    quad is a bomb; in 2 decks a bomb takes 5 or more of a kind).
    A play becomes Play(cards, pattern): its Cards lowest first, in a tuple as the engine keeps
    them, and the pattern from Python's classify. Raises ValueError if the cards are not a play.
    """
    if wire == WIRE_PASS:
        return PASS

    # Sorted Cards in a tuple, so the Play equals the one legal_actions builds for the same cards.
    cards = []
    for card_id in wire:
        cards.append(card_from_id(card_id))
    cards = tuple(sorted(cards))

    # Node only sends legal actions; a play with no pattern would reach the encoder unnoticed,
    # so fail loudly instead.
    pattern = classify(cards, num_decks, CLASSIFY_AS_LEAD)
    if pattern is None:
        raise ValueError(f"not a play: {wire}")
    return Play(cards, pattern)


def adapt(observation, actions):
    """
    Turns one position from Node into what encode_decision takes.
    observation: dict, JS observe's fields with every play in wire form:
      { seat, hand: [ids], numDecks, table: [ids] or None, tableSeat, passed: [bool],
        cardsLeft: [int], finishOrder: [int], openingCard: id or None,
        history: [{ seat, action: wire }] }
    actions: list of wire actions, the legal moves in the order Node offers them.
    Returns (Observation, actions): the Python Observation, with tuples where Python's own
    observe has them, and the actions as engine actions, in the same order.
    """
    num_decks = observation["numDecks"]

    # The hand keeps the order it came in; the encoder does not depend on it.
    hand = []
    for card_id in observation["hand"]:
        hand.append(card_from_id(card_id))

    # An empty table and the opening card both arrive as JSON null, which is Python's None.
    if observation["table"] is None:
        table = None
    else:
        table = action_from_wire(observation["table"], num_decks)
    if observation["openingCard"] is None:
        opening_card = None
    else:
        opening_card = card_from_id(observation["openingCard"])

    # Python's history is (seat, action) pairs, in play order.
    history = []
    for entry in observation["history"]:
        history.append((entry["seat"], action_from_wire(entry["action"], num_decks)))

    engine_actions = []
    for wire in actions:
        engine_actions.append(action_from_wire(wire, num_decks))

    python_observation = Observation(
        seat=observation["seat"],
        hand=tuple(hand),
        num_decks=num_decks,
        table=table,
        table_seat=observation["tableSeat"],
        passed=tuple(observation["passed"]),
        cards_left=tuple(observation["cardsLeft"]),
        finish_order=tuple(observation["finishOrder"]),
        opening_card=opening_card,
        history=tuple(history),
    )
    return python_observation, engine_actions
