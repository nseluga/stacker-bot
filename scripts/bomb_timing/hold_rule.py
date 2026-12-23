"""
Rules that change when a player may bomb (stage plan `bomb_timing`, piece B2).

The hold rule makes the net keep its bomb until the hand is nearly over: until the closest rival, or the
net itself after the bomb, has only a few cards left. The always-bomb rule does the opposite and is the
sanity check. Both wrap a normal player and step in only where the rule forbids its move, so a hand in
which the rule never matters is played exactly as before.
"""

from error_tests.common import quad_ranks, top_move_index

from stacker.game import PASS
from stacker.patterns import BOMB

# The three kinds of move open to a player holding four of a kind.
BOMBED = "bombed"
BROKE_UP = "broke up the four"
HELD = "held the four"


def move_kind(hand, action):
    """
    What a move does with four of a kind in hand: plays a bomb (BOMBED), uses some of the four in
    another play (BROKE_UP), or leaves it whole (HELD: a pass or a play of other cards).
    """
    if action == PASS:
        return HELD
    if action.pattern.kind == BOMB:
        return BOMBED
    four_ranks = quad_ranks(hand)
    for card in action.cards:
        if card.rank in four_ranks:
            return BROKE_UP
    return HELD


def closest_rival_cards(observation):
    """The fewest cards held by any other player who is still in the hand."""
    fewest = None
    for seat, cards_left in enumerate(observation.cards_left):
        # A player who has gone out is no longer a threat.
        if seat == observation.seat or cards_left == 0:
            continue
        if fewest is None or cards_left < fewest:
            fewest = cards_left
    return fewest


def allowed_moves(observation, actions, card_limit, keep_four):
    """
    The moves the hold rule leaves open, as a list of indexes into actions (never empty).
    card_limit: a bomb is allowed once the closest rival has this many cards or fewer, or the player
      itself would after playing it.
    keep_four: True puts the same limit on plays that break up the four.
    """
    every_move = list(range(len(actions)))
    if closest_rival_cards(observation) <= card_limit:
        return every_move

    allowed = []
    for index, action in enumerate(actions):
        kind = move_kind(observation.hand, action)
        limited = kind == BOMBED or (kind == BROKE_UP and keep_four)
        if not limited:
            allowed.append(index)
        # This also lets every move that empties the hand through: it leaves 0 cards.
        elif len(observation.hand) - len(action.cards) <= card_limit:
            allowed.append(index)

    # The player must move, so a rule that blocks everything blocks nothing.
    if len(allowed) == 0:
        return every_move
    return allowed


def best_allowed_action(q_scorer, observation, actions, allowed):
    """The action with the highest Q among the allowed indexes. q_scorer(observation, actions) -> Q per action."""
    def is_allowed(index):
        return index in allowed

    q_values = q_scorer(observation, actions)
    return actions[top_move_index({"q_values": q_values}, is_allowed)]


def holding_agent(normal_agent, q_scorer, card_limit, keep_four, observation, actions, rng):
    """
    Plays as normal_agent does, except where the hold rule forbids its move: then the allowed move with
    the highest Q. The caller binds the first four arguments with functools.partial.
    normal_agent is always asked first, so rng moves on exactly as in the normal game and the other
    players' random draws stay the same.
    """
    action = normal_agent(observation, actions, rng)
    allowed = allowed_moves(observation, actions, card_limit, keep_four)
    if actions.index(action) in allowed:
        return action
    return best_allowed_action(q_scorer, observation, actions, allowed)


def always_bomb_agent(normal_agent, q_scorer, observation, actions, rng):
    """Bombs whenever a bomb is legal (the one with the highest Q), and otherwise plays as normal_agent does."""
    action = normal_agent(observation, actions, rng)
    bombs = []
    for index, candidate in enumerate(actions):
        if move_kind(observation.hand, candidate) == BOMBED:
            bombs.append(index)
    if len(bombs) == 0:
        return action
    return best_allowed_action(q_scorer, observation, actions, bombs)
