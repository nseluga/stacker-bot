"""
Gate for the compiled sampling loop of the heuristic (stacker.fast_beat_chance): it must play
exactly as the Python loop does, since the heuristic is the fixed opponent every net is scored against.
"""

import random

import pytest

from stacker import fast_beat_chance
from stacker.cards import CONFIGS
from stacker.game import new_hand, play_out
from stacker.heuristic import heuristic_agent

DEV_SEED = 11


@pytest.mark.parametrize("num_players", sorted(CONFIGS))
def test_compiled_loop_plays_the_same_hands_as_python(monkeypatch, num_players):
    # catches: any difference in the shuffle, the dealing, or what beats a play; and random numbers
    # drawn or put back wrongly, which would change every later draw. The hand's own rng also feeds
    # the heuristic, so its state at the end covers every estimate made on the way.
    fast_beat_chance.compile_library()
    library = fast_beat_chance.load_library()
    assert library is not None

    played = []
    for loaded_library in (None, library):
        monkeypatch.setattr(fast_beat_chance, "LIBRARY", loaded_library)
        rng = random.Random(DEV_SEED)
        agents = [heuristic_agent] * num_players
        trace, seat_points = play_out(new_hand(num_players, rng), agents, rng)
        played.append((trace, seat_points, rng.getstate()))
    assert played[0] == played[1]
