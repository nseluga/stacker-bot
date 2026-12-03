"""
Tests for scripts/belief_search_eval.py (stage plan belief_search, stage 1 piece 5).
A tiny seeded net and dev deals only: seeds 0-2 are kept for confirm runs.
"""

import sys
from pathlib import Path

from test_evaluate_checkpoints import save_seeded_checkpoint
from test_net import DEV_SEED

from stacker.agents import greedy_agent

# scripts/ is not a package, and the script imports its neighbours by name, so the folder goes on
# the import path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import belief_search_eval  # noqa: E402

# No net keys, so the loader builds the control net; 4 players, the dev net's format.
TINY_RUN_CONFIG = {"players": 4}
# k = 1 keeps the test fast; two deals are enough to split into two chunks.
TEST_SAMPLES_PER_MOVE = 1
FIRST_CHUNK = [0]
SECOND_CHUNK = [1]
# Deals for the seating test: a few, so every rotation is checked more than once.
SEATING_DEALS = [0, 1, 2]
# The seat search holds at rotation 0 (SEARCH_SEATS = (0,)), moved one seat on per rotation.
SEARCH_SEAT_AT_ROTATION_ZERO = 0
NUM_PLAYERS = 4


def test_chunks_score_like_one_run(tmp_path):
    """
    Scoring deals 0 and 1 as two chunks must give exactly what one chunk of both gives.
    catches: a deal renumbered inside its chunk (its cards or rotation rngs shift, so it is
    replayed with other luck); a search log shared between chunks or dropped.
    """
    checkpoint_path = str(save_seeded_checkpoint(tmp_path))

    def play(deal_indices):
        task = (checkpoint_path, TINY_RUN_CONFIG, TEST_SAMPLES_PER_MOVE, "cpu", deal_indices, DEV_SEED)
        return belief_search_eval.play_deal_chunk_with_search_seat(task)

    whole = play(FIRST_CHUNK + SECOND_CHUNK)
    first = play(FIRST_CHUNK)
    second = play(SECOND_CHUNK)

    assert first["differences"] + second["differences"] == whole["differences"]
    assert first["search_log"] + second["search_log"] == whole["search_log"]
    # Search played at least one turn with a choice, so the log check is not vacuous.
    assert len(whole["search_log"]) > 0


def test_search_sits_in_one_seat_per_rotation(tmp_path, monkeypatch):
    """
    Replaces search and the raw net with spies that both play greedy and record the seat they
    act for. With the same agent in both roles, every paired difference must be exactly 0.0, and
    in rotation r search must act for seat r only.
    catches: a wrong field share (the difference is no longer 0); search and the raw net swapped
    (search then holds three seats a rotation); the raw net replaced by search (four seats).
    """
    checkpoint_path = str(save_seeded_checkpoint(tmp_path))

    # Each call records (role, seat, whether a hand starts here). A hand's first decision sees
    # an empty history, so a new rotation starts at every call with no history.
    calls = []

    def search_spy(net, history_window, samples_per_move, device, search_log, observation, actions, rng):
        calls.append(("search", observation.seat, len(observation.history) == 0))
        return greedy_agent(observation, actions, rng)

    def raw_net_spy(net, history_window, observation, actions, rng):
        calls.append(("raw", observation.seat, len(observation.history) == 0))
        return greedy_agent(observation, actions, rng)

    # The worker builds its agents from these module names, so the spies take their place.
    monkeypatch.setattr(belief_search_eval, "search_agent", search_spy)
    monkeypatch.setattr(belief_search_eval, "checkpoint_agent", raw_net_spy)

    task = (checkpoint_path, TINY_RUN_CONFIG, TEST_SAMPLES_PER_MOVE, "cpu", SEATING_DEALS, DEV_SEED)
    result = belief_search_eval.play_deal_chunk_with_search_seat(task)

    # Equal agents: search's mean points equal the field share exactly.
    for difference in result["differences"]:
        assert difference == 0.0

    # Split the calls into hands, then collect the seats search acted for in each hand.
    search_seats_per_hand = []
    for role, seat, hand_starts in calls:
        if hand_starts:
            search_seats_per_hand.append(set())
        if role == "search":
            search_seats_per_hand[-1].add(seat)

    # Hands run deal by deal, rotation 0 to 3 within a deal.
    assert len(search_seats_per_hand) == len(SEATING_DEALS) * NUM_PLAYERS
    for hand in range(len(search_seats_per_hand)):
        rotation = hand % NUM_PLAYERS
        expected_seat = (SEARCH_SEAT_AT_ROTATION_ZERO + rotation) % NUM_PLAYERS
        assert search_seats_per_hand[hand] == {expected_seat}
