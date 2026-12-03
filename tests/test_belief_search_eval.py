"""
Tests for scripts/belief_search_eval.py (stage plan belief_search, stage 1 piece 5).
A tiny seeded net and dev deals only: seeds 0-2 are kept for confirm runs.
"""

import sys
from pathlib import Path

from test_evaluate_checkpoints import save_seeded_checkpoint
from test_net import DEV_SEED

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
