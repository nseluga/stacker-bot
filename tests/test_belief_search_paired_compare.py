"""
Tests for scripts/belief_search_paired_compare.py (stage plan belief_search, stage 2 piece 3).
"""

import csv
import sys
from pathlib import Path

# scripts/ is not a package, and the script imports its neighbours by name, so the folder goes on
# the import path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from belief_search_paired_compare import paired_difference_on_shared_deals  # noqa: E402

# Two made-up evals, rows out of deal order. Only deals 0 and 2 are in both: deal 1 is k=2 only,
# deal 5 is k=1 only. Gaps on the shared deals: deal 0, 1.0 - 0.5 = 0.5; deal 2, 0.5 - 0.25 = 0.25.
FIRST_K = 2
SECOND_K = 1
FIRST_K_ROWS = [(2, 0.5), (0, 1.0), (1, 0.0)]
SECOND_K_ROWS = [(2, 0.25), (5, 9.0), (0, 0.5)]
EXPECTED_SHARED_DEALS = [0, 2]
EXPECTED_MEAN = 0.375


def write_deals_file(path, samples_per_move, rows):
    """Writes a _deals.csv as belief_search_eval.py does; rows are (deal_index, difference)."""
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["samples_per_move", "deal_index", "difference"])
        for deal_index, difference in rows:
            writer.writerow([samples_per_move, deal_index, difference])


def test_pairs_by_deal_on_shared_deals_only(tmp_path):
    """
    A known answer: the gap is first k minus second k, on deals 0 and 2 only.
    catches: pairing by row order instead of deal_index, counting a deal only one k played, and
    the wrong sign (second minus first).
    """
    first_file = tmp_path / "first_deals.csv"
    second_file = tmp_path / "second_deals.csv"
    write_deals_file(first_file, FIRST_K, FIRST_K_ROWS)
    write_deals_file(second_file, SECOND_K, SECOND_K_ROWS)

    shared_deals, mean, _ci_low, _ci_high = paired_difference_on_shared_deals(
        [first_file, second_file], FIRST_K, SECOND_K
    )

    assert shared_deals == EXPECTED_SHARED_DEALS
    assert mean == EXPECTED_MEAN
