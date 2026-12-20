"""Tests for scripts/oracle_arms/confirm_report.py (cutoff dial, Dial 6)."""

import pytest

from oracle_arms.confirm_report import pooled_gaps


# catches: pooling that is not per deal (e.g. nets matched by row position after a reorder, or
# deals one net lacks silently dropped), which would pair different deals across nets.
def test_pooled_gaps_average_per_deal_and_refuse_mismatched_deals():
    net_a = {0: 0.0, 1: 1.0}
    net_b = {1: 0.5, 0: 1.0}
    assert pooled_gaps([net_a, net_b]) == [0.5, 0.75]
    with pytest.raises(ValueError):
        pooled_gaps([net_a, {0: 0.0}])
