"""Tests for the softmax plan's pre-registered rules (soft_tuning_report S3, soft_eval_report S4)."""

import pytest

from oracle_arms.soft_eval_report import paired_differences, s4_passes
from oracle_arms.soft_tuning_report import choose_temperature, s3_passes


# catches: the worst T chosen instead of the best, or a bar read the wrong way round (CI low > 0
# where CI high >= 0 is the rule, or the reverse), which would pass a guesser the rule fails.
def test_rules_choose_the_best_temperature_and_read_each_bar_the_right_way():
    assert choose_temperature({0.063: 0.55, 0.126: 0.61, 0.252: 0.58}) == 0.126

    assert s3_passes(0.01, 0.0)[0] is True        # (b) holds at exactly 0: not worse
    assert s3_passes(-0.01, 0.05)[0] is False      # (a) fails: mixed CI low not above 0
    assert s3_passes(0.02, -0.001)[0] is False     # (b) fails: soft clearly worse on ε 0.25

    assert s4_passes(0.001, 0.002, 0.0) is True
    assert s4_passes(0.0, 0.02, 0.05) is False     # heuristic gain CI reaches 0: no clear gain
    assert s4_passes(0.01, 0.02, -0.001) is False  # soft clearly worse than hard on ε 0.25


# catches: soft and hard paired by row position instead of deal, or deals one side lacks dropped.
def test_paired_differences_pair_by_deal_and_refuse_mismatched_deals():
    assert paired_differences({1: 0.5, 0: 0.0}, {0: 0.25, 1: 0.0}) == [-0.25, 0.5]
    with pytest.raises(ValueError):
        paired_differences({0: 0.0}, {1: 0.0})
