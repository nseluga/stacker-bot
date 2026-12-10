"""Tests for scripts/owner_probe/report.py (stage plan `specialist_levers`, stage 2b)."""

import math

import numpy as np
from owner_probe.report import FLOOR, deal_bootstrap

# Two deals with very different card counts, so a mean of per-row means differs from the
# pooled mean: deal 0 has one row of 2 cards, deal 1 one row of 8 cards.
ROW_DEALS = np.array([0, 1])
FLOOR_SCORES = (np.array([2.0, 4.0]), np.array([1.0, 6.0]), np.array([2.0, 8.0]))
OTHER_SCORES = (np.array([1.0, 2.0]), np.array([2.0, 8.0]), np.array([2.0, 8.0]))
TWIN = "twin_of_floor"
OTHER = "other"


# catches: averaging per-row means instead of pooling cards (the pooled log-loss is 6/10 = 0.6;
# a mean of row means would give 0.75), unpaired resamples (a reading identical to the floor
# must have a gap CI of exactly [0, 0]), and a gap with the wrong sign.
def test_pooled_point_and_paired_gap():
    stats = deal_bootstrap({FLOOR: FLOOR_SCORES, TWIN: FLOOR_SCORES, OTHER: OTHER_SCORES}, ROW_DEALS)

    assert math.isclose(stats[FLOOR]["log_loss"], 6.0 / 10.0)
    assert math.isclose(stats[FLOOR]["accuracy"], 7.0 / 10.0)
    assert stats[TWIN]["gap_to_floor_low"] == 0.0
    assert stats[TWIN]["gap_to_floor_high"] == 0.0
    assert math.isclose(stats[OTHER]["gap_to_floor"], 3.0 / 10.0 - 6.0 / 10.0)
