"""Tests for scripts/oracle_arms/fit_temperature.py (softmax plan S2)."""

import math
import random

from oracle_arms.fit_temperature import fit_temperature

TRUE_TEMPERATURE = 0.2
DECISIONS = 3000
MOVES_PER_DECISION = 5
Q_LOW = 0.0
Q_HIGH = 1.5
SEED = 0
# The grid is about 15% per step; the fit must land within two steps of the truth.
FIT_TOLERANCE = 1.35


# catches: a likelihood read at the wrong move (index off by one, or the best move instead of the
# one played), a sign flip (fitting the smallest likelihood), or Q multiplied by T: each sends the
# fit to the grid's edge or far from the T the moves were drawn with.
def test_fit_recovers_the_temperature_moves_were_drawn_with():
    rng = random.Random(SEED)
    rows = []
    for unused_decision in range(DECISIONS):
        q_values = []
        for unused_move in range(MOVES_PER_DECISION):
            q_values.append(rng.uniform(Q_LOW, Q_HIGH))
        weights = []
        for q_value in q_values:
            weights.append(math.exp(q_value / TRUE_TEMPERATURE))
        chosen_index = rng.choices(range(MOVES_PER_DECISION), weights=weights)[0]
        rows.append({"forced": False, "q_values": q_values, "chosen_index": chosen_index})

    fitted = fit_temperature(rows)
    assert TRUE_TEMPERATURE / FIT_TOLERANCE < fitted < TRUE_TEMPERATURE * FIT_TOLERANCE
