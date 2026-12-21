"""
Fitting the softmax play model's temperature (decision log 2026-12-20, softmax plan S2).

The soft play model says a player picks each legal move with chance proportional to
exp(Q(move) / T), Q from the guesser's net. For a set of a player's real decisions, the
log-likelihood of T is the sum over decisions of log P(the move actually played); the T with
the highest sum is the maximum-likelihood T, the one that best describes how loosely that player
follows the net. One number, so it is found by scanning a grid of T values.
"""

import numpy as np

from oracle_arms.cheating_search import soft_log_odds_from_q

# The T grid: log-spaced, since T sets a ratio of chances (exp of Q gaps / T), from nearly
# "always the top move" (Q gaps of 0.05 points are 10 in logs at T 0.005) to nearly uniform
# (Q spans about 2 points; at T 2 that is a factor e between best and worst).
TEMPERATURE_MIN = 0.005
TEMPERATURE_MAX = 2.0
TEMPERATURE_STEPS = 40
TEMPERATURE_GRID = np.geomspace(TEMPERATURE_MIN, TEMPERATURE_MAX, TEMPERATURE_STEPS)


def softmax_log_likelihood(rows, temperature):
    """
    The log-likelihood of temperature on rows: the sum over decisions with a choice of
    log softmax(Q / temperature) at the move played.
    rows: decision rows (stacker.decision_table.decision_row) with q_values (the guesser's net)
      and chosen_index. Forced turns (one legal move) are skipped: their chance is 1 at any T.
    Returns a float (higher is a better fit).
    """
    total = 0.0
    for row in rows:
        if row["forced"]:
            continue
        total = total + soft_log_odds_from_q(row["q_values"], temperature)[row["chosen_index"]]
    return total


def fit_temperature(rows):
    """The grid T with the highest softmax_log_likelihood on rows."""
    best_temperature = None
    best_log_likelihood = None
    for temperature in TEMPERATURE_GRID:
        log_likelihood = softmax_log_likelihood(rows, temperature)
        if best_log_likelihood is None or log_likelihood > best_log_likelihood:
            best_temperature = float(temperature)
            best_log_likelihood = log_likelihood
    return best_temperature
