"""Tests for field_move_probabilities in scripts/oracle_arms/cheating_search.py (stage 2c piece 12a)."""

import random

import oracle_arms.cheating_search as cheating_search
from oracle_arms.cheating_search import field_move_probabilities, noisy_specialist

EPSILON = 0.25
NUM_DRAWS = 20000
TOLERANCE = 0.01
DRAW_SEED = 0
# Stub Q values per turn. The 4-move turn ties moves 0 and 2 for top: the field keeps the lower
# index first, so move 0 is top and move 2 is 2nd (a tie at the top is the one that changes odds).
# The 2-move turn has no 3rd move; the forced turn has one.
FOUR_MOVE_Q = [0.9, 0.1, 0.9, 0.5]
TWO_MOVE_Q = [0.2, 0.7]
FORCED_Q = [0.3]


# catches: the likelihood drifting from the field that actually plays: the 2-move turn giving
# the 2nd move only epsilon / 2, wrong ranks taking the noise, a tie broken differently than
# the field, or a forced move not read as certain.
def test_odds_match_the_noisy_field_draws(monkeypatch):
    for q_values in (FOUR_MOVE_Q, TWO_MOVE_Q, FORCED_Q):
        actions = []
        for index in range(len(q_values)):
            actions.append("move" + str(index))

        def stub_q(net, history_window, observation, candidate_actions, q_values=q_values):
            return q_values

        monkeypatch.setattr(cheating_search, "net_q_values", stub_q)
        probabilities = field_move_probabilities(None, None, None, actions, EPSILON)

        agent = noisy_specialist(None, None, EPSILON)
        rng = random.Random(DRAW_SEED)
        counts = [0] * len(actions)
        for _draw in range(NUM_DRAWS):
            counts[actions.index(agent(None, actions, rng))] += 1

        for index in range(len(actions)):
            assert abs(counts[index] / NUM_DRAWS - probabilities[index]) < TOLERANCE
