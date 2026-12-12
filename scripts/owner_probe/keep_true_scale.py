"""
Places an owner predictor on the honest-search keep_true curve (stage plan `specialist_levers`,
stage 2c piece 9 and the prediction-ceiling follow-up; decision log 2026-12-11 Findings).

The curve's x-axis is keep_true p, an artificial knob: each unseen card stays with its true owner
with probability p, and the rest are pooled and dealt back by count. A real predictor has no p;
it gives each unseen card a probability per owner. Both are put on one scale by asking the same
question: on average, how much probability goes to the true owner?

- Knob p: a kept card is right for sure; a pooled card lands with its true owner by chance, at
  rate n_owner / N (that owner's share of the unseen cards). Averaged over cards that chance is u,
  so the knob gives p + (1 - p) u.
- Predictor: m, its mean probability on the true owner over the same cards.

Setting m = p + (1 - p) u and solving gives the equivalent keep_true p_eq = (m - u) / (1 - u).
The count floor gives each card exactly n_owner / N, so u is the floor's own mean probability and
the floor reads p_eq = 0; a predictor that is always sure and right reads p_eq = 1.

Known limit: this matches the two per card. Search plays whole guessed deals, so equal p_eq is an
approximation; a predictor near the threshold is checked with the paired search eval itself.
"""

import numpy as np


def keep_true_equivalent(card_losses, floor_card_losses, unseen):
    """
    The keep_true value that matches a predictor's mean probability on the true owner.
    card_losses [N, C]: the predictor's -log P(true owner) per row and card grid cell.
    floor_card_losses [N, C]: the same for the card-count floor (fit.floor_card_scores).
    unseen [N, C]: 1 on unseen cards, 0 elsewhere; only unseen cells are averaged.
    Returns (m, u, p_eq), floats: the predictor's mean P(true owner), the floor's (= the chance a
    pooled card lands right), and p_eq = (m - u) / (1 - u).
    """
    unseen_cells = unseen > 0
    # Losses are -log p, so exp(-loss) is the probability itself. The mean is over probabilities,
    # not log-probabilities: the knob's hit rate is a probability.
    predictor_probabilities = np.exp(-card_losses[unseen_cells])
    floor_probabilities = np.exp(-floor_card_losses[unseen_cells])

    mean_true_probability = predictor_probabilities.mean()
    chance_hit_rate = floor_probabilities.mean()
    p_equivalent = (mean_true_probability - chance_hit_rate) / (1.0 - chance_hit_rate)
    return mean_true_probability, chance_hit_rate, p_equivalent
