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
from owner_probe.fit import fit_owner_probe, floor_card_scores
from owner_probe.labels import NOT_UNSEEN
from owner_probe.report import BOOTSTRAP_SEED, FLOOR, reading_inputs

from stacker.style_profiles import CI_HIGH_PERCENT, CI_LOW_PERCENT, draw_deals


# Calibration bins: equal-width slices of the stated probability, 0-0.1 up to 0.9-1.
NUM_CALIBRATION_BINS = 10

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


def resampled_keep_true(card_losses, floor_card_losses, unseen, row_deals, times_picked):
    """
    p_eq recomputed on each bootstrap resample of whole deals.
    card_losses, floor_card_losses, unseen [T, C]: as keep_true_equivalent, over T rows.
    row_deals int [T]: the deal of each row. times_picked int [R, D]: from draw_deals, how often
    each of the D deals (sorted ids of the deals present in row_deals) is in each of R resamples.
    Returns float [R]: p_eq of each resample. Two calls with the same times_picked use the same
    resampled deals, so their difference is a paired difference.
    """
    # Per deal: summed P(true owner) for the predictor and the floor, and the unseen cards.
    # Only unseen cells count; the zeros elsewhere would add exp(0) = 1 each.
    _, deal_of_row = np.unique(row_deals, return_inverse=True)
    num_deals = times_picked.shape[1]
    unseen_cells = unseen > 0
    predictor_row_sums = np.where(unseen_cells, np.exp(-card_losses), 0.0).sum(axis=1)
    floor_row_sums = np.where(unseen_cells, np.exp(-floor_card_losses), 0.0).sum(axis=1)
    row_cards = unseen_cells.sum(axis=1)
    deal_predictor = np.bincount(deal_of_row, weights=predictor_row_sums, minlength=num_deals)
    deal_floor = np.bincount(deal_of_row, weights=floor_row_sums, minlength=num_deals)
    deal_cards = np.bincount(deal_of_row, weights=row_cards, minlength=num_deals)

    # m and u come from the same resampled deals, so a lucky draw moves both together and p_eq
    # is a paired quantity; separate draws would widen its CI for no reason.
    resampled_cards = times_picked @ deal_cards
    resampled_m = (times_picked @ deal_predictor) / resampled_cards
    resampled_u = (times_picked @ deal_floor) / resampled_cards
    return (resampled_m - resampled_u) / (1.0 - resampled_u)


def keep_true_with_ci(card_losses, floor_card_losses, unseen, row_deals, times_picked):
    """
    keep_true_equivalent with a 95% CI from resampling whole deals.
    card_losses, floor_card_losses, unseen [T, C]: as keep_true_equivalent, over T test rows.
    row_deals int [T]: the deal of each row. times_picked int [R, D]: from draw_deals, how often
    each of the D deals (sorted deal ids) is in each of R resamples.
    Returns dict: mean_true_probability, chance_hit_rate, p_equivalent, and p_equivalent_low,
    p_equivalent_high.
    """
    mean_true_probability, chance_hit_rate, p_equivalent = keep_true_equivalent(card_losses, floor_card_losses, unseen)
    resampled_p = resampled_keep_true(card_losses, floor_card_losses, unseen, row_deals, times_picked)
    p_low, p_high = np.percentile(resampled_p, [CI_LOW_PERCENT, CI_HIGH_PERCENT])

    return {
        "mean_true_probability": float(mean_true_probability),
        "chance_hit_rate": float(chance_hit_rate),
        "p_equivalent": float(p_equivalent),
        "p_equivalent_low": float(p_low),
        "p_equivalent_high": float(p_high),
    }


def keep_true_summary(rows, reading_names):
    """
    Refits the named owner-probe readings (same split and grids as report.probe_summary) and
    places each on the keep_true scale.
    rows: the collected .npz. reading_names: names from report.reading_inputs, e.g. raw, state.
    Returns dict reading name -> keep_true_with_ci's dict plus accuracy (argmax hit rate on the
    test cards, to check the refit against summary.json) and calibration (calibration_table);
    the floor is always included, with accuracy but no calibration (its odds are n_j / N).
    """
    labels = rows["labels"]
    cards_left = rows["cards_left"]
    deals = rows["deal"]

    # Every reading shares one seeded split, so one set of test rows and one bootstrap draw
    # serve them all: the floor is scored once on those rows.
    test_rows = None
    floor_losses = None
    unseen = None
    times_picked = None
    summary = {}
    for name, features, nonlinear in reading_inputs(rows):
        if name not in reading_names:
            continue
        result = fit_owner_probe(features, labels, cards_left, deals, nonlinear=nonlinear)

        if test_rows is None:
            test_rows = result["test_rows"]
            test_labels = labels[test_rows]
            floor_losses, floor_correct = floor_card_scores(cards_left[test_rows], test_labels)
            unseen = (test_labels != NOT_UNSEEN).astype(np.float64)
            num_test_deals = len(np.unique(deals[test_rows]))
            times_picked = draw_deals(num_test_deals, np.random.default_rng(BOOTSTRAP_SEED))
            floor_stats = keep_true_with_ci(floor_losses, floor_losses, unseen, deals[test_rows], times_picked)
            floor_stats["accuracy"] = float(floor_correct.sum() / unseen.sum())
            summary[FLOOR] = floor_stats
        assert np.array_equal(result["test_rows"], test_rows)

        stats = keep_true_with_ci(result["card_losses"], floor_losses, unseen, deals[test_rows], times_picked)
        stats["accuracy"] = float(result["card_correct"].sum() / unseen.sum())
        # p_eq trusts the stated probabilities; the table shows whether they come true as stated.
        stats["calibration"] = calibration_table(result["test_probabilities"], test_labels, cards_left[test_rows])
        summary[name] = stats
        print(f"{name}: m {stats['mean_true_probability']:.4f}, u {stats['chance_hit_rate']:.4f}, "
              f"p_eq {stats['p_equivalent']:.4f} [{stats['p_equivalent_low']:.4f}, {stats['p_equivalent_high']:.4f}], "
              f"accuracy {stats['accuracy']:.4f}")
    return summary


def calibration_table(probabilities, labels, cards_left):
    """
    Reliability table: does a stated P(owner j) of q come true about q of the time?
    Every (unseen card, rival with cards left) pair is one guess, true when that rival owns the
    card; a rival with no cards left is skipped (its P is 0 and it is never the owner, a free hit).
    probabilities float [T, C, O]: P(owner j) per cell and rival. labels int [T, C]: the true
    owner, NOT_UNSEEN on other cells. cards_left int [T, O].
    Returns a list of NUM_CALIBRATION_BINS dicts (bin_low, bin_high, guesses, mean_stated,
    share_true); mean_stated and share_true are nan for an empty bin.
    """
    num_owners = probabilities.shape[2]
    unseen_cells = labels != NOT_UNSEEN
    # Guesses [T, C, O]: an unseen card paired with a rival who still holds cards.
    rival_has_cards = cards_left > 0
    is_guess = unseen_cells[:, :, None] & rival_has_cards[:, None, :]
    # True when rival j is the card's owner; labels on seen cells never match a rival index.
    owner_index = np.arange(num_owners)
    came_true = labels[:, :, None] == owner_index[None, None, :]

    stated = probabilities[is_guess]
    outcomes = came_true[is_guess]
    # Bin index 0..NUM_CALIBRATION_BINS-1; a stated 1.0 goes in the top bin.
    bin_of_guess = np.floor(stated * NUM_CALIBRATION_BINS).astype(int)
    bin_of_guess = np.minimum(bin_of_guess, NUM_CALIBRATION_BINS - 1)

    table = []
    for bin_index in range(NUM_CALIBRATION_BINS):
        in_bin = bin_of_guess == bin_index
        guesses = int(in_bin.sum())
        if guesses > 0:
            mean_stated = float(stated[in_bin].mean())
            share_true = float(outcomes[in_bin].mean())
        else:
            mean_stated = float("nan")
            share_true = float("nan")
        table.append({
            "bin_low": bin_index / NUM_CALIBRATION_BINS,
            "bin_high": (bin_index + 1) / NUM_CALIBRATION_BINS,
            "guesses": guesses,
            "mean_stated": mean_stated,
            "share_true": share_true,
        })
    return table
