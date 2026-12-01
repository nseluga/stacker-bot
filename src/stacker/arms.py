"""
Stage 5 (exploration arms) scoring: the rule that labels an arm against the control band
(stage plan specialist_explore, "Rule"; decision log 2026-11-22, "the rule by which a result
counts").

- end_scores reads one run's per-deal results (the _deals.csv evaluate_checkpoints.py writes) and
  gives each deal its paired difference averaged over the run's last checkpoints, with the deal
  indices, so runs are matched deal by deal, never by list position.
- arm_verdict compares an arm's end scores with the 3 control seeds' on the same deals and labels
  the arm candidate, loses or tie. A winner is a candidate whose second seed is also a candidate;
  the caller makes that call from two verdicts.
- paired_seed_gaps is the width rule (decision log 2026-11-26): an arm against a base with the
  same seeds, each seed paired with its own, over seeds and deals.

The label is exploration only: it is not a claim, and Nate picks winners from the graphs.
"""

import csv
import statistics

from stacker.evaluate import BOOTSTRAP_RESAMPLES, QUANTILE_STEPS, bootstrap_ci

# The labels arm_verdict gives.
CANDIDATE = "candidate"
LOSES = "loses"
TIE = "tie"


def end_scores(deals_csv, field, checkpoints):
    """
    Each deal's paired difference against one field, averaged over the named checkpoints.
    deals_csv: path to a <run>_eval_..._deals.csv, rows (checkpoint, field, deal_index,
      difference).
    field: the field column to read, e.g. "heuristic".
    checkpoints: the updates-done numbers to average, e.g. the last 3 at or before arm length.
      Passed in, not taken from the file: the 300M control is read at arm length, so its last
      3 checkpoints in the file are not the ones that count.
    Returns (deal_indices, scores): two lists in deal_index order, scores[i] the end score of
      deal deal_indices[i]. The callers check the indices match before pairing two runs.
    Raises ValueError if a named checkpoint is missing, or if the checkpoints do not all hold the
    same deals.
    """
    # difference_by_checkpoint[checkpoint][deal_index] = difference, for the field asked for.
    difference_by_checkpoint = {}
    for checkpoint in checkpoints:
        difference_by_checkpoint[checkpoint] = {}
    with open(deals_csv) as file:
        for row in csv.DictReader(file):
            checkpoint = int(row["checkpoint"])
            if row["field"] == field and checkpoint in difference_by_checkpoint:
                deal_index = int(row["deal_index"])
                difference_by_checkpoint[checkpoint][deal_index] = float(row["difference"])

    # Every named checkpoint must have scored the same deals, or a deal's mean would mix
    # different numbers of checkpoints.
    first_deals = None
    for checkpoint in checkpoints:
        deals = set(difference_by_checkpoint[checkpoint])
        if not deals:
            raise ValueError(f"{deals_csv}: no {field!r} rows for checkpoint {checkpoint}")
        if first_deals is None:
            first_deals = deals
        elif deals != first_deals:
            raise ValueError(f"{deals_csv}: checkpoint {checkpoint} holds different deals")

    # Per deal, the mean over checkpoints: deal d's end score.
    deal_indices = sorted(first_deals)
    scores = []
    for deal_index in deal_indices:
        total = 0.0
        for checkpoint in checkpoints:
            total += difference_by_checkpoint[checkpoint][deal_index]
        scores.append(total / len(checkpoints))
    return deal_indices, scores


def same_deals_scores(arm, others):
    """
    Checks every run scored the same deals as the arm, then returns the bare score lists.
    arm: (deal_indices, scores) from end_scores; others: a list of such pairs.
    Returns (arm_scores, other_scores): a list of floats and a list of lists, all in the same
      deal order, so position i is the same deal in every list.
    Raises ValueError if any run's deal indices differ from the arm's.
    """
    arm_deals, arm_scores = arm
    other_scores = []
    for deals, scores in others:
        if deals != arm_deals:
            raise ValueError("runs were not scored on the same deals")
        other_scores.append(scores)
    return arm_scores, other_scores


def arm_verdict(arm, controls, rng):
    """
    Labels an arm against the control band (the stage plan's rule).
    arm: (deal_indices, scores) from end_scores.
    controls: list of the control seeds' (deal_indices, scores) pairs (3 seeds).
    rng: a random.Random for the bootstrap; the caller names it from the seed, so a label
      replays.
    Returns (label, mean, ci_low, ci_high): label is CANDIDATE, LOSES or TIE; the other three are
      the mean and 95% bootstrap interval over deals of [arm - mean of the control seeds].
      Positive means the arm is stronger.
    Raises ValueError if any control seed's deal indices differ from the arm's.

    candidate: interval low > 0, and the arm's end score is above every control seed's.
    loses: the mirror: interval high < 0, and the arm's end score is below every control seed's.
    tie: anything else; the control setting stays.
    The interval removes deal luck (every net plays the same deals). It does not see training
    luck, so the end score must also clear every single control seed (decision log 2026-11-22).
    """
    arm_scores, control_scores = same_deals_scores(arm, controls)
    num_deals = len(arm_scores)

    # Per deal: the arm minus the mean of the control seeds on that same deal.
    differences = []
    for deal_index in range(num_deals):
        control_total = 0.0
        for seed_scores in control_scores:
            control_total += seed_scores[deal_index]
        control_mean = control_total / len(control_scores)
        differences.append(arm_scores[deal_index] - control_mean)
    mean, ci_low, ci_high = bootstrap_ci(differences, rng)

    # A run's end score: its mean over deals.
    arm_end = sum(arm_scores) / num_deals
    control_ends = []
    for seed_scores in control_scores:
        control_ends.append(sum(seed_scores) / num_deals)

    if ci_low > 0 and arm_end > max(control_ends):
        label = CANDIDATE
    elif ci_high < 0 and arm_end < min(control_ends):
        label = LOSES
    else:
        label = TIE
    return label, mean, ci_low, ci_high


def paired_seed_gaps(arm_by_seed, base_by_seed, rng):
    """
    The width rule (decision log 2026-11-26; Nate, 2026-12-01): is the arm better than the base
    when each seed is paired with the same seed of the base?
    arm_by_seed, base_by_seed: {seed: (deal_indices, scores) from end_scores}. The same seeds
      on both sides, every run on the same deals.
    rng: a random.Random, so the intervals replay.
    Returns (seed_rows, mean, ci_low, ci_high, passed):
      seed_rows: one dict per seed in seed order: seed, gap (mean over deals of arm - base),
        ci_low, ci_high (95% bootstrap over deals).
      mean: the gaps' mean, every seed weighted equally.
      ci_low, ci_high: its 95% interval from a two-level bootstrap over seeds, then deals.
      passed: ci_low > 0 (Nate, 2026-12-01: the seed-level interval clears 0).
    Raises ValueError if the seeds differ between the sides or a pair's deal indices differ.

    Why two levels: an interval over deals alone treats the seeds as fixed, so it misses
    training luck, the bigger noise here. Each resample draws the seeds with replacement, then
    the deals within each drawn seed, and averages; the spread of those averages is the interval
    (the stratified bootstrap over runs of Agarwal et al. 2021, with deals inside each run).
    With 3 seeds only 10 seed mixes exist, so the interval is coarse.
    """
    if sorted(arm_by_seed) != sorted(base_by_seed):
        raise ValueError(f"arm seeds {sorted(arm_by_seed)} != base seeds {sorted(base_by_seed)}")

    # Per seed: arm minus base on each deal, paired by the seed key, never by list position.
    differences_by_seed = {}
    seed_rows = []
    for seed in sorted(arm_by_seed):
        arm_scores, paired_base = same_deals_scores(arm_by_seed[seed], [base_by_seed[seed]])
        base_scores = paired_base[0]
        differences = []
        for deal_index in range(len(arm_scores)):
            differences.append(arm_scores[deal_index] - base_scores[deal_index])
        differences_by_seed[seed] = differences
        gap, gap_low, gap_high = bootstrap_ci(differences, rng)
        seed_rows.append({"seed": seed, "gap": gap, "ci_low": gap_low, "ci_high": gap_high})

    gaps = []
    for row in seed_rows:
        gaps.append(row["gap"])
    mean = sum(gaps) / len(gaps)

    # Two-level bootstrap: seeds with replacement, then deals with replacement in each.
    seeds = sorted(differences_by_seed)
    resample_means = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        drawn_seeds = rng.choices(seeds, k=len(seeds))
        total = 0.0
        for seed in drawn_seeds:
            differences = differences_by_seed[seed]
            drawn_deals = rng.choices(differences, k=len(differences))
            total += sum(drawn_deals) / len(drawn_deals)
        resample_means.append(total / len(drawn_seeds))
    cut_points = statistics.quantiles(resample_means, n=QUANTILE_STEPS, method="inclusive")
    ci_low = cut_points[0]
    ci_high = cut_points[-1]
    return seed_rows, mean, ci_low, ci_high, ci_low > 0
