"""
Gates for src/stacker/arms.py (stage plan specialist_explore, stage 5 pieces 7a-7b): end scores
read from a deals file, and the arm rule's three known-answer cases.
"""

import csv
import random

from test_net import DEV_SEED

from stacker.arms import CANDIDATE, LOSES, TIE, arm_verdict, end_scores, paired_seed_gaps

# Enough deals for a tight interval; the bootstrap stays under a second.
NUM_DEALS = 200
# The control seeds sit at fixed offsets from one another, per deal: a band 0.2 wide.
CONTROL_OFFSETS = (0.0, 0.1, 0.2)
# The hand-written deals file: 4 checkpoints, 2 deals, greedy rows at a value far from any mean.
FILE_CHECKPOINTS = (0, 10, 20, 30)
NAMED_CHECKPOINTS = [10, 20, 30]
NUM_FILE_DEALS = 2
DEAL_STEP = 100
OTHER_FIELD_VALUE = -1000.0
# Per-deal spread shared by every run (deal luck), near the measured per-deal SD (0.23-0.36).
DEAL_SPREAD = 0.3
# Each arm's own per-deal noise: small, so the interval has width but stays tight.
ARM_NOISE = 0.01
# Arm offsets for the three known answers: above the best seed, below the worst seed, and
# above the band's mean (0.1) but below the best seed (0.2).
CLEAR_WIN_OFFSET = 0.3
CLEAR_LOSS_OFFSET = -0.1
BETWEEN_OFFSET = 0.15


def test_end_scores_average_the_named_checkpoints_of_one_field(tmp_path):
    # catches: averaging every checkpoint in the file, mixing fields, or averaging across deals.
    path = tmp_path / "run_deals.csv"
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["checkpoint", "field", "deal_index", "difference"])
        for checkpoint in FILE_CHECKPOINTS:
            for deal_index in range(NUM_FILE_DEALS):
                # Each value says where it came from: deal 1 is DEAL_STEP more than deal 0.
                value = checkpoint + DEAL_STEP * deal_index
                writer.writerow([checkpoint, "heuristic", deal_index, value])
                writer.writerow([checkpoint, "greedy", deal_index, OTHER_FIELD_VALUE])

    # Checkpoints 10, 20, 30: deal 0 averages 20, deal 1 averages 120. Greedy rows are -1000,
    # so mixing fields would show.
    assert end_scores(path, "heuristic", NAMED_CHECKPOINTS) == [20.0, 120.0]


def known_band():
    """The 3 control seeds' end scores: shared per-deal noise plus each seed's offset."""
    rng = random.Random(DEV_SEED)
    base = []
    for _ in range(NUM_DEALS):
        base.append(rng.gauss(0.0, DEAL_SPREAD))
    control_scores = []
    for offset in CONTROL_OFFSETS:
        seed_scores = []
        for value in base:
            seed_scores.append(value + offset)
        control_scores.append(seed_scores)
    return base, control_scores


def test_verdict_known_answers():
    base, control_scores = known_band()
    noise_rng = random.Random(DEV_SEED + 1)

    def arm_at(offset):
        # Arm = shared noise + offset + a little noise of its own, so the interval has width.
        scores = []
        for value in base:
            scores.append(value + offset + noise_rng.gauss(0.0, ARM_NOISE))
        return scores

    # catches: a rule that never says candidate. Arm 0.3 clears every seed (best is 0.2).
    label, mean, low, high = arm_verdict(
        arm_at(CLEAR_WIN_OFFSET), control_scores, random.Random(DEV_SEED)
    )
    assert label == CANDIDATE
    assert low > 0

    # catches: a wrong sign in the mirrored test. Arm -0.1 is under every seed (worst is 0).
    label, mean, low, high = arm_verdict(
        arm_at(CLEAR_LOSS_OFFSET), control_scores, random.Random(DEV_SEED)
    )
    assert label == LOSES
    assert high < 0

    # catches: condition (b) dropped. Arm 0.15 beats the band's mean (0.1) on the interval,
    # but not the best seed (0.2): a tie.
    label, mean, low, high = arm_verdict(
        arm_at(BETWEEN_OFFSET), control_scores, random.Random(DEV_SEED)
    )
    assert low > 0
    assert label == TIE


# The width rule's known answer: every arm seed sits exactly this far above its own base seed.
PAIRED_GAP = 0.3
PAIRED_SEEDS = (20, 21, 23)
PAIRED_TOLERANCE = 1e-9


def test_paired_seed_gaps_pair_by_seed_not_by_position():
    # catches: arm and base paired by list position instead of by seed (the arm dict is built
    # in another order, so positional pairing gives gaps 0.5, 0.2, 0.2, not 0.3 each); a wrong
    # seed-level mean or interval (zero noise: both must be exactly the gap).
    deal_rng = random.Random(DEV_SEED)
    deal_luck = []
    for _ in range(NUM_DEALS):
        deal_luck.append(deal_rng.gauss(0.0, DEAL_SPREAD))
    base_by_seed = {}
    for seed, offset in zip(PAIRED_SEEDS, CONTROL_OFFSETS):
        scores = []
        for luck in deal_luck:
            scores.append(luck + offset)
        base_by_seed[seed] = scores
    arm_by_seed = {}
    for seed in (23, 20, 21):
        scores = []
        for base_score in base_by_seed[seed]:
            scores.append(base_score + PAIRED_GAP)
        arm_by_seed[seed] = scores

    seed_rows, mean, ci_low, ci_high, passed = paired_seed_gaps(
        arm_by_seed, base_by_seed, random.Random(f"{DEV_SEED}:paired")
    )

    for row in seed_rows:
        assert abs(row["gap"] - PAIRED_GAP) < PAIRED_TOLERANCE
    assert abs(mean - PAIRED_GAP) < PAIRED_TOLERANCE
    assert abs(ci_low - PAIRED_GAP) < PAIRED_TOLERANCE
    assert abs(ci_high - PAIRED_GAP) < PAIRED_TOLERANCE
    assert passed


# Seeds whose gaps differ: training luck that only the seed level of the interval can see.
SPREAD_GAPS = (0.1, 0.2, 0.6)


def test_paired_seed_interval_widens_with_seed_spread():
    # catches: the seed level dropped (seeds held fixed, deals resampled only), which gives an
    # interval about as narrow as one seed's while the seeds' gaps lie 0.5 apart.
    noise_rng = random.Random(f"{DEV_SEED}:spread")
    base_by_seed = {}
    arm_by_seed = {}
    for seed, gap in zip(PAIRED_SEEDS, SPREAD_GAPS):
        base_scores = []
        arm_scores = []
        for _ in range(NUM_DEALS):
            base_score = noise_rng.gauss(0.0, DEAL_SPREAD)
            base_scores.append(base_score)
            arm_scores.append(base_score + gap + noise_rng.gauss(0.0, ARM_NOISE))
        base_by_seed[seed] = base_scores
        arm_by_seed[seed] = arm_scores

    seed_rows, _, ci_low, ci_high, _ = paired_seed_gaps(
        arm_by_seed, base_by_seed, random.Random(f"{DEV_SEED}:spread-bootstrap")
    )

    widest_seed_interval = 0.0
    for row in seed_rows:
        widest_seed_interval = max(widest_seed_interval, row["ci_high"] - row["ci_low"])
    assert ci_high - ci_low > widest_seed_interval
