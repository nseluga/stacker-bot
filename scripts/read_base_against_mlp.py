"""
Reads base, the transformer that goes on, against the MLP at the same sample counts, and applies the
quitting rule (stage plan generalist_explore, section 4, "Two fairer tables, and base to 300M").

Both played the same 300 dev deals of each config, from every seat and with every seating of the
opponents. A score is points per hand above an equal share. It is averaged over two saves at 20M to
80M samples and over five at 100M and 300M, and the six configs count equally.

Quitting rule, on the blend table, base minus the MLP:
    clearly behind at 100M      it goes on to 600M only if the gap at 300M is at most half as large
    not clearly behind at 100M  it goes on only if it is not clearly behind at 300M either
"Clearly behind" means the whole 95% interval is below 0.

Also read: width 256 and 8 layers against base on blend. An arm clearly behind base there is not
considered again.

Limits: one training seed each. The intervals cover luck in the deals, not luck in training.

Run from the repo root, after scripts/score_arms_mixed_tables.py --set families. The 300M point is
left out until --set long-base is scored too, and the early points until --set history is:
    PYTHONPATH=src .venv/bin/python scripts/read_base_against_mlp.py
Output: results/generalist_explore/base_against_mlp.json
"""

import json

import score_arms_mixed_tables as scoring
from evaluate_agents import RESULTS_ROOT, git_state
from read_arms_mixed_tables import interval_of
from read_config_scores import interval_text, paired_gaps
from read_generalist_pilot import read_scores
from run_transformer_arms import MLP_RUN, SLUG

from stacker.cards import CONFIGS
from stacker.sealed import config_name

OUTPUT_NAME = "base_against_mlp.json"
BASE = "base"
MLP = "MLP"
LAST_POINT = "300M"
RULE_POINT = "100M"
# At 300M the gap may be at most this share of the gap at 100M.
GAP_SHARE_ALLOWED = 0.5

# Where the nets of each point of the curve are: {point: {player: (run, the checkpoints its score
# file holds, the checkpoints of this point)}}. The first four points are pairs of saves.
ROUND_2_EARLY = scoring.ROUND_2_EARLY_CHECKPOINTS
MLP_EARLY = scoring.MLP_EARLY_CHECKPOINTS
POINTS = {
    "20M": {
        BASE: (
            scoring.ROUND_1_BASE_ARM, scoring.ROUND_1_EARLY_CHECKPOINTS,
            scoring.ROUND_1_EARLY_CHECKPOINTS,
        ),
        MLP: (MLP_RUN, MLP_EARLY, MLP_EARLY[0:2]),
    },
    "40M": {
        BASE: (scoring.BASE_ARM, ROUND_2_EARLY, ROUND_2_EARLY[0:2]),
        MLP: (MLP_RUN, MLP_EARLY, MLP_EARLY[2:4]),
    },
    "60M": {
        BASE: (scoring.BASE_ARM, ROUND_2_EARLY, ROUND_2_EARLY[2:4]),
        MLP: (MLP_RUN, MLP_EARLY, MLP_EARLY[4:6]),
    },
    "80M": {
        BASE: (scoring.BASE_ARM, ROUND_2_EARLY, ROUND_2_EARLY[4:6]),
        MLP: (MLP_RUN, MLP_EARLY, MLP_EARLY[6:8]),
    },
    RULE_POINT: {
        BASE: (scoring.BASE_ARM, scoring.ARM_CHECKPOINTS, scoring.ARM_CHECKPOINTS),
        MLP: (MLP_RUN, scoring.MLP_CHECKPOINTS, scoring.MLP_CHECKPOINTS),
    },
    LAST_POINT: {
        BASE: (
            scoring.LONG_BASE_ARM, scoring.LONG_BASE_CHECKPOINTS, scoring.LONG_BASE_CHECKPOINTS
        ),
        MLP: (MLP_RUN, scoring.MLP_LONG_CHECKPOINTS, scoring.MLP_LONG_CHECKPOINTS),
    },
}
ALL_POINTS = tuple(POINTS)
# The early points were not scored at the transformer table.
POINTS_BY_TABLE = {
    scoring.BLEND_TABLE: ALL_POINTS,
    scoring.TRANSFORMERS_TABLE: (RULE_POINT, LAST_POINT),
    scoring.NETS_TABLE: ALL_POINTS,
}


def passes_quitting_rule(gap_at_100, gap_at_300):
    """
    True if base goes on to 600M samples. Each gap: base minus the MLP on blend, a dict of mean,
    low and high.
    """
    if gap_at_100["high"] < 0:
        # Both gaps are below 0, so "at most half as large" means above half of the first.
        return gap_at_300["mean"] >= GAP_SHARE_ALLOWED * gap_at_100["mean"]
    else:
        return gap_at_300["high"] >= 0


def point_scores(run, file_checkpoints, checkpoints, table):
    """
    One net's score on every deal of every config, averaged over the named checkpoints.
    file_checkpoints: all the checkpoints its score file holds.
    Returns {number of players: list of floats, one per deal}.
    """
    scores = {}
    for num_players in sorted(CONFIGS):
        path = scoring.scores_path(run, table, num_players, file_checkpoints)
        scores[num_players] = read_scores(
            path, f"mixed-{table}", checkpoints, scoring.NUM_DEALS
        )
    return scores


def compare(scores, other_scores, label):
    """
    The first net minus the second, deal by deal. Both as point_scores returns.
    Returns a dict: mean, low, high, and by_config with the mean gap of each config.
    """
    gaps = {}
    by_config = {}
    for num_players in sorted(CONFIGS):
        gaps[num_players] = paired_gaps(scores[num_players], other_scores[num_players])
        by_config[config_name(num_players)] = sum(gaps[num_players]) / len(gaps[num_players])
    gap = interval_of(gaps, label)
    gap["by_config"] = by_config
    return gap


def is_scored(point, table):
    """True if every score file of this point at this table is there."""
    for run, file_checkpoints, _checkpoints in POINTS[point].values():
        for num_players in CONFIGS:
            if not scoring.scores_path(run, table, num_players, file_checkpoints).exists():
                return False
    return True


def read_curve(table):
    """
    Base and the MLP at every point scored at one table.
    Returns {point: {base: score, MLP: score, "gap": base minus the MLP}}.
    """
    curve = {}
    for point in POINTS_BY_TABLE[table]:
        # The rule needs only 100M and 300M, and the early points are scored last. So a point that
        # has no scores yet is left out, and does not hold up the rule.
        if point != RULE_POINT and not is_scored(point, table):
            print(f"{table}: {point} is not scored yet")
            continue
        scores = {}
        curve[point] = {}
        for player, (run, file_checkpoints, checkpoints) in POINTS[point].items():
            scores[player] = point_scores(run, file_checkpoints, checkpoints, table)
            curve[point][player] = interval_of(scores[player], f"{table}|{point}|{player}")
        curve[point]["gap"] = compare(scores[BASE], scores[MLP], f"{table}|{point}|gap")
    return curve


def read_arms(table):
    """
    The 3e-4 arms at 100M samples at one table: {arm: {"score", "minus_base", "minus_mlp"}}.
    Base's own entry has None for minus_base.
    """
    arm_saves = scoring.ARM_CHECKPOINTS
    base_scores = point_scores(scoring.BASE_ARM, arm_saves, arm_saves, table)
    mlp_scores = point_scores(MLP_RUN, scoring.MLP_CHECKPOINTS, scoring.MLP_CHECKPOINTS, table)
    readings = {}
    for arm in scoring.RESCORED_ARMS:
        scores = point_scores(arm, arm_saves, arm_saves, table)
        readings[arm] = {
            "score": interval_of(scores, f"{table}|{arm}"),
            "minus_base": None,
            "minus_mlp": compare(scores, mlp_scores, f"{table}|{arm}|MLP"),
        }
        if arm != scoring.BASE_ARM:
            readings[arm]["minus_base"] = compare(scores, base_scores, f"{table}|{arm}|base")
    return readings


def main():
    """Prints the curves and the arms, applies the rule once 300M is scored, and saves it all."""
    curves = {}
    for table in POINTS_BY_TABLE:
        curves[table] = read_curve(table)
        print(f"{table}: base, the MLP, base minus the MLP")
        for point, reading in curves[table].items():
            print(
                f"  {point}: {interval_text(reading[BASE])}, {interval_text(reading[MLP])}, "
                f"{interval_text(reading['gap'])}"
            )

    arms = {}
    for table in (scoring.BLEND_TABLE, scoring.TRANSFORMERS_TABLE):
        arms[table] = read_arms(table)
        print(f"{table}, arms at 100M: minus base, minus the MLP")
        for arm, reading in arms[table].items():
            if reading["minus_base"] is not None:
                print(
                    f"  {arm}: {interval_text(reading['minus_base'])}, "
                    f"{interval_text(reading['minus_mlp'])}"
                )
    not_behind_base = []
    for arm, reading in arms[scoring.BLEND_TABLE].items():
        if reading["minus_base"] is not None and reading["minus_base"]["high"] >= 0:
            not_behind_base.append(arm)
    print(f"arms not clearly behind base on blend: {not_behind_base}")

    blend_curve = curves[scoring.BLEND_TABLE]
    goes_on = None
    if LAST_POINT in blend_curve:
        goes_on = passes_quitting_rule(
            blend_curve[RULE_POINT]["gap"], blend_curve[LAST_POINT]["gap"]
        )
        print(f"by the quitting rule, base goes on to 600M: {goes_on}")
    else:
        print("the quitting rule waits for the 300M scores")

    commit, uncommitted_changes = git_state()
    record = {
        "curves": curves,
        "arms_at_100M": arms,
        "arms_not_clearly_behind_base": not_behind_base,
        "base_goes_on_to_600M": goes_on,
        "deals_per_config": scoring.NUM_DEALS,
        "deal_seed": scoring.DEAL_SEED,
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
    }
    output_path = RESULTS_ROOT / SLUG / OUTPUT_NAME
    with open(output_path, "w") as file:
        json.dump(record, file, indent=2)
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
