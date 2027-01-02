"""
Reads the move-attention arm against base at 100M samples, and applies the arm's rule (stage plan
generalist_explore, section 4, "Arm: each legal move attends to all tokens").

Both trained on the same seeds and the same number of samples, and played the same 300 dev deals of
each config, from every seat and with every seating of the opponents. A score is points per hand
above an equal share, averaged over the five saves from 84M to 100M; the six configs count equally.

Rule, on the blend table: the arm wins if the 95% interval of its gap to base is all above 0 and it
is ahead at 4 or more of the 5 saves. The other two tables are for information only.

Limits: one training seed each. The interval covers luck in the deals, not luck in training.

Run from the repo root, after scripts/score_arms_mixed_tables.py --set move-attention:
    PYTHONPATH=src .venv/bin/python scripts/read_move_attention.py
Output: results/generalist_explore/move_attention.json
"""

import json

import score_arms_mixed_tables as scoring
from evaluate_agents import RESULTS_ROOT, git_state
from read_arms_mixed_tables import beats_base, interval_of
from read_base_against_mlp import compare, point_scores
from read_config_scores import interval_text
from read_round2_extra_saves import config_average
from run_transformer_arms import MLP_RUN, SLUG

OUTPUT_NAME = "move_attention.json"
SAVES = scoring.ARM_CHECKPOINTS
MLP_SAVES = scoring.MLP_CHECKPOINTS


def read_table(table):
    """
    The arm at one table. Returns a dict: score, minus_base and minus_mlp, each with mean, low and
    high. minus_base also has gap_at_each_save, a list of five floats, oldest save first.
    """
    arm_scores = point_scores(scoring.MOVE_ATTENTION_ARM, SAVES, SAVES, table)
    base_scores = point_scores(scoring.BASE_ARM, SAVES, SAVES, table)
    mlp_scores = point_scores(MLP_RUN, MLP_SAVES, MLP_SAVES, table)
    minus_base = compare(arm_scores, base_scores, f"{table}|move attention|base")
    minus_base["gap_at_each_save"] = []
    for save in SAVES:
        arm_mean = config_average(
            point_scores(scoring.MOVE_ATTENTION_ARM, SAVES, (save,), table)
        )
        base_mean = config_average(point_scores(scoring.BASE_ARM, SAVES, (save,), table))
        minus_base["gap_at_each_save"].append(arm_mean - base_mean)
    return {
        "score": interval_of(arm_scores, f"{table}|move attention"),
        "minus_base": minus_base,
        "minus_mlp": compare(arm_scores, mlp_scores, f"{table}|move attention|MLP"),
    }


def main():
    """Prints the three tables, applies the rule to blend, and saves it all."""
    tables = {}
    for table in scoring.scoring_set("move-attention")[1]:
        tables[table] = read_table(table)
        gap_texts = []
        for save_gap in tables[table]["minus_base"]["gap_at_each_save"]:
            gap_texts.append(f"{save_gap:+.3f}")
        print(f"{table}: {interval_text(tables[table]['score'])}")
        print(f"  minus base: {interval_text(tables[table]['minus_base'])}")
        print(f"  minus base at each save: {' '.join(gap_texts)}")
        print(f"  minus the MLP: {interval_text(tables[table]['minus_mlp'])}")
    wins = beats_base(tables[scoring.BLEND_TABLE]["minus_base"])
    print(f"by the rule, move attention takes base's place: {wins}")

    commit, uncommitted_changes = git_state()
    record = {
        "tables": tables,
        "deciding_table": scoring.BLEND_TABLE,
        "takes_bases_place": wins,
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
