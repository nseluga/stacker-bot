"""
Reads the ExIt arm by the rule set before it was scored (decision log 2026-12-25, "ExIt reading").

Three nets were scored on the same 2,000 dev deals at four tables: the ExIt arm, its control (the
same start and seed, plain self-play) and the 300M net both started from. ExIt spends hours on
play-outs, so the control is read twice: after the same number of training rows (120M), and after
the same training hours (180M rows).

A trained net's score on a deal is its average over 3 checkpoints. The 300M net has one checkpoint.
Every comparison is paired: the same deal gives one gap, and whole deals are resampled for the 95%
interval.

  read_net      one net's score on every deal, at each table and averaged over the four.
  gap_with_ci   one net minus another on the same deals.
  read_verdict  the rule: promising, unclear or not promising.

Run from the repo root:
    PYTHONPATH=src .venv/bin/python scripts/exit_reading.py
Input: the *_eval_dev_n2000_seed50_*_deals.csv files of the three runs in results/specialist/runs/.
Output: results/specialist/checks/exit_reading.json
"""

import json
import random
import statistics

from evaluate_agents import RESULTS_ROOT

from stacker.arms import end_scores
from stacker.evaluate import bootstrap_ci

RUNS_DIR = RESULTS_ROOT / "specialist" / "runs"
OUTPUT_PATH = RESULTS_ROOT / "specialist" / "checks" / "exit_reading.json"

SAVED_DEALS = 2000
DEAL_SEED = 50

EXIT_RUN = "4p1d_dmc_teapot_a24_u37500_seed24_exit"
CONTROL_RUN = "4p1d_dmc_teapot_a24_u56250_seed24_exit-control"
START_RUN = "4p1d_dmc_teapot_a24_u93750_seed20_width1024-adam-lr3e-4"

EXIT = "exit"
CONTROL_EQUAL_ROWS = "control equal rows"
CONTROL_EQUAL_HOURS = "control equal hours"
START = "300M"

# A checkpoint's number is the updates done: 37,500 updates is 120M rows, 56,250 is 180M.
ROWS_120M_CHECKPOINTS = (35000, 36250, 37500)
ROWS_180M_CHECKPOINTS = (53750, 55000, 56250)
START_CHECKPOINTS = (93750,)
# Each net: its run, every checkpoint scored in that run's files (they are part of the file names),
# and the checkpoints averaged into its score.
NETS = {
    EXIT: (EXIT_RUN, ROWS_120M_CHECKPOINTS, ROWS_120M_CHECKPOINTS),
    CONTROL_EQUAL_ROWS: (
        CONTROL_RUN, ROWS_120M_CHECKPOINTS + ROWS_180M_CHECKPOINTS, ROWS_120M_CHECKPOINTS),
    CONTROL_EQUAL_HOURS: (
        CONTROL_RUN, ROWS_120M_CHECKPOINTS + ROWS_180M_CHECKPOINTS, ROWS_180M_CHECKPOINTS),
    START: (START_RUN, START_CHECKPOINTS, START_CHECKPOINTS),
}

# The four tables, each with the part of the file name that tells its scores apart.
GREEDY = "greedy"
STYLES_FIELD_NET = "4p1d_dmc_teapot_a24_u18750_seed20_ckpt18750"
TABLE_FILE_PARTS = {
    "heuristic": "",
    GREEDY: "",
    "mixed-styles": f"mixed-styles_vs_{STYLES_FIELD_NET}_",
    "mixed-nets": "mixed-nets_",
}
FOUR_TABLES = "four-table average"

# The rule reads the first two pairs. The others show how far each net moved from the start.
RULE_PAIRS = ((EXIT, CONTROL_EQUAL_ROWS), (EXIT, CONTROL_EQUAL_HOURS))
CONTEXT_PAIRS = (
    (EXIT, START),
    (CONTROL_EQUAL_ROWS, START),
    (CONTROL_EQUAL_HOURS, START),
    (CONTROL_EQUAL_HOURS, CONTROL_EQUAL_ROWS),
)

# A table fails when its whole interval is below this many points per hand.
TABLE_FAIL_BAR = -0.02
PROMISING = "promising"
UNCLEAR = "unclear: a second seed runs"
NOT_PROMISING = "not promising"


def read_net(run_name, scored_checkpoints, averaged_checkpoints):
    """
    One net's score on every saved deal, at each table and averaged over the tables.
    run_name: the net's run. scored_checkpoints: every checkpoint in the run's files, which their
      names list. averaged_checkpoints: the ones averaged into the net's score.
    Returns {table: list of SAVED_DEALS floats}, position i = deal i, with one extra key,
      FOUR_TABLES, holding each deal's mean over the four tables.
    Raises ValueError if a file does not hold deals 0 to SAVED_DEALS - 1.
    """
    checkpoint_texts = []
    for checkpoint in scored_checkpoints:
        checkpoint_texts.append(str(checkpoint))
    checkpoint_part = "ckpt" + "-".join(checkpoint_texts)

    scores = {}
    for table, table_part in TABLE_FILE_PARTS.items():
        file_name = (
            f"{run_name}_eval_dev_n{SAVED_DEALS}_seed{DEAL_SEED}"
            f"_{table_part}{checkpoint_part}_deals.csv"
        )
        deals_csv = RUNS_DIR / run_name / file_name
        deal_indices, table_scores = end_scores(deals_csv, table, averaged_checkpoints)
        if deal_indices != list(range(SAVED_DEALS)):
            raise ValueError(f"{deals_csv}: does not hold deals 0 to {SAVED_DEALS - 1}")
        scores[table] = table_scores

    # Deal i is the same cards at all four tables, so its four scores are averaged first and the
    # deal stays the unit that is resampled.
    averages = []
    for deal_index in range(SAVED_DEALS):
        total = 0.0
        for table in TABLE_FILE_PARTS:
            total += scores[table][deal_index]
        averages.append(total / len(TABLE_FILE_PARTS))
    scores[FOUR_TABLES] = averages
    return scores


def gap_with_ci(first_scores, second_scores, rng):
    """
    How much better the first net does than the second on the same deals.
    first_scores, second_scores: one float per deal, same deal order. rng: for the resampling.
    Returns a dict: mean (points per hand, first minus second), low and high (95% interval).
    """
    gaps = []
    for first_score, second_score in zip(first_scores, second_scores):
        gaps.append(first_score - second_score)
    mean, low, high = bootstrap_ci(gaps, rng)
    return {"mean": mean, "low": low, "high": high}


def read_verdict(gap_by_table):
    """
    The rule set before the arm was scored (decision log 2026-12-25).
    gap_by_table: {table: a gap_with_ci dict}, ExIt minus a control, with the FOUR_TABLES key.
    Returns PROMISING, UNCLEAR or NOT_PROMISING.
    """
    failed_tables = []
    for table in TABLE_FILE_PARTS:
        if gap_by_table[table]["high"] < TABLE_FAIL_BAR:
            failed_tables.append(table)

    # Plain nets already differ this much on greedy by training luck, so a fail there alone does
    # not count against the arm.
    if failed_tables == [GREEDY]:
        return UNCLEAR
    if failed_tables:
        return NOT_PROMISING
    if gap_by_table[FOUR_TABLES]["low"] > 0.0:
        return PROMISING
    else:
        return NOT_PROMISING


def main():
    """Reads the four nets, compares the pairs, prints and saves the gaps and the two verdicts."""
    scores_by_net = {}
    levels = {}
    for net_name, (run_name, scored_checkpoints, averaged_checkpoints) in NETS.items():
        scores_by_net[net_name] = read_net(run_name, scored_checkpoints, averaged_checkpoints)
        levels[net_name] = {}
        for table, table_scores in scores_by_net[net_name].items():
            levels[net_name][table] = statistics.mean(table_scores)
        print(f"{net_name}: {levels[net_name][FOUR_TABLES]:+.4f} on the {FOUR_TABLES}")

    gaps = {}
    verdicts = {}
    for first_net, second_net in (*RULE_PAIRS, *CONTEXT_PAIRS):
        pair_name = f"{first_net} minus {second_net}"
        print(pair_name)
        gaps[pair_name] = {}
        for table in (*TABLE_FILE_PARTS, FOUR_TABLES):
            # The seed names the comparison, so each interval comes out the same on every run.
            rng = random.Random(f"{DEAL_SEED}|{first_net}|{second_net}|{table}")
            gap = gap_with_ci(
                scores_by_net[first_net][table], scores_by_net[second_net][table], rng)
            gaps[pair_name][table] = gap
            print(f"  {table}: {gap['mean']:+.4f} [{gap['low']:+.4f}, {gap['high']:+.4f}]")
        if (first_net, second_net) in RULE_PAIRS:
            verdicts[pair_name] = read_verdict(gaps[pair_name])
            print(f"  verdict: {verdicts[pair_name]}")

    record = {
        "deals": SAVED_DEALS,
        "deal_seed": DEAL_SEED,
        "table_fail_bar": TABLE_FAIL_BAR,
        "nets": NETS,
        "levels": levels,
        "gaps": gaps,
        "verdicts": verdicts,
    }
    with open(OUTPUT_PATH, "w") as file:
        json.dump(record, file, indent=2)
    print(f"wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
