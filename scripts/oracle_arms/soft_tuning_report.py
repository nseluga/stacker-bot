"""
The S3 reading of the softmax plan (decision log 2026-12-20, "Plan: softmax play model (S1–S4),
pre-registered tuning and dev-eval rules").

Inputs are run_weighted_guess.py runs (16 chains × 200 steps, read at ≤ 15 unseen cards):
  mixed table, seed 40, 256 deals: the hard top-3 guesser and the soft guesser at T*/2, T*, 2T*;
  ε 0.25 field, seed 40, 64 deals: the hard guesser (the 2026-12-14 tuning run) and the soft
    guesser at the chosen T.
Runs over the same games guess at the same decisions, so soft and hard are compared paired: both
are resampled with the same picked deals (tuning_report.paired_step_difference).

Two stages, so the driver can run the ε check only once T is chosen:
  choose: T = the soft run with the best p_eq on the mixed table; writes s3_choice.json.
  verdict: S3 passes when (a) on the mixed table soft at the chosen T beats hard (paired p_eq
    difference CI low > 0) and (b) on the ε 0.25 field soft is not worse than hard (paired CI high
    ≥ 0, Nate's reading of "not below the hard model's by more than its CI"); writes s3_decision.json.
The tuning bar on feasible endpoints does not apply: under the soft model every endpoint explains
the moves.

Run: PYTHONPATH=src:scripts .venv/bin/python scripts/oracle_arms/soft_tuning_report.py choose \
       --mixed-hard H.npz --mixed-soft S1.npz S2.npz S3.npz
     PYTHONPATH=src:scripts .venv/bin/python scripts/oracle_arms/soft_tuning_report.py verdict \
       --eps-hard H.npz --eps-soft S.npz
Output: results/specialist_levers/soft_play_model/s3_choice.json, s3_decision.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from oracle_arms.run_cheating_search import BOOTSTRAP_SEED
from oracle_arms.tuning_report import cutoff_reading, load_run, paired_step_difference, rows_at_or_below
from stacker.style_profiles import draw_deals

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "results" / "specialist_levers" / "soft_play_model"
SEARCH_CUTOFF = 15


def choose_temperature(soft_p_eq_by_temperature):
    """The temperature whose soft run has the highest p_eq. soft_p_eq_by_temperature: {T: p_eq}."""
    best_temperature = None
    for temperature, p_eq in soft_p_eq_by_temperature.items():
        if best_temperature is None or p_eq > soft_p_eq_by_temperature[best_temperature]:
            best_temperature = temperature
    return best_temperature


def s3_passes(mixed_difference_low, eps_difference_high):
    """
    The pre-registered S3 rule on paired soft - hard p_eq differences: (a) mixed table CI low > 0
    and (b) ε 0.25 field CI high >= 0. Returns (passes, a, b).
    """
    beats_on_mixed = mixed_difference_low > 0.0
    not_worse_on_eps = eps_difference_high >= 0.0
    return beats_on_mixed and not_worse_on_eps, beats_on_mixed, not_worse_on_eps


def shared_draw(run):
    """One bootstrap draw over the deals with rows at or below the cutoff, shared by paired runs."""
    deal_count = len(np.unique(run["deal"][rows_at_or_below(run, SEARCH_CUTOFF)]))
    return draw_deals(deal_count, np.random.default_rng(BOOTSTRAP_SEED))


def run_temperature(npz_path):
    """
    A run's --temperature, from the json beside its npz: None for the hard guesser, including runs
    from before the softmax plan, whose json has no temperature field.
    """
    summary = json.loads(Path(npz_path).with_suffix(".json").read_text())
    if "temperature" in summary:
        return summary["temperature"]
    else:
        return None


def main():
    """Runs one stage, writes its json and prints it."""
    parser = argparse.ArgumentParser(description="S3 reading of the softmax plan.")
    parser.add_argument("stage", choices=("choose", "verdict"))
    parser.add_argument("--mixed-hard")
    parser.add_argument("--mixed-soft", nargs="+")
    parser.add_argument("--eps-hard")
    parser.add_argument("--eps-soft")
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.stage == "choose":
        hard = load_run(args.mixed_hard)
        times_picked = shared_draw(hard)
        hard_reading = cutoff_reading(hard, SEARCH_CUTOFF, times_picked)
        soft_rows = []
        p_eq_by_temperature = {}
        for path in args.mixed_soft:
            soft = load_run(path)
            temperature = run_temperature(path)
            reading = cutoff_reading(soft, SEARCH_CUTOFF, times_picked)
            difference = paired_step_difference(hard, soft, SEARCH_CUTOFF, times_picked)
            p_eq_by_temperature[temperature] = reading["p_equivalent"]
            soft_rows.append({"temperature": temperature, "p_eq": reading["p_equivalent"],
                              "p_eq_low": reading["p_equivalent_low"], "p_eq_high": reading["p_equivalent_high"],
                              "decisions": reading["decisions"], **difference})
        chosen = choose_temperature(p_eq_by_temperature)
        choice = {
            "chosen_temperature": chosen,
            "hard": {"p_eq": hard_reading["p_equivalent"], "p_eq_low": hard_reading["p_equivalent_low"],
                     "p_eq_high": hard_reading["p_equivalent_high"], "decisions": hard_reading["decisions"]},
            "soft": soft_rows, "runs": {"mixed_hard": args.mixed_hard, "mixed_soft": args.mixed_soft},
        }
        (OUTPUT_DIR / "s3_choice.json").write_text(json.dumps(choice, indent=2) + "\n")
        print(f"hard: p_eq {hard_reading['p_equivalent']:.3f}")
        for row in soft_rows:
            print(f"soft T {row['temperature']:g}: p_eq {row['p_eq']:.3f}, soft - hard {row['difference']:+.3f} "
                  f"[{row['difference_low']:+.3f}, {row['difference_high']:+.3f}]")
        print(f"chosen T: {chosen}")
    else:
        choice = json.loads((OUTPUT_DIR / "s3_choice.json").read_text())
        chosen = choice["chosen_temperature"]
        mixed_difference = None
        for row in choice["soft"]:
            if row["temperature"] == chosen:
                mixed_difference = row
        eps_hard = load_run(args.eps_hard)
        eps_soft = load_run(args.eps_soft)
        if run_temperature(args.eps_soft) != chosen:
            parser.error(f"--eps-soft was run at T {run_temperature(args.eps_soft)}, not the chosen {chosen}")
        eps_difference = paired_step_difference(eps_hard, eps_soft, SEARCH_CUTOFF, shared_draw(eps_hard))
        passes, beats_on_mixed, not_worse_on_eps = s3_passes(mixed_difference["difference_low"],
                                                             eps_difference["difference_high"])
        decision = {
            "chosen_temperature": chosen, "passes": passes,
            "a_beats_hard_on_mixed": beats_on_mixed, "mixed_difference": mixed_difference,
            "b_not_worse_on_eps": not_worse_on_eps, "eps_difference": eps_difference,
            "runs": {"eps_hard": args.eps_hard, "eps_soft": args.eps_soft},
        }
        (OUTPUT_DIR / "s3_decision.json").write_text(json.dumps(decision, indent=2) + "\n")
        print(f"(a) mixed, soft - hard: {mixed_difference['difference']:+.3f} "
              f"[{mixed_difference['difference_low']:+.3f}, {mixed_difference['difference_high']:+.3f}] -> {beats_on_mixed}")
        print(f"(b) eps 0.25, soft - hard: {eps_difference['difference']:+.3f} "
              f"[{eps_difference['difference_low']:+.3f}, {eps_difference['difference_high']:+.3f}] -> {not_worse_on_eps}")
        print(f"S3 passes: {passes}")


if __name__ == "__main__":
    main()
