"""
Prices picking moves by a mix of points and match wins (stage plan `specialist_arms`, step 3, piece 1).

The match-aware arm trains two estimates for every move: the hand points it leads to and the match
wins it leads to. It then picks by (1 - mix) × points + mix × multiplier × match chance. This script
asks what each mix would do to the 300M net's saved choices (run_check.py's play-outs), with no
training. It is background for the arm's small mix test, which trains nets and chooses the mix.

How one choice is priced, at every unfinished match score:
  1. Half of a move's play-outs give its average points and its chance of winning the match.
  2. The multiplier puts both on one scale. Points differ between moves by several times as much as
     match chances do, so without it an even mix would follow points almost alone.
  3. Each mix picks a move. The other half of the play-outs prices that pick against the points pick,
     so a move picked for its lucky play-outs gains nothing from that luck.

Choices add up to a match the way report.py does it: weighted by how often a match visits each score,
× every (one choice in `every` was saved), ÷ 4 (one of the four seats is the match-aware one).
Mix 1 is the match pick, so it must return report.py's held-out 1.39 pp.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_agents import git_state
from match_aware.compare import PERCENT, expected_points, match_win_chance
from match_aware.match_model import NUM_SEATS, match_win_table, score_visits
from match_aware.report import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, counter_of

from stacker.style_profiles import CI_HIGH_PERCENT, CI_LOW_PERCENT

# The share of the pick that follows match wins; the rest follows points. 1 is match wins only.
MIXES = [0.25, 0.5, 0.75, 1.0]


def move_values(move_count_rows, seat, table, score_vectors):
    """
    Both values of every candidate move, from one half of its play-outs.
    move_count_rows: one saved counts list per move, highest Q first. seat: the net's seat.
    table: match_win_table's output. score_vectors: list of V unfinished score tuples.
    Returns (points [K], match_chances [V, K]) for K moves. Points do not depend on the score.
    """
    points = np.zeros(len(move_count_rows))
    match_chances = np.zeros((len(score_vectors), len(move_count_rows)))
    for move_index, count_rows in enumerate(move_count_rows):
        counts = counter_of(count_rows)
        points[move_index] = expected_points(counts, seat)
        for vector_index, scores in enumerate(score_vectors):
            match_chances[vector_index, move_index] = match_win_chance(counts, seat, scores, table)
    return points, match_chances


def spread_multiplier(choices, visit_weights):
    """
    The number that makes match chances differ between moves by as much as points do, on average.
    choices: list of dicts with "points_choose" [K] and "match_choose" [V, K].
    visit_weights [V]: expected hands per match at each score.
    Returns the mean spread of points ÷ the mean spread of match chances. A choice's spread is the
    standard deviation over its moves; match spreads are averaged over scores by visit weight.
    """
    points_spreads = []
    match_spreads = []
    for choice in choices:
        points_spreads.append(np.std(choice["points_choose"]))
        spread_by_score = np.std(choice["match_choose"], axis=1)
        match_spreads.append(np.average(spread_by_score, weights=visit_weights))
    return float(np.mean(points_spreads) / np.mean(match_spreads))


def deal_changes(choices, mix, multiplier, visit_weights, every, deal_count):
    """
    What picking by `mix` changes against picking by points, per deal.
    choices: list of dicts with "deal", and points [K] and match chances [V, K] from the choosing half
      ("points_choose", "match_choose") and the pricing half ("points_price", "match_price").
    mix: 0 to 1. multiplier: spread_multiplier's output. visit_weights [V].
    every: one choice in this many was saved. deal_count: deals played, those with no choice included.
    Returns (match_gain_pp [deal_count], points_change [deal_count]): match-win chance gained per
    match in percentage points, and points gained per hand (negative is a loss).
    """
    match_gain_pp = np.zeros(deal_count)
    points_change = np.zeros(deal_count)
    every_score = np.arange(len(visit_weights))
    # One choice stands for `every` choices of four seats, and one seat is the match-aware one.
    choices_per_seat = every / NUM_SEATS

    for choice in choices:
        # The points pick is the same at every score; the mixed pick can change with the score.
        points_pick = np.argmax(choice["points_choose"])
        mixed_values = (1 - mix) * choice["points_choose"] + mix * multiplier * choice["match_choose"]
        mixed_picks = np.argmax(mixed_values, axis=1)

        # Price both picks at each score on the play-outs that did not choose them.
        match_price = choice["match_price"]
        points_price = choice["points_price"]
        match_differences = match_price[every_score, mixed_picks] - match_price[:, points_pick]
        points_differences = points_price[mixed_picks] - points_price[points_pick]

        # Match gains sum over the hands of a match; points are averaged to one hand.
        deal = choice["deal"]
        match_gain = np.sum(match_differences * visit_weights) * PERCENT
        points_gain = np.average(points_differences, weights=visit_weights)
        match_gain_pp[deal] = match_gain_pp[deal] + match_gain * choices_per_seat
        points_change[deal] = points_change[deal] + points_gain * choices_per_seat
    return match_gain_pp, points_change


def mean_with_ci(per_deal):
    """
    The mean over deals with its 95% CI. per_deal [deals]. Returns {"value", "ci_low", "ci_high"}.
    Whole deals are redrawn with replacement, from the same seed as report.py, so mix 1 gets
    report.py's exact CI and every mix is judged on the same redraws.
    """
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    resampled_means = []
    for resample_index in range(BOOTSTRAP_RESAMPLES):
        picked_deals = rng.integers(0, len(per_deal), size=len(per_deal))
        resampled_means.append(np.mean(per_deal[picked_deals]))
    return {
        "value": float(np.mean(per_deal)),
        "ci_low": float(np.percentile(resampled_means, CI_LOW_PERCENT)),
        "ci_high": float(np.percentile(resampled_means, CI_HIGH_PERCENT)),
    }


def price_mixes(rows, table, visits, every, deal_count):
    """
    Every mix in MIXES priced against picking by points.
    rows: run_check rows. table, visits: from match_model. every, deal_count: as in deal_changes.
    Returns {"multiplier", "choices", "deals", "mixes"}; mixes is a list of {"mix",
    "match_gain_pp_per_match", "points_change_per_hand"}, the last two as mean_with_ci returns them.
    """
    score_vectors = list(visits)
    visit_weights = np.array(list(visits.values()))

    choices = []
    for row in rows:
        points_choose, match_choose = move_values(row["counts_choose"], row["seat"], table, score_vectors)
        points_price, match_price = move_values(row["counts_score"], row["seat"], table, score_vectors)
        choices.append({"deal": row["deal"], "points_choose": points_choose, "match_choose": match_choose,
                        "points_price": points_price, "match_price": match_price})

    multiplier = spread_multiplier(choices, visit_weights)
    priced_mixes = []
    for mix in MIXES:
        match_gain_pp, points_change = deal_changes(choices, mix, multiplier, visit_weights, every, deal_count)
        priced_mixes.append({
            "mix": mix,
            "match_gain_pp_per_match": mean_with_ci(match_gain_pp),
            "points_change_per_hand": mean_with_ci(points_change),
        })
    return {"multiplier": multiplier, "choices": len(rows), "deals": deal_count, "mixes": priced_mixes}


def main(argv=None):
    """
    Reads a run_check play-outs file and its summary, prices the mixes, prints them and writes
    mix_pricing.json beside the play-outs. argv: [play-outs .jsonl path]; None reads the command line.
    """
    parser = argparse.ArgumentParser(description="Price mixes of points and match wins on saved play-outs.")
    parser.add_argument("rollouts", type=Path,
                        help="results/specialist_analysis/match_aware/match_aware_rollouts_*.jsonl")
    args = parser.parse_args(argv)

    rows = []
    with open(args.rollouts) as rows_file:
        for line in rows_file:
            rows.append(json.loads(line))
    run_info = json.loads(args.rollouts.with_suffix(".json").read_text())

    table = match_win_table()
    visits = score_visits(table)
    record = price_mixes(rows, table, visits, run_info["every"], run_info["deals"])

    print(f"multiplier: {record['multiplier']:.2f}")
    for priced in record["mixes"]:
        match_gain = priced["match_gain_pp_per_match"]
        points_change = priced["points_change_per_hand"]
        print(f"mix {priced['mix']}: match wins {match_gain['value']:+.2f} pp "
              f"[{match_gain['ci_low']:+.2f}, {match_gain['ci_high']:+.2f}], "
              f"points per hand {points_change['value']:+.4f} "
              f"[{points_change['ci_low']:+.4f}, {points_change['ci_high']:+.4f}]")

    commit, uncommitted_code = git_state()
    record["rollouts_file"] = args.rollouts.name
    record["git_commit"] = commit
    record["uncommitted_code"] = uncommitted_code
    output_path = args.rollouts.parent / "mix_pricing.json"
    output_path.write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote: {output_path}")


if __name__ == "__main__":
    main()
