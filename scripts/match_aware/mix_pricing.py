"""
Prices picking moves by a blend of points, Elo and match wins (stage plan `specialist_arms`, step 3, piece 1).

The match-aware arm trains more than one estimate for every move and picks by a weighted sum of them.
This script asks what each blend would do to the 300M net's saved choices (run_check.py's play-outs),
with no training. It is background for the arm's small mix test, which trains nets and chooses the blend.

The three goals a move can be valued by:
  points  the hand's own points, 2 for 1st and 1 for 2nd. The match score does not matter.
  elo     the expected change in stackerbot.org rating over the whole match.
  win     the chance of winning the match.

How one choice is priced, at every unfinished match score:
  1. Half of a move's play-outs give its average value under each goal.
  2. A multiplier per goal puts Elo and win on the points scale. Points differ between moves by several
     times as much as win chances do, so without it an even blend would follow points almost alone.
  3. Each blend picks a move. The other half of the play-outs prices that pick against the points pick,
     so a move picked for its lucky play-outs gains nothing from that luck.

Choices add up to a match the way report.py does it: weighted by how often a match visits each score,
× every (one choice in `every` was saved), ÷ 4 (one of the four seats picks by the blend).
Win only is the match pick, so it must return report.py's held-out 1.39 pp.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_agents import git_state
from match_aware.compare import PERCENT, expected_points, match_win_chance
from match_aware.report import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, counter_of

from stacker.match_model import NUM_SEATS, match_elo_table, match_win_table, score_visits
from stacker.style_profiles import CI_HIGH_PERCENT, CI_LOW_PERCENT

# Each blend is the weight of (points, elo, win) in the pick. Points only is what every blend is compared with.
THIRD = 1 / 3
BLENDS = [
    (0.0, 0.0, 1.0),
    (0.25, 0.0, 0.75),
    (0.5, 0.0, 0.5),
    (0.75, 0.0, 0.25),
    (0.0, 1.0, 0.0),
    (0.25, 0.75, 0.0),
    (0.5, 0.5, 0.0),
    (0.75, 0.25, 0.0),
    (0.0, 0.5, 0.5),
    (0.0, 0.75, 0.25),
    (THIRD, THIRD, THIRD),
    (0.5, 0.25, 0.25),
]


def move_values(move_count_rows, seat, elo_table, win_table, score_vectors):
    """
    Every candidate move's value under each goal, from one half of its play-outs.
    move_count_rows: one saved counts list per move, highest Q first. seat: the net's seat.
    elo_table, win_table: from match_model. score_vectors: list of V unfinished score tuples.
    Returns {"points" [K], "elo" [V, K], "win" [V, K]} for K moves. Points do not depend on the score.
    """
    points = np.zeros(len(move_count_rows))
    elo = np.zeros((len(score_vectors), len(move_count_rows)))
    win = np.zeros((len(score_vectors), len(move_count_rows)))
    for move_index, count_rows in enumerate(move_count_rows):
        counts = counter_of(count_rows)
        points[move_index] = expected_points(counts, seat)
        for vector_index, scores in enumerate(score_vectors):
            # match_win_chance averages a table over the hand's results, so the Elo table works in it too.
            elo[vector_index, move_index] = match_win_chance(counts, seat, scores, elo_table)
            win[vector_index, move_index] = match_win_chance(counts, seat, scores, win_table)
    return {"points": points, "elo": elo, "win": win}


def spread_multiplier(choices, goal, visit_weights):
    """
    The number that makes a goal's values differ between moves by as much as points do, on average.
    choices: list of dicts whose "choose" holds move_values' output. goal: "elo" or "win".
    visit_weights [V]: expected hands per match at each score.
    Returns the mean spread of points ÷ the mean spread of the goal. A choice's spread is the
    standard deviation over its moves; the goal's spreads are averaged over scores by visit weight.
    """
    points_spreads = []
    goal_spreads = []
    for choice in choices:
        points_spreads.append(np.std(choice["choose"]["points"]))
        spread_by_score = np.std(choice["choose"][goal], axis=1)
        goal_spreads.append(np.average(spread_by_score, weights=visit_weights))
    return float(np.mean(points_spreads) / np.mean(goal_spreads))


def deal_changes(choices, blend, multipliers, visit_weights, every, deal_count):
    """
    What picking by `blend` changes against picking by points, per deal.
    choices: list of dicts with "deal", and move_values' output from the choosing half ("choose") and
      the pricing half ("price").
    blend: (points, elo, win) weights. multipliers: {"elo", "win"} from spread_multiplier.
    visit_weights [V]. every: one choice in this many was saved. deal_count: deals played, those with
      no choice included.
    Returns {"win_pp", "elo", "points"}, each [deal_count]: the change per match in match-win chance
    (percentage points), rating points and hand points. Negative is a loss.
    """
    points_weight, elo_weight, win_weight = blend
    win_change = np.zeros(deal_count)
    elo_change = np.zeros(deal_count)
    points_change = np.zeros(deal_count)
    every_score = np.arange(len(visit_weights))
    # One choice stands for `every` choices of four seats, and one seat picks by the blend.
    choices_per_seat = every / NUM_SEATS

    for choice in choices:
        # The points pick is the same at every score; the blended pick can change with the score.
        choose = choice["choose"]
        points_pick = np.argmax(choose["points"])
        blended_values = (points_weight * choose["points"]
                          + elo_weight * multipliers["elo"] * choose["elo"]
                          + win_weight * multipliers["win"] * choose["win"])
        blended_picks = np.argmax(blended_values, axis=1)

        # Price both picks at each score on the play-outs that did not choose them.
        price = choice["price"]
        win_differences = price["win"][every_score, blended_picks] - price["win"][:, points_pick]
        elo_differences = price["elo"][every_score, blended_picks] - price["elo"][:, points_pick]
        points_differences = price["points"][blended_picks] - price["points"][points_pick]

        # Weighting by visits and summing adds the hands of one match.
        deal = choice["deal"]
        win_change[deal] += np.sum(win_differences * visit_weights) * PERCENT * choices_per_seat
        elo_change[deal] += np.sum(elo_differences * visit_weights) * choices_per_seat
        points_change[deal] += np.sum(points_differences * visit_weights) * choices_per_seat
    return {"win_pp": win_change, "elo": elo_change, "points": points_change}


def mean_with_ci(per_deal):
    """
    The mean over deals with its 95% CI. per_deal [deals]. Returns {"value", "ci_low", "ci_high"}.
    Whole deals are redrawn with replacement, from the same seed as report.py, so win only gets
    report.py's exact CI and every blend is judged on the same redraws.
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


def price_blends(rows, win_table, visits, every, deal_count):
    """
    Every blend in BLENDS priced against picking by points.
    rows: run_check rows. win_table, visits: from match_model. every, deal_count: as in deal_changes.
    Returns {"multipliers", "hands_per_match", "choices", "deals", "blends"}; blends is a list of
    {"points_weight", "elo_weight", "win_weight", "win_change_pp", "elo_change", "points_change"},
    the three changes per match, as mean_with_ci returns them.
    """
    score_vectors = list(visits)
    visit_weights = np.array(list(visits.values()))
    elo_table = match_elo_table(win_table)

    choices = []
    for row in rows:
        choose = move_values(row["counts_choose"], row["seat"], elo_table, win_table, score_vectors)
        price = move_values(row["counts_score"], row["seat"], elo_table, win_table, score_vectors)
        choices.append({"deal": row["deal"], "choose": choose, "price": price})

    multipliers = {
        "elo": spread_multiplier(choices, "elo", visit_weights),
        "win": spread_multiplier(choices, "win", visit_weights),
    }
    priced_blends = []
    for blend in BLENDS:
        changes = deal_changes(choices, blend, multipliers, visit_weights, every, deal_count)
        points_weight, elo_weight, win_weight = blend
        priced_blends.append({
            "points_weight": points_weight,
            "elo_weight": elo_weight,
            "win_weight": win_weight,
            "win_change_pp": mean_with_ci(changes["win_pp"]),
            "elo_change": mean_with_ci(changes["elo"]),
            "points_change": mean_with_ci(changes["points"]),
        })
    return {"multipliers": multipliers, "hands_per_match": float(np.sum(visit_weights)),
            "choices": len(rows), "deals": deal_count, "blends": priced_blends}


def ci_text(change, decimals):
    """One change as text: value [low, high], signed. change: mean_with_ci's output."""
    return (f"{change['value']:+.{decimals}f} "
            f"[{change['ci_low']:+.{decimals}f}, {change['ci_high']:+.{decimals}f}]")


def main(argv=None):
    """
    Reads a run_check play-outs file and its summary, prices the blends, prints them and writes
    mix_pricing.json beside the play-outs. argv: [play-outs .jsonl path]; None reads the command line.
    """
    parser = argparse.ArgumentParser(description="Price blends of points, Elo and match wins on saved play-outs.")
    parser.add_argument("rollouts", type=Path,
                        help="results/specialist_analysis/match_aware/match_aware_rollouts_*.jsonl")
    args = parser.parse_args(argv)

    rows = []
    with open(args.rollouts) as rows_file:
        for line in rows_file:
            rows.append(json.loads(line))
    run_info = json.loads(args.rollouts.with_suffix(".json").read_text())

    win_table = match_win_table()
    visits = score_visits(win_table)
    record = price_blends(rows, win_table, visits, run_info["every"], run_info["deals"])

    print(f"multipliers: elo {record['multipliers']['elo']:.3f}, win {record['multipliers']['win']:.2f}")
    print("change per match against points only:")
    for priced in record["blends"]:
        print(f"points {priced['points_weight']:.2f} elo {priced['elo_weight']:.2f} win {priced['win_weight']:.2f}: "
              f"match wins {ci_text(priced['win_change_pp'], 2)} pp, "
              f"elo {ci_text(priced['elo_change'], 3)}, "
              f"points {ci_text(priced['points_change'], 3)}")

    commit, uncommitted_code = git_state()
    record["rollouts_file"] = args.rollouts.name
    record["git_commit"] = commit
    record["uncommitted_code"] = uncommitted_code
    output_path = args.rollouts.parent / "mix_pricing.json"
    output_path.write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote: {output_path}")


if __name__ == "__main__":
    main()
