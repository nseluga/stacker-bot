"""
Prices the match-aware rollouts in match wins (stage plan `specialist_levers`, stage 1, piece 6b).

run_check.py saved, for a sample of the net's real decisions, each top move's finish-order counts
on two rollout halves. Here every decision is priced at every unfinished score vector of the
equal-skill match model (compare.compare_picks): the points pick (what the net plays) against the
match pick (what a seat that knew the score would play), and the match-win chance the points pick
gives up.

Turning decision costs into a cost per match:
  a deal's cost at vector v = the summed costs of its sampled decisions at v × K (one decision in
    K was sampled) ÷ 4 (all four seats are the net; the match-aware seat is one of them);
  cost per match = Σ over v of visits(v) × (mean over deals of the deal's cost at v), where
    visits(v) is the expected number of hands a match plays at v (match_model.score_visits).
Summing decision costs within a hand is a first-order approximation: it ignores how one changed
move would shift the later decisions of the same hand.

Two prices bracket the truth. Held-out (half A chooses, half B prices) is a lower bound: with few
rollouts the match pick is often a noise fluke that half B exposes. In-sample (all rollouts choose
and price) is an upper bound: a fluke counts as a real gain. More rollouts close the gap.

The 95% CI resamples whole deals (decisions of one deal share its cards), with visits held fixed:
they come from the match model, not from the sample.
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_agents import git_state
from match_aware.compare import compare_picks
from match_aware.match_model import NUM_SEATS, POINTS_TO_WIN, match_win_table, score_visits

from stacker.style_profiles import CI_HIGH_PERCENT, CI_LOW_PERCENT

# A close spot: someone is this near the win, and the net is at most CLOSE_GAP behind the leader.
CLOSE_TOP_SCORE = 4
CLOSE_GAP = 1
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 22
# The bracket rule (Nate 2026-12-08), on the cost per match: park match-aware play when the
# in-sample CI upper end is below this; go when the held-out CI lower end is above it; else more rollouts.
PARK_THRESHOLD_PP = 1.0
PARK = "park"
GO = "go"
INCONCLUSIVE = "inconclusive: more rollouts"


def counter_of(count_rows):
    """A saved counts list [[first seat, second seat, rollouts], ...] back as a Counter."""
    counts = Counter()
    for first_seat, second_seat, rollouts in count_rows:
        # Added, not assigned: a pooled list holds each finish order once per half.
        counts[(first_seat, second_seat)] = counts[(first_seat, second_seat)] + rollouts
    return counts


def is_close(scores, seat):
    """True when someone has at least CLOSE_TOP_SCORE and the seat is within CLOSE_GAP of the top."""
    top_score = max(scores)
    return top_score >= CLOSE_TOP_SCORE and top_score - scores[seat] <= CLOSE_GAP


def decision_prices(row, table, visits):
    """
    One sampled decision priced at every unfinished vector, as visit-weighted sums.
    row: one run_check row. table: match_win_table(). visits: score_visits(table).
    Returns a dict:
      cost_all, cost_close: Σ visits(v) × cost_pp(v), over all vectors / over the close ones;
      disagree_all, disagree_close: Σ visits(v) × (1 if the picks differ), same two sets;
      by_vector: list of (scores, cost_pp, disagree) for the per-score report.
    """
    counts_choose = []
    counts_score = []
    for count_rows in row["counts_choose"]:
        counts_choose.append(counter_of(count_rows))
    for count_rows in row["counts_score"]:
        counts_score.append(counter_of(count_rows))

    vectors = list(visits)
    priced = compare_picks(counts_choose, counts_score, row["seat"], table, vectors)

    prices = {"cost_all": 0.0, "cost_close": 0.0, "disagree_all": 0.0, "disagree_close": 0.0, "by_vector": []}
    for price in priced:
        scores = price["scores"]
        weight = visits[scores]
        disagree = 0.0
        if price["disagree"]:
            disagree = 1.0
        prices["cost_all"] = prices["cost_all"] + weight * price["cost_pp"]
        prices["disagree_all"] = prices["disagree_all"] + weight * disagree
        if is_close(scores, row["seat"]):
            prices["cost_close"] = prices["cost_close"] + weight * price["cost_pp"]
            prices["disagree_close"] = prices["disagree_close"] + weight * disagree
        prices["by_vector"].append((scores, price["cost_pp"], price["disagree"]))
    return prices


def deal_totals(rows, table, visits, deal_count):
    """
    Per deal, the summed visit-weighted prices of its sampled decisions, and the decision count.
    deal_count: deals the run played; a deal with no sampled decision still counts, with zeros.
    Returns (totals, by_vector): totals is a list of deal_count dicts with the four sums of
    decision_prices plus decisions; by_vector is every decision's per-vector list, with its seat.
    """
    totals = []
    for deal_index in range(deal_count):
        totals.append({"cost_all": 0.0, "cost_close": 0.0, "disagree_all": 0.0, "disagree_close": 0.0,
                       "decisions": 0})
    by_vector = []
    for row in rows:
        prices = decision_prices(row, table, visits)
        deal_total = totals[row["deal"]]
        for key in ["cost_all", "cost_close", "disagree_all", "disagree_close"]:
            deal_total[key] = deal_total[key] + prices[key]
        deal_total["decisions"] = deal_total["decisions"] + 1
        by_vector.append((row["seat"], prices["by_vector"]))
    return totals, by_vector


def summary_numbers(totals, visits, every):
    """
    The headline numbers from per-deal totals (all deals, or one bootstrap resample of them).
    Returns a dict:
      cost_per_match_pp, close_cost_per_match_pp: mean over deals of the deal's visit-weighted cost
        sum × every ÷ NUM_SEATS (see the module docstring);
      disagree_rate, close_disagree_rate: visit-weighted share of (decision, vector) pairs where the
        picks differ, over all vectors / over the close ones (each decision's close weight is its
        own seat's close vectors).
    """
    deal_count = len(totals)
    total_visits = sum(visits.values())
    sums = {"cost_all": 0.0, "cost_close": 0.0, "disagree_all": 0.0, "disagree_close": 0.0, "decisions": 0}
    for deal_total in totals:
        for key in sums:
            sums[key] = sums[key] + deal_total[key]

    # Every seat has the same close weight by symmetry; seat 0's stands for all.
    close_visits = 0.0
    for scores in visits:
        if is_close(scores, 0):
            close_visits = close_visits + visits[scores]

    numbers = {}
    numbers["cost_per_match_pp"] = sums["cost_all"] / deal_count * every / NUM_SEATS
    numbers["close_cost_per_match_pp"] = sums["cost_close"] / deal_count * every / NUM_SEATS
    if sums["decisions"] == 0:
        numbers["disagree_rate"] = 0.0
        numbers["close_disagree_rate"] = 0.0
    else:
        numbers["disagree_rate"] = sums["disagree_all"] / (sums["decisions"] * total_visits)
        numbers["close_disagree_rate"] = sums["disagree_close"] / (sums["decisions"] * close_visits)
    return numbers


def match_cost_summary(rows, table, visits, every, deal_count):
    """
    The headline numbers with 95% deal-bootstrap CIs, for one way of pricing the rows.
    rows: run_check rows. table, visits: from match_model. every: run_check's K.
    deal_count: deals the run played (deals without a sampled decision count as zero cost).
    Returns (summary, by_vector): summary maps each headline name to {"value", "ci_low",
    "ci_high"} and adds "decisions" and "deals"; by_vector as deal_totals returns it.
    """
    totals, by_vector = deal_totals(rows, table, visits, deal_count)
    point = summary_numbers(totals, visits, every)

    # Resample whole deals with replacement and recompute every headline number.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    resampled = {}
    for name in point:
        resampled[name] = []
    for resample_index in range(BOOTSTRAP_RESAMPLES):
        picks = rng.integers(0, deal_count, size=deal_count)
        resample_totals = []
        for pick in picks:
            resample_totals.append(totals[pick])
        numbers = summary_numbers(resample_totals, visits, every)
        for name in numbers:
            resampled[name].append(numbers[name])

    summary = {}
    for name in point:
        summary[name] = {
            "value": point[name],
            "ci_low": float(np.percentile(resampled[name], CI_LOW_PERCENT)),
            "ci_high": float(np.percentile(resampled[name], CI_HIGH_PERCENT)),
        }
    summary["decisions"] = len(rows)
    summary["deals"] = deal_count
    return summary, by_vector


def pooled_rows(rows):
    """
    The rows for the in-sample price: each decision's two halves joined, so all its rollouts both
    choose and price the picks. Returns new rows; the input rows are left as they are.
    """
    pooled = []
    for row in rows:
        both_halves = []
        for choose_rows, score_rows in zip(row["counts_choose"], row["counts_score"]):
            both_halves.append(choose_rows + score_rows)
        pooled_row = dict(row)
        pooled_row["counts_choose"] = both_halves
        pooled_row["counts_score"] = both_halves
        pooled.append(pooled_row)
    return pooled


def bracket_verdict(held_out, in_sample):
    """
    The bracket rule on the cost per match. held_out, in_sample: match_cost_summary results for the
    lower and the upper bound. Returns PARK, GO or INCONCLUSIVE.
    """
    if in_sample["cost_per_match_pp"]["ci_high"] < PARK_THRESHOLD_PP:
        return PARK
    if held_out["cost_per_match_pp"]["ci_low"] > PARK_THRESHOLD_PP:
        return GO
    return INCONCLUSIVE


def by_score_cells(by_vector, visits):
    """
    The per-score view: every (decision, vector) pair grouped by the deciding seat's own score and
    the top rival score. Returns a dict (own score, top rival score) -> {"pairs", "visits",
    "disagree", "cost_pp"}: the pair count, the summed visits, and the visit-weighted mean
    disagreement and cost per decision.
    """
    cells = {}
    for seat, priced in by_vector:
        for scores, cost_pp, disagree in priced:
            top_rival = 0
            for other_seat in range(NUM_SEATS):
                if other_seat != seat and scores[other_seat] > top_rival:
                    top_rival = scores[other_seat]
            key = (scores[seat], top_rival)
            if key not in cells:
                cells[key] = {"pairs": 0, "visits": 0.0, "weighted_disagree": 0.0, "weighted_cost": 0.0}
            weight = visits[scores]
            cells[key]["pairs"] = cells[key]["pairs"] + 1
            cells[key]["visits"] = cells[key]["visits"] + weight
            if disagree:
                cells[key]["weighted_disagree"] = cells[key]["weighted_disagree"] + weight
            cells[key]["weighted_cost"] = cells[key]["weighted_cost"] + weight * cost_pp

    for key in cells:
        cell = cells[key]
        cell["disagree"] = cell["weighted_disagree"] / cell["visits"]
        cell["cost_pp"] = cell["weighted_cost"] / cell["visits"]
    return cells


def write_report(record, cells, run_info, output_dir, repo_root):
    """
    Writes summary.json (record: both bounds with CIs and the verdict; plus run_info, git state),
    by_score.csv
    (one line per own score / top rival score cell) and cost_by_score.png (mean cost per decision
    by cell, a heatmap) into output_dir. run_info: the rollouts run's own summary json.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    commit, uncommitted_code = git_state(repo_root)
    record = dict(record)
    record["rollouts_run"] = run_info
    record["git_commit"] = commit
    record["uncommitted_code"] = uncommitted_code
    (output_dir / "summary.json").write_text(json.dumps(record, indent=2) + "\n")

    keys = sorted(cells)
    with open(output_dir / "by_score.csv", "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["own_score", "top_rival_score", "pairs", "visits", "disagree_rate", "cost_pp_per_decision"])
        for key in keys:
            cell = cells[key]
            writer.writerow([key[0], key[1], cell["pairs"], f"{cell['visits']:.4f}", f"{cell['disagree']:.4f}",
                             f"{cell['cost_pp']:.4f}"])

    # Heatmap: rows = own score, columns = top rival score; blank where no vector exists.
    max_own = 0
    max_rival = 0
    for own_score, rival_score in keys:
        max_own = max(max_own, own_score)
        max_rival = max(max_rival, rival_score)
    grid = np.full((max_own + 1, max_rival + 1), np.nan)
    for own_score, rival_score in keys:
        grid[own_score, rival_score] = cells[(own_score, rival_score)]["cost_pp"]

    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(grid, origin="lower", cmap="viridis")
    axis.set_xlabel("top rival score")
    axis.set_ylabel("own score")
    axis.set_title(f"match-win cost of the points pick (pp per decision), match to {POINTS_TO_WIN}")
    figure.colorbar(image, ax=axis, label="pp per decision, visit-weighted")
    figure.tight_layout()
    figure.savefig(output_dir / "cost_by_score.png", dpi=150)
    plt.close(figure)


def main(argv=None):
    """
    Reads a run_check rollouts file and its summary, prices it, writes the report and prints the
    headline numbers. argv: [rollouts .jsonl path]; None reads the real command line.
    """
    parser = argparse.ArgumentParser(description="Price the match-aware rollouts in match wins.")
    parser.add_argument("rollouts", type=Path, help="runs/specialist_analysis/match_aware_rollouts_*.jsonl")
    args = parser.parse_args(argv)

    rows = []
    with open(args.rollouts) as rows_file:
        for line in rows_file:
            rows.append(json.loads(line))
    run_info = json.loads(args.rollouts.with_suffix(".json").read_text())

    table = match_win_table()
    visits = score_visits(table)
    # The per-score view uses the held-out prices, the conservative side.
    held_out, by_vector = match_cost_summary(rows, table, visits, run_info["every"], run_info["deals"])
    in_sample, unused_by_vector = match_cost_summary(pooled_rows(rows), table, visits, run_info["every"],
                                                     run_info["deals"])
    verdict = bracket_verdict(held_out, in_sample)
    cells = by_score_cells(by_vector, visits)
    record = {"held_out": held_out, "in_sample": in_sample, "verdict": verdict}

    repo_root = Path(__file__).resolve().parents[2]
    output_dir = repo_root / "results" / "specialist_analysis" / "match_aware"
    write_report(record, cells, run_info, output_dir, repo_root)

    for bound_name in ["held_out", "in_sample"]:
        for name in ["cost_per_match_pp", "close_cost_per_match_pp", "disagree_rate", "close_disagree_rate"]:
            number = record[bound_name][name]
            print(f"{bound_name} {name}: {number['value']:.3f} "
                  f"(95% CI {number['ci_low']:.3f} to {number['ci_high']:.3f})")
    print(f"decisions: {held_out['decisions']}, deals: {held_out['deals']}")
    print(f"verdict: {verdict}")
    print(f"wrote: {output_dir}")


if __name__ == "__main__":
    main()
