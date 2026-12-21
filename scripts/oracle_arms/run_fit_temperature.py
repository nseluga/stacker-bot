"""
Fits the softmax play model's temperature T to each field (decision log 2026-12-20, softmax plan
S2; scripts/oracle_arms/fit_temperature.py has the likelihood).

Each player type plays 200 dev deals (seed 22) in all four seats; every decision with a choice is
scored by W512 BASE_RUN, the net the guesser uses, with the true hands, and T is fitted by maximum
likelihood. Fields are pools of player types, with each deal's decisions of every member summed:
  eps0.25: the noisy specialist the search was tuned and confirmed on;
  heuristic; v0.1: the site's W1024 seed-23 net;
  styles: heuristic, greedy and the 60M seed-20 net (the M3 styles table, held out of tuning);
  mixed: eps0.25, heuristic and v0.1, the field S3 tunes on; its fit is T* (S3 tries T*/2, T*, 2T*).
Site humans (anonymized export, decision log 2026-12-05) are fitted as a readout only: their T does
not choose T. Each T has a 95% bootstrap CI over deals (site: over hands). The pre-registered
one-T check: do the fields' T (eps0.25, heuristic, v0.1, styles) differ by more than 2×?
Pooling each type's own self-play games is an approximation of a mixed table: a type's decisions
come from games where it sits in every seat.

Run: PYTHONPATH=src:scripts .venv/bin/python scripts/oracle_arms/run_fit_temperature.py
Output: results/specialist_levers/soft_play_model/fit_temperature.{json,csv,png}
"""

import argparse
import csv
import functools
import json
import multiprocessing
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluate_agents import git_state, select_deals
from oracle_arms.cheating_search import noisy_specialist
from oracle_arms.fit_temperature import TEMPERATURE_GRID, softmax_log_likelihood

from stacker.agents import greedy_agent
from stacker.decision_table import net_q_values, play_deal_recording_decisions, site_hand_rows
from stacker.dmc import checkpoint_agent, load_checkpoint_net
from stacker.heuristic import heuristic_agent

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = REPO_ROOT / "runs" / "specialist_explore"
SITE_EXPORT = REPO_ROOT / "data" / "site-play" / "4p1d_site_2026-12-20.jsonl"
OUTPUT_DIR = REPO_ROOT / "results" / "specialist_levers" / "soft_play_model"
# The guesser's net scores every move; the others only play.
SCORER_RUN = ("4p1d_dmc_teapot_a24_u37500_seed20_adam-lr3e-4", "checkpoint_037500.pt")
PLAYING_NETS = {
    "v0.1": ("4p1d_dmc_teapot_a24_u37500_seed23_width1024-adam-lr3e-4", "checkpoint_037500.pt"),
    "60M net": ("4p1d_dmc_teapot_a24_u18750_seed20", "checkpoint_018750.pt"),
}
FIELD_EPSILON = 0.25
PLAYER_TYPES = ("eps0.25", "heuristic", "greedy", "v0.1", "60M net")
FIELDS = {
    "eps0.25": ("eps0.25",),
    "heuristic": ("heuristic",),
    "v0.1": ("v0.1",),
    "styles": ("heuristic", "greedy", "60M net"),
    "mixed": ("eps0.25", "heuristic", "v0.1"),
}
ONE_T_FIELDS = ("eps0.25", "heuristic", "v0.1", "styles")
ONE_T_RATIO = 2.0
SITE_HUMANS = "site humans"
FOUR_PLAYERS = 4
DEV_DEAL_SEED = 22
AGENT_SEED = 22
DEFAULT_DEALS = 200
DEFAULT_WORKERS = 12
THREADS_PER_WORKER = 1
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 22
CI_LOW_PERCENTILE = 2.5
CI_HIGH_PERCENTILE = 97.5
FIGURE_SIZE = (8, 5)
FIGURE_DPI = 150

# Each worker's nets, loaded once by load_worker_nets: the scorer and the playing nets.
worker_nets = {}


def load_net(run_name, checkpoint):
    """(net, history_window) of run_name at checkpoint."""
    run_dir = RUNS_DIR / run_name
    config = json.loads((run_dir / "config.json").read_text())
    return load_checkpoint_net(run_dir / checkpoint, config)


def load_worker_nets():
    """Pool initializer: one torch thread, the scorer and every playing net loaded once."""
    torch.set_num_threads(THREADS_PER_WORKER)
    worker_nets["scorer"] = load_net(*SCORER_RUN)
    for name, (run_name, checkpoint) in PLAYING_NETS.items():
        worker_nets[name] = load_net(run_name, checkpoint)


def grid_log_likelihoods(rows):
    """
    The log-likelihood of every grid T on rows: float array [len(TEMPERATURE_GRID)], and the
    number of decisions with a choice.
    """
    values = []
    for temperature in TEMPERATURE_GRID:
        values.append(softmax_log_likelihood(rows, temperature))
    choices = 0
    for row in rows:
        if not row["forced"]:
            choices += 1
    return np.array(values), choices


def dev_job(job):
    """One player type on one dev deal, every seat. job: (type, deal index, deck order)."""
    player, deal_index, deck_order = job
    scorer_net, scorer_window = worker_nets["scorer"]
    if player == "eps0.25":
        agent = noisy_specialist(scorer_net, scorer_window, FIELD_EPSILON)
    elif player == "heuristic":
        agent = heuristic_agent
    elif player == "greedy":
        agent = greedy_agent
    else:
        net, history_window = worker_nets[player]
        agent = functools.partial(checkpoint_agent, net, history_window)
    q_scorer = functools.partial(net_q_values, scorer_net, scorer_window)
    rows, _points = play_deal_recording_decisions(deck_order, deal_index, FOUR_PLAYERS, agent, q_scorer, AGENT_SEED)
    values, choices = grid_log_likelihoods(rows)
    return player, deal_index, values, choices


def site_job(job):
    """Every human decision of one site hand. job: (line index, parsed line). None for a set-up hand."""
    line_index, site_hand = job
    scorer_net, scorer_window = worker_nets["scorer"]
    rows = site_hand_rows(site_hand, line_index, functools.partial(net_q_values, scorer_net, scorer_window))
    if rows is None or len(rows) == 0:
        return None
    values, choices = grid_log_likelihoods(rows)
    return SITE_HUMANS, line_index, values, choices


def fit_with_ci(per_unit_values, rng):
    """
    Maximum-likelihood T and its 95% bootstrap CI.
    per_unit_values: float array [U, len(TEMPERATURE_GRID)], one row per deal (or hand): that
      unit's log-likelihood at each grid T. Units are resampled with replacement; each resample's
      best grid T is kept, and the 2.5th and 97.5th percentiles of those are the CI.
    Returns (T, low, high).
    """
    best = float(TEMPERATURE_GRID[int(np.argmax(per_unit_values.sum(axis=0)))])
    unit_count = per_unit_values.shape[0]
    resampled_best = []
    for unused_resample in range(BOOTSTRAP_RESAMPLES):
        picks = rng.integers(0, unit_count, size=unit_count)
        totals = per_unit_values[picks].sum(axis=0)
        resampled_best.append(float(TEMPERATURE_GRID[int(np.argmax(totals))]))
    low = float(np.percentile(resampled_best, CI_LOW_PERCENTILE))
    high = float(np.percentile(resampled_best, CI_HIGH_PERCENTILE))
    return best, low, high


def main():
    """Plays and scores every type, fits each field and the site humans, writes and prints the fits."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--deals", type=int, default=DEFAULT_DEALS)
    parser.add_argument("--site-hands", type=int, default=None, help="first N site hands only (smoke)")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    needed = [SCORER_RUN]
    for run in PLAYING_NETS.values():
        needed.append(run)
    for run_name, checkpoint in needed:
        if not (RUNS_DIR / run_name / checkpoint).exists():
            parser.error(f"missing net checkpoint {RUNS_DIR / run_name / checkpoint}")

    deck_orders = select_deals(FOUR_PLAYERS, args.deals, DEV_DEAL_SEED, confirm=False)
    dev_jobs = []
    for player in PLAYER_TYPES:
        for deal_index in range(len(deck_orders)):
            dev_jobs.append((player, deal_index, deck_orders[deal_index]))
    site_jobs = []
    with open(SITE_EXPORT) as export_file:
        for line_index, line in enumerate(export_file):
            if args.site_hands is not None and line_index >= args.site_hands:
                break
            site_jobs.append((line_index, json.loads(line)))

    # per type: {deal or hand index: grid log-likelihoods}, and its decision count.
    values_by_type = {}
    choices_by_type = {}
    for player in PLAYER_TYPES + (SITE_HUMANS,):
        values_by_type[player] = {}
        choices_by_type[player] = 0
    start = time.perf_counter()
    with multiprocessing.Pool(args.workers, initializer=load_worker_nets) as pool:
        for result in pool.imap_unordered(dev_job, dev_jobs):
            player, unit, values, choices = result
            values_by_type[player][unit] = values
            choices_by_type[player] += choices
        for result in pool.imap_unordered(site_job, site_jobs, chunksize=8):
            if result is not None:
                player, unit, values, choices = result
                values_by_type[player][unit] = values
                choices_by_type[player] += choices
    seconds = time.perf_counter() - start

    # A field's unit is a deal: its row is the sum over member types of that deal's values, so
    # resampling a deal keeps every member's decisions on it together.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    fits = []
    curves = {}
    for field, members in FIELDS.items():
        per_deal = []
        for deal_index in range(len(deck_orders)):
            total = np.zeros(len(TEMPERATURE_GRID))
            for member in members:
                total = total + values_by_type[member][deal_index]
            per_deal.append(total)
        per_deal = np.array(per_deal)
        choices = 0
        for member in members:
            choices += choices_by_type[member]
        temperature, low, high = fit_with_ci(per_deal, rng)
        fits.append({"field": field, "members": "+".join(members), "decisions": choices,
                     "temperature": temperature, "low": low, "high": high})
        curves[field] = per_deal.sum(axis=0) / choices
    site_values = np.array(list(values_by_type[SITE_HUMANS].values()))
    temperature, low, high = fit_with_ci(site_values, rng)
    fits.append({"field": SITE_HUMANS, "members": "readout only", "decisions": choices_by_type[SITE_HUMANS],
                 "temperature": temperature, "low": low, "high": high})
    curves[SITE_HUMANS] = site_values.sum(axis=0) / choices_by_type[SITE_HUMANS]

    # The pre-registered one-T check: largest over smallest fitted T among the single fields.
    one_t = []
    for fit in fits:
        if fit["field"] in ONE_T_FIELDS:
            one_t.append(fit["temperature"])
    spread_ratio = max(one_t) / min(one_t)

    # What one shared T costs each field: its mean log-likelihood per decision at the mixed field's
    # T*, minus at its own best T (0 = no loss), so a wide T spread on a flat curve reads as cheap.
    mixed_index = int(np.argmax(curves["mixed"]))
    for fit in fits:
        curve = curves[fit["field"]]
        fit["loss_at_t_star_per_decision"] = float(curve[mixed_index] - curve.max())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    commit, uncommitted_code = git_state(REPO_ROOT)
    mixed_temperature = None
    for fit in fits:
        if fit["field"] == "mixed":
            mixed_temperature = fit["temperature"]
    summary = {
        "fits": fits, "t_star_mixed": mixed_temperature,
        "s3_temperatures": [mixed_temperature / 2, mixed_temperature, mixed_temperature * 2],
        "one_t_spread_ratio": spread_ratio, "one_t_spread_over_2x": spread_ratio > ONE_T_RATIO,
        "grid": list(TEMPERATURE_GRID.tolist()), "deals": args.deals, "dev_deal_seed": DEV_DEAL_SEED,
        "site_hands": len(values_by_type[SITE_HUMANS]), "scorer": SCORER_RUN[0], "seconds": seconds,
        "git_commit": commit, "uncommitted_code": uncommitted_code,
    }
    (args.output_dir / "fit_temperature.json").write_text(json.dumps(summary, indent=2) + "\n")
    with open(args.output_dir / "fit_temperature.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fits[0].keys()))
        writer.writeheader()
        for fit in fits:
            writer.writerow(fit)

    # Mean log-likelihood per decision against T, one line per field, the fitted T marked.
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    for fit in fits:
        curve = curves[fit["field"]]
        line = axis.plot(TEMPERATURE_GRID, curve, label=f"{fit['field']} (T {fit['temperature']:.3f})")
        best_index = int(np.argmax(curve))
        axis.plot([TEMPERATURE_GRID[best_index]], [curve[best_index]], marker="o", color=line[0].get_color())
    axis.set_xscale("log")
    axis.set_xlabel("temperature T (points)")
    axis.set_ylabel("mean log-likelihood per decision")
    axis.set_title("How loosely each field follows W512's Q (softmax fit)")
    axis.legend(fontsize="small")
    figure.tight_layout()
    figure.savefig(args.output_dir / "fit_temperature.png", dpi=FIGURE_DPI)
    plt.close(figure)

    for fit in fits:
        print(f"{fit['field']:12s} ({fit['members']}): T {fit['temperature']:.4f} [{fit['low']:.4f}, {fit['high']:.4f}], "
              f"decisions {fit['decisions']}, log-lik per decision lost at T*: {fit['loss_at_t_star_per_decision']:+.4f}")
    print(f"one-T check: largest / smallest field T = {spread_ratio:.2f} (over 2x: {spread_ratio > ONE_T_RATIO})")
    print(f"S3 temperatures: {summary['s3_temperatures']}")
    print(f"seconds: {seconds:.0f}")


if __name__ == "__main__":
    main()
