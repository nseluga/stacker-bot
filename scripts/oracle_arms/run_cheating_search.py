"""
Runs the cheating search check (stage plan `specialist_levers`, stage 2c, piece 8; decision log
2026-12-11) and writes its summary.

The cheating search (oracle_arms.cheating_search.CheatingSearchAgent) sits in one seat, the field
in the other three; evaluate.rotation_scores rotates it through all 4 seats of each dev deal. The
same deal is played again with the greedy specialist in that seat, on the same rng names, and each
deal's difference is the search's points per hand minus the specialist's. The CI resamples whole
deals.

The field (--field-epsilon): the specialist, playing its 2nd or 3rd best move with probability
epsilon (noisy_specialist). At epsilon 0 the search's playouts are an exact copy of the field, so
the gap mixes knowing the hands with knowing the opponents exactly; epsilon above 0 breaks the
second part, as real opponents would.

Reading rule, set before the run (2026-12-11): lower CI bound above READING_THRESHOLD points per
hand means knowing the hands is worth a lot to a planner (belief_search is the next lever); upper
bound below it means it is worth little even with planning (points to the generalist); a CI that
straddles it is inconclusive (1,000 deals next).

Dev deals only; select_deals refuses the test seeds.
Run: PYTHONPATH=src:scripts .venv/bin/python scripts/oracle_arms/run_cheating_search.py --deals 200 --workers 4 --field-epsilon 0.1
Output: results/specialist_explore/oracle_cheating_search/summary_field-eps<epsilon>.json and
per_deal_field-eps<epsilon>.csv (the first run, epsilon 0, is summary.json and per_deal.csv).

Stage 2c piece 9, the keep_true curve (--samples k > 0): the honest search (HonestSearchAgent) in place of the
cheating search, scoring each move over k guessed deals where each unseen card keeps its true
owner with probability --keep-true p. Files get an _honest-k<k>-p<p> tag. The reading rule above
is the cheating search's; honest runs carry no reading (the +0.05 rule at p 0 and the curve are
read by Nate from the plot).

Late-only check A2 (decision log 2026-12-12): --search-cutoff c makes either search run only when at
most c cards are unseen by its seat, playing the specialist's move before that. Files get a
_late-u<c> tag. These runs carry no automatic reading: their rule (pre-registered 2026-12-12) is
read by hand from the two runs' CIs.

Dial 2c (cutoff dial, decision log 2026-12-12): --sampler mcmc runs the honest search with MCMC
guesses (oracle_arms.mcmc_search.MCMCSearchAgent; --chains, --steps) in place of the keep_true
guesses. It needs --search-cutoff. Files get an _mcmc-c<chains>-s<steps> tag, and per deal the
explaining endpoints summed over searched turns (feasible_total) and the searched turns with none
(fallback_turns). A dev seed other than 22 adds _seed<seed> to the file names.
Run: PYTHONPATH=src:scripts .venv/bin/python scripts/oracle_arms/run_cheating_search.py --sampler mcmc
  --search-cutoff 15 --field-epsilon 0.25 --seed 41 --deals 200 --workers 40

Dial 6 (decision log 2026-12-19, pre-registered confirm): --net-seed picks which W512 120M net
(checkpoint 37500) plays every role: the search's ranking, playouts and chains, the field and the
greedy specialist it is paired against. --confirm plays the first --deals sealed 4p1d deals at a
test seed (0-2; select_deals refuses any other) and refuses to start from uncommitted code. Files
get _confirm and, for a net other than seed 20, _net-seed<N> tags.

Eval 2 (2026-12-20, not gating): --field heuristic puts the heuristic bot in every field seat;
--field styles plays the M3 styles mixed table (heuristic, greedy, the 60M seed-20 net), each deal
12 times (stacker.evaluate.mixed_table_differences), and the search minus the specialist per deal
cancels the fair share. --field-epsilon then sets only the noise the search's chains assume of
its rivals, which no longer matches the field: that mismatch is what these runs measure. Files get
_field-heuristic or _field-styles in place of _field-eps<epsilon>.

Softmax plan S1 (decision log 2026-12-20): --play-model soft --temperature T makes the MCMC
search's chains assume Softmax(T) rivals instead of TopThree(--field-epsilon); files get _soft-T<T>.
The default, top3, is every earlier run.
"""

import argparse
import csv
import json
import multiprocessing
import random
import statistics
import sys
import time
from pathlib import Path

import torch

# The script lives in scripts/oracle_arms/; its siblings in scripts/ are imported by name.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_agents import git_state, select_deals
from evaluate_checkpoints import mixed_table_field
from oracle_arms.cheating_search import (
    DEFAULT_TOP_MOVES, NO_CUTOFF, CheatingSearchAgent, HonestSearchAgent, Softmax, TopThree, noisy_specialist,
)
from oracle_arms.mcmc_search import DEFAULT_CHAINS, DEFAULT_STEPS, MCMCSearchAgent
from oracle_arms.run_eval_path import CHECKPOINT, RUNS_DIR, load_run

from stacker.agents import greedy_agent
from stacker.dmc import checkpoint_agent, load_checkpoint_net
from stacker.evaluate import bootstrap_ci, mixed_table_differences, rotation_scores
from stacker.heuristic import heuristic_agent

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "results" / "specialist_explore" / "oracle_cheating_search"
FOUR_PLAYERS = 4
# 1v3: the search holds one seat, the specialist the other three.
TEST_SEATS = (0,)
DEV_DEAL_SEED = 22
DEFAULT_DEALS = 200
THREADS_PER_WORKER = 1
BOOTSTRAP_SEED = 22
# Points per hand: about 7% over the fair 0.75 share of one seat at 4 players.
READING_THRESHOLD = 0.05
LARGE = "large: knowing the hands is worth a lot to a planner"
SMALL = "small: knowing the hands is worth little even with planning"
INCONCLUSIVE = "inconclusive: CI straddles the threshold"
# The W512 120M nets (Adam 3e-4, checkpoint 37500) the search can run on, by training seed; seed 20
# is BASE_RUN, the net every dev run used. Dial 6 confirms on seeds 20, 21 and 23.
NET_RUN_TEMPLATE = "4p1d_dmc_teapot_a24_u37500_seed{net_seed}_adam-lr3e-4"
DEFAULT_NET_SEED = 20
CONFIRM_NET_SEEDS = (20, 21, 23)
# --play-model values: the hard top-3 model (every run before the softmax plan) or Softmax.
TOP_THREE_MODEL = "top3"
SOFT_MODEL = "soft"
# --field values: the ε-noisy specialist (every run before eval 2), the heuristic bot in every
# field seat, or the M3 styles mixed table.
NOISY_FIELD = "noisy"
HEURISTIC_FIELD = "heuristic"
STYLES_FIELD = "styles"
# The styles table's net seat: the 60M seed-20 net (plot_arms.STYLES_NET_RUN, as in M3 and M4).
STYLES_NET_RUN = "4p1d_dmc_teapot_a24_u18750_seed20"
STYLES_NET_CHECKPOINT = "checkpoint_018750.pt"
# --sampler values: the keep_true re-deal of the honest curve, or MCMC guesses (Dial 2c).
REDEAL_SAMPLER = "redeal"
MCMC_SAMPLER = "mcmc"


def cheating_summary(deal_records):
    """
    Mean gap with its 95% deal-bootstrap CI, the override rate and the reading.
    deal_records: one dict per deal with
      gap: search points per hand minus the specialist's, from paired_differences;
      searched_turns: the search seat's turns with at least two moves tried (forced turns excluded);
      overrides: those turns where it played a move other than the top-Q move.
    Returns a dict: deals, gap, gap_low, gap_high, searched_turns, overrides, override_rate,
      threshold, reading.
    The override rate pools turns over all deals, so each searched turn weighs the same.
    """
    gaps = []
    searched_turns = 0
    overrides = 0
    for record in deal_records:
        gaps.append(record["gap"])
        searched_turns += record["searched_turns"]
        overrides += record["overrides"]
    mean_gap, gap_low, gap_high = bootstrap_ci(gaps, random.Random(BOOTSTRAP_SEED))

    if gap_low > READING_THRESHOLD:
        reading = LARGE
    elif gap_high < READING_THRESHOLD:
        reading = SMALL
    else:
        reading = INCONCLUSIVE

    if searched_turns > 0:
        override_rate = overrides / searched_turns
    else:
        override_rate = 0.0

    return {
        "deals": len(gaps),
        "gap": mean_gap,
        "gap_low": gap_low,
        "gap_high": gap_high,
        "searched_turns": searched_turns,
        "overrides": overrides,
        "override_rate": override_rate,
        "threshold": READING_THRESHOLD,
        "reading": reading,
    }


# Each worker loads the specialist once and keeps it here.
worker_net = {}


def load_worker_net(run_name, field):
    """
    Pool initializer: one torch thread, the specialist (run_name at CHECKPOINT) loaded once, and
    for the styles field its net seat (STYLES_NET_RUN) as well.
    """
    torch.set_num_threads(THREADS_PER_WORKER)
    worker_net["net"], unused_config = load_run(run_name)
    if field == STYLES_FIELD:
        styles_dir = RUNS_DIR / STYLES_NET_RUN
        styles_config = json.loads((styles_dir / "config.json").read_text())
        worker_net["styles_net"] = load_checkpoint_net(styles_dir / STYLES_NET_CHECKPOINT, styles_config)


def field_agents_for(field, net, history_window, field_epsilon, styles_net=None):
    """
    The field's agents. field: NOISY_FIELD, HEURISTIC_FIELD or STYLES_FIELD.
    net, history_window: the specialist; field_epsilon: the noisy field's off-top rate.
    styles_net: (net, history_window) of the styles table's net seat, for STYLES_FIELD only.
    Returns a list: one agent that sits in every field seat (noisy, heuristic), or the styles
    table's three agents in seat order (heuristic, greedy, net), as mixed_table_differences takes.
    """
    if field == NOISY_FIELD:
        return [noisy_specialist(net, history_window, field_epsilon)]
    elif field == HEURISTIC_FIELD:
        return [heuristic_agent]
    else:
        styles_model, styles_window = styles_net

        def styles_net_agent(observation, actions, rng):
            return checkpoint_agent(styles_model, styles_window, observation, actions, rng)

        return mixed_table_field(STYLES_FIELD, styles_net_agent, [])


def paired_gap(deck_order, deal_index, seed, test_agent, baseline_agent, field_agent):
    """
    Points per hand of test_agent minus baseline_agent, each in the test seat of the deal's 4
    rotations against field_agent. Both games use the same rng names (seed, deal_index, rotation),
    so the field's random draws line up as long as the two seat agents draw alike.
    """
    test_scores = rotation_scores(deck_order, FOUR_PLAYERS, test_agent, field_agent, TEST_SEATS, seed, deal_index)
    baseline_scores = rotation_scores(
        deck_order, FOUR_PLAYERS, baseline_agent, field_agent, TEST_SEATS, seed, deal_index
    )
    return (sum(test_scores) - sum(baseline_scores)) / FOUR_PLAYERS


def deal_job(job):
    """
    One deal's record for cheating_summary.
    job: (deck_order, deal_index, seed, field_epsilon, samples, keep_true, search_cutoff, sampler,
    chains, steps, field, temperature); sampler MCMC_SAMPLER runs MCMCSearchAgent with chains x steps (seeded by the deal
    index, its chains assuming Softmax(temperature) rivals, or TopThree(field epsilon) when temperature
    is None); otherwise samples 0 runs the cheating search,
    above 0 the honest search with that many guesses (seeded by the deal index); search_cutoff
    NO_CUTOFF searches the whole game, a number only the late game.
    The record also holds feasible_counts: per searched turn, the explaining MCMC endpoints (empty
    for the other searches).
    The gap is the search's points per hand minus the greedy specialist's, against the noisy field
    (paired_gap). At epsilon 0 the specialist's side is exactly its fair share, 0.75.
    """
    deck_order, deal_index, seed, field_epsilon, samples, keep_true, search_cutoff, sampler, chains, steps, field, temperature = job
    net, history_window = worker_net["net"]
    # Each deal's guesses get their own seed (the deal index), so a deal replays the same alone or
    # in a pool.
    if sampler == MCMC_SAMPLER:
        if temperature is None:
            play_model = TopThree(field_epsilon)
        else:
            play_model = Softmax(temperature)
        search_agent = MCMCSearchAgent(
            net, history_window, DEFAULT_TOP_MOVES, deal_index, search_cutoff, chains, steps, play_model
        )
    elif samples == 0:
        search_agent = CheatingSearchAgent(net, history_window, DEFAULT_TOP_MOVES, search_cutoff)
    else:
        search_agent = HonestSearchAgent(
            net, history_window, DEFAULT_TOP_MOVES, samples, deal_index, keep_true, search_cutoff
        )
    field_agents = field_agents_for(field, net, history_window, field_epsilon, worker_net.get("styles_net"))

    def specialist(observation, actions, rng):
        return checkpoint_agent(net, history_window, observation, actions, rng)

    # One field agent sits in every field seat; the styles table's three rotate through them. In
    # the styles table each game's rng is named from seed and the deal's place in the list given,
    # so one deal at a time goes in with the deal index folded into the seed: names stay unique
    # per deal and identical for the search and the specialist.
    if len(field_agents) == 1:
        gap = paired_gap(deck_order, deal_index, seed, search_agent, specialist, field_agents[0])
    else:
        deal_seed = f"{seed}:{deal_index}"
        search_difference = mixed_table_differences([deck_order], FOUR_PLAYERS, search_agent, field_agents, deal_seed)[0]
        specialist_difference = mixed_table_differences([deck_order], FOUR_PLAYERS, specialist, field_agents, deal_seed)[0]
        gap = search_difference - specialist_difference

    return {
        "deal": deal_index,
        "gap": gap,
        "searched_turns": search_agent.searched_turns,
        "overrides": search_agent.overrides,
        "feasible_counts": getattr(search_agent, "feasible_counts", []),
    }


def main(argv=None):
    """Plays the dev deals in parallel, writes summary.json and per_deal.csv, prints the result."""
    parser = argparse.ArgumentParser(description="Cheating search vs the specialist, dev deals.")
    parser.add_argument("--deals", type=int, default=DEFAULT_DEALS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=DEV_DEAL_SEED, help="dev deal seed, ≥ 10")
    parser.add_argument("--field-epsilon", type=float, default=0.0, help="field's off-top move rate")
    parser.add_argument("--samples", type=int, default=0, help="guesses per turn; 0 = cheating search")
    parser.add_argument("--keep-true", type=float, default=0.0, help="honest search: chance a card keeps its owner")
    parser.add_argument("--search-cutoff", type=int, default=NO_CUTOFF,
                        help="search only at or below this many unseen cards; default: whole game")
    parser.add_argument("--sampler", choices=(REDEAL_SAMPLER, MCMC_SAMPLER), default=REDEAL_SAMPLER,
                        help="honest search guesses: keep_true re-deal (with --samples) or MCMC chains")
    parser.add_argument("--chains", type=int, default=DEFAULT_CHAINS, help="mcmc: chains per searched turn")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="mcmc: swaps per chain")
    parser.add_argument("--play-model", choices=(TOP_THREE_MODEL, SOFT_MODEL), default=TOP_THREE_MODEL,
                        help="mcmc: the chains' model of the rivals")
    parser.add_argument("--temperature", type=float, help="--play-model soft: the softmax temperature (points)")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="where the files go (smoke runs: scratch/)")
    parser.add_argument("--net-seed", type=int, choices=CONFIRM_NET_SEEDS, default=DEFAULT_NET_SEED,
                        help="training seed of the W512 120M net that plays every role")
    parser.add_argument("--confirm", action="store_true", help="sealed deals, test seed 0-2, committed code only")
    parser.add_argument("--field", choices=(NOISY_FIELD, HEURISTIC_FIELD, STYLES_FIELD), default=NOISY_FIELD,
                        help="who sits in the field seats; --field-epsilon stays the noise the chains assume")
    args = parser.parse_args(argv)
    # A confirm run must be reproducible from its recorded commit.
    if args.confirm:
        unused_commit, uncommitted = git_state(REPO_ROOT)
        if uncommitted:
            parser.error("--confirm refuses to run with uncommitted code under src/, scripts/ or tests/")
    # The MCMC search is built for the late game only, and takes no keep_true guesses.
    if args.sampler == MCMC_SAMPLER:
        if args.search_cutoff is NO_CUTOFF:
            parser.error("--sampler mcmc needs --search-cutoff")
        if args.samples != 0 or args.keep_true != 0.0:
            parser.error("--sampler mcmc takes --chains and --steps, not --samples or --keep-true")
    # The soft model needs its temperature, and only the MCMC search has a play model.
    temperature = None
    if args.play_model == SOFT_MODEL:
        if args.sampler != MCMC_SAMPLER or args.temperature is None or args.temperature <= 0.0:
            parser.error("--play-model soft needs --sampler mcmc and --temperature > 0")
        temperature = args.temperature
    elif args.temperature is not None:
        parser.error("--temperature needs --play-model soft")
    # keep_true only means something for the honest search.
    if args.samples == 0 and args.keep_true != 0.0:
        parser.error("--keep-true needs --samples > 0")

    deck_orders = select_deals(FOUR_PLAYERS, args.deals, args.seed, confirm=args.confirm)
    run_name = NET_RUN_TEMPLATE.format(net_seed=args.net_seed)
    # Missing nets stop the run here: a pool whose initializer fails restarts its workers forever.
    needed_checkpoints = [RUNS_DIR / run_name / CHECKPOINT]
    if args.field == STYLES_FIELD:
        needed_checkpoints.append(RUNS_DIR / STYLES_NET_RUN / STYLES_NET_CHECKPOINT)
    for checkpoint_path in needed_checkpoints:
        if not checkpoint_path.exists():
            parser.error(f"missing net checkpoint {checkpoint_path}")
    jobs = []
    for deal_index in range(len(deck_orders)):
        jobs.append((deck_orders[deal_index], deal_index, args.seed, args.field_epsilon, args.samples, args.keep_true,
                     args.search_cutoff, args.sampler, args.chains, args.steps, args.field, temperature))

    start = time.perf_counter()
    deal_records = []
    with multiprocessing.Pool(args.workers, initializer=load_worker_net, initargs=(run_name, args.field)) as pool:
        for record in pool.imap(deal_job, jobs):
            deal_records.append(record)
    seconds = time.perf_counter() - start

    # Which player sat in the search seat: the MCMC search, or samples 0 is the cheating search.
    if args.sampler == MCMC_SAMPLER:
        agent_name = "mcmc"
    elif args.samples == 0:
        agent_name = "cheating"
    else:
        agent_name = "honest"
    summary = cheating_summary(deal_records)
    commit, uncommitted_code = git_state(REPO_ROOT)
    summary.update({
        "specialist_run": run_name, "checkpoint": CHECKPOINT, "confirm": args.confirm, "field": args.field,
        "play_model": args.play_model, "temperature": temperature, "top_moves": DEFAULT_TOP_MOVES,
        "seed": args.seed, "field_epsilon": args.field_epsilon, "seconds": seconds,
        "agent": agent_name, "samples": args.samples, "keep_true": args.keep_true,
        "search_cutoff": args.search_cutoff, "sampler": args.sampler,
        "git_commit": commit, "uncommitted_code": uncommitted_code,
    })
    # MCMC runs: how many guesses each searched turn rested on, how often none explained the moves,
    # and the worker-seconds per searched turn (wall time x workers, specialist games included),
    # which sizes the next run's ETA.
    if args.sampler == MCMC_SAMPLER:
        all_feasible_counts = []
        for record in deal_records:
            all_feasible_counts.extend(record["feasible_counts"])
        fallback_turns = 0
        for count in all_feasible_counts:
            if count == 0:
                fallback_turns = fallback_turns + 1
        summary["chains"] = args.chains
        summary["steps"] = args.steps
        if len(all_feasible_counts) > 0:
            summary["median_feasible"] = statistics.median(all_feasible_counts)
            summary["fallback_share"] = fallback_turns / len(all_feasible_counts)
            summary["worker_seconds_per_searched_turn"] = seconds * args.workers / len(all_feasible_counts)
    # The first run (epsilon 0) kept the plain names; each noisy field gets its own files.
    if args.field != NOISY_FIELD:
        suffix = f"_field-{args.field}"
    elif args.field_epsilon == 0.0:
        suffix = ""
    else:
        suffix = f"_field-eps{args.field_epsilon:.2f}"
    # Each honest point of the curve gets its own files, and no reading: the cheating search's
    # rule does not apply to it (Nate reads the curve from the plot).
    if args.samples > 0:
        suffix = f"_honest-k{args.samples}-p{args.keep_true:.2f}" + suffix
        summary["reading"] = None
    # An MCMC run names its sampler size; it carries no reading (its rule is pre-registered).
    if args.sampler == MCMC_SAMPLER:
        suffix = f"_mcmc-c{args.chains}-s{args.steps}" + suffix
        if temperature is not None:
            suffix = suffix + f"_soft-T{temperature:g}"
        summary["reading"] = None
    # A late-only run gets its own files and no automatic reading: its rule is read by hand.
    if args.search_cutoff is not NO_CUTOFF:
        suffix = f"_late-u{args.search_cutoff}" + suffix
        summary["reading"] = None
    # Every run before Dial 5 used dev seed 22 and left it out of the name; other seeds say so.
    if args.seed != DEV_DEAL_SEED:
        suffix = suffix + f"_seed{args.seed}"
    # Dial 6: a net other than BASE_RUN, and sealed deals, each say so in the name.
    if args.net_seed != DEFAULT_NET_SEED:
        suffix = suffix + f"_net-seed{args.net_seed}"
    if args.confirm:
        suffix = suffix + "_confirm"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / f"summary{suffix}.json").write_text(json.dumps(summary, indent=2) + "\n")

    with open(args.output_dir / f"per_deal{suffix}.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["deal", "gap", "searched_turns", "overrides", "feasible_total", "fallback_turns"])
        for record in deal_records:
            fallback_turns = 0
            for count in record["feasible_counts"]:
                if count == 0:
                    fallback_turns = fallback_turns + 1
            writer.writerow([record["deal"], record["gap"], record["searched_turns"], record["overrides"],
                             sum(record["feasible_counts"]), fallback_turns])

    print(f"deals: {summary['deals']}, seconds: {seconds:.0f}")
    print(f"gap: {summary['gap']:+.4f} [{summary['gap_low']:+.4f}, {summary['gap_high']:+.4f}] points per hand")
    print(f"override rate: {summary['override_rate']:.3f} ({summary['overrides']} of {summary['searched_turns']})")
    print(f"reading: {summary['reading']}")


if __name__ == "__main__":
    main()
