"""
Runs the mistake replay (stage plan `mistake_replay`, piece 7): saves what v0.1's top 3 moves score on
many possible deals, at choices where its top move may have been a mistake.

One job is one deal at one home table: play the hand with v0.1 in one seat, keep its misses and a sample
of its other choices (find_positions), re-deal the cards it could not see (redeal_position), and play
its top 3 out on every re-deal, once with the home rivals and once with each held-out table. Every raw
score is saved; read_mistake_replay.py does the reading.

Tables (each three rivals; their order round the table shifts with the deal):
  home-self       v0.1 and its siblings, training seeds 20 and 21
  home-styles     heuristic, greedy and the 60M net
  held-out-nets   three older strong nets (evaluate_checkpoints.MIXED_TABLES "nets")
  held-out-noisy  the epsilon 0.25 W512 specialist in all three seats
Held-out rivals only finish the hands. The moves before the choice always come from the home rivals.

Dev deals only: diagnostic, no claims. Run from the repo root:
  PYTHONPATH=src:scripts .venv/bin/python scripts/mistake_replay/run_mistake_replay.py --deals N --workers W
--first-deal K skips deals 0 to K-1, so a finished run of K deals can be carried on instead of repeated.
--stop-early gives up on a position once too many of its chains have failed for it to be read. Such a
position is saved with no re-deals. The gains read from the run do not change (redeal_position).
--rivals six re-deals without knowing who sits where: each rival might be any of the six home-table bots
(stage plan, "Check A"). The real rivals still made the past moves and still finish the hands.
--flagged-only keeps the misses alone, the same ones a full run keeps. compare_rivals.py reads such runs.
Output: runs/mistake_replay/<run name>.jsonl (one line per position) and .json (arguments, commit, time).
"""

import argparse
import functools
import json
import multiprocessing
import random
import sys
import time
from pathlib import Path

import torch

# The script lives in scripts/mistake_replay/; its siblings in scripts/ are imported by name.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build_playout_values import styles_field_agents
from evaluate_agents import git_state, select_deals
from evaluate_checkpoints import listed_net_checkpoints, mixed_table_field
from mistake_replay.find_positions import PILOT_KEEP_RATE, find_positions
from mistake_replay.read_mistake_replay import (
    HELD_OUT_NETS,
    HELD_OUT_NOISY,
    HELD_OUT_TABLES,
    HOME_SELF,
    HOME_STYLES,
    HOME_TABLES,
    KNOWN_RIVALS,
    RAW_DIR,
    RIVAL_CHOICES,
    SIX_RIVALS,
)
from mistake_replay.redeal_position import rebuild_position, redeal_position
from mistake_replay.warm_up import PLAIN, WARM_UPS
from oracle_arms.cheating_search import noisy_specialist
from oracle_arms.run_eval_path import BASE_RUN, load_run
from oracle_arms.run_weighted_guess import V01_RUN, mixed_field_seats
from oracle_arms.weighted_guess import FIELD_EPSILON, remember_answers

from stacker.decision_table import move_playout_values, net_q_values, replay_moves
from stacker.dmc import checkpoint_agent, load_checkpoint_net
from stacker.game import legal_actions

REPO_ROOT = Path(__file__).resolve().parents[2]
FOUR_PLAYERS = 4
RIVALS_PER_TABLE = 3
# The moves compared: the net's own and its next two.
TOP_MOVES = 3
# v0.1's siblings: the same recipe from other training seeds.
SIBLING_RUNS = (
    "4p1d_dmc_teapot_a24_u37500_seed20_width1024-adam-lr3e-4",
    "4p1d_dmc_teapot_a24_u37500_seed21_width1024-adam-lr3e-4",
)
NETS_TABLE = "nets"
# The pilot's dev deal seed (the main run uses 44).
PILOT_DEAL_SEED = 43
# Starting sizes for the pilot: 16 chains and 200 swaps are the earlier sampler runs' sizes, and the
# spacing is a guess that the readability check tests.
DEFAULT_CHAINS = 16
DEFAULT_DEALS_PER_CHAIN = 8
DEFAULT_WARM_UP_SWAPS = 200
DEFAULT_SPACING_SWAPS = 50
THREADS_PER_WORKER = 1

# What each worker process loads once: "tested" (v0.1 as an agent), "q_scorer", and "rivals" by table.
worker_agents = {}


def load_worker():
    """Pool initializer: one torch thread per worker, then v0.1 and the rivals of all four tables."""
    torch.set_num_threads(THREADS_PER_WORKER)
    (tested_net, tested_window), unused_config = load_run(V01_RUN)
    tested_agent = functools.partial(checkpoint_agent, tested_net, tested_window)

    # Home table 1: v0.1 itself and its two siblings.
    self_rivals = [tested_agent]
    for run_name in SIBLING_RUNS:
        (net, history_window), unused_config = load_run(run_name)
        self_rivals.append(functools.partial(checkpoint_agent, net, history_window))

    # Held-out table 1: the three nets that evaluation's mixed table names.
    listed_agents = []
    for checkpoint_path, run_config in listed_net_checkpoints(NETS_TABLE):
        net, history_window = load_checkpoint_net(checkpoint_path, run_config)
        listed_agents.append(functools.partial(checkpoint_agent, net, history_window))

    # Held-out table 2: the specialist that sometimes plays its 2nd or 3rd best move.
    (noisy_net, noisy_window), unused_config = load_run(BASE_RUN)
    noisy_agent = noisy_specialist(noisy_net, noisy_window, FIELD_EPSILON)

    worker_agents["tested"] = tested_agent
    worker_agents["q_scorer"] = functools.partial(net_q_values, tested_net, tested_window)
    worker_agents["rivals"] = {
        HOME_SELF: self_rivals,
        HOME_STYLES: styles_field_agents(),
        HELD_OUT_NETS: mixed_table_field(NETS_TABLE, None, listed_agents),
        HELD_OUT_NOISY: [noisy_agent] * RIVALS_PER_TABLE,
    }


def replay_game(job, tested_agent, q_scorer, rivals):
    """
    One deal at one home table: its kept positions, each with the raw scores of its re-deals.
    job: dict with deck_order, deal, seed, home_table, keep_rate, chains, deals_per_chain,
      warm_up_swaps, spacing_swaps, warm_up, stop_early, rivals and flagged_only.
    tested_agent: v0.1 as an agent. q_scorer: q_scorer(observation, actions) -> its Q per action.
    rivals: dict, table name -> its three rival agents.
    Returns a list of dicts, one per position: home_table, deal, seat, turn_index, unseen_cards, flagged,
      weight; moves (M texts, the moves played out); top_index (the net's move among them);
      real_values (M scores on the real deal); chains (N ints, the chain of each re-deal);
      different_deals (how many of the N re-deals are not repeats); values (table name -> [N][M] scores).
    """
    deal_index = job["deal"]
    seed = job["seed"]
    home_table = job["home_table"]
    home_agents, tested_seat = mixed_field_seats(deal_index, tested_agent, rivals[home_table])

    # The home table's name takes the rotation's place in the game rng's name.
    rows, unused_points = move_playout_values(
        job["deck_order"], deal_index, FOUR_PLAYERS, home_agents, [tested_seat], q_scorer, seed,
        rotation=home_table, top_moves=TOP_MOVES)
    label = f"{seed}:{deal_index}:{home_table}"
    kept_positions = find_positions(rows, random.Random(f"{label}:find"), job["keep_rate"])
    # Dropped after the draw, so the misses kept are the ones a full run keeps.
    positions = []
    for position in kept_positions:
        if position["flagged"] or not job["flagged_only"]:
            positions.append(position)

    # Who finishes the hands: the home rivals, then each held-out table. v0.1 keeps its seat.
    finishing_agents = {home_table: home_agents}
    for table in HELD_OUT_TABLES:
        finishing_agents[table], unused_seat = mixed_field_seats(deal_index, tested_agent, rivals[table])

    # The chains ask the bots the same questions again and again, so they remember their answers. Only
    # the chains: a remembered answer would hide the heuristic's random draws in a played-out hand.
    remembering_agents = []
    for agent in home_agents:
        remembering_agents.append(remember_answers(agent))
    # Each of the six bots is wrapped once, so all three rival seats share its answers.
    if job["rivals"] == SIX_RIVALS:
        rival_bots = []
        for table in HOME_TABLES:
            for agent in rivals[table]:
                rival_bots.append(remember_answers(agent))
    else:
        rival_bots = None

    records = []
    for position in positions:
        turn_index = position["turn_index"]
        state, trace = rebuild_position(
            job["deck_order"], deal_index, FOUR_PLAYERS, home_agents, seed, home_table, turn_index)

        # The moves that were played out, and where the net's own move sits among them.
        moves = []
        move_texts = []
        real_values = []
        top_index = None
        actions = legal_actions(state)
        for index in range(len(actions)):
            if position["playout_values"][index] is not None:
                if index == position["chosen_index"]:
                    top_index = len(moves)
                moves.append(actions[index])
                move_texts.append(position["move_texts"][index])
                real_values.append(position["playout_values"][index])

        unseen_cards = len(state.aside)
        for seat in range(FOUR_PLAYERS):
            if seat != tested_seat:
                unseen_cards += len(state.hands[seat])

        deals = redeal_position(
            state, trace, tested_seat, remembering_agents, job["chains"], job["deals_per_chain"],
            job["warm_up_swaps"], job["spacing_swaps"], random.Random(f"{label}:{turn_index}:redeal"),
            warm_up=job["warm_up"], stop_early=job["stop_early"], rival_bots=rival_bots)

        chains = []
        different_deals = set()
        values = {}
        for table in finishing_agents:
            values[table] = []
        for draw in range(len(deals)):
            chain, deal = deals[draw]
            chains.append(chain)
            # v0.1's hand never changes and the set-aside cards are what is left, so the hands name the deal.
            hands = []
            for hand in deal.hands:
                hands.append(tuple(sorted(hand)))
            different_deals.add(tuple(hands))
            # One rng per re-deal, shared by every move and table; replay_moves copies it.
            replay_rng = random.Random(f"{label}:{turn_index}:{draw}:replay")
            for table in finishing_agents:
                values[table].append(replay_moves(deal, trace, moves, finishing_agents[table], replay_rng))

        records.append({
            "home_table": home_table,
            "deal": deal_index,
            "seat": tested_seat,
            "turn_index": turn_index,
            "unseen_cards": unseen_cards,
            "flagged": position["flagged"],
            "weight": position["weight"],
            "moves": move_texts,
            "top_index": top_index,
            "real_values": real_values,
            "chains": chains,
            "different_deals": len(different_deals),
            "values": values,
        })
    return records


def game_job(job):
    """Pool job: replay_game with the agents this worker loaded."""
    return replay_game(job, worker_agents["tested"], worker_agents["q_scorer"], worker_agents["rivals"])


def list_jobs(deck_orders, args):
    """
    The games to play: every deal from args.first_deal on, at both home tables, in deal order.
    deck_orders: list, one shuffled deck per deal, from deal 0. args: main's parsed arguments.
    Returns a list of job dicts (see replay_game).

    A job keeps its deal's own number, which names all of its random draws. So a deal gives the same
    rows whether it is played in one long run or in a later part.
    """
    jobs = []
    for deal_index in range(args.first_deal, len(deck_orders)):
        for home_table in HOME_TABLES:
            jobs.append({
                "deck_order": deck_orders[deal_index],
                "deal": deal_index,
                "seed": args.seed,
                "home_table": home_table,
                "keep_rate": args.keep_rate,
                "chains": args.chains,
                "deals_per_chain": args.deals_per_chain,
                "warm_up_swaps": args.warm_up_swaps,
                "spacing_swaps": args.spacing_swaps,
                "warm_up": args.warm_up,
                "stop_early": args.stop_early,
                "rivals": args.rivals,
                "flagged_only": args.flagged_only,
            })
    return jobs


def main(argv=None):
    """Plays the deals at both home tables in parallel workers and saves every score. Returns the .jsonl path."""
    parser = argparse.ArgumentParser(description="Mistake replay of v0.1, dev deals.")
    parser.add_argument("--deals", type=int, required=True, help="dev deals; each is played at both home tables")
    parser.add_argument("--first-deal", type=int, default=0, help="skip the deals before this one; --deals still counts from 0")
    parser.add_argument("--seed", type=int, default=PILOT_DEAL_SEED, help="dev deal seed, at least 10")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--chains", type=int, default=DEFAULT_CHAINS)
    parser.add_argument("--deals-per-chain", type=int, default=DEFAULT_DEALS_PER_CHAIN)
    parser.add_argument("--warm-up-swaps", type=int, default=DEFAULT_WARM_UP_SWAPS)
    parser.add_argument("--warm-up", choices=WARM_UPS, default=PLAIN, help="how chains warm up (warm_up.py)")
    parser.add_argument("--spacing-swaps", type=int, default=DEFAULT_SPACING_SWAPS)
    parser.add_argument("--stop-early", action="store_true", help="skip the rest of a position once it cannot be readable")
    parser.add_argument("--keep-rate", type=float, default=PILOT_KEEP_RATE, help="share of unflagged choices kept")
    parser.add_argument("--rivals", choices=RIVAL_CHOICES, default=KNOWN_RIVALS, help="what the re-dealing knows about the rivals")
    parser.add_argument("--flagged-only", action="store_true", help="keep only the choices the 2nd or 3rd move beat")
    parser.add_argument("--output-dir", type=Path, default=RAW_DIR, help="where the files go (smoke runs: scratch/)")
    args = parser.parse_args(argv)
    if not 0 <= args.first_deal < args.deals:
        parser.error(f"--first-deal must be 0 to {args.deals - 1}")

    # confirm=False: dev shuffles from the seed; select_deals refuses a test seed (0-2).
    deck_orders = select_deals(FOUR_PLAYERS, args.deals, args.seed, confirm=False)
    jobs = list_jobs(deck_orders, args)

    run_name = (f"replay_dev_n{args.deals}_seed{args.seed}_c{args.chains}x{args.deals_per_chain}"
                f"_s{args.warm_up_swaps}-{args.spacing_swaps}_keep{args.keep_rate:g}")
    # Plain runs keep the name they had before there was a choice of warm-up.
    if args.warm_up != PLAIN:
        run_name = run_name + "_" + args.warm_up
    if args.stop_early:
        run_name = run_name + "_stop"
    if args.rivals == SIX_RIVALS:
        run_name = run_name + "_six-rivals"
    if args.flagged_only:
        run_name = run_name + "_flagged"
    if args.first_deal > 0:
        run_name = run_name + f"_from{args.first_deal}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.output_dir / (run_name + ".jsonl")

    # Rows are written job by job, so a long run keeps what it has. imap returns jobs in order, so the
    # file is the same for any number of workers.
    start = time.perf_counter()
    num_positions = 0
    with open(raw_path, "w") as raw_file:
        with multiprocessing.Pool(args.workers, initializer=load_worker) as pool:
            jobs_done = 0
            for records in pool.imap(game_job, jobs):
                for record in records:
                    raw_file.write(json.dumps(record) + "\n")
                raw_file.flush()
                num_positions += len(records)
                jobs_done += 1
                print(f"games done: {jobs_done} of {len(jobs)}, positions: {num_positions}", flush=True)
    seconds = time.perf_counter() - start

    commit, uncommitted_code = git_state(REPO_ROOT)
    run_config = {
        "tested_net": V01_RUN,
        "deals": args.deals,
        "first_deal": args.first_deal,
        "seed": args.seed,
        "chains": args.chains,
        "deals_per_chain": args.deals_per_chain,
        "warm_up_swaps": args.warm_up_swaps,
        "spacing_swaps": args.spacing_swaps,
        "warm_up": args.warm_up,
        "stop_early": args.stop_early,
        "rivals": args.rivals,
        "flagged_only": args.flagged_only,
        "keep_rate": args.keep_rate,
        "workers": args.workers,
        "positions": num_positions,
        "seconds": seconds,
        "git_commit": commit,
        "uncommitted_code": uncommitted_code,
    }
    (args.output_dir / (run_name + ".json")).write_text(json.dumps(run_config, indent=2) + "\n")
    print(f"run name: {run_name}")
    print(f"positions: {num_positions}, seconds: {seconds:.1f}")
    return raw_path


if __name__ == "__main__":
    main()
