"""
Collects the rollouts of the match-aware check (stage plan `specialist_levers`, stage 1, piece 6a).

Replays the self-field dev games (the dev net in all four seats, seed 22: the same games as the
specialist_analysis stage 1 decision table). At a sample of the net's real decisions (two or more
legal moves), the top moves by Q are each played out many times on re-dealt hidden cards
(rollouts.finish_order_counts), and the finish-order counts are saved. Pricing those counts in
match wins is a separate step (match_cost_summary), so a re-price never reruns the rollouts.

Each move's rollouts come in two halves on two named rngs: half A chooses the picks, half B prices
them (compare.compare_picks). Every move of a decision uses the same two rng names (common random
numbers), so moves differ by the move, not by luckier re-deals.

Dev deals only: select_deals refuses the test seeds, and sealed deals are never loaded.
Run from the repo root, e.g. a 2-minute probe:
    PYTHONPATH=src:scripts .venv/bin/python scripts/match_aware/run_check.py --deals 4 --every 4 --rollouts 32
Output: runs/specialist_analysis/match_aware_rollouts_dev_n<N>_r<R>_every<K>_seed<S>.jsonl (one row per sampled
decision) and a .json beside it (arguments, git commit, rows, seconds, the self-check).
Self-check: at every sampled decision the move the game played is the net's top-Q move, so the
replay is the real game and the agent is the net that scored the moves.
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

# The script lives in scripts/match_aware/; its siblings in scripts/ are imported by name.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build_playout_values import DEV_DEAL_SEED, FOUR_PLAYERS, OUTPUT_DIR, REPO_ROOT
from build_seed_agreement import DEV_NET_RUN, load_net
from evaluate_agents import git_state, select_deals
from match_aware.rollouts import finish_order_counts

from stacker.cards import CONFIGS, deal_from_order
from stacker.decision_table import action_text, net_q_values, net_ranks
from stacker.dmc import checkpoint_agent
from stacker.game import HandState, apply_action, legal_actions, observe

# Moves played out per decision: the net's top 3 by Q (all of them if fewer are legal).
TOP_MOVES = 3
# The stage 1 self-field game is the one played with agent rng label 0.
SELF_FIELD_LABEL = 0
CHOOSE_HALF = "A"
SCORE_HALF = "B"
# One torch thread per worker: the workers already fill the cores.
THREADS_PER_WORKER = 1

# Set once per worker process by load_worker_net, so each worker loads the net only once.
worker_net = None


def load_worker_net():
    """Loads the dev net into this process (a multiprocessing initializer)."""
    global worker_net
    torch.set_num_threads(THREADS_PER_WORKER)
    worker_net = load_net(DEV_NET_RUN)


def is_sampled(seed, deal_index, decision_number, every):
    """
    True for about one decision in `every`, the same ones on every run: a named rng per decision,
    so the sample is spread over the whole hand rather than always the first decision.
    """
    sample_rng = random.Random(f"match_aware_sample:{seed}:{deal_index}:{decision_number}")
    return sample_rng.random() < 1.0 / every


def counts_as_rows(counts):
    """A finish-order Counter as a json-friendly list of [first seat, second seat, rollouts]."""
    rows = []
    for (first_seat, second_seat), rollouts in sorted(counts.items()):
        rows.append([first_seat, second_seat, rollouts])
    return rows


def collect_deal(deck_order, deal_index, seed, every, rollouts):
    """
    Plays one self-field dev game and returns the rollout rows of its sampled decisions.
    deck_order, deal_index, seed: the dev deal, as select_deals gives it. every: sample about one
    decision in `every`. rollouts: total per move, split evenly between halves A and B.
    Returns a list of dicts, one per sampled decision: deal, decision_number, seat, cards_left,
    move_texts and q_values (top moves, highest Q first), played_is_top (the self-check),
    counts_choose and counts_score (one counts list per move, half A and half B).
    """
    net, history_window = worker_net
    net_agent = functools.partial(checkpoint_agent, net, history_window)
    seat_agents = [net_agent] * FOUR_PLAYERS
    half_rollouts = rollouts // 2

    num_decks = CONFIGS[FOUR_PLAYERS].num_decks
    dealt = deal_from_order(deck_order, FOUR_PLAYERS)
    state = HandState(dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)
    agent_rng = random.Random(f"{seed}:{deal_index}:{SELF_FIELD_LABEL}")

    rows = []
    trace = []
    decision_number = 0
    while state.turn is not None:
        acting_seat = state.turn
        actions = legal_actions(state)
        observation = observe(state, trace)
        action = net_agent(observation, actions, agent_rng)

        if len(actions) >= 2:
            if is_sampled(seed, deal_index, decision_number, every):
                q_values = net_q_values(net, history_window, observation, actions)
                ranks = net_ranks(q_values)

                # The top moves, highest Q first; the first rank-1 move is the one the net plays.
                top_indices = []
                for rank in range(1, len(actions) + 1):
                    for index in range(len(actions)):
                        if ranks[index] == rank and len(top_indices) < TOP_MOVES:
                            top_indices.append(index)

                move_texts = []
                top_q_values = []
                counts_choose = []
                counts_score = []
                for index in top_indices:
                    move = actions[index]
                    choose_rng = random.Random(f"match_aware:{seed}:{deal_index}:{decision_number}:{CHOOSE_HALF}")
                    score_rng = random.Random(f"match_aware:{seed}:{deal_index}:{decision_number}:{SCORE_HALF}")
                    move_texts.append(action_text(move))
                    top_q_values.append(q_values[index])
                    counts_choose.append(counts_as_rows(
                        finish_order_counts(state, trace, move, seat_agents, choose_rng, half_rollouts)))
                    counts_score.append(counts_as_rows(
                        finish_order_counts(state, trace, move, seat_agents, score_rng, half_rollouts)))

                cards_left = []
                for hand in state.hands:
                    cards_left.append(len(hand))
                rows.append({
                    "deal": deal_index,
                    "decision_number": decision_number,
                    "seat": acting_seat,
                    "cards_left": cards_left,
                    "move_texts": move_texts,
                    "q_values": top_q_values,
                    "played_is_top": action == actions[top_indices[0]],
                    "counts_choose": counts_choose,
                    "counts_score": counts_score,
                })
            decision_number = decision_number + 1

        # The real game goes on with the move the net chose.
        trace.append((acting_seat, action))
        apply_action(state, action)
    return rows


def collect_deal_job(job):
    """collect_deal for one (deck_order, deal_index, seed, every, rollouts) tuple (a pool job)."""
    return collect_deal(*job)


def main(argv=None):
    """
    Parses the command line, collects the rollouts over the dev deals (in parallel workers),
    writes the rows and the summary, prints the self-check. Returns the rows file's path.
    """
    parser = argparse.ArgumentParser(description="Rollouts of the match-aware check, dev deals.")
    parser.add_argument("--deals", type=int, required=True, help="number of dev deals N")
    parser.add_argument("--every", type=int, required=True, help="sample about one decision in K")
    parser.add_argument("--rollouts", type=int, required=True, help="rollouts per move, split A/B")
    parser.add_argument("--workers", type=int, default=1, help="processes; deals are split among them")
    parser.add_argument("--seed", type=int, default=DEV_DEAL_SEED, help="dev deal seed, ≥ 10")
    args = parser.parse_args(argv)

    # confirm=False: dev shuffles from the seed; select_deals refuses a test seed (0–2).
    deck_orders = select_deals(FOUR_PLAYERS, args.deals, args.seed, confirm=False)
    jobs = []
    for deal_index in range(len(deck_orders)):
        jobs.append((deck_orders[deal_index], deal_index, args.seed, args.every, args.rollouts))

    run_name = f"match_aware_rollouts_dev_n{args.deals}_r{args.rollouts}_every{args.every}_seed{args.seed}"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows_path = OUTPUT_DIR / (run_name + ".jsonl")
    summary_path = OUTPUT_DIR / (run_name + ".json")

    # Rows are written deal by deal as workers finish, so a long run keeps what it has.
    start = time.perf_counter()
    all_rows = []
    with open(rows_path, "w") as rows_file:
        with multiprocessing.Pool(args.workers, initializer=load_worker_net) as pool:
            for deal_rows in pool.imap(collect_deal_job, jobs):
                for row in deal_rows:
                    rows_file.write(json.dumps(row) + "\n")
                    all_rows.append(row)
    seconds = time.perf_counter() - start

    played_is_top = 0
    for row in all_rows:
        if row["played_is_top"]:
            played_is_top = played_is_top + 1

    commit, uncommitted_code = git_state(REPO_ROOT)
    summary = {
        "net": DEV_NET_RUN,
        "deals": args.deals,
        "seed": args.seed,
        "every": args.every,
        "rollouts": args.rollouts,
        "workers": args.workers,
        "rows": len(all_rows),
        "played_is_top": played_is_top,
        "seconds": seconds,
        "git_commit": commit,
        "uncommitted_code": uncommitted_code,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"rows: {len(all_rows)}")
    print(f"played move is the top-Q move: {played_is_top} of {len(all_rows)}")
    print(f"seconds: {seconds:.1f}")
    print(f"wrote: {rows_path}")
    return rows_path


if __name__ == "__main__":
    main()
