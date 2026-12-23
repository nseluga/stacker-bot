"""
Runs the bomb check (stage plan `bomb_timing`, piece B4): plays hands in which v0.1 holds four of a kind
once normally and once under each rule about bombs, and saves every score.

First the tune hands: both home tables, normal and all 8 hold rules. The best hold rule on them then
plays the test hands at all four tables, next to the normal game and the always-bomb rule. The normal
test games at the home tables also record the single bomb choices (bomb_choices.py). Only v0.1's own seat
follows a rule; a v0.1 among the rivals plays normally. The tables are run_mistake_replay.py's.

Dev deals only: diagnostic, no claims. Run from the repo root:
  PYTHONPATH=src:scripts .venv/bin/python scripts/bomb_timing/run_bomb_timing.py --workers W
Output: runs/bomb_timing/<run name>.jsonl (one line per deal and table) and .json (arguments, commit, time).
"""

import argparse
import functools
import json
import multiprocessing
import random
import time
from pathlib import Path

from bomb_timing.bomb_choices import play_and_compare
from bomb_timing.deal_bomb_hands import FOUR_PLAYERS, deal_bomb_hands
from bomb_timing.hold_rule import always_bomb_agent, holding_agent
from bomb_timing.read_bomb_timing import ALWAYS_BOMB, HOLD_RULES, NORMAL, RAW_DIR, REPO_ROOT, TEST, TUNE, best_rule
from evaluate_agents import git_state
from mistake_replay.read_mistake_replay import HELD_OUT_TABLES, HOME_TABLES
from mistake_replay.run_mistake_replay import load_worker, worker_agents
from oracle_arms.run_weighted_guess import V01_RUN, mixed_field_seats

from stacker.cards import CONFIGS, deal_from_order
from stacker.game import HandState, play_out

# Two dev deal seeds, so no deal can be in both sets.
TUNE_SEED = 47
TEST_SEED = 48
TUNE_HANDS = 4000
TEST_HANDS = 8000
# Jobs handed to a worker at a time. One job takes about a second.
JOBS_PER_BATCH = 4


def rule_agent(rule, normal_agent, q_scorer):
    """The tested player under one rule: NORMAL, ALWAYS_BOMB or a name in HOLD_RULES."""
    if rule == NORMAL:
        return normal_agent
    elif rule == ALWAYS_BOMB:
        return functools.partial(always_bomb_agent, normal_agent, q_scorer)
    else:
        card_limit, keep_four = HOLD_RULES[rule]
        return functools.partial(holding_agent, normal_agent, q_scorer, card_limit, keep_four)


def play_deal(job, tested_agent, q_scorer, rivals):
    """
    One deal at one table, played once per rule.
    job: dict with hand_set, seed, deal, deck_order, table, rules (names) and record_choices.
    tested_agent, q_scorer: v0.1 as an agent and as Q per action. rivals: table name -> three agents.
    Returns a dict: hand_set, deal, table, seat, scores (rule name -> v0.1's points) and choices
      (play_and_compare's, from the normal game; empty unless record_choices).
    Every rule gets the same cards, the same seats and an rng started from the same name, so its score
    differs from the normal one only through v0.1's moves.
    """
    scores = {}
    choices = []
    for rule in job["rules"]:
        dealt = deal_from_order(job["deck_order"], FOUR_PLAYERS)
        num_decks = CONFIGS[FOUR_PLAYERS].num_decks
        state = HandState(dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)
        agents, tested_seat = mixed_field_seats(
            job["deal"], rule_agent(rule, tested_agent, q_scorer), rivals[job["table"]])
        rng = random.Random(f"{job['seed']}:{job['deal']}:{job['table']}")
        if rule == NORMAL and job["record_choices"]:
            seat_points, choices = play_and_compare(state, agents, tested_seat, q_scorer, rng)
        else:
            unused_trace, seat_points = play_out(state, agents, rng)
        scores[rule] = seat_points[tested_seat]
    return {"hand_set": job["hand_set"], "deal": job["deal"], "table": job["table"], "seat": tested_seat,
            "scores": scores, "choices": choices}


def deal_job(job):
    """play_deal with the agents this worker process loaded."""
    return play_deal(job, worker_agents["tested"], worker_agents["q_scorer"], worker_agents["rivals"])


def list_jobs(hand_set, bomb_hands, seed, tables, rules):
    """One job per deal and table. Single choices are recorded on the test hands at the home tables."""
    jobs = []
    for deal_index, deck_order in bomb_hands:
        for table in tables:
            jobs.append({
                "hand_set": hand_set, "seed": seed, "deal": deal_index, "deck_order": deck_order, "table": table,
                "rules": rules, "record_choices": hand_set == TEST and table in HOME_TABLES,
            })
    return jobs


def main(argv=None):
    """Plays the tune hands, picks the best hold rule, plays the test hands, and saves every row."""
    parser = argparse.ArgumentParser(description="Does v0.1 score more when it holds its bomb? Dev deals.")
    parser.add_argument("--tune-hands", type=int, default=TUNE_HANDS)
    parser.add_argument("--test-hands", type=int, default=TEST_HANDS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=RAW_DIR, help="where the files go (smoke runs: scratch/)")
    args = parser.parse_args(argv)

    run_name = f"bombs_dev_tune{args.tune_hands}-seed{TUNE_SEED}_test{args.test_hands}-seed{TEST_SEED}"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tune_jobs = list_jobs(TUNE, deal_bomb_hands(args.tune_hands, TUNE_SEED), TUNE_SEED, HOME_TABLES,
                          [NORMAL] + list(HOLD_RULES))
    test_hands = deal_bomb_hands(args.test_hands, TEST_SEED)
    rows = []
    with open(args.output_dir / (run_name + ".jsonl"), "w") as raw_file:
        with multiprocessing.Pool(args.workers, initializer=load_worker) as pool:

            def play_jobs(jobs):
                """Plays jobs in the pool, saving rows in job order as they come. Returns the seconds taken."""
                start = time.perf_counter()
                report_every = max(1, len(jobs) // 20)
                for jobs_done, row in enumerate(pool.imap(deal_job, jobs, JOBS_PER_BATCH), start=1):
                    rows.append(row)
                    raw_file.write(json.dumps(row) + "\n")
                    if jobs_done % report_every == 0:
                        raw_file.flush()
                        seconds = time.perf_counter() - start
                        print(f"{jobs[0]['hand_set']}: {jobs_done} of {len(jobs)}, {seconds:.0f} s", flush=True)
                return time.perf_counter() - start

            tune_seconds = play_jobs(tune_jobs)
            chosen_rule = best_rule(rows)
            print(f"best hold rule on the tune hands: {chosen_rule}", flush=True)
            test_jobs = list_jobs(TEST, test_hands, TEST_SEED, HOME_TABLES + HELD_OUT_TABLES,
                                  [NORMAL, chosen_rule, ALWAYS_BOMB])
            test_seconds = play_jobs(test_jobs)

    commit, uncommitted_code = git_state(REPO_ROOT)
    run_config = {
        "tested_net": V01_RUN,
        "tune_hands": args.tune_hands,
        "tune_seed": TUNE_SEED,
        "test_hands": args.test_hands,
        "test_seed": TEST_SEED,
        "chosen_rule": chosen_rule,
        "workers": args.workers,
        "tune_seconds": tune_seconds,
        "test_seconds": test_seconds,
        "git_commit": commit,
        "uncommitted_code": uncommitted_code,
    }
    (args.output_dir / (run_name + ".json")).write_text(json.dumps(run_config, indent=2) + "\n")
    print(f"run name: {run_name}")
    print(f"seconds: tune {tune_seconds:.0f}, test {test_seconds:.0f}")


if __name__ == "__main__":
    main()
