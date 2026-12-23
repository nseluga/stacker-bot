"""
Runs the practice check (stage plan `bomb_timing`, pieces C1 and C2): do nets with more training waste
fewer points with their bombs?

Four nets play the same hands, each hand once normally and once under Check B's winning rule about
bombs. Points a net gains from the rule are points it was wasting. One net is a training run saved at 120M
decisions and again at 300M; the other two are 120M runs from other seeds. Only the tested seat changes
between nets: the cards, the seats, the luck and the three rivals are the same for all four.

Before the run, v0.1 replays some of Check B's hands and must score exactly what Check B saved.

Dev deals only: diagnostic, no claims. Run from the repo root:
  PYTHONPATH=src:scripts .venv/bin/python scripts/bomb_timing/run_bomb_practice.py --workers W
Output: runs/bomb_timing/<run name>.jsonl (one line per net, deal and table) and .json (arguments, commit, time).
"""

import argparse
import functools
import hashlib
import json
import multiprocessing
import time
from pathlib import Path

from bomb_timing.deal_bomb_hands import deal_bomb_hands
from bomb_timing.read_bomb_practice import PRACTICE_RULE, SEED_20_120M, SEED_20_300M, SEED_21_120M, SEED_23_120M
from bomb_timing.read_bomb_timing import NORMAL, RAW_DIR, REPO_ROOT, TEST
from bomb_timing.run_bomb_timing import JOBS_PER_BATCH, TEST_SEED, list_jobs, play_deal
from evaluate_agents import git_state
from mistake_replay.read_mistake_replay import HOME_TABLES
from mistake_replay.run_mistake_replay import load_worker, worker_agents

from stacker.decision_table import net_q_values
from stacker.dmc import checkpoint_agent, load_checkpoint_net

# A dev deal seed no earlier check used.
PRACTICE_SEED = 49
PRACTICE_HANDS = 8000

# The tested nets: name -> (checkpoint file, its sha256). A run's folder holds several checkpoints, and two
# different runs are both "seed 20 at 120M", so the hash is what proves the right file was loaded.
SEED_20_RUN = REPO_ROOT / "runs" / "specialist" / "4p1d_dmc_teapot_a24_u93750_seed20_width1024-adam-lr3e-4"
OTHER_RUNS = REPO_ROOT / "runs" / "specialist_explore"
TESTED_NETS = {
    SEED_20_120M: (SEED_20_RUN / "checkpoint_037500.pt",
                   "90b598142e0d540f179d49a2be7f5f25479722f8a5b36800e77b5bf68c3fb47b"),
    SEED_20_300M: (SEED_20_RUN / "checkpoint_093750.pt",
                   "7294f0e1b99c05061cc278361be557ccc6a7fdf79772e4c549fbc0206d4a2597"),
    SEED_21_120M: (OTHER_RUNS / "4p1d_dmc_teapot_a24_u37500_seed21_width1024-adam-lr3e-4" / "checkpoint_037500.pt",
                   "1ebdc0b8edb5834d7d02e231562c958f773e67ad5cc5aa10cc3e547bc700ef01"),
    SEED_23_120M: (OTHER_RUNS / "4p1d_dmc_teapot_a24_u37500_seed23_width1024-adam-lr3e-4" / "checkpoint_037500.pt",
                   "96c698cc5f4a78f6e6766780ea5e8c35304d9bb81d14271f3819dbd64c32a55c"),
}

# Check B's saved rows, and how many of its test hands v0.1 replays before the run.
KNOWN_ROWS = RAW_DIR / "bombs_dev_tune4000-seed47_test8000-seed48.jsonl"
REPLAYED_HANDS = 100

# What each worker process loads once: net name -> (agent, q_scorer).
tested_players = {}


def load_tested_net(net_name):
    """
    One tested net, as play_deal takes it: (agent, q_scorer), its top move and its Q per action.
    Raises ValueError when the file is not the checkpoint named in TESTED_NETS.
    """
    checkpoint_path, expected_hash = TESTED_NETS[net_name]
    file_hash = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    if file_hash != expected_hash:
        raise ValueError(f"{net_name}: {checkpoint_path} has sha256 {file_hash}, expected {expected_hash}")
    config = json.loads((checkpoint_path.parent / "config.json").read_text())
    net, history_window = load_checkpoint_net(checkpoint_path, config)
    agent = functools.partial(checkpoint_agent, net, history_window)
    q_scorer = functools.partial(net_q_values, net, history_window)
    return agent, q_scorer


def load_practice_worker():
    """Pool initializer: Check B's rivals, which stay the same for every tested net, then the four nets."""
    load_worker()
    for net_name in TESTED_NETS:
        tested_players[net_name] = load_tested_net(net_name)


def list_net_jobs(bomb_hands, seed, net_names):
    """
    One job per deal, table and net: Check B's test job at the home tables, with the net's name added.
    A deal's jobs sit together, so a run that is cut short still has the same deals for every net.
    """
    jobs = []
    for job in list_jobs(TEST, bomb_hands, seed, HOME_TABLES, [NORMAL, PRACTICE_RULE]):
        for net_name in net_names:
            jobs.append({**job, "net": net_name})
    return jobs


def net_job(job):
    """play_deal with the job's net in the tested seat. Returns play_deal's row plus the net's name."""
    agent, q_scorer = tested_players[job["net"]]
    row = play_deal(job, agent, q_scorer, worker_agents["rivals"])
    row["net"] = job["net"]
    return row


def check_against_known(rows, known_rows):
    """
    Raises ValueError unless v0.1's replayed rows match Check B's saved ones: same seat, same score under both
    rules, same single choices. rows: net_job's, for v0.1. known_rows: Check B's rows, all of them.
    """
    known = {}
    for known_row in known_rows:
        if known_row["hand_set"] == TEST:
            known[known_row["deal"], known_row["table"]] = known_row
    for row in rows:
        known_row = known[row["deal"], row["table"]]
        same = row["seat"] == known_row["seat"] and row["choices"] == known_row["choices"]
        for rule in (NORMAL, PRACTICE_RULE):
            if row["scores"][rule] != known_row["scores"][rule]:
                same = False
        if not same:
            raise ValueError(f"deal {row['deal']} at {row['table']} does not replay Check B's saved row")


def main(argv=None):
    """Replays some of Check B's hands as a check, plays the new hands with all four nets, saves every row."""
    parser = argparse.ArgumentParser(description="Does a longer-trained net waste its bombs less? Dev deals.")
    parser.add_argument("--hands", type=int, default=PRACTICE_HANDS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=RAW_DIR, help="where the files go (smoke runs: scratch/)")
    args = parser.parse_args(argv)

    run_name = f"practice_dev_n{args.hands}-seed{PRACTICE_SEED}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    known_rows = []
    with open(KNOWN_ROWS) as known_file:
        for line in known_file:
            known_rows.append(json.loads(line))

    replay_jobs = list_net_jobs(deal_bomb_hands(REPLAYED_HANDS, TEST_SEED), TEST_SEED, [SEED_23_120M])
    jobs = list_net_jobs(deal_bomb_hands(args.hands, PRACTICE_SEED), PRACTICE_SEED, list(TESTED_NETS))
    report_every = max(1, len(jobs) // 20)
    with multiprocessing.Pool(args.workers, initializer=load_practice_worker) as pool:
        check_against_known(pool.map(net_job, replay_jobs, JOBS_PER_BATCH), known_rows)
        print(f"v0.1 replays {REPLAYED_HANDS} of Check B's hands exactly", flush=True)

        start = time.perf_counter()
        with open(args.output_dir / (run_name + ".jsonl"), "w") as raw_file:
            for jobs_done, row in enumerate(pool.imap(net_job, jobs, JOBS_PER_BATCH), start=1):
                raw_file.write(json.dumps(row) + "\n")
                if jobs_done % report_every == 0:
                    raw_file.flush()
                    print(f"{jobs_done} of {len(jobs)}, {time.perf_counter() - start:.0f} s", flush=True)
        seconds = time.perf_counter() - start

    checkpoints = {}
    for net_name, (checkpoint_path, file_hash) in TESTED_NETS.items():
        checkpoints[net_name] = {"file": str(checkpoint_path.relative_to(REPO_ROOT)), "sha256": file_hash}
    commit, uncommitted_code = git_state(REPO_ROOT)
    run_config = {
        "tested_nets": checkpoints,
        "hands": args.hands,
        "seed": PRACTICE_SEED,
        "rule": PRACTICE_RULE,
        "replayed_hands": REPLAYED_HANDS,
        "workers": args.workers,
        "seconds": seconds,
        "git_commit": commit,
        "uncommitted_code": uncommitted_code,
    }
    (args.output_dir / (run_name + ".json")).write_text(json.dumps(run_config, indent=2) + "\n")
    print(f"run name: {run_name}")
    print(f"seconds: {seconds:.0f}")


if __name__ == "__main__":
    main()
