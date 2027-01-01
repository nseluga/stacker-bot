"""
Trains and scores round 1 of the transformer search (stage plan generalist_explore, section 4):
11 arms of 20M samples each, all from new weights and the same training seed.

How it works: each GPU trains one arm at a time and takes the next from a shared list when it is
done. When an arm finishes, its last four saved nets are scored in the background on 300 dev deals
of each config against the heuristic, while the next arm trains. An arm that crashes is moved aside
and trained once more. Read the result with scripts/read_transformer_arms.py.

It can be stopped and started again: an arm that has its last checkpoint is not trained again, and
a config with a score file is not scored again.

Run on teapot from the repo root, inside NVIDIA's GPU sharing service (nvidia-cuda-mps-control -d):
    PYTHONPATH=src:scripts python scripts/run_transformer_arms.py --gpus 0,1
Writes runs/generalist_explore/<arm>/, results/generalist_explore/runs/<arm>/ and
runs/generalist_explore/round1_logs/ (one log per arm and per scoring).
"""

import argparse
import os
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from evaluate_agents import RESULTS_ROOT, run_results_dir
from train_dmc import slug_runs_dir

from stacker.cards import CONFIGS
from stacker.sealed import config_name

SLUG = "generalist_explore"

# 6,250 updates of 3,200 samples: 20M. A net is saved every 4M.
UPDATES = 6250
CHECKPOINT_EVERY = 1250
TRAINING_SEED = 40
# The saved nets that are scored: 8M, 12M, 16M and 20M samples.
SCORED_CHECKPOINTS = (2500, 3750, 5000, 6250)
NUM_DEALS = 300
# A dev seed no earlier reading used, so no arm is judged on deals that shaped a decision.
DEAL_SEED = 60
FIELD = "heuristic"

# Settings of the arms that differ from the start settings in train_dmc.py.
EIGHT_LAYERS = ("--num-layers", "8")
# 8 heads keep 32 numbers per head, and the feed-forward part stays 4 times the width.
WIDTH_256 = ("--width", "256", "--num-heads", "8", "--feed-forward-width", "1024")
# Nearly every hand between decent players fits in 200 moves: with 8 heuristics the mean is 99 and
# about 1 in 300 is longer. Of a longer hand the net sees the last 200 moves. Many more tokens per
# sample, so fewer samples go through the net at once.
WHOLE_HAND = ("--history-window", "200", "--samples-per-backward", "200")
# Twice the start setting: fewer, larger GPU calls. The update is the same up to rounding.
PARTS_OF_800 = ("--samples-per-backward", "800")

# {arm: its flags}, slowest first, so that no slow arm is left to run alone at the end.
ARMS = {
    "round1-whole-hand-lr1e-4": WHOLE_HAND + ("--lr", "1e-4"),
    "round1-whole-hand-lr3e-4": WHOLE_HAND + ("--lr", "3e-4"),
    "round1-layers8-lr1e-4": EIGHT_LAYERS + PARTS_OF_800 + ("--lr", "1e-4"),
    "round1-layers8-lr3e-4": EIGHT_LAYERS + PARTS_OF_800 + ("--lr", "3e-4"),
    "round1-layers8-lr1e-3": EIGHT_LAYERS + PARTS_OF_800 + ("--lr", "1e-3"),
    "round1-width256-lr1e-4": WIDTH_256 + PARTS_OF_800 + ("--lr", "1e-4"),
    "round1-width256-lr3e-4": WIDTH_256 + PARTS_OF_800 + ("--lr", "3e-4"),
    "round1-width256-lr1e-3": WIDTH_256 + PARTS_OF_800 + ("--lr", "1e-3"),
    "round1-base-lr1e-4": PARTS_OF_800 + ("--lr", "1e-4"),
    "round1-base-lr3e-4": PARTS_OF_800 + ("--lr", "3e-4"),
    "round1-base-lr1e-3": PARTS_OF_800 + ("--lr", "1e-3"),
}
# The MLP generalist trained from new weights, scored at the same sample counts for comparison.
MLP_RUN = "mixed_dmc_teapot_a24_u187500_seed38_fast_long-from-scratch"

# The run whose config the arms are checked against: every setting that differs must be named.
BASE_RUN = "4p1d_dmc_teapot_a24_u93750_seed20_width1024-adam-lr3e-4"
BASE_SLUG = "specialist"
# The layout that was fastest in the speed probes (decision log 2026-12-31).
ACTORS = 12
ACTOR_HANDS = 32

ATTEMPTS = 2
# Scorings at once while arms train. Each uses one process per scored checkpoint, and about 3.5 GB
# of the GPU the arm trained on. Three beside a large arm could fill a 24 GB card.
SCORINGS_AT_ONCE = 2


def training_command(arm, updates, checkpoint_every):
    """The train_dmc.py command line of one arm, as a list of words."""
    return [
        sys.executable, "scripts/train_dmc.py", "--slug", SLUG, "--players", "mixed",
        "--seed", str(TRAINING_SEED), "--net", "transformer",
        "--fast-actor", "--actors", str(ACTORS), "--actor-hands", str(ACTOR_HANDS),
        "--actor-devices", "cuda:0", "--device", "cuda", "--learner-threads", "4",
        "--epsilon", "0.01", "--updates", str(updates),
        "--checkpoint-every", str(checkpoint_every), "--run-name", arm, "--arm", arm,
        "--base-run", BASE_RUN, "--base-slug", BASE_SLUG, *ARMS[arm],
    ]


def scoring_command(run, num_players):
    """The evaluate_checkpoints.py command line that scores one run on one config."""
    checkpoint_texts = []
    for checkpoint in SCORED_CHECKPOINTS:
        checkpoint_texts.append(str(checkpoint))
    return [
        sys.executable, "scripts/evaluate_checkpoints.py", "--slug", SLUG, "--run", run,
        "--fields", FIELD, "--players", str(num_players), "--deals", str(NUM_DEALS),
        "--seed", str(DEAL_SEED), "--checkpoints", ",".join(checkpoint_texts),
        "--workers", str(len(SCORED_CHECKPOINTS)), "--device", "cuda",
    ]


def scores_path(run, num_players):
    """Where evaluate_checkpoints.py writes the per-deal scores of that command."""
    checkpoint_texts = []
    for checkpoint in SCORED_CHECKPOINTS:
        checkpoint_texts.append(str(checkpoint))
    return run_results_dir(RESULTS_ROOT / SLUG, run) / (
        f"{run}_eval_dev_n{NUM_DEALS}_seed{DEAL_SEED}_on-{config_name(num_players)}"
        f"_ckpt{'-'.join(checkpoint_texts)}_deals.csv"
    )


def is_trained(run):
    """True once the run's last scored checkpoint is on disk."""
    return (slug_runs_dir(SLUG) / run / f"checkpoint_{SCORED_CHECKPOINTS[-1]:06d}.pt").exists()


def say(message):
    """Prints a message with the time, at once, so the log can be followed."""
    print(f"{time.strftime('%F %T')} {message}", flush=True)


def run_on_gpu(command, gpu, log_path):
    """Runs a command that sees only one GPU, at the lowest priority. Returns True if it worked."""
    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = gpu
    with open(log_path, "w") as log_file:
        finished = subprocess.run(
            ["nice", "-n", "19", *command], env=environment, stdout=log_file,
            stderr=subprocess.STDOUT,
        )
    return finished.returncode == 0


def train_arm(arm, gpu, logs_dir):
    """
    Trains one arm, a second time if the first crashes. A crashed run's folder is moved aside, never
    deleted. Returns True once the arm has its last checkpoint.
    """
    for attempt in range(1, ATTEMPTS + 1):
        if is_trained(arm):
            return True
        run_dir = slug_runs_dir(SLUG) / arm
        # train_dmc.py refuses a run folder that exists, so what a crash left behind has to move.
        if run_dir.exists():
            run_dir.rename(run_dir.with_name(f"{arm}_stopped-{int(time.time())}"))
        say(f"{arm}: training on GPU {gpu}, attempt {attempt}")
        start = time.monotonic()
        command = training_command(arm, UPDATES, CHECKPOINT_EVERY)
        worked = run_on_gpu(command, gpu, logs_dir / f"{arm}_attempt{attempt}.log")
        say(f"{arm}: worked {worked}, {(time.monotonic() - start) / 60:.1f} minutes")
    return is_trained(arm)


def score_run(run, num_players, gpu, logs_dir):
    """Scores one run on one config, unless its score file is there. Returns True if it is after."""
    path = scores_path(run, num_players)
    if not path.exists():
        log_path = logs_dir / f"{run}_score-{config_name(num_players)}.log"
        run_on_gpu(scoring_command(run, num_players), gpu, log_path)
    say(f"{run}: scored on {config_name(num_players)}: {path.exists()}")
    return path.exists()


def main():
    """Trains the arms, one per GPU at a time, scores each when it is done, and reports failures."""
    parser = argparse.ArgumentParser(description="Train and score round 1 of the transformer arms.")
    parser.add_argument("--gpus", default="0,1", help="GPU numbers, comma-separated")
    args = parser.parse_args()
    gpus = args.gpus.split(",")
    logs_dir = slug_runs_dir(SLUG) / "round1_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    waiting_arms = queue.Queue()
    for arm in ARMS:
        waiting_arms.put(arm)
    failed = []
    scorings = []
    scoring_pool = ThreadPoolExecutor(SCORINGS_AT_ONCE)

    def score_all_configs(run, gpu):
        # The largest tables take longest, so they start first.
        for num_players in sorted(CONFIGS, reverse=True):
            scorings.append(scoring_pool.submit(score_run, run, num_players, gpu, logs_dir))

    def keep_gpu_busy(gpu):
        while True:
            try:
                arm = waiting_arms.get_nowait()
            except queue.Empty:
                return
            if train_arm(arm, gpu, logs_dir):
                score_all_configs(arm, gpu)
            else:
                failed.append(arm)

    if is_trained(MLP_RUN):
        score_all_configs(MLP_RUN, gpus[0])
    else:
        say(f"{MLP_RUN}: not in {slug_runs_dir(SLUG)}, so there is no MLP comparison")
    threads = []
    for gpu in gpus:
        thread = threading.Thread(target=keep_gpu_busy, args=(gpu,))
        thread.start()
        threads.append(thread)
    for thread in threads:
        thread.join()
    say("training is done")

    unscored = 0
    for scoring in scorings:
        if not scoring.result():
            unscored += 1
    say(f"all done. arms that failed: {failed}. scorings that failed: {unscored}")
    if len(failed) > 0 or unscored > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
