"""
Trains and scores one round of the transformer search (stage plan generalist_explore, section 4).
    round 1: 11 arms of 20M samples each, all from new weights and the same training seed
    round 2: 7 of those arms, each trained on from its last saved net to 100M samples
    round 3: the base arm, trained on to 300M samples. Its nets are scored by
             scripts/score_arms_mixed_tables.py, not here
    rounds 4 and 5: the move-attention arm, trained as base was in rounds 1 and 2: same seeds,
             lengths and learning rate. Scored like round 3

How it works: each GPU trains one arm at a time and takes the next from a shared list when it is
done. When an arm finishes, some of its saved nets are scored in the background on dev deals of each
config against the heuristic, while the next arm trains. An arm that crashes is moved aside and
trained once more. Read round 1 with scripts/read_transformer_arms.py.

It can be stopped and started again: an arm that has its last checkpoint is not trained again, and
a config with a score file is not scored again.

Run on teapot from the repo root, inside NVIDIA's GPU sharing service (nvidia-cuda-mps-control -d):
    PYTHONPATH=src:scripts python scripts/run_transformer_arms.py --round 2 --gpus 0,1
Writes runs/generalist_explore/<arm>/, results/generalist_explore/runs/<arm>/ and
runs/generalist_explore/round<number>_logs/ (one log per arm and per scoring).
"""

import argparse
import os
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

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

# Round 2 trains each arm on for 25,000 updates, 80M samples, so it ends at 100M. Its update numbers
# start again at 0: update 6,250 of round 2 is 40M samples in all.
ROUND_2_UPDATES = 25_000
# A new seed, so the arms do not see round 1's hands a second time.
ROUND_2_TRAINING_SEED = 41
# The saved nets that are scored: 40M, 60M, 80M, 96M and 100M samples in all.
ROUND_2_SCORED_CHECKPOINTS = (6250, 12_500, 18_750, 23_750, 25_000)
# More deals than round 1, whose best five arms were too close to rank on 300.
ROUND_2_NUM_DEALS = 1000
ROUND_2_DEAL_SEED = 61

# {round 2 arm: the round 1 arm it trains on from}, slowest first. Each keeps its own settings.
ROUND_2_START_ARMS = {
    "round2-whole-hand-lr3e-4": "round1-whole-hand-lr3e-4",
    "round2-layers8-lr1e-4": "round1-layers8-lr1e-4",
    "round2-layers8-lr3e-4": "round1-layers8-lr3e-4",
    "round2-width256-lr1e-4": "round1-width256-lr1e-4",
    "round2-width256-lr3e-4": "round1-width256-lr3e-4",
    "round2-width256-lr1e-3": "round1-width256-lr1e-3",
    "round2-base-lr3e-4": "round1-base-lr3e-4",
}

# Round 3 trains the base arm on for 62,500 updates, 200M samples, so it ends at 300M.
ROUND_3_UPDATES = 62_500
ROUND_3_TRAINING_SEED = 42
ROUND_3_START_ARMS = {"round3-base-lr3e-4": "round2-base-lr3e-4"}

# The move-attention arm: base, plus a part that lets each legal move read all the tokens. Rounds 4
# and 5 repeat base's rounds 1 and 2, so that part is the only difference.
MOVE_ATTENTION_ARMS = {
    "round1-move-attention-lr3e-4": ("--move-attention",) + PARTS_OF_800 + ("--lr", "3e-4"),
}
MOVE_ATTENTION_START_ARMS = {"round2-move-attention-lr3e-4": "round1-move-attention-lr3e-4"}

# The MLP generalist trained from new weights, scored at the same sample counts for comparison.
MLP_RUN = "mixed_dmc_teapot_a24_u187500_seed38_fast_long-from-scratch"

# The run whose config round 1's arms are checked against: every setting that differs must be
# named. A round 2 arm is checked against the arm it trains on from.
BASE_RUN = "4p1d_dmc_teapot_a24_u93750_seed20_width1024-adam-lr3e-4"
BASE_SLUG = "specialist"
# The layout that was fastest in the speed probes (decision log 2026-12-31).
ACTORS = 12
ACTOR_HANDS = 32

ATTEMPTS = 2
# Scorings at once while arms train. Each uses four processes and about 3.5 GB of the GPU the arm
# trained on. Three beside a large arm could fill a 24 GB card.
SCORINGS_AT_ONCE = 2
SCORING_WORKERS = 4
# The most GPU memory per scoring process, in GiB. The MLP is wider than any arm.
ARM_SCORING_GIB = 0.6
MLP_SCORING_GIB = 1.5


class SearchRound(NamedTuple):
    """What one round of the search trains and how it is scored."""

    # {arm: its train_dmc.py flags}, slowest first.
    arms: dict
    training_seed: int
    updates: int
    # Empty when the round is not scored here.
    scored_checkpoints: tuple
    # The MLP's checkpoints at the same sample counts.
    mlp_checkpoints: tuple
    num_deals: int
    deal_seed: int


def continue_flags(start_arm, start_updates):
    """
    The flags that train on from an earlier arm's net, saved after start_updates updates. Its
    optimizer's memory goes along, so there is no new warmup. train_dmc.py takes every other setting
    from that arm's config, and with that arm as the base run it refuses a setting that changed
    without being named here.
    """
    start_net = slug_runs_dir(SLUG) / start_arm / f"checkpoint_{start_updates:06d}.pt"
    return (
        "--start-from", str(start_net), "--continue-optimizer", "--ramp-updates", "0",
        "--base-run", start_arm, "--base-slug", SLUG,
    )


def search_round(number):
    """The SearchRound of round 1 to 5."""
    if number in (1, 4):
        flags_by_arm = ARMS
        if number == 4:
            flags_by_arm = MOVE_ATTENTION_ARMS
        arms = {}
        for arm, flags in flags_by_arm.items():
            arms[arm] = (
                "--net", "transformer", "--base-run", BASE_RUN, "--base-slug", BASE_SLUG, *flags
            )
        if number == 4:
            return SearchRound(arms, TRAINING_SEED, UPDATES, (), (), NUM_DEALS, DEAL_SEED)
        return SearchRound(
            arms, TRAINING_SEED, UPDATES, SCORED_CHECKPOINTS, SCORED_CHECKPOINTS, NUM_DEALS,
            DEAL_SEED,
        )
    if number == 3:
        arms = {}
        for arm, start_arm in ROUND_3_START_ARMS.items():
            arms[arm] = continue_flags(start_arm, ROUND_2_UPDATES)
        return SearchRound(
            arms, ROUND_3_TRAINING_SEED, ROUND_3_UPDATES, (), (), ROUND_2_NUM_DEALS,
            ROUND_2_DEAL_SEED,
        )
    if number == 5:
        arms = {}
        for arm, start_arm in MOVE_ATTENTION_START_ARMS.items():
            arms[arm] = continue_flags(start_arm, UPDATES)
        return SearchRound(
            arms, ROUND_2_TRAINING_SEED, ROUND_2_UPDATES, (), (), ROUND_2_NUM_DEALS,
            ROUND_2_DEAL_SEED,
        )
    arms = {}
    for arm, start_arm in ROUND_2_START_ARMS.items():
        arms[arm] = continue_flags(start_arm, UPDATES)
    # The MLP was trained in one go, so its update numbers include the first 20M samples.
    mlp_checkpoints = []
    for checkpoint in ROUND_2_SCORED_CHECKPOINTS:
        mlp_checkpoints.append(UPDATES + checkpoint)
    return SearchRound(
        arms, ROUND_2_TRAINING_SEED, ROUND_2_UPDATES, ROUND_2_SCORED_CHECKPOINTS,
        tuple(mlp_checkpoints), ROUND_2_NUM_DEALS, ROUND_2_DEAL_SEED,
    )


def training_command(arm, settings):
    """The train_dmc.py command line of one arm, as a list of words. settings: its SearchRound."""
    return [
        sys.executable, "scripts/train_dmc.py", "--slug", SLUG, "--players", "mixed",
        "--seed", str(settings.training_seed),
        "--fast-actor", "--actors", str(ACTORS), "--actor-hands", str(ACTOR_HANDS),
        "--actor-devices", "cuda:0", "--device", "cuda", "--learner-threads", "4",
        "--epsilon", "0.01", "--updates", str(settings.updates),
        "--checkpoint-every", str(CHECKPOINT_EVERY), "--run-name", arm, "--arm", arm,
        *settings.arms[arm],
    ]


def scoring_command(run, num_players, checkpoints, settings):
    """The evaluate_checkpoints.py command line that scores one run's checkpoints on one config."""
    checkpoint_texts = []
    for checkpoint in checkpoints:
        checkpoint_texts.append(str(checkpoint))
    worker_gpu_gib = ARM_SCORING_GIB
    if run == MLP_RUN:
        worker_gpu_gib = MLP_SCORING_GIB
    return [
        sys.executable, "scripts/evaluate_checkpoints.py", "--slug", SLUG, "--run", run,
        "--fields", FIELD, "--players", str(num_players), "--deals", str(settings.num_deals),
        "--seed", str(settings.deal_seed), "--checkpoints", ",".join(checkpoint_texts),
        "--workers", str(SCORING_WORKERS), "--device", "cuda",
        "--worker-gpu-gib", str(worker_gpu_gib),
    ]


def scores_path(
    run, num_players, checkpoints=SCORED_CHECKPOINTS, num_deals=NUM_DEALS, deal_seed=DEAL_SEED
):
    """Where that command writes the per-deal scores. The defaults are round 1's."""
    checkpoint_texts = []
    for checkpoint in checkpoints:
        checkpoint_texts.append(str(checkpoint))
    return run_results_dir(RESULTS_ROOT / SLUG, run) / (
        f"{run}_eval_dev_n{num_deals}_seed{deal_seed}_on-{config_name(num_players)}"
        f"_ckpt{'-'.join(checkpoint_texts)}_deals.csv"
    )


def has_checkpoint(run, checkpoint):
    """True once the run has saved this checkpoint."""
    return (slug_runs_dir(SLUG) / run / f"checkpoint_{checkpoint:06d}.pt").exists()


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


def train_arm(arm, gpu, logs_dir, settings):
    """
    Trains one arm, a second time if the first crashes. A crashed run's folder is moved aside, never
    deleted. settings: the arm's SearchRound. Returns True once the arm has its last checkpoint.
    """
    for attempt in range(1, ATTEMPTS + 1):
        if has_checkpoint(arm, settings.updates):
            return True
        run_dir = slug_runs_dir(SLUG) / arm
        # train_dmc.py refuses a run folder that exists, so what a crash left behind has to move.
        if run_dir.exists():
            run_dir.rename(run_dir.with_name(f"{arm}_stopped-{int(time.time())}"))
        say(f"{arm}: training on GPU {gpu}, attempt {attempt}")
        start = time.monotonic()
        command = training_command(arm, settings)
        worked = run_on_gpu(command, gpu, logs_dir / f"{arm}_attempt{attempt}.log")
        say(f"{arm}: worked {worked}, {(time.monotonic() - start) / 60:.1f} minutes")
    return has_checkpoint(arm, settings.updates)


def score_run(run, num_players, checkpoints, gpu, logs_dir, settings):
    """Scores one run on one config, unless its score file is there. Returns True if it is after."""
    path = scores_path(
        run, num_players, checkpoints, settings.num_deals, settings.deal_seed
    )
    if not path.exists():
        log_path = logs_dir / f"{run}_score-{config_name(num_players)}.log"
        command = scoring_command(run, num_players, checkpoints, settings)
        run_on_gpu(command, gpu, log_path)
    say(f"{run}: scored on {config_name(num_players)}: {path.exists()}")
    return path.exists()


def main():
    """Trains the arms, one per GPU at a time, scores each when it is done, and reports failures."""
    parser = argparse.ArgumentParser(description="Train and score a round of transformer arms.")
    parser.add_argument(
        "--round", type=int, choices=(1, 2, 3, 4, 5), required=True, help="which round"
    )
    parser.add_argument("--gpus", default="0,1", help="GPU numbers, comma-separated")
    args = parser.parse_args()
    gpus = args.gpus.split(",")
    settings = search_round(args.round)
    logs_dir = slug_runs_dir(SLUG) / f"round{args.round}_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    waiting_arms = queue.Queue()
    for arm in settings.arms:
        waiting_arms.put(arm)
    failed = []
    scorings = []
    scoring_pool = ThreadPoolExecutor(SCORINGS_AT_ONCE)

    def score_all_configs(run, checkpoints, gpu):
        # The largest tables take longest, so they start first.
        for num_players in sorted(CONFIGS, reverse=True):
            scorings.append(scoring_pool.submit(
                score_run, run, num_players, checkpoints, gpu, logs_dir, settings
            ))

    def keep_gpu_busy(gpu):
        while True:
            try:
                arm = waiting_arms.get_nowait()
            except queue.Empty:
                return
            if not train_arm(arm, gpu, logs_dir, settings):
                failed.append(arm)
            elif len(settings.scored_checkpoints) > 0:
                score_all_configs(arm, settings.scored_checkpoints, gpu)

    if len(settings.scored_checkpoints) == 0:
        say("this round is not scored here")
    elif has_checkpoint(MLP_RUN, settings.mlp_checkpoints[-1]):
        score_all_configs(MLP_RUN, settings.mlp_checkpoints, gpus[0])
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
