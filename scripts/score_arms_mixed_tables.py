"""
Scores the round 2 transformer arms and the MLP at the mixed tables (stage plan generalist_explore,
section 4, "Round 2 nets at the mixed tables"). No training.

Each scoring plays one run's five saves from 84M to 100M samples on one config at one table. Several
run at once on each GPU and take the next from a shared list. It can be stopped and started again: a
scoring whose file is there is not done again. Read with scripts/read_arms_mixed_tables.py.

Run on teapot from the repo root, inside NVIDIA's GPU sharing service (nvidia-cuda-mps-control -d):
    PYTHONPATH=src:scripts python scripts/score_arms_mixed_tables.py --gpus 0,1
Writes results/generalist_explore/runs/<run>/ and runs/generalist_explore/mixed_tables_logs/.
"""

import argparse
import queue
import sys
import threading

from evaluate_agents import RESULTS_ROOT, run_results_dir
from run_transformer_arms import MLP_RUN, SLUG, has_checkpoint, run_on_gpu, say, search_round
from train_dmc import slug_runs_dir

from stacker.cards import CONFIGS
from stacker.sealed import config_name

ARMS = tuple(search_round(2).arms)
# 84M, 88M, 92M, 96M and 100M samples. The MLP's updates count from its own start.
ARM_CHECKPOINTS = (20_000, 21_250, 22_500, 23_750, 25_000)
MLP_CHECKPOINTS = (26_250, 27_500, 28_750, 30_000, 31_250)
NUM_DEALS = 300
# A dev seed no earlier reading used.
DEAL_SEED = 62

# The table that decides goes first. {table: its extra evaluate_checkpoints.py flags}
NETS_TABLE = "generalist-nets"
STYLES_TABLE = "styles"
PILOT_RUN = "mixed_dmc_teapot_a24_u18750_seed37_from-300m"
PILOT_CHECKPOINT = 18_750
TABLES = {
    NETS_TABLE: (),
    STYLES_TABLE: (
        "--field-run", PILOT_RUN, "--field-slug", SLUG, "--field-checkpoint", str(PILOT_CHECKPOINT)
    ),
}

# One process per save. The cap has room for the scored net and three MLP opponents.
WORKERS = len(ARM_CHECKPOINTS)
WORKER_GPU_GIB = 1.5
SCORINGS_PER_GPU = 2


def checkpoints_of(run):
    """The five scored update numbers of an arm or of the MLP."""
    if run == MLP_RUN:
        return MLP_CHECKPOINTS
    else:
        return ARM_CHECKPOINTS


def scoring_command(run, table, num_players, num_deals=NUM_DEALS):
    """The evaluate_checkpoints.py command line of one scoring, as a list of words."""
    checkpoint_texts = []
    for checkpoint in checkpoints_of(run):
        checkpoint_texts.append(str(checkpoint))
    return [
        sys.executable, "scripts/evaluate_checkpoints.py", "--slug", SLUG, "--run", run,
        "--mixed-table", table, *TABLES[table], "--players", str(num_players),
        "--deals", str(num_deals), "--seed", str(DEAL_SEED),
        "--checkpoints", ",".join(checkpoint_texts), "--workers", str(WORKERS),
        "--device", "cuda", "--worker-gpu-gib", str(WORKER_GPU_GIB),
    ]


def scores_path(run, table, num_players):
    """Where that command writes the per-deal scores."""
    name = f"{run}_eval_dev_n{NUM_DEALS}_seed{DEAL_SEED}_on-{config_name(num_players)}"
    name += f"_mixed-{table}"
    if table == STYLES_TABLE:
        name += f"_vs_{PILOT_RUN}_ckpt{PILOT_CHECKPOINT}"
    checkpoint_texts = []
    for checkpoint in checkpoints_of(run):
        checkpoint_texts.append(str(checkpoint))
    name += f"_ckpt{'-'.join(checkpoint_texts)}_deals.csv"
    return run_results_dir(RESULTS_ROOT / SLUG, run) / name


def main():
    """Runs every scoring that has no file yet, and exits with an error if any failed."""
    parser = argparse.ArgumentParser(description="Score the arms at the mixed tables.")
    parser.add_argument("--gpus", default="0,1", help="GPU numbers, comma-separated")
    args = parser.parse_args()
    logs_dir = slug_runs_dir(SLUG) / "mixed_tables_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    waiting = queue.Queue()
    for table in TABLES:
        # The largest tables take longest, so they start first.
        for num_players in sorted(CONFIGS, reverse=True):
            for run in (*ARMS, MLP_RUN):
                waiting.put((run, table, num_players))
    for run in (*ARMS, MLP_RUN):
        for checkpoint in checkpoints_of(run):
            if not has_checkpoint(run, checkpoint):
                raise SystemExit(f"{run} has no checkpoint at {checkpoint} updates")
    failed = []

    def keep_gpu_busy(gpu):
        while True:
            try:
                run, table, num_players = waiting.get_nowait()
            except queue.Empty:
                return
            path = scores_path(run, table, num_players)
            label = f"{run} at {table} on {config_name(num_players)}"
            if not path.exists():
                log_path = logs_dir / f"{run}_{table}_{config_name(num_players)}.log"
                run_on_gpu(scoring_command(run, table, num_players), gpu, log_path)
            say(f"{label}: scored {path.exists()}")
            if not path.exists():
                failed.append(label)

    threads = []
    for gpu in args.gpus.split(","):
        for _ in range(SCORINGS_PER_GPU):
            thread = threading.Thread(target=keep_gpu_busy, args=(gpu,))
            thread.start()
            threads.append(thread)
    for thread in threads:
        thread.join()
    say(f"all done. scorings that failed: {failed}")
    if len(failed) > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
