"""
Scores transformer arms and the MLP at the mixed tables (stage plan generalist_explore, section 4).
No training. --set names what is scored:
    arms       the 7 round 2 arms and the MLP at 84M to 100M samples, at generalist-nets and styles;
               read with scripts/read_arms_mixed_tables.py
    families   the 3e-4 arms and the MLP at 84M to 100M, at blend and transformer-nets
    history    base and the MLP from 16M to 80M, at blend and generalist-nets
    long-base  base and the MLP at 284M to 300M, at all three
    move-attention  the move-attention arm at 84M to 100M, at blend, transformer-nets and
               generalist-nets; read with scripts/read_move_attention.py
The families, history and long-base sets are read with scripts/read_base_against_mlp.py.

Each scoring plays some of one run's saves on one config at one table. Several run at once on each
GPU and take the next from a shared list. It can be stopped and started again: a scoring whose file
is there is not done again.

Run on teapot from the repo root, inside NVIDIA's GPU sharing service (nvidia-cuda-mps-control -d):
    PYTHONPATH=src:scripts python scripts/score_arms_mixed_tables.py --set families --gpus 0,1
Writes results/generalist_explore/runs/<run>/ and runs/generalist_explore/mixed_tables_logs/.
"""

import argparse
import queue
import sys
import threading

from evaluate_agents import RESULTS_ROOT, run_results_dir
from evaluate_checkpoints import checkpoint_name_suffix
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
BLEND_TABLE = "blend"
TRANSFORMERS_TABLE = "transformer-nets"
TABLES = {
    NETS_TABLE: (),
    STYLES_TABLE: (
        "--field-run", PILOT_RUN, "--field-slug", SLUG, "--field-checkpoint", str(PILOT_CHECKPOINT)
    ),
    BLEND_TABLE: (),
    TRANSFORMERS_TABLE: (),
}
# The tables of the arms set.
ARMS_TABLES = (NETS_TABLE, STYLES_TABLE)

BASE_ARM = "round2-base-lr3e-4"
ROUND_1_BASE_ARM = "round1-base-lr3e-4"
LONG_BASE_ARM = "round3-base-lr3e-4"
MOVE_ATTENTION_ARM = "round2-move-attention-lr3e-4"
RESCORED_ARMS = (BASE_ARM, "round2-width256-lr3e-4", "round2-layers8-lr3e-4")
# Before 84M, in pairs of saves 4M samples apart: 16M and 20M are round 1 nets; 36M, 40M, 56M, 60M,
# 76M and 80M are round 2 nets, whose updates count from 20M.
ROUND_1_EARLY_CHECKPOINTS = (5000, 6250)
ROUND_2_EARLY_CHECKPOINTS = (5000, 6250, 11_250, 12_500, 17_500, 18_750)
MLP_EARLY_CHECKPOINTS = (5000, 6250, 11_250, 12_500, 17_500, 18_750, 23_750, 25_000)
# 284M, 288M, 292M, 296M and 300M. Round 3's updates count from 100M.
LONG_BASE_CHECKPOINTS = (57_500, 58_750, 60_000, 61_250, 62_500)
MLP_LONG_CHECKPOINTS = (88_750, 90_000, 91_250, 92_500, 93_750)

# One process per save. The cap has room for the scored net and three MLP opponents.
WORKERS = 5
WORKER_GPU_GIB = 1.5
SCORINGS_PER_GPU = 2


def checkpoints_of(run):
    """The five scored update numbers of an arm or of the MLP."""
    if run == MLP_RUN:
        return MLP_CHECKPOINTS
    else:
        return ARM_CHECKPOINTS


def scoring_set(name):
    """
    What one --set scores. Returns (nets, tables): nets is a list of (run, its checkpoints) pairs,
    tables a tuple of TABLES keys, the most important first.
    """
    if name == "arms":
        nets = []
        for run in (*ARMS, MLP_RUN):
            nets.append((run, checkpoints_of(run)))
        return nets, ARMS_TABLES
    elif name == "families":
        nets = []
        for run in (*RESCORED_ARMS, MLP_RUN):
            nets.append((run, checkpoints_of(run)))
        return nets, (BLEND_TABLE, TRANSFORMERS_TABLE)
    elif name == "history":
        nets = [
            (ROUND_1_BASE_ARM, ROUND_1_EARLY_CHECKPOINTS),
            (BASE_ARM, ROUND_2_EARLY_CHECKPOINTS),
            (MLP_RUN, MLP_EARLY_CHECKPOINTS),
        ]
        return nets, (BLEND_TABLE, NETS_TABLE)
    elif name == "long-base":
        nets = [(LONG_BASE_ARM, LONG_BASE_CHECKPOINTS), (MLP_RUN, MLP_LONG_CHECKPOINTS)]
        return nets, (BLEND_TABLE, TRANSFORMERS_TABLE, NETS_TABLE)
    elif name == "move-attention":
        nets = [(MOVE_ATTENTION_ARM, ARM_CHECKPOINTS)]
        return nets, (BLEND_TABLE, TRANSFORMERS_TABLE, NETS_TABLE)
    else:
        raise ValueError(f"no scoring set {name!r}")


def scoring_command(run, table, num_players, checkpoints):
    """The evaluate_checkpoints.py command line of one scoring, as a list of words."""
    checkpoint_texts = []
    for checkpoint in checkpoints:
        checkpoint_texts.append(str(checkpoint))
    return [
        sys.executable, "scripts/evaluate_checkpoints.py", "--slug", SLUG, "--run", run,
        "--mixed-table", table, *TABLES[table], "--players", str(num_players),
        "--deals", str(NUM_DEALS), "--seed", str(DEAL_SEED),
        "--checkpoints", ",".join(checkpoint_texts), "--workers", str(WORKERS),
        "--device", "cuda", "--worker-gpu-gib", str(WORKER_GPU_GIB),
    ]


def scores_path(run, table, num_players, checkpoints=None):
    """Where that command writes the per-deal scores. checkpoints: default the arms set's."""
    if checkpoints is None:
        checkpoints = checkpoints_of(run)
    name = f"{run}_eval_dev_n{NUM_DEALS}_seed{DEAL_SEED}_on-{config_name(num_players)}"
    name += f"_mixed-{table}"
    if table == STYLES_TABLE:
        name += f"_vs_{PILOT_RUN}_ckpt{PILOT_CHECKPOINT}"
    name += f"{checkpoint_name_suffix(checkpoints)}_deals.csv"
    return run_results_dir(RESULTS_ROOT / SLUG, run) / name


def main():
    """Runs every scoring that has no file yet, and exits with an error if any failed."""
    parser = argparse.ArgumentParser(description="Score the arms at the mixed tables.")
    parser.add_argument(
        "--set", choices=("arms", "families", "history", "long-base", "move-attention"),
        required=True, help="which nets, saves and tables",
    )
    parser.add_argument("--gpus", default="0,1", help="GPU numbers, comma-separated")
    args = parser.parse_args()
    logs_dir = slug_runs_dir(SLUG) / "mixed_tables_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    nets, tables = scoring_set(args.set)
    waiting = queue.Queue()
    for table in tables:
        # The largest tables take longest, so they start first.
        for num_players in sorted(CONFIGS, reverse=True):
            for run, checkpoints in nets:
                waiting.put((run, table, num_players, checkpoints))
    for run, checkpoints in nets:
        for checkpoint in checkpoints:
            if not has_checkpoint(run, checkpoint):
                raise SystemExit(f"{run} has no checkpoint at {checkpoint} updates")
    failed = []

    def keep_gpu_busy(gpu):
        while True:
            try:
                run, table, num_players, checkpoints = waiting.get_nowait()
            except queue.Empty:
                return
            path = scores_path(run, table, num_players, checkpoints)
            label = f"{run} at {table} on {config_name(num_players)}"
            if not path.exists():
                log_name = f"{args.set}_{run}_{table}_{config_name(num_players)}.log"
                command = scoring_command(run, table, num_players, checkpoints)
                run_on_gpu(command, gpu, logs_dir / log_name)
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
