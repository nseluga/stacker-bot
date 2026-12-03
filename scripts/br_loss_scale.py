"""
Gate 3 of the best response (BR) (stage plan specialist, stage 2; decision log 2026-12-02, "BR
gate rules"): a BR's first loss is on the scale of its start net's own late loss.

A BR starts from θ₀ and, against three frozen copies of θ₀, plays the same game θ₀ trained on in
self-play. So before its first update its loss must look like θ₀'s loss at the end of training.
A loss far above it means θ₀ did not load or the returns are wrong; far below, the samples or
returns are degenerate (all zeros, the wrong seat). The bound is a factor of LOSS_SCALE_FACTOR
either way: a 256-sample loss swings about 2×, so the first loss is measured over
FIRST_LOSS_SAMPLES samples and compared with the mean of θ₀'s last LATE_LOSS_UPDATES logged
updates.

Exploration only (rule 2): dev seeds ≥ 10, no sealed deals.

Run from the repo root, on the M3 W1024 seed-20 net the dev BR attacks:
    PYTHONPATH=src .venv/bin/python scripts/br_loss_scale.py
Trains one update in a fresh folder under scratch/ (gitignored), so runs/ is untouched. Writes
results/specialist/checks/br_loss_scale.json: both losses, their ratio, the verdict, the
checkpoint, the seed and the git state. Exits 1 if the gate fails.
"""

import argparse
import json
import statistics
import sys
import tempfile
from pathlib import Path

from evaluate_agents import DEV_SEED_MIN, REPO_ROOT, git_state

from stacker.dmc import HEAD_MSE, net_config_of, train

# θ₀ of the dev BR (stage plan specialist, stage 2: "BR to 120M vs the M3 W1024 seed-20 net").
DEFAULT_START_CHECKPOINT = (
    REPO_ROOT
    / "runs/specialist_explore/4p1d_dmc_teapot_a24_u37500_seed20_width1024-adam-lr3e-4"
    / "checkpoint_037500.pt"
)
# The dev BR's seed (decision log 2026-12-02); 30-32 belong to the confirm BRs.
DEV_BR_SEED = 33
# The rule's numbers (decision log 2026-12-02).
FIRST_LOSS_SAMPLES = 2048
LATE_LOSS_UPDATES = 10
LOSS_SCALE_FACTOR = 2.0
# The BR settings of the stage plan: fresh Adam at the M3 rate, ε 0.01.
BR_LEARNING_RATE = 3e-4
BR_EPSILON = 0.01
BR_OPTIMIZER = "adam"
# Two actors are enough for one update on the laptop.
ACTORS = 2
RESULTS_PATH = REPO_ROOT / "results/specialist/checks/br_loss_scale.json"
SCRATCH_DIR = REPO_ROOT / "scratch"


def loss_scale_passes(ratio):
    """
    The gate's rule: True when ratio (first loss / θ₀'s late loss) is within LOSS_SCALE_FACTOR
    of 1 in either direction.
    """
    return 1 / LOSS_SCALE_FACTOR <= ratio <= LOSS_SCALE_FACTOR


def late_loss(run_dir):
    """
    The mean loss of a run's last LATE_LOSS_UPDATES logged updates.
    run_dir: a training run's folder, holding log.jsonl (one JSON object per update).
    """
    losses = []
    with open(run_dir / "log.jsonl") as log_file:
        for line in log_file:
            losses.append(json.loads(line)["loss"])
    return statistics.mean(losses[-LATE_LOSS_UPDATES:])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    parser.add_argument("--start-from", default=str(DEFAULT_START_CHECKPOINT),
                        help="θ₀: the checkpoint the BR starts from and plays against")
    parser.add_argument("--seed", type=int, default=DEV_BR_SEED)
    args = parser.parse_args()
    if args.seed < DEV_SEED_MIN:
        raise SystemExit(f"--seed {args.seed}: exploration uses dev seeds ≥ {DEV_SEED_MIN}")
    start_checkpoint = Path(args.start_from).resolve()
    theta_zero_late_loss = late_loss(start_checkpoint.parent)

    # The BR's net must have θ₀'s shape and head, so both come from θ₀'s own config, as in
    # train_dmc.py. A config without "head" is an mse run.
    with open(start_checkpoint.parent / "config.json") as file:
        start_config = json.load(file)
    start_net_config = net_config_of(start_config)
    start_head = start_config.get("head", HEAD_MSE)

    # One update in a fresh folder. The first logged loss is measured on the batch before the
    # update changes the weights, so it is θ₀'s loss on BR samples.
    SCRATCH_DIR.mkdir(exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="br_loss_scale_", dir=SCRATCH_DIR))
    train(
        args.seed,
        ACTORS,
        run_dir,
        1,
        samples_per_update=FIRST_LOSS_SAMPLES,
        checkpoint_every=1,
        learning_rate=BR_LEARNING_RATE,
        epsilon=BR_EPSILON,
        optimizer=BR_OPTIMIZER,
        width=start_net_config["width"],
        hidden_layers=start_net_config["hidden_layers"],
        history_hidden=start_net_config["history_hidden"],
        history_window=start_net_config["history_window"],
        head=start_head,
        fixed_policy=str(start_checkpoint),
        start_checkpoint=str(start_checkpoint),
    )
    with open(run_dir / "log.jsonl") as log_file:
        first_loss = json.loads(log_file.readline())["loss"]

    ratio = first_loss / theta_zero_late_loss
    passed = loss_scale_passes(ratio)
    commit, uncommitted_changes = git_state()
    record = {
        "gate": "BR loss scale (stage plan specialist, stage 2, gate 3)",
        "start_checkpoint": str(start_checkpoint),
        "seed": args.seed,
        "first_loss_samples": FIRST_LOSS_SAMPLES,
        "first_loss": first_loss,
        "late_loss_updates": LATE_LOSS_UPDATES,
        "theta_zero_late_loss": theta_zero_late_loss,
        "ratio": ratio,
        "bound": [1 / LOSS_SCALE_FACTOR, LOSS_SCALE_FACTOR],
        "passed": passed,
        "scratch_run": str(run_dir),
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as file:
        json.dump(record, file, indent=2)
    print(f"first loss: {first_loss:.4f}")
    print(f"θ₀ late loss: {theta_zero_late_loss:.4f}")
    print(f"ratio: {ratio:.3f}")
    print(f"passed: {passed}")
    print(f"wrote {RESULTS_PATH}")
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
