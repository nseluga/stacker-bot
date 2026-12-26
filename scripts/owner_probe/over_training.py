"""
Does longer training teach the net more about who holds the hidden cards? (`specialist_arms`,
side check after step 2)

The net's LSTM squeezes the last 15 moves into a short summary, z. A small separate model, the
owner probe (fit.py), guesses each hidden card's owner from z. The better it guesses, the more
z knows about the cards. This script reads z from one training line at several points: before
training, then at 120M, 300M and 480M rows.

Every net reads the same saved positions (collect.py, the 300M net's own games), so a gap
between two nets comes from the nets and not from the positions. Only the move history feeds z,
and it is saved with the positions, so no game is played again.

Reading, set before the run: longer training helps if the linear probe reads more from the 480M
net than from the 120M net, with the whole 95% CI above 0, and the gain is larger than the
largest gap between the 480M run's last three checkpoints. The MLP probe is a second look.

  summarize_positions  z for every saved position, from one net.
  gain                 how much more one net's z knows than another's, on the same cards.

Limits: one training line; z only, so neither what the later layers know nor whether the net
uses it; and the positions come from the 300M net's play.

Run: PYTHONPATH=src .venv/bin/python scripts/owner_probe/over_training.py
Input: the rows file of collect.py and the checkpoints in runs/specialist/.
Output: results/specialist_analysis/owner_probe/over_training.json
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

# The script lives in scripts/owner_probe/; its siblings in scripts/ are imported by name.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_agents import git_state
from owner_probe.fit import fit_owner_probe, floor_log_loss
from owner_probe.report import FLOOR, OUTPUT_DIR, REPO_ROOT, deal_bootstrap

from stacker.dmc import load_checkpoint_net
from stacker.encode import MOVE_DIM
from stacker.net import QNet

RUNS_DIR = REPO_ROOT / "runs" / "specialist"
ROWS_PATH = REPO_ROOT / "runs/specialist_analysis/owner_probe_rows_dev_n2000_seed22.npz"
OUTPUT_PATH = OUTPUT_DIR / "over_training.json"
FIRST_RUN = "4p1d_dmc_teapot_a24_u93750_seed20_width1024-adam-lr3e-4"
# Carries on from the first run's last checkpoint, so its rows add to the first run's 300M.
SECOND_RUN = "4p1d_dmc_teapot_a24_u56250_seed24_exit-control"

UNTRAINED = "untrained"
AT_120M = "120M"
AT_300M = "300M"
AT_472M = "472M"
AT_476M = "476M"
AT_480M = "480M"
# Each trained net: its run and the checkpoint's update count (3,200 rows per update).
CHECKPOINTS = {
    AT_120M: (FIRST_RUN, 37500),
    AT_300M: (FIRST_RUN, 93750),
    AT_472M: (SECOND_RUN, 53750),
    AT_476M: (SECOND_RUN, 55000),
    AT_480M: (SECOND_RUN, 56250),
}
# The gains reported: (net, the net it is compared with).
GAIN_PAIRS = (
    (AT_120M, UNTRAINED),
    (AT_300M, AT_120M),
    (AT_480M, AT_300M),
    (AT_480M, AT_120M),
)
# Neighbouring checkpoints of one run: their gaps show how much a reading moves by chance.
WOBBLE_PAIRS = ((AT_476M, AT_472M), (AT_480M, AT_476M), (AT_480M, AT_472M))

LINEAR = "linear"
MLP = "mlp"
# The untrained net's random starting weights: the first run's own seed.
UNTRAINED_SEED = 20
# Positions summarized at once, to keep memory small.
SUMMARY_BATCH = 4096
# The rows file holds the 300M net's z at half precision, exact to about 0.0005.
SUMMARY_TOLERANCE = 0.001


def load_nets():
    """Returns {net name: QNet}: the untrained net, then every net in CHECKPOINTS."""
    torch.manual_seed(UNTRAINED_SEED)
    # Sizes from the first run's config, so the untrained net is the trained ones' twin.
    config = json.loads((RUNS_DIR / FIRST_RUN / "config.json").read_text())
    untrained_net = QNet(
        width=config["width"],
        hidden_layers=config["hidden_layers"],
        history_hidden=config["history_hidden"],
    )
    untrained_net.eval()

    nets = {UNTRAINED: untrained_net}
    for name, (run_name, updates) in CHECKPOINTS.items():
        config = json.loads((RUNS_DIR / run_name / "config.json").read_text())
        net, history_window = load_checkpoint_net(
            RUNS_DIR / run_name / f"checkpoint_{updates:06d}.pt", config)
        nets[name] = net
    return nets


def summarize_positions(net, history):
    """
    The net's summary z of the recent moves, for every saved position.
    net: a QNet. history: float [N, H * MOVE_DIM], the last H moves of N positions, flattened
      oldest first, with all-zero rows in front when fewer than H moves were played.
    Returns z, float32 [N, history_hidden].
    """
    summaries = []
    with torch.no_grad():
        for start in range(0, len(history), SUMMARY_BATCH):
            batch = history[start:start + SUMMARY_BATCH].astype(np.float32)
            batch = torch.from_numpy(batch.reshape(len(batch), -1, MOVE_DIM))  # [B, H, MOVE_DIM]
            # The net multiplies padded rows by 0. They are saved as 0 already, so marking every
            # row as real gives the same z.
            every_row = torch.ones(batch.shape[:2], dtype=torch.bool)
            summaries.append(net.summarize_history(batch, every_row).numpy())
    return np.concatenate(summaries)


def gain(scores, base_scores, row_deals):
    """
    How much more one net's z knows about the hidden cards than another's.
    scores, base_scores: the net's and the compared net's (loss_sums, correct_counts,
      card_counts), each float [T] over the same T test positions. row_deals: int [T].
    Returns mean, low and high (95% CI over deals) of the compared net's log-loss minus the
    net's, per hidden card. Above 0 means the net knows more.
    """
    # deal_bootstrap reports each reading's loss minus the floor's, on the same deals. With the
    # net in the floor's place, that is the compared net's loss minus the net's.
    stats = deal_bootstrap({FLOOR: scores, "base": base_scores}, row_deals)["base"]
    return {
        "mean": float(stats["gap_to_floor"]),
        "low": float(stats["gap_to_floor_low"]),
        "high": float(stats["gap_to_floor_high"]),
    }


def longer_training_helps(gains, wobble):
    """
    The reading set before the run, for one probe kind.
    gains, wobble: {"net minus base": gain dict}. Returns True or False.
    """
    largest_wobble = 0.0
    for gap in wobble.values():
        largest_wobble = max(largest_wobble, abs(gap["mean"]))
    full_line = gains[f"{AT_480M} minus {AT_120M}"]
    return full_line["low"] > 0.0 and full_line["mean"] > largest_wobble


def read_pairs(pairs, scores_by_net, row_deals):
    """gain() for every (net, base) pair, printed and returned as {"net minus base": dict}."""
    results = {}
    for net_name, base_name in pairs:
        label = f"{net_name} minus {base_name}"
        result = gain(scores_by_net[net_name], scores_by_net[base_name], row_deals)
        results[label] = result
        print(f"  {label}: {result['mean']:+.4f} [{result['low']:+.4f}, {result['high']:+.4f}]")
    return results


def main():
    """Reads z from every net, fits both probes, prints the gains and writes the JSON."""
    start = time.perf_counter()
    rows = np.load(ROWS_PATH)
    history = rows["history"]
    labels = rows["labels"]
    cards_left = rows["cards_left"]
    deals = rows["deal"]

    summaries = {}
    for name, net in load_nets().items():
        summaries[name] = summarize_positions(net, history)
    # Known answer: the saved z came from the 300M net while it played these positions.
    largest_difference = np.abs(summaries[AT_300M] - rows["history_summary"]).max()
    assert largest_difference < SUMMARY_TOLERANCE, f"300M z is off by {largest_difference}"

    probes = {}
    for kind, nonlinear in ((LINEAR, False), (MLP, True)):
        scores_by_net = {}
        for name, summary in summaries.items():
            fit = fit_owner_probe(summary, labels, cards_left, deals, nonlinear=nonlinear)
            scores_by_net[name] = (fit["loss_sums"], fit["correct_counts"], fit["card_counts"])
            # The split is seeded, so every fit is scored on these same rows.
            test_rows = fit["test_rows"]
        row_deals = deals[test_rows]
        floor_scores = floor_log_loss(cards_left[test_rows], labels[test_rows])

        print(f"{kind} probe: gain over guessing from the card counts, log-loss per hidden card")
        floor_pairs = []
        for name in summaries:
            floor_pairs.append((name, FLOOR))
        over_floor = read_pairs(floor_pairs, scores_by_net | {FLOOR: floor_scores}, row_deals)
        print(f"{kind} probe: gain of one net over another")
        gains = read_pairs(GAIN_PAIRS, scores_by_net, row_deals)
        print(f"{kind} probe: wobble between the last checkpoints")
        wobble = read_pairs(WOBBLE_PAIRS, scores_by_net, row_deals)

        helps = longer_training_helps(gains, wobble)
        print(f"{kind} probe: longer training helps: {helps}")
        probes[kind] = {
            "over_floor": over_floor, "gains": gains, "wobble": wobble,
            "longer_training_helps": helps,
        }

    commit, uncommitted_code = git_state(REPO_ROOT)
    record = {
        "rows_file": ROWS_PATH.name,
        "checkpoints": CHECKPOINTS,
        "positions": len(deals),
        "test_positions": len(test_rows),
        "probes": probes,
        "seconds": time.perf_counter() - start,
        "git_commit": commit,
        "uncommitted_code": uncommitted_code,
    }
    OUTPUT_PATH.write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {OUTPUT_PATH} in {record['seconds']:.0f} s")


if __name__ == "__main__":
    main()
