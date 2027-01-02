"""
Checks of the mixed-table scoring job and its reader (stage plan generalist_explore, section 4,
"Round 2 nets at the mixed tables").
"""

import csv
import sys
from pathlib import Path

import pytest

from stacker.cards import CONFIGS

# scripts/ is not a package, so the folder goes on the import path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_checkpoints  # noqa: E402
import read_arms_mixed_tables as reading  # noqa: E402
import score_arms_mixed_tables as scoring  # noqa: E402

FEW_DEALS = 20
WHOLE_HAND = "round2-whole-hand-lr3e-4"
WIDTH_256 = "round2-width256-lr3e-4"


@pytest.mark.parametrize(
    ("low", "gap_at_each_save", "expected"),
    [
        (0.001, [0.02, 0.02, 0.02, 0.02, -0.01], True),
        # catches: the save check left out. One great save carries the average.
        (0.001, [0.09, 0.01, 0.01, -0.01, -0.01], False),
        # catches: the interval check left out.
        (-0.001, [0.01, 0.01, 0.01, 0.01, 0.01], False),
    ],
)
def test_the_rule_needs_both_parts(low, gap_at_each_save, expected):
    assert reading.beats_base({"low": low, "gap_at_each_save": gap_at_each_save}) is expected


def test_the_nets_table_decides(monkeypatch, tmp_path):
    # catches: the rule read from the styles table, a gap with its sign flipped, the MLP's
    # checkpoints used for an arm, and a reader that looks for other files than the job writes.
    monkeypatch.setattr(scoring, "RESULTS_ROOT", tmp_path)
    monkeypatch.setattr(scoring, "NUM_DEALS", FEW_DEALS)
    # Width 256 is better at the nets table only, whole hand at the styles table only.
    better = {scoring.NETS_TABLE: WIDTH_256, scoring.STYLES_TABLE: WHOLE_HAND}
    for table, best_arm in better.items():
        for run in (*scoring.ARMS, scoring.MLP_RUN):
            for num_players in CONFIGS:
                path = scoring.scores_path(run, table, num_players)
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "w", newline="") as file:
                    rows = csv.writer(file)
                    rows.writerow(["checkpoint", "field", "deal_index", "difference"])
                    for checkpoint in scoring.checkpoints_of(run):
                        for deal in range(FEW_DEALS):
                            score = (deal % 5) / 10
                            if run == best_arm:
                                score += 0.1
                            rows.writerow([checkpoint, f"mixed-{table}", deal, score])
    nets = reading.read_table(scoring.NETS_TABLE)
    styles = reading.read_table(scoring.STYLES_TABLE)
    assert reading.arms_that_beat_base(nets) == [WIDTH_256]
    assert reading.arms_that_beat_base(styles) == [WHOLE_HAND]
    assert nets[WIDTH_256]["minus_base"]["mean"] == pytest.approx(0.1)


@pytest.mark.parametrize("table", list(scoring.TABLES))
@pytest.mark.parametrize("run", [WHOLE_HAND, scoring.MLP_RUN])
def test_the_job_finds_the_file_its_command_writes(monkeypatch, tmp_path, table, run):
    # catches: a file name that differs from the one evaluate_checkpoints.py writes, so every
    # scoring would count as failed after hours of play; a flag the script refuses.
    monkeypatch.setattr(scoring, "RESULTS_ROOT", tmp_path / "results")
    monkeypatch.setattr(evaluate_checkpoints, "RESULTS_ROOT", tmp_path / "results")
    runs_dir = tmp_path / "runs"
    monkeypatch.setattr(evaluate_checkpoints, "slug_runs_dir", lambda slug: runs_dir)
    seated = [(scoring.PILOT_RUN, scoring.PILOT_CHECKPOINT)]
    for seat in evaluate_checkpoints.MIXED_TABLES[table]:
        if not isinstance(seat, str):
            seated.append(seat)
    for checkpoint in scoring.checkpoints_of(run):
        seated.append((run, checkpoint))
    for name, updates in seated:
        (runs_dir / name).mkdir(parents=True, exist_ok=True)
        (runs_dir / name / f"checkpoint_{updates:06d}.pt").touch()
        (runs_dir / name / "config.json").write_text(
            '{"players": 4, "samples_per_update": 3200, "git_commit": "x",'
            ' "uncommitted_changes": false}'
        )

    class OneProcessPool:
        """Stands in for the worker processes: every scoring returns the same made-up result."""

        def __init__(self, _workers):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_error):
            pass

        def map(self, _score_one, tasks):
            results = []
            for task in tasks:
                results.append({
                    "field": task[1], "mean": 0.0, "ci_low": 0.0, "ci_high": 0.0,
                    "standard_deviation": 0.0, "seconds": 0.0,
                    "differences": [0.0] * scoring.NUM_DEALS,
                })
            return results

    class OneProcessContext:
        Pool = OneProcessPool

    monkeypatch.setattr(
        evaluate_checkpoints.torch.multiprocessing, "get_context", lambda _name: OneProcessContext
    )
    monkeypatch.setattr(sys, "argv", scoring.scoring_command(run, table, 8)[1:])
    evaluate_checkpoints.main()
    assert scoring.scores_path(run, table, 8).exists()
