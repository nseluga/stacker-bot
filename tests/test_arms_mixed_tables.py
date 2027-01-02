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
import read_base_against_mlp as base_reading  # noqa: E402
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
@pytest.mark.parametrize("run", [WIDTH_256, scoring.MLP_RUN])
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
    command = scoring.scoring_command(run, table, 8, scoring.checkpoints_of(run))
    monkeypatch.setattr(sys, "argv", command[1:])
    evaluate_checkpoints.main()
    assert scoring.scores_path(run, table, 8).exists()


def samples_of(run, checkpoint):
    """Training samples in all behind a saved net. Rounds 2 and 3 count from 20M and 100M."""
    before = 0
    if run.startswith("round2"):
        before = 20_000_000
    elif run.startswith("round3"):
        before = 100_000_000
    return before + checkpoint * 3200


def test_base_and_the_mlp_are_compared_at_the_same_sample_counts():
    # catches: a point that pairs nets of different ages, or that is not at its name's samples; a
    # point that asks for a save its score file does not hold.
    for point, players in base_reading.POINTS.items():
        ages = []
        for run, file_checkpoints, checkpoints in players.values():
            assert set(checkpoints) <= set(file_checkpoints)
            run_ages = []
            for checkpoint in checkpoints:
                run_ages.append(samples_of(run, checkpoint))
            ages.append(run_ages)
        assert ages[0] == ages[1]
        assert f"{ages[0][-1] // 1_000_000}M" == point


def test_every_point_reads_files_that_a_scoring_set_writes():
    # catches: a reader that asks for a run, table or list of saves that no --set scores, which
    # would only show after hours of play.
    scored = set()
    for name in ("arms", "families", "history", "long-base"):
        nets, tables = scoring.scoring_set(name)
        for run, checkpoints in nets:
            for table in tables:
                scored.add((run, table, tuple(checkpoints)))
    for table, points in base_reading.POINTS_BY_TABLE.items():
        for point in points:
            for run, file_checkpoints, _checkpoints in base_reading.POINTS[point].values():
                assert (run, table, tuple(file_checkpoints)) in scored
    for table in (scoring.BLEND_TABLE, scoring.TRANSFORMERS_TABLE):
        for arm in scoring.RESCORED_ARMS:
            assert (arm, table, scoring.ARM_CHECKPOINTS) in scored


@pytest.mark.parametrize("table", [scoring.BLEND_TABLE, scoring.TRANSFORMERS_TABLE])
def test_no_compared_net_sits_at_a_fair_table(table):
    # catches: a net that plays against itself or its own run at the tables made to be fair.
    seated_runs = set()
    for seat in evaluate_checkpoints.MIXED_TABLES[table]:
        if not isinstance(seat, str):
            seated_runs.add(seat[0])
    for name in ("families", "history", "long-base", "move-attention"):
        nets, _tables = scoring.scoring_set(name)
        for run, _checkpoints in nets:
            assert run not in seated_runs


@pytest.mark.parametrize(
    ("gap_at_100", "gap_at_300", "expected"),
    [
        # catches: the half taken the wrong way round, with gaps below 0.
        ((-0.020, -0.025, -0.015), (-0.009, -0.014, -0.004), True),
        ((-0.020, -0.025, -0.015), (-0.011, -0.016, -0.006), False),
        # catches: the half rule used when base was level, which would stop a net that is level.
        ((0.002, -0.003, 0.007), (-0.002, -0.007, 0.003), True),
        ((0.002, -0.003, 0.007), (-0.010, -0.015, -0.005), False),
    ],
)
def test_the_quitting_rule(gap_at_100, gap_at_300, expected):
    gaps = []
    for mean, low, high in (gap_at_100, gap_at_300):
        gaps.append({"mean": mean, "low": low, "high": high})
    assert base_reading.passes_quitting_rule(*gaps) is expected
