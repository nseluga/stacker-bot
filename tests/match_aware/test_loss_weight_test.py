"""Tests for scripts/match_aware/loss_weight_test.py (stage plan `specialist_arms`, step 3, piece 11)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

# The tested script lives in scripts/, which pytest does not put on the path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from match_aware import loss_weight_test
from match_aware.loss_weight_test import (
    BLENDED,
    FULL_WEIGHT,
    LOWER_WEIGHT,
    MEASURES,
    check_run_pair,
    choose_weight,
    compare_runs,
    held_out_match,
    score_matches,
    summed_errors,
)
from test_dmc import plain_and_match_nets

from stacker.encode import ACTION_DIM, HISTORY_WINDOW, MATCH_SCORES_DIM, MOVE_DIM, STATE_DIM
from stacker.net import HEAD_MATCH, OUTPUT_POINTS, QNet

POINTS_PER_HAND = 3
MATCH_POINTS_TO_WIN = 6
SEATS = 4

# Small nets, so that a test can save and load four of them.
SMALL_NET = {"width": 16, "hidden_layers": 2, "history_hidden": 8, "history_window": HISTORY_WINDOW}
CHECKPOINTS = (1, 2)
# Not arm B's blend, so a net given arm B's by mistake shows.
OWN_BLEND = [0.2, 0.5, 0.3]

FULL_CONFIG = {
    "arm": "match-b",
    "win_loss_weight": 1.0,
    "match_blend": [0.5, 0.0, 0.5],
    "seed": 24,
    "epsilon": 0.01,
    "git_commit": "a",
}
LOWER_CONFIG = {**FULL_CONFIG, "arm": "match-b-win07", "win_loss_weight": 0.7, "git_commit": "b"}


def test_errors_match_a_hand_worked_example():
    # catches: the blend's weights on the wrong outputs or left out, misses that should cancel being
    # added, an output's error under another's name, or an average where the sum belongs.
    guesses = torch.tensor([[[1.0, 0.0, 2.0]], [[0.5, 1.0, -1.0]]])  # [2 decisions, 1 move, 3]
    net = SimpleNamespace(
        match_blend=torch.tensor([0.5, 0.2, 0.3]),
        head_outputs=lambda state, history, history_mask, actions: guesses,
    )
    samples = []
    for targets in ((2.0, 1.0, 1.0), (0.5, 0.0, 1.0)):
        samples.append(
            (
                np.zeros(STATE_DIM + MATCH_SCORES_DIM, dtype=np.float32),
                np.zeros((HISTORY_WINDOW, MOVE_DIM), dtype=np.float32),
                np.zeros(HISTORY_WINDOW, dtype=bool),
                np.zeros((1, ACTION_DIM), dtype=np.float32),
                targets,
            )
        )

    # Misses (-1, -1, 1) and (0, 1, -2).
    # Blended: -0.5 - 0.2 + 0.3 = -0.4 and 0.2 - 0.6 = -0.4, so 0.16 + 0.16.
    errors = summed_errors(net, samples)
    assert errors == pytest.approx({BLENDED: 0.32, "points": 1.0, "elo": 2.0, "win": 5.0})


def test_held_out_match_carries_its_scores_to_a_win():
    # catches: every hand played at 0-0-0-0, a match cut short or played past its win, or two matches
    # with the same cards.
    _, match_net = plain_and_match_nets()
    samples = held_out_match(match_net, HISTORY_WINDOW, 0)

    # The state ends with four rows of score cells, the deciding seat's own row first.
    score_totals = []
    best_result_after = {}
    for state_vector, _, _, _, targets in samples:
        score_rows = state_vector[STATE_DIM:].reshape(SEATS, -1)
        seat_scores = score_rows.argmax(axis=1)
        total = int(seat_scores.sum())
        if total not in score_totals:
            score_totals.append(total)
        own_score_after = seat_scores[0] + targets[OUTPUT_POINTS]
        best_result_after[total] = max(best_result_after.get(total, 0), own_score_after)

    # A hand gives out 3 points, so the hands start at totals 0, 3, 6, ...
    assert score_totals == list(range(0, POINTS_PER_HAND * len(score_totals), POINTS_PER_HAND))
    assert len(score_totals) >= MATCH_POINTS_TO_WIN / 2
    # The match goes on to the hand in which a seat gets to 6.
    assert best_result_after[score_totals[-1]] >= MATCH_POINTS_TO_WIN

    other_samples = held_out_match(match_net, HISTORY_WINDOW, 1)
    assert not np.array_equal(samples[0][0], other_samples[0][0])


def save_run(run_dir, seed, match_blend):
    """Writes a run folder of small nets: a match run, or a plain one if match_blend is None."""
    run_dir.mkdir()
    config = dict(SMALL_NET)
    head_settings = {}
    if match_blend is not None:
        head_settings = {"head": HEAD_MATCH, "match_blend": match_blend}
    config.update(head_settings)
    (run_dir / "config.json").write_text(json.dumps(config))
    nets = []
    for updates in CHECKPOINTS:
        torch.manual_seed(seed + updates)
        net = QNet(
            width=SMALL_NET["width"],
            hidden_layers=SMALL_NET["hidden_layers"],
            history_hidden=SMALL_NET["history_hidden"],
            **head_settings,
        )
        torch.save(net.state_dict(), run_dir / f"checkpoint_{updates:06d}.pt")
        nets.append(net)
    return nets


def test_both_runs_are_scored_on_the_same_decisions(tmp_path, monkeypatch):
    # catches: the two runs judged on different hands, or given back in the wrong order; one
    # checkpoint read instead of the average; a match net's own blend replaced; matches mixed up.
    player_dir = tmp_path / "player"
    save_run(player_dir, 0, None)
    monkeypatch.setattr(loss_weight_test, "PLAYER_RUN", player_dir)
    monkeypatch.setattr(loss_weight_test, "PLAYER_CHECKPOINT", CHECKPOINTS[0])
    nets_of_runs = []
    run_dirs = []
    for name, seed in (("full", 10), ("lower", 20)):
        nets_of_runs.append(save_run(tmp_path / name, seed, OWN_BLEND))
        run_dirs.append(str(tmp_path / name))

    threads_before = torch.get_num_threads()
    try:
        rows = score_matches((range(3, 5), run_dirs, CHECKPOINTS))
    finally:
        torch.set_num_threads(threads_before)

    # The same matches again, one at a time, each net scored on its own.
    player_net, _ = loss_weight_test.load_as_match_net(player_dir, CHECKPOINTS[0], (1.0, 0.0, 0.0))
    assert len(rows) == 2
    for row, match_index in zip(rows, (3, 4)):
        samples = held_out_match(player_net, HISTORY_WINDOW, match_index)
        assert row["decisions"] == len(samples)
        for run_errors, nets in zip(row["errors"], nets_of_runs):
            first_errors = summed_errors(nets[0], samples)
            second_errors = summed_errors(nets[1], samples)
            for measure in MEASURES:
                average = (first_errors[measure] + second_errors[measure]) / 2
                assert run_errors[measure] == pytest.approx(average, rel=1e-5)


def test_the_gap_counts_every_decision_once():
    # catches: the gap taken the wrong way round, or a short match counting for as much as a long one.
    rows = [
        {"decisions": 10, "errors": [{BLENDED: 5.0}, {BLENDED: 9.0}]},
        {"decisions": 30, "errors": [{BLENDED: 20.0}, {BLENDED: 8.0}]},
    ]
    comparison = compare_runs(rows, BLENDED)
    assert comparison["full_weight"] == pytest.approx(25 / 40)
    assert comparison["lower_weight"] == pytest.approx(17 / 40)
    # Averaging each match's own error per decision would give 0.0 here, not -0.2.
    assert comparison["gap"] == pytest.approx(-8 / 40)
    # One match alone, each way, is the widest a resample can be: +4 / 20 and -12 / 20.
    assert comparison["low"] == pytest.approx(-12 / 20)
    assert comparison["high"] == pytest.approx(4 / 20)


def test_the_lower_weight_needs_a_clear_gain():
    # catches: 0.7 chosen on an unclear gap, on a clearly worse one, or on one small enough to be luck
    # in training.
    assert choose_weight({"gap": -0.003, "low": -0.005, "high": -0.001}) == LOWER_WEIGHT
    assert choose_weight({"gap": -0.003, "low": -0.007, "high": 0.001}) == FULL_WEIGHT
    assert choose_weight({"gap": 0.003, "low": 0.001, "high": 0.005}) == FULL_WEIGHT
    assert choose_weight({"gap": -0.0019, "low": -0.0024, "high": -0.0014}) == FULL_WEIGHT


def test_only_arm_b_at_both_weights_is_read():
    # catches: the two runs swapped, which turns the verdict round; another arm's runs; or two runs
    # that differ in more than win's weight.
    check_run_pair(FULL_CONFIG, LOWER_CONFIG)

    with pytest.raises(SystemExit, match="win_loss_weight"):
        check_run_pair(LOWER_CONFIG, FULL_CONFIG)
    other_blend = {"match_blend": [0.25, 0.0, 0.75]}
    with pytest.raises(SystemExit, match="blend"):
        check_run_pair({**FULL_CONFIG, **other_blend}, {**LOWER_CONFIG, **other_blend})
    with pytest.raises(SystemExit, match="epsilon"):
        check_run_pair(FULL_CONFIG, {**LOWER_CONFIG, "epsilon": 0.05})
