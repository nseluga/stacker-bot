"""Tests for scripts/match_aware/play_matches.py (stage plan `specialist_arms`, step 3, piece 12)."""

import functools
import json
import random
import sys
from pathlib import Path

import pytest
import torch

# The tested script lives in scripts/, which pytest does not put on the path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from evaluate_agents import AGENTS
from match_aware import play_matches
from match_aware.play_matches import check_request, load_tested_agent, run_matches

from stacker.dmc import checkpoint_agent
from stacker.encode import HISTORY_WINDOW
from stacker.evaluate import match_table_results, play_match
from stacker.net import HEAD_MATCH, QNet

# Small nets, so that a test can save three and play whole matches with them.
SMALL_NET = {"width": 16, "hidden_layers": 2, "history_hidden": 8}
CHECKPOINTS = (1, 2, 3)
# No weight on points, so a net that ignores --points-only picks by other guesses.
WIN_ONLY_BLEND = [0.0, 0.0, 1.0]
POINTS_ONLY_BLEND = [1.0, 0.0, 0.0]
DEV_SEED = 51

# The table with no learned net, so the test needs no saved run. Its rivals in seat order.
BOTS_TABLE = "weak"
BOTS_IN_SEAT_ORDER = ("random", "greedy", "heuristic")


def save_run(run_dir, match_blend):
    """Writes a run folder of small nets, one per checkpoint: match nets, or plain if no blend."""
    run_dir.mkdir()
    head_settings = {}
    if match_blend is not None:
        head_settings = {"head": HEAD_MATCH, "match_blend": match_blend}
    config = {**SMALL_NET, "history_window": HISTORY_WINDOW, **head_settings}
    (run_dir / "config.json").write_text(json.dumps(config))
    nets = []
    for updates in CHECKPOINTS:
        torch.manual_seed(updates)
        net = QNet(**SMALL_NET, **head_settings)
        net.eval()
        torch.save(net.state_dict(), run_dir / f"checkpoint_{updates:06d}.pt")
        nets.append(net)
    return nets


def test_split_matches_equal_matches_played_alone(tmp_path, monkeypatch):
    # catches: a match lost, repeated, out of order, given to the wrong checkpoint or labelled with
    # another one, the wrong rivals, or a seed that is not passed on.
    run_dir = tmp_path / "run"
    nets = save_run(run_dir, WIN_ONLY_BLEND)
    rivals = []
    for bot_name in BOTS_IN_SEAT_ORDER:
        rivals.append(AGENTS[bot_name])

    # 5 matches in parts of 2 make three parts, the last one short. The parts start at 0, 2 and 4, so
    # turns counted from the start of a part, not by match number, give other checkpoints.
    monkeypatch.setattr(play_matches, "MATCHES_PER_TASK", 2)
    num_matches = 5
    expected_rows = []
    for match_index in range(num_matches):
        turn = match_index % len(CHECKPOINTS)
        agent = functools.partial(checkpoint_agent, nets[turn], HISTORY_WINDOW)
        result = match_table_results([match_index], agent, rivals, DEV_SEED)[0]
        expected_rows.append({"match": match_index, "checkpoint": CHECKPOINTS[turn], **result})

    rows = run_matches(
        num_matches, run_dir, CHECKPOINTS, BOTS_TABLE, DEV_SEED, points_only=False, workers=2
    )

    assert rows == expected_rows


def test_points_only_picks_by_the_points_guess(tmp_path):
    # catches: the switch ignored, the weight put on another guess, or some weight left on win.
    run_dir = tmp_path / "run"
    save_run(run_dir, WIN_ONLY_BLEND)
    # The same weights saved as a net trained to pick by points: what the switch should play like.
    points_dir = tmp_path / "points"
    save_run(points_dir, POINTS_ONLY_BLEND)

    def match_played_by(agent):
        """Every move of a match the agent plays in all four seats."""
        moves = []

        def recorded(observation, actions, rng):
            move = agent(observation, actions, rng)
            moves.append(move)
            return move

        play_match([recorded] * 4, DEV_SEED, 0, random.Random(0))
        return moves

    switched_moves = match_played_by(load_tested_agent(run_dir, 1, points_only=True))
    points_moves = match_played_by(load_tested_agent(points_dir, 1, points_only=False))
    blend_moves = match_played_by(load_tested_agent(run_dir, 1, points_only=False))

    assert switched_moves == points_moves
    assert switched_moves != blend_moves


def test_wrong_requests_are_refused(tmp_path, monkeypatch):
    # catches: a test seed used outside a confirm run, a missing checkpoint found only after the
    # processes start, the points switch accepted where it does nothing, or a saved result replaced.
    match_dir = tmp_path / "match"
    save_run(match_dir, WIN_ONLY_BLEND)
    plain_dir = tmp_path / "plain"
    save_run(plain_dir, None)
    new_file = tmp_path / "new.csv"
    saved_file = tmp_path / "saved.csv"
    saved_file.write_text("kept")

    # A right request passes, so each refusal below comes from its one changed setting.
    check_request(match_dir, CHECKPOINTS, DEV_SEED, True, new_file)

    with pytest.raises(SystemExit, match="test seeds"):
        check_request(match_dir, CHECKPOINTS, 2, True, new_file)
    with pytest.raises(SystemExit, match="not found"):
        check_request(match_dir, (1, 4), DEV_SEED, True, new_file)
    with pytest.raises(SystemExit, match="plain net"):
        check_request(plain_dir, CHECKPOINTS, DEV_SEED, True, new_file)
    with pytest.raises(SystemExit, match="already saved"):
        check_request(match_dir, CHECKPOINTS, DEV_SEED, True, saved_file)

    # The command itself asks for the check, before it plays.
    def no_play(*settings):
        raise AssertionError("matches were played")

    monkeypatch.setattr(play_matches, "run_matches", no_play)
    command = f"play_matches --run {match_dir} --table nets --matches 3 --checkpoints 1 2 3"
    monkeypatch.setattr(sys, "argv", command.split() + ["--output", str(saved_file)])
    with pytest.raises(SystemExit, match="already saved"):
        play_matches.main()
    assert saved_file.read_text() == "kept"
