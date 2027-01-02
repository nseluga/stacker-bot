"""Tests of the launcher and of round 1's rule (scripts/run_ and read_transformer_arms.py)."""

import csv
import sys
from pathlib import Path

import pytest

# The tested scripts live in scripts/, which pytest does not put on the path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import read_transformer_arms as reading
import read_transformer_round2 as round2_reading
import run_transformer_arms as launcher

from stacker.cards import CONFIGS

FEW_DEALS = 4


def test_the_rule_keeps_the_best_four_and_the_steepest_climber():
    # catches: arms ranked by the early score or lowest first; the climber picked among the four
    # already kept; the climb's sign flipped.
    late = {"a": 0.9, "b": 0.8, "c": 0.7, "d": 0.6, "e": 0.5, "f": 0.4, "g": 0.3}
    # Arm a climbed most of all, but it is kept already. Of the rest, f climbed and g fell.
    early = {"a": 0.0, "b": 0.8, "c": 0.7, "d": 0.6, "e": 0.45, "f": 0.1, "g": 0.95}
    assert reading.arms_to_keep(early, late) == (["a", "b", "c", "d"], "f")


def write_scores(run, score_of):
    """Writes the run's score file of every config. score_of(players, checkpoint, deal) -> float."""
    for num_players in CONFIGS:
        path = launcher.scores_path(run, num_players)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as file:
            rows = csv.writer(file)
            rows.writerow(["checkpoint", "field", "deal_index", "difference"])
            for checkpoint in launcher.SCORED_CHECKPOINTS:
                for deal in range(FEW_DEALS):
                    score = score_of(num_players, checkpoint, deal)
                    rows.writerow([checkpoint, launcher.FIELD, deal, score])


def test_scores_are_read_from_the_right_nets_and_configs(monkeypatch, tmp_path):
    # catches: early and late swapped or mixed; a config left out or counted by its deals; the
    # whole-hand gap taken the wrong way round; one-deck and two-deck configs mixed up.
    monkeypatch.setattr(launcher, "RESULTS_ROOT", tmp_path)
    monkeypatch.setattr(reading, "NUM_DEALS", FEW_DEALS)

    def short_history_score(num_players, checkpoint, deal):
        # Updates / 10,000: 0.25 and 0.375 early, 0.5 and 0.625 late. Players / 100 on top.
        return checkpoint / 10_000 + num_players / 100

    def whole_hand_score(num_players, checkpoint, deal):
        gain = 0.1
        if CONFIGS[num_players].num_decks == 2:
            gain = 0.3
        return short_history_score(num_players, checkpoint, deal) + gain

    write_scores("short", short_history_score)
    write_scores("long", whole_hand_score)

    # 3 to 8 players average 5.5.
    found = reading.read_run("short")
    assert found["early"]["mean"] == pytest.approx(0.3125 + 0.055)
    assert found["late"]["mean"] == pytest.approx(0.5625 + 0.055)
    gaps = reading.history_gaps("long", "short")
    assert gaps["one deck"]["mean"] == pytest.approx(0.1)
    assert gaps["two decks"]["mean"] == pytest.approx(0.3)
    assert gaps["all"]["mean"] == pytest.approx(0.2)


def test_a_crashed_arm_is_moved_aside_and_trained_once_more(monkeypatch, tmp_path):
    # catches: a crashed run deleted or overwritten, tried forever, or counted as trained; a
    # finished arm trained again after a restart.
    monkeypatch.setattr(launcher, "slug_runs_dir", lambda slug: tmp_path)
    monkeypatch.setattr(launcher.time, "time", iter(range(100)).__next__)
    arm = "round1-base-lr1e-4"
    settings = launcher.search_round(1)
    last_checkpoint = tmp_path / arm / f"checkpoint_{launcher.SCORED_CHECKPOINTS[-1]:06d}.pt"
    results = [False, False, False, True]
    started = []

    def fake_run(command, gpu, log_path):
        started.append(gpu)
        (tmp_path / arm).mkdir()
        worked = results.pop(0)
        if worked:
            last_checkpoint.touch()
        return worked

    monkeypatch.setattr(launcher, "run_on_gpu", fake_run)
    assert launcher.train_arm(arm, "0", tmp_path, settings) is False
    assert len(started) == launcher.ATTEMPTS
    assert launcher.train_arm(arm, "1", tmp_path, settings) is True
    assert len(started) == 4
    assert len(list(tmp_path.glob(f"{arm}_stopped-*"))) == 3
    assert launcher.train_arm(arm, "1", tmp_path, settings) is True
    assert len(started) == 4


def test_a_round_2_arm_trains_on_from_its_own_round_1_net():
    # catches: an arm started from another arm's net, from an early net, or with a cold optimizer;
    # an arm checked against another arm's settings; round 1's seed or length used again; the
    # MLP read at other sample counts than the arms.
    settings = launcher.search_round(2)
    for arm in settings.arms:
        command = launcher.training_command(arm, settings)
        start_net = Path(command[command.index("--start-from") + 1])
        assert start_net.parent.name == arm.replace("round2", "round1")
        assert start_net.name == "checkpoint_006250.pt"
        assert "--continue-optimizer" in command
        assert command[command.index("--base-run") + 1] == start_net.parent.name
        assert command[command.index("--seed") + 1] == "41"
        assert command[command.index("--updates") + 1] == "25000"
    # 20M samples were behind an arm when round 2 began, and 3,200 come with every update.
    for checkpoint, mlp_checkpoint in zip(settings.scored_checkpoints, settings.mlp_checkpoints):
        assert 20_000_000 + checkpoint * 3200 == mlp_checkpoint * 3200


def test_round_3_trains_base_on_from_100m_to_300m():
    # catches: base started from a round 1 net or an early one; the wrong length, so it ends at
    # another sample count than the MLP's 300M nets; round 2's hands seen again.
    settings = launcher.search_round(3)
    command = launcher.training_command("round3-base-lr3e-4", settings)
    start_net = Path(command[command.index("--start-from") + 1])
    assert start_net.parent.name == "round2-base-lr3e-4"
    assert start_net.name == "checkpoint_025000.pt"
    assert "--continue-optimizer" in command
    assert command[command.index("--seed") + 1] == "42"
    updates = int(command[command.index("--updates") + 1])
    assert 100_000_000 + updates * 3200 == 300_000_000


@pytest.mark.parametrize(
    ("base_round", "arm_round", "base", "arm"),
    [
        (1, 4, "round1-base-lr3e-4", "round1-move-attention-lr3e-4"),
        (2, 5, "round2-base-lr3e-4", "round2-move-attention-lr3e-4"),
    ],
)
def test_move_attention_trains_as_base_did(base_round, arm_round, base, arm):
    # catches: a seed, length, rate or start net that differs from base's, which would be a second
    # difference between the two.
    base_command = launcher.training_command(base, launcher.search_round(base_round))
    command = launcher.training_command(arm, launcher.search_round(arm_round))
    expected = []
    for word in base_command:
        expected.append(word.replace("-base-lr", "-move-attention-lr"))
    if arm_round == 4:
        assert command.count("--move-attention") == 1
        command.remove("--move-attention")
    assert command == expected


def test_round_2_ties_are_read_deal_by_deal():
    # catches: a gap taken between averages, not deal by deal, which would call c a tie;
    # the arms compared with the first place, which would list b.
    late_scores = {"a": {}, "b": {}, "c": {}}
    for num_players in CONFIGS:
        # Deals differ a lot, but c is behind b by the same 0.1 on every one of them.
        b_scores = [-1.0, 1.0] * 20
        a_scores = []
        c_scores = []
        for deal, score in enumerate(b_scores):
            # a is ahead by 0.5 on one half of the deals and behind by 0.4 on the other.
            if deal < 20:
                a_scores.append(score + 0.5)
            else:
                a_scores.append(score - 0.4)
            c_scores.append(score - 0.1)
        late_scores["a"][num_players] = a_scores
        late_scores["b"][num_players] = b_scores
        late_scores["c"][num_players] = c_scores
    assert round2_reading.ties_with_second(["a", "b", "c"], late_scores) == ["a"]
