"""
Gates for scripts/evaluate_checkpoints.py (stage plan specialist_explore, stage 4 piece 9;
spec part 14, equation 15).

Eval hygiene: a loaded checkpoint is in eval mode, on the CPU, with the saved weights; the agent
plays the net's highest-scoring action on every turn that has a choice and never calls the net
on a forced turn; scoring the same checkpoint twice gives the same numbers, and the bootstrap's
rng is named by the seed.
The split: scoring a checkpoint never loads the sealed deals; a test seed is refused by the
function and by the script, before anything is written.
Seeds start at 10: seeds 0-2 are kept for confirm runs.
"""

import csv
import functools
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from test_net import DEV_SEED, seeded_net

from stacker.dmc import CONTROL_NET_CONFIG
from stacker.encode import encode_decision
from stacker.evaluate import bootstrap_ci, mixed_table_differences, paired_differences
from stacker.net import QNet, collate_decisions
from stacker.transformer_net import TransformerNet

# scripts/ is not a package, and evaluate_checkpoints.py imports its neighbours by name
# (evaluate_agents, train_dmc), so the folder goes on the import path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_agents  # noqa: E402
import evaluate_checkpoints  # noqa: E402
import train_dmc  # noqa: E402
from evaluate_agents import AGENTS, run_results_dir, select_deals  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

NUM_PLAYERS = 4
# Few deals: each is played in all 4 rotations, enough for hundreds of turns.
GATE_DEALS = 5
FIELD_NAME = "random"
# A test seed (rule 2: 0-2 are for confirm runs) and the run name the refused run is given.
REFUSED_SEED = 2
REFUSED_RUN_NAME = "gate_refused_test_seed"
# A config.json from before stage 5: none of the net keys, so the control net at window 15.
PRE_STAGE_5_CONFIG = {}
# The widest arm (decision log 2026-11-22), as a full stage 5 config's net keys.
WIDE_CONFIG = {"width": 1024, "hidden_layers": 5, "history_hidden": 128, "history_window": 15}
# The nets-table load test only needs the table to play: two deals.
NETS_TABLE_DEALS = 2


def save_seeded_checkpoint(tmp_path):
    """Saves seeded_net()'s weights as a checkpoint file under tmp_path. Returns its path."""
    path = tmp_path / "checkpoint_000000.pt"
    torch.save(seeded_net().state_dict(), path)
    return path


def test_loaded_checkpoint_is_ready_to_play(tmp_path):
    net, history_window = evaluate_checkpoints.load_checkpoint_net(
        save_seeded_checkpoint(tmp_path), PRE_STAGE_5_CONFIG
    )
    assert history_window == 15

    # Eval mode: nothing in the net behaves as it does in training.
    assert net.training is False

    saved_weights = seeded_net().state_dict()
    loaded_weights = net.state_dict()
    assert set(loaded_weights) == set(saved_weights)
    for name in saved_weights:
        assert torch.equal(loaded_weights[name], saved_weights[name]), name
        assert loaded_weights[name].device.type == "cpu", name


def test_agent_plays_the_highest_scoring_action(tmp_path):
    net, history_window = evaluate_checkpoints.load_checkpoint_net(
        save_seeded_checkpoint(tmp_path), PRE_STAGE_5_CONFIG
    )
    # Same weights in a second net, so working out the expected action adds no call to `net`.
    reference_net = seeded_net()

    net_calls = []

    def count_call(module, inputs, output):
        net_calls.append(1)

    # A forward hook runs once after every forward pass of the net.
    net.register_forward_hook(count_call)

    forced_turns = []
    choice_turns = []

    def watched_agent(observation, actions, rng):
        calls_before = len(net_calls)
        action = evaluate_checkpoints.checkpoint_agent(
            net, history_window, observation, actions, rng
        )

        if len(actions) == 1:
            # Forced turn: the only action, and the net was not called.
            forced_turns.append(1)
            assert action == actions[0]
            assert len(net_calls) == calls_before
            return action

        # A turn with a choice: one net call, and the action is the one the net scores highest.
        # This holds on every such turn, so the agent made no random move (epsilon is 0).
        choice_turns.append(1)
        assert len(net_calls) == calls_before + 1
        batch = collate_decisions([encode_decision(observation, actions)])
        with torch.no_grad():
            q_values = reference_net(*batch)  # [1, K]
        assert action == actions[int(q_values[0].argmax())]
        return action

    deck_orders = select_deals(NUM_PLAYERS, GATE_DEALS, DEV_SEED, False)
    paired_differences(
        deck_orders,
        NUM_PLAYERS,
        watched_agent,
        AGENTS[FIELD_NAME],
        evaluate_checkpoints.TEST_SEATS,
        DEV_SEED,
    )

    # Both kinds of turn came up, so neither branch above passed by never running.
    assert len(forced_turns) > 0
    assert len(choice_turns) > 0


def test_same_checkpoint_scores_the_same_twice(tmp_path, monkeypatch):
    # Record the first number of the rng the bootstrap is handed, then run the real bootstrap.
    # With this few deals the interval itself can come out equal from two different rngs.
    bootstrap_draws = []

    def recording_bootstrap(differences, rng):
        bootstrap_draws.append(rng.random())
        return bootstrap_ci(differences, rng)

    monkeypatch.setattr(evaluate_checkpoints, "bootstrap_ci", recording_bootstrap)

    task = (
        str(save_seeded_checkpoint(tmp_path)),
        FIELD_NAME,
        NUM_PLAYERS,
        GATE_DEALS,
        DEV_SEED,
        PRE_STAGE_5_CONFIG,
        None,
        False,
    )
    first = evaluate_checkpoints.evaluate_checkpoint(task)
    second = evaluate_checkpoints.evaluate_checkpoint(task)

    # seconds is play time on the clock; everything else comes from the weights and the seed.
    del first["seconds"]
    del second["seconds"]
    assert first == second
    assert len(first["differences"]) == GATE_DEALS

    # The bootstrap's rng is named by the seed alone, as in evaluate_agents.py.
    expected_draw = random.Random(f"{DEV_SEED}:bootstrap").random()
    assert bootstrap_draws == [expected_draw, expected_draw]


def test_a_1024_wide_checkpoint_loads_and_scores(tmp_path):
    # catches: a loader that builds the control net whatever the config says.
    torch.manual_seed(DEV_SEED)
    path = tmp_path / "checkpoint_000000.pt"
    torch.save(QNet(width=1024).state_dict(), path)
    task = (str(path), FIELD_NAME, NUM_PLAYERS, GATE_DEALS, DEV_SEED, WIDE_CONFIG, None, False)
    result = evaluate_checkpoints.evaluate_checkpoint(task)
    assert len(result["differences"]) == GATE_DEALS


def test_a_config_missing_one_net_key_is_refused(tmp_path):
    # catches: a gap in a stage 5 config filled in with the control's value.
    partial_config = dict(WIDE_CONFIG)
    del partial_config["history_window"]
    with pytest.raises(ValueError, match="history_window"):
        evaluate_checkpoints.load_checkpoint_net(save_seeded_checkpoint(tmp_path), partial_config)


def test_decisions_are_encoded_at_the_runs_window(tmp_path, monkeypatch):
    # catches: eval encoding at 15 whatever window the run trained with.
    history_rows_seen = []

    def recording_choose_action(net, decision, epsilon, rng):
        history_rows_seen.append(decision[1].shape[0])
        return 0

    monkeypatch.setattr("stacker.dmc.choose_action", recording_choose_action)
    window_zero_config = dict(CONTROL_NET_CONFIG, history_window=0)
    task = (
        str(save_seeded_checkpoint(tmp_path)),
        FIELD_NAME,
        NUM_PLAYERS,
        GATE_DEALS,
        DEV_SEED,
        window_zero_config,
        None,
        False,
    )
    evaluate_checkpoints.evaluate_checkpoint(task)
    assert len(history_rows_seen) > 0
    assert set(history_rows_seen) == {0}


def test_field_net_is_built_from_its_own_config(tmp_path):
    # catches: the field net built from the test run's config (a 1024-wide file in a 512 net).
    torch.manual_seed(DEV_SEED)
    wide_path = tmp_path / "checkpoint_wide.pt"
    torch.save(QNet(width=1024).state_dict(), wide_path)
    task = (
        str(save_seeded_checkpoint(tmp_path)),
        "net",
        NUM_PLAYERS,
        GATE_DEALS,
        DEV_SEED,
        PRE_STAGE_5_CONFIG,
        (str(wide_path), WIDE_CONFIG),
        False,
    )
    result = evaluate_checkpoints.evaluate_checkpoint(task)
    assert len(result["differences"]) == GATE_DEALS


def test_script_scores_a_net_against_itself_as_exactly_zero(tmp_path):
    # catches: --field-run parsed and then ignored (the field stays an agent, so not 0), or the
    # result written over the run's curve against agents.
    # Identical deterministic nets in every seat play the same game in every rotation, so the
    # test seat covers every seat of one game and each paired difference is exactly 0.
    run_name = "eval-gate-self-play"
    run_dir = evaluate_checkpoints.RUNS_DIR / run_name
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True)
    torch.save(seeded_net().state_dict(), run_dir / "checkpoint_000000.pt")
    run_config = {
        "players": NUM_PLAYERS,
        "samples_per_update": 1,
        "git_commit": "gate",
        "uncommitted_changes": False,
    }
    with open(run_dir / "config.json", "w") as file:
        json.dump(run_config, file)

    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(REPO_ROOT / "src")
    finished = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "evaluate_checkpoints.py"),
            "--run", run_name, "--field-run", run_name, "--field-checkpoint", "0",
            "--deals", str(GATE_DEALS), "--seed", str(DEV_SEED), "--workers", "1",
        ],
        cwd=REPO_ROOT, env=environment, capture_output=True, text=True,
    )

    # Read what the asserts need, then remove the run and its results.
    run_results = run_results_dir(evaluate_checkpoints.RESULTS_DIR, run_name)
    result_paths = sorted(run_results.glob(f"{run_name}_*"))
    differences = []
    for path in result_paths:
        if path.name.endswith("_deals.csv"):
            with open(path) as file:
                for row in csv.DictReader(file):
                    differences.append(float(row["difference"]))
    result_names = [path.name for path in result_paths]
    for path in result_paths:
        path.unlink()
    run_results.rmdir()
    shutil.rmtree(run_dir)

    assert finished.returncode == 0, finished.stderr
    for name in result_names:
        assert f"_vs_{run_name}_ckpt0" in name
    assert len(differences) == GATE_DEALS
    assert differences == [0.0] * GATE_DEALS


def test_scoring_never_loads_the_sealed_deals(tmp_path, monkeypatch):
    def refuse_sealed(num_players):
        raise AssertionError("evaluate_checkpoint asked for the sealed deals")

    # select_deals is the only caller of load_sealed, and looks the name up in its own module,
    # so this stand-in runs if any path reaches the sealed set.
    monkeypatch.setattr(evaluate_agents, "load_sealed", refuse_sealed)

    task = (
        str(save_seeded_checkpoint(tmp_path)),
        FIELD_NAME,
        NUM_PLAYERS,
        GATE_DEALS,
        DEV_SEED,
        PRE_STAGE_5_CONFIG,
        None,
        False,
    )
    result = evaluate_checkpoints.evaluate_checkpoint(task)
    assert len(result["differences"]) == GATE_DEALS


def test_function_refuses_a_test_seed(tmp_path):
    # The real load_sealed is in place here: a wrong path to the sealed deals would return them
    # and not raise.
    task = (
        str(save_seeded_checkpoint(tmp_path)),
        FIELD_NAME,
        NUM_PLAYERS,
        GATE_DEALS,
        REFUSED_SEED,
        PRE_STAGE_5_CONFIG,
        None,
        False,
    )
    with pytest.raises(ValueError, match="dev runs use seeds"):
        evaluate_checkpoints.evaluate_checkpoint(task)


def test_script_refuses_a_test_seed():
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(REPO_ROOT / "src")
    command = [
        sys.executable, str(REPO_ROOT / "scripts" / "evaluate_checkpoints.py"),
        "--run", REFUSED_RUN_NAME, "--seed", str(REFUSED_SEED),
    ]
    finished = subprocess.run(
        command, cwd=REPO_ROOT, env=environment, capture_output=True, text=True
    )
    assert finished.returncode != 0
    # The seed is what stopped it. The run does not exist either, and that would also exit
    # with an error, so the exit code alone proves nothing.
    assert "dev seeds are" in finished.stderr
    # The refusal comes before anything is written.
    assert not run_results_dir(evaluate_checkpoints.RESULTS_DIR, REFUSED_RUN_NAME).exists()


def test_mixed_table_seats_its_named_agents_and_the_net_only_where_listed():
    # catches: a table seat wired to the wrong kind (the net seat given an agent, or an agent
    # seat given the net), seats out of table order, or a net silently dropped from a no-net table.
    net_stand_in = "the field net"
    styles = evaluate_checkpoints.mixed_table_field("styles", net_stand_in, [])
    assert styles == [AGENTS["heuristic"], AGENTS["greedy"], net_stand_in]
    weak = evaluate_checkpoints.mixed_table_field("weak", None, [])
    assert weak == [AGENTS["random"], AGENTS["greedy"], AGENTS["heuristic"]]
    with pytest.raises(ValueError):
        evaluate_checkpoints.mixed_table_field("weak", net_stand_in, [])
    with pytest.raises(ValueError):
        evaluate_checkpoints.mixed_table_field("styles", None, [])


def test_nets_table_seats_each_listed_net_once_in_order():
    # catches: one listed net copied into every seat, listed nets in the wrong seats, or one
    # silently dropped (a short list, or listed nets handed to a table that names none).
    listed_stand_ins = ["first net", "second net", "third net"]
    nets = evaluate_checkpoints.mixed_table_field("nets", None, listed_stand_ins)
    assert nets == listed_stand_ins
    with pytest.raises(ValueError):
        evaluate_checkpoints.mixed_table_field("nets", None, listed_stand_ins[:2])
    with pytest.raises(ValueError):
        evaluate_checkpoints.mixed_table_field("weak", None, listed_stand_ins)


def test_nets_table_loads_each_listed_net_with_its_own_config(tmp_path, monkeypatch):
    # catches: listed nets built with the test run's config instead of their own. In the real
    # table that builds the W1024 net at width 512, and loading its weights fails.
    listed_width = 64
    listed_config = dict(WIDE_CONFIG)
    listed_config["width"] = listed_width
    listed_seats = []
    for index in range(NUM_PLAYERS - 1):
        run_name = f"listed-{index}"
        run_dir = tmp_path / run_name
        run_dir.mkdir()
        torch.manual_seed(DEV_SEED + index)
        torch.save(QNet(width=listed_width).state_dict(), run_dir / "checkpoint_000000.pt")
        with open(run_dir / "config.json", "w") as file:
            json.dump(listed_config, file)
        listed_seats.append((run_name, 0))
    monkeypatch.setattr(evaluate_checkpoints, "RUNS_DIR", tmp_path)
    monkeypatch.setitem(evaluate_checkpoints.MIXED_TABLES, "nets", tuple(listed_seats))

    # The test net is the default-width control, so its config and the listed ones differ.
    task = (
        str(save_seeded_checkpoint(tmp_path)),
        evaluate_checkpoints.MIXED_PREFIX + "nets",
        NUM_PLAYERS,
        NETS_TABLE_DEALS,
        DEV_SEED,
        PRE_STAGE_5_CONFIG,
        None,
        False,
    )
    result = evaluate_checkpoints.evaluate_checkpoint(task)
    assert result["field"] == "mixed-nets"
    assert len(result["differences"]) == NETS_TABLE_DEALS


def test_each_mixed_table_writes_its_own_files(tmp_path):
    # catches: two tables written to one file name (the second replaces the first), or the
    # table missing from the field column the plots read.
    run_name = "eval-gate-mixed-tables"
    run_dir = evaluate_checkpoints.RUNS_DIR / run_name
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True)
    torch.save(seeded_net().state_dict(), run_dir / "checkpoint_000000.pt")
    run_config = {
        "players": NUM_PLAYERS,
        "samples_per_update": 1,
        "git_commit": "gate",
        "uncommitted_changes": False,
    }
    with open(run_dir / "config.json", "w") as file:
        json.dump(run_config, file)

    # The weak table has no net seat; the styles table seats this run's own net in it.
    table_arguments = [
        ["--mixed-table", "weak"],
        ["--mixed-table", "styles", "--field-run", run_name, "--field-checkpoint", "0"],
    ]
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(REPO_ROOT / "src")
    return_codes = []
    for arguments in table_arguments:
        finished = subprocess.run(
            [
                sys.executable, str(REPO_ROOT / "scripts" / "evaluate_checkpoints.py"),
                "--run", run_name, "--deals", str(GATE_DEALS), "--seed", str(DEV_SEED),
                "--workers", "1",
            ] + arguments,
            cwd=REPO_ROOT, env=environment, capture_output=True, text=True,
        )
        return_codes.append((finished.returncode, finished.stderr))

    # Read what the asserts need, then remove the run and its results.
    run_results = run_results_dir(evaluate_checkpoints.RESULTS_DIR, run_name)
    result_paths = sorted(run_results.glob(f"{run_name}_*"))
    fields_by_name = {}
    for path in result_paths:
        if path.name.endswith(".csv"):
            with open(path) as file:
                for row in csv.DictReader(file):
                    fields_by_name[path.name] = row["field"]
    for path in result_paths:
        path.unlink()
    run_results.rmdir()
    shutil.rmtree(run_dir)

    for return_code, stderr in return_codes:
        assert return_code == 0, stderr
    # Three files per table: curve, summary, per-deal.
    assert len(result_paths) == 6
    weak_curve = f"{run_name}_eval_dev_n{GATE_DEALS}_seed{DEV_SEED}_mixed-weak.csv"
    styles_curve = (
        f"{run_name}_eval_dev_n{GATE_DEALS}_seed{DEV_SEED}_mixed-styles_vs_{run_name}_ckpt0.csv"
    )
    assert fields_by_name[weak_curve] == "mixed-weak"
    assert fields_by_name[styles_curve] == "mixed-styles"


def test_nets_table_refuses_to_score_one_of_its_own_nets():
    # catches: a run scored at a table that seats a copy of itself. The refusal must name the
    # reason, so it is not the missing-checkpoint stop that a laptop without the nets also gives.
    seated_run = evaluate_checkpoints.MIXED_TABLES["nets"][0][0]
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(REPO_ROOT / "src")
    finished = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "evaluate_checkpoints.py"),
            "--run", seated_run, "--mixed-table", "nets", "--workers", "1",
        ],
        cwd=REPO_ROOT, env=environment, capture_output=True, text=True,
    )
    assert finished.returncode != 0
    assert "seats" in finished.stderr


# The M4 slug (manifest slug map): a run there must never land in M3's folders.
M4_SLUG = "specialist"


class CheckpointWritten(Exception):
    """Raised by the stand-in train once it has saved a checkpoint, so nothing trains."""


def test_slug_places_a_run_and_its_results_under_that_slug(monkeypatch, tmp_path):
    # catches: one script still on runs/specialist_explore while the other takes --slug, so an M4
    # run is trained in one folder and scored from, or written to, M3's.
    runs_root = tmp_path / "runs"
    results_root = tmp_path / "results"
    monkeypatch.setattr(train_dmc, "RUNS_ROOT", runs_root)
    monkeypatch.setattr(evaluate_checkpoints, "RESULTS_ROOT", results_root)

    # The stand-in train saves an untrained net where training would put checkpoint 0, then stops.
    def checkpoint_only_train(seed, num_actors, run_dir, *args, **kwargs):
        torch.save(seeded_net().state_dict(), run_dir / "checkpoint_000000.pt")
        raise CheckpointWritten

    monkeypatch.setattr(train_dmc, "train", checkpoint_only_train)
    run_name = "slug-gate"
    monkeypatch.setattr(sys, "argv", [
        "train_dmc.py", "--seed", str(DEV_SEED), "--actors", "1", "--updates", "1",
        "--run-name", run_name, "--slug", M4_SLUG,
    ])
    with pytest.raises(CheckpointWritten):
        train_dmc.main()

    # The eval script finds that run by the same slug and writes its curve under it.
    monkeypatch.setattr(sys, "argv", [
        "evaluate_checkpoints.py", "--run", run_name, "--slug", M4_SLUG, "--fields", "random",
        "--deals", str(GATE_DEALS), "--seed", str(DEV_SEED), "--workers", "1",
    ])
    evaluate_checkpoints.main()

    assert (runs_root / M4_SLUG / run_name / "checkpoint_000000.pt").exists()
    curve_name = f"{run_name}_eval_dev_n{GATE_DEALS}_seed{DEV_SEED}.csv"
    assert (run_results_dir(results_root / M4_SLUG, run_name) / curve_name).exists()


# A config the net did not train on: 8p2d, two decks.
OTHER_PLAYERS = 8


@pytest.mark.parametrize("num_players", [NUM_PLAYERS, OTHER_PLAYERS])
@pytest.mark.parametrize("make_net", [seeded_net, TransformerNet])
def test_games_side_by_side_score_as_one_at_a_time(monkeypatch, num_players, make_net):
    # catches: points added to the wrong deal, a rotation skipped, a game given another's action or
    # rng, a wrong equal share, games lost when a new one takes a finished one's place.
    # Fewer games at once than there are, so finished games are replaced.
    monkeypatch.setattr(evaluate_checkpoints, "GAMES_AT_ONCE", 7)
    torch.manual_seed(DEV_SEED)
    net = make_net()
    net.eval()
    window = CONTROL_NET_CONFIG["history_window"]
    deck_orders = select_deals(num_players, GATE_DEALS, DEV_SEED, False)
    # The random bot draws from the game's rng, so a mixed-up rng changes the game.
    field_agent = AGENTS[FIELD_NAME]
    found = evaluate_checkpoints.batched_paired_differences(
        deck_orders, num_players, net, window, field_agent, DEV_SEED, torch.device("cpu")
    )
    test_agent = functools.partial(evaluate_checkpoints.checkpoint_agent, net, window)
    expected = paired_differences(
        deck_orders, num_players, test_agent, field_agent, evaluate_checkpoints.TEST_SEATS, DEV_SEED
    )
    assert found == pytest.approx(expected)
    # The deals score differently, so a mix-up between them would show.
    assert len(set(expected)) > 1


@pytest.mark.parametrize("num_players", [NUM_PLAYERS, OTHER_PLAYERS])
def test_mixed_tables_side_by_side_score_as_one_at_a_time(monkeypatch, num_players):
    # catches: an opponent in the wrong seat or seating, one net answering another net's turns or
    # reading another net's history window, a game's rng named wrongly, a wrong fair share.
    monkeypatch.setattr(evaluate_checkpoints, "GAMES_AT_ONCE", 7)
    torch.manual_seed(DEV_SEED)
    # Three different nets, one with a shorter window, and a bot that draws from the game's rng.
    test_player = evaluate_checkpoints.NetPlayer(TransformerNet().eval(), 15)
    field_players = [
        AGENTS[FIELD_NAME],
        evaluate_checkpoints.NetPlayer(seeded_net().eval(), 15),
        evaluate_checkpoints.NetPlayer(QNet().eval(), 5),
    ]
    deck_orders = select_deals(num_players, NETS_TABLE_DEALS, DEV_SEED, False)
    found = evaluate_checkpoints.batched_mixed_table_differences(
        deck_orders, num_players, test_player, field_players, DEV_SEED, torch.device("cpu")
    )

    # The known answer: the same table played one game at a time.
    agents = []
    for player in (test_player, *field_players):
        if isinstance(player, evaluate_checkpoints.NetPlayer):
            agents.append(functools.partial(
                evaluate_checkpoints.checkpoint_agent, player.net, player.history_window
            ))
        else:
            agents.append(player)
    expected = mixed_table_differences(
        deck_orders, num_players, agents[0], agents[1:], DEV_SEED
    )
    assert found == pytest.approx(expected)
    # The deals score differently, so a mix-up between them would show.
    assert len(set(expected)) > 1


def test_device_plays_the_mixed_table_side_by_side(monkeypatch, tmp_path):
    # catches: --device refused or ignored with a mixed table, or the bots path taken for it, so
    # the scores saved are not the table's.
    path = save_seeded_checkpoint(tmp_path)
    opponent_path = tmp_path / "opponent.pt"
    torch.manual_seed(DEV_SEED)
    torch.save(QNet().state_dict(), opponent_path)
    task = (
        str(path), "mixed-styles", NUM_PLAYERS, NETS_TABLE_DEALS, DEV_SEED, PRE_STAGE_5_CONFIG,
        (str(opponent_path), PRE_STAGE_5_CONFIG), False,
    )
    expected = evaluate_checkpoints.evaluate_checkpoint(task)["differences"]

    def one_at_a_time_refused(*arguments):
        raise AssertionError("the games were not played side by side")

    monkeypatch.setattr(evaluate_checkpoints, "mixed_table_differences", one_at_a_time_refused)
    found = evaluate_checkpoints.evaluate_checkpoint(task, device="cpu")["differences"]
    assert found == pytest.approx(expected)


def test_players_flag_scores_the_other_config(monkeypatch, tmp_path):
    # catches: --players parsed and then ignored, so 4p1d deals are saved under an 8p2d label.
    monkeypatch.setattr(train_dmc, "RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(evaluate_checkpoints, "RESULTS_ROOT", tmp_path / "results")
    run_name = "players-gate"
    run_dir = train_dmc.slug_runs_dir(M4_SLUG) / run_name
    run_dir.mkdir(parents=True)
    net = seeded_net()
    torch.save(net.state_dict(), run_dir / "checkpoint_000000.pt")
    run_config = {
        "players": NUM_PLAYERS,
        "samples_per_update": 1,
        "git_commit": "gate",
        "uncommitted_changes": False,
    }
    with open(run_dir / "config.json", "w") as file:
        json.dump(run_config, file)

    monkeypatch.setattr(sys, "argv", [
        "evaluate_checkpoints.py", "--run", run_name, "--slug", M4_SLUG,
        "--players", str(OTHER_PLAYERS), "--fields", FIELD_NAME,
        "--deals", str(GATE_DEALS), "--seed", str(DEV_SEED), "--workers", "1",
    ])
    evaluate_checkpoints.main()

    name = f"{run_name}_eval_dev_n{GATE_DEALS}_seed{DEV_SEED}_on-8p2d_deals.csv"
    differences = []
    with open(run_results_dir(tmp_path / "results" / M4_SLUG, run_name) / name) as file:
        for row in csv.DictReader(file):
            differences.append(float(row["difference"]))

    # The known answer: the same net scored on 8-player deals without going through the script.
    net.eval()
    test_agent = functools.partial(
        evaluate_checkpoints.checkpoint_agent, net, CONTROL_NET_CONFIG["history_window"]
    )
    expected = paired_differences(
        select_deals(OTHER_PLAYERS, GATE_DEALS, DEV_SEED, False), OTHER_PLAYERS, test_agent,
        AGENTS[FIELD_NAME], evaluate_checkpoints.TEST_SEATS, DEV_SEED,
    )
    assert differences == expected


def test_field_net_is_read_from_the_slug_named(monkeypatch, tmp_path):
    # catches: --field-slug ignored, so the wrong stage's net is the opponent. Both slugs hold a
    # "field-net". The specialist one is the scored net itself, so every paired difference is 0;
    # the other has different weights.
    monkeypatch.setattr(train_dmc, "RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(evaluate_checkpoints, "RESULTS_ROOT", tmp_path / "results")
    scored_slug = "generalist_explore"
    scored_net = seeded_net()
    # Made without reseeding, so its weights differ from the scored net's.
    other_net = QNet()
    run_config = {
        "players": NUM_PLAYERS,
        "samples_per_update": 1,
        "git_commit": "gate",
        "uncommitted_changes": False,
    }
    saved_nets = (
        (scored_slug, "scored-net", scored_net),
        (scored_slug, "field-net", other_net),
        (M4_SLUG, "field-net", scored_net),
    )
    for slug, run_name, net in saved_nets:
        run_dir = train_dmc.slug_runs_dir(slug) / run_name
        run_dir.mkdir(parents=True)
        torch.save(net.state_dict(), run_dir / "checkpoint_000000.pt")
        with open(run_dir / "config.json", "w") as file:
            json.dump(run_config, file)

    monkeypatch.setattr(sys, "argv", [
        "evaluate_checkpoints.py", "--run", "scored-net", "--slug", scored_slug,
        "--field-run", "field-net", "--field-checkpoint", "0", "--field-slug", M4_SLUG,
        "--deals", str(GATE_DEALS), "--seed", str(DEV_SEED), "--workers", "1",
    ])
    evaluate_checkpoints.main()

    name = f"scored-net_eval_dev_n{GATE_DEALS}_seed{DEV_SEED}_vs_field-net_ckpt0_deals.csv"
    differences = []
    with open(run_results_dir(tmp_path / "results" / scored_slug, "scored-net") / name) as file:
        for row in csv.DictReader(file):
            differences.append(float(row["difference"]))
    assert differences == [0.0] * GATE_DEALS


def test_players_flag_is_refused_on_a_confirm(monkeypatch):
    # catches: a missing refusal, so another config's sealed deals are opened by accident. The run
    # does not exist, so only the refusal can raise this message.
    common = ["evaluate_checkpoints.py", "--run", "players-gate-refused",
              "--players", str(OTHER_PLAYERS)]
    monkeypatch.setattr(sys, "argv", common + ["--confirm", "--seed", "0"])
    with pytest.raises(SystemExit, match="--players does not go with --confirm"):
        evaluate_checkpoints.main()


def test_generalist_nets_table_allows_an_earlier_self_but_never_the_scored_checkpoint(
    tmp_path, monkeypatch
):
    # catches: a long run's net scored against its own copy, the later checkpoints refused too, or
    # the table's nets looked for under another stage's runs.
    seated_run, seated_updates = evaluate_checkpoints.MIXED_TABLES["generalist-nets"][1]
    # An empty runs folder: a command that is allowed stops next at the table's first missing net.
    monkeypatch.setattr(evaluate_checkpoints, "slug_runs_dir", lambda slug: tmp_path / slug)
    command = ["evaluate_checkpoints.py", "--run", seated_run, "--slug", "generalist_explore",
               "--mixed-table", "generalist-nets", "--players", str(OTHER_PLAYERS)]
    later = str(seated_updates + 1250)

    for refused in ([], ["--checkpoints", f"{seated_updates},{later}"]):
        monkeypatch.setattr(sys, "argv", command + refused)
        with pytest.raises(SystemExit, match="itself"):
            evaluate_checkpoints.main()
    monkeypatch.setattr(sys, "argv", command + ["--checkpoints", later])
    with pytest.raises(SystemExit, match="needs .*/generalist_explore/.*from-300m"):
        evaluate_checkpoints.main()


# Linux refuses a file name longer than this many bytes.
MAX_FILE_NAME_BYTES = 255


def test_long_checkpoint_lists_get_short_distinct_names():
    """
    catches: a partial curve named by listing every checkpoint, which overflows the file-name
    limit at the M4 long run's 39 checkpoints, and a shortened name that lets two different
    checkpoint lists share one file.
    """
    run_name = "4p1d_dmc_teapot_a24_u93750_seed20_width1024-adam-lr3e-4"
    every_second = []
    for updates in range(0, 92501, 2500):
        every_second.append(updates)
    every_second.append(93750)
    # Same first, last and count as every_second; one middle checkpoint differs.
    one_shifted = list(every_second)
    one_shifted[5] += 1250
    names = []
    for checkpoints in (every_second, one_shifted):
        suffix = evaluate_checkpoints.checkpoint_name_suffix(checkpoints)
        name = f"{run_name}_eval_dev_n1000_seed22_mixed-nets{suffix}_deals.csv"
        assert len(name.encode()) <= MAX_FILE_NAME_BYTES
        names.append(name)
    assert names[0] != names[1]


# The --confirm path (M4 confirm, decision log 2026-12-03): a run with two checkpoints, of which
# only the last is final, scored on two sealed deals at test seed 0.
CONFIRM_TEST_SEED = 0
CONFIRM_GATE_DEALS = 2
CONFIRM_FINAL_UPDATES = 2


def run_confirm_main(monkeypatch, arguments):
    """
    Runs evaluate_checkpoints.main in this process with the given command-line arguments, as if
    from a clean commit and with CONFIRM_DEALS set to CONFIRM_GATE_DEALS.
    """
    monkeypatch.setattr(evaluate_checkpoints, "git_state", lambda: ("gate", False))
    monkeypatch.setattr(evaluate_checkpoints, "CONFIRM_DEALS", CONFIRM_GATE_DEALS)
    monkeypatch.setattr(sys, "argv", ["evaluate_checkpoints.py"] + arguments)
    evaluate_checkpoints.main()


def test_confirm_scores_only_the_final_checkpoint_on_sealed_deals(monkeypatch):
    # catches: --confirm still playing dev deals, or scoring a checkpoint other than the final one.
    # Seed 0 can only finish on the sealed set: select_deals refuses a seed below 10 for dev
    # deals. Checkpoint 0 sits beside the final one, so a missing final-only rule shows in the
    # per-deal file.
    run_name = "eval-gate-confirm"
    run_dir = train_dmc.slug_runs_dir(train_dmc.CONFIRM_SLUG) / run_name
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True)
    torch.save(seeded_net().state_dict(), run_dir / "checkpoint_000000.pt")
    torch.save(seeded_net().state_dict(), run_dir / f"checkpoint_{CONFIRM_FINAL_UPDATES:06d}.pt")
    run_config = {
        "players": NUM_PLAYERS,
        "samples_per_update": 1,
        "updates": CONFIRM_FINAL_UPDATES,
        "git_commit": "gate",
        "uncommitted_changes": False,
    }
    with open(run_dir / "config.json", "w") as file:
        json.dump(run_config, file)

    run_results = run_results_dir(
        evaluate_agents.RESULTS_ROOT / train_dmc.CONFIRM_SLUG, run_name
    )
    try:
        run_confirm_main(monkeypatch, [
            "--run", run_name, "--slug", train_dmc.CONFIRM_SLUG, "--confirm",
            "--deals", str(CONFIRM_GATE_DEALS), "--seed", str(CONFIRM_TEST_SEED),
            "--fields", FIELD_NAME, "--workers", "1",
        ])
        name = f"{run_name}_eval_sealed_n{CONFIRM_GATE_DEALS}_seed{CONFIRM_TEST_SEED}"
        scored_checkpoints = set()
        deal_rows = 0
        with open(run_results / (name + "_deals.csv")) as file:
            for row in csv.DictReader(file):
                scored_checkpoints.add(int(row["checkpoint"]))
                deal_rows += 1
        with open(run_results / (name + ".json")) as file:
            summary = json.load(file)
    finally:
        shutil.rmtree(run_results, ignore_errors=True)
        shutil.rmtree(run_dir)

    assert scored_checkpoints == {CONFIRM_FINAL_UPDATES}
    assert deal_rows == CONFIRM_GATE_DEALS
    assert summary["source"] == "sealed"
    assert summary["confirm"] is True


def test_confirm_refuses_a_command_off_the_pre_registration(monkeypatch):
    # catches: the guard letting a dev seed, a chosen checkpoint, or uncommitted code reach the
    # sealed deals. The run does not exist, so only the guard can raise these messages.
    common = ["--run", "eval-gate-confirm-refused", "--slug", train_dmc.CONFIRM_SLUG, "--confirm",
              "--deals", str(CONFIRM_GATE_DEALS)]
    with pytest.raises(SystemExit, match="test seed"):
        run_confirm_main(monkeypatch, common + ["--seed", str(DEV_SEED)])
    with pytest.raises(SystemExit, match="final checkpoint only"):
        run_confirm_main(monkeypatch, common + ["--seed", "0", "--checkpoints", "0"])

    # Uncommitted code: git_state reports changes this time.
    monkeypatch.setattr(sys, "argv", ["evaluate_checkpoints.py"] + common + ["--seed", "0"])
    monkeypatch.setattr(evaluate_checkpoints, "CONFIRM_DEALS", CONFIRM_GATE_DEALS)
    monkeypatch.setattr(evaluate_checkpoints, "git_state", lambda: ("gatecommit", True))
    with pytest.raises(SystemExit, match="committed code"):
        evaluate_checkpoints.main()
