"""
Tests of scripts/read_speed_test.py, the reader of the transformer's speed test, on hand-made logs
whose speeds are known.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from read_speed_test import read_speed_test  # noqa: E402

SAMPLES_PER_UPDATE = 3200
# Each made-up log lasts longer than the 10 minutes the rule asks for.
UPDATES = 900
MLP_SECONDS = 1.0
SHARED_CONFIG = {
    "machine": "box",
    "gpu_name": "gpu",
    "device": "cuda",
    "players": "mixed",
    "samples_per_update": SAMPLES_PER_UPDATE,
    "learner_threads": 4,
    "fast_actor": True,
    "actor_hands": 16,
    "actors": 24,
    "actor_devices": ["cuda:0"],
    "epsilon": 0.01,
    "git_commit": "abc",
}
MLP_CONFIG = {**SHARED_CONFIG, "width": 1024}
TRANSFORMER_CONFIG = {**SHARED_CONFIG, "net": "transformer", "width": 128}


def made_up_log(seconds_of_updates):
    """A run's log lines, one per update, from how long each update took. A quarter is waiting."""
    log_lines = []
    for update_index, seconds in enumerate(seconds_of_updates):
        samples_so_far = (update_index + 1) * SAMPLES_PER_UPDATE
        log_lines.append(
            {
                "samples_per_second": SAMPLES_PER_UPDATE / seconds,
                "wait_seconds": seconds / 4,
                "samples_by_config": {"3p1d": samples_so_far / 4, "8p2d": samples_so_far * 3 / 4},
            }
        )
    return log_lines


def read_with_transformer_seconds(seconds_of_updates):
    """The reading of an even MLP run of 1 second per update beside a transformer run."""
    return read_speed_test(
        MLP_CONFIG,
        made_up_log([MLP_SECONDS] * UPDATES),
        TRANSFORMER_CONFIG,
        made_up_log(seconds_of_updates),
    )


def test_the_pass_line_is_a_third_of_the_mlp():
    # catches: a wrong pass line, or the ratio upside down.
    just_above = read_with_transformer_seconds([2.99] * UPDATES)
    just_below = read_with_transformer_seconds([3.01] * UPDATES)
    assert just_above["verdict"] == "passes"
    assert just_below["verdict"] == "fails"
    assert just_above["ratio"] == pytest.approx(1 / 2.99)
    assert just_above["transformer"]["waiting_share"] == pytest.approx(0.25)
    assert just_above["transformer"]["config_shares"] == pytest.approx({"3p1d": 0.25, "8p2d": 0.75})


def test_speed_is_samples_over_time():
    # catches: averaging the updates' own speeds, which gives 2 of every 3 seconds too little weight.
    # Updates of 1 and 5 seconds take 3 on average. Their speeds average to 0.6 of the MLP's.
    reading = read_with_transformer_seconds([1.0, 5.0] * (UPDATES // 2))
    assert reading["ratio"] == pytest.approx(1 / 3)


def test_the_first_third_is_left_out():
    # catches: start-up counted, or too much of the log left out.
    startup = [30.0] * (UPDATES // 3)
    next_third = [2.0] * (UPDATES // 3)
    last_third = [4.0] * (UPDATES // 3)
    reading = read_with_transformer_seconds(startup + next_third + last_third)
    assert reading["ratio"] == pytest.approx(1 / 3)


def test_a_short_run_gets_no_verdict():
    # catches: a probe of a few minutes read as the speed test.
    log = made_up_log([MLP_SECONDS] * 500)
    reading = read_speed_test(MLP_CONFIG, log, TRANSFORMER_CONFIG, log)
    assert reading["verdict"] == "too short"


@pytest.mark.parametrize(
    "mlp_change, transformer_change, message",
    [
        ({"gpu_name": "other"}, {}, "gpu_name"),
        ({"players": 4}, {}, "players"),
        ({}, {"actor_devices": ["cuda:1"]}, "actor_devices"),
        ({}, {"git_commit": "def"}, "git_commit"),
        ({"width": 512}, {}, "width 1024"),
        ({"net": "transformer"}, {"net": "mlp"}, "must be an MLP"),
        ({}, {"net": "mlp"}, "must be a transformer"),
    ],
)
def test_runs_that_do_not_compare_are_refused(mlp_change, transformer_change, message):
    # catches: a speed from another box, config mix or net, or the two runs swapped.
    log = made_up_log([MLP_SECONDS] * UPDATES)
    with pytest.raises(ValueError, match=message):
        read_speed_test(
            {**MLP_CONFIG, **mlp_change}, log, {**TRANSFORMER_CONFIG, **transformer_change}, log
        )
