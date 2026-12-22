"""Tests for scripts/mistake_replay/read_mistake_replay.py (stage plan `mistake_replay`, pieces 5, 6, 8, 9)."""

import json
import pathlib
import random
import sys

import numpy as np
import pytest

# The research scripts are not a package install, so put scripts/ on the path.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))

from mistake_replay.read_mistake_replay import (
    GAIN,
    GO_ON,
    HELD_OUT_NETS,
    HELD_OUT_NOISY,
    HOME_SELF,
    HOME_STYLES,
    HOME_TABLES,
    NO_GAIN,
    NO_GAIN_WHERE_READABLE,
    STEP_ONE,
    STEP_TWO,
    STYLE_SPECIFIC,
    UNCLEAR,
    is_readable,
    load_runs,
    main,
    points_per_hand,
    position_summary,
    read_result,
    read_step,
    split_half_gain,
)

CHAINS = 16
DEALS_PER_CHAIN = 8
TOP_INDEX = 0
NOISE_SEED = 3


def chain_labels(deals_per_chain):
    """The chain of each re-deal, in draw order. deals_per_chain: list, how many deals each chain gave."""
    labels = []
    for chain in range(len(deals_per_chain)):
        labels.extend([chain] * deals_per_chain[chain])
    return np.array(labels, dtype=np.int64)


def noisy_scores(num_deals):
    """float [num_deals, 3]: scores with nothing to find, every move drawn from the same points."""
    return np.random.default_rng(NOISE_SEED).choice([-1.0, 0.0, 1.0], size=(num_deals, 3))


# catches: a check that fails healthy chains (all others below would then pass for the wrong reason).
def test_chains_that_agree_are_readable():
    # Long chains: with few deals each, luck alone can push R-hat over the limit.
    chains = chain_labels([200] * CHAINS)
    assert is_readable(chains, noisy_scores(len(chains)), TOP_INDEX, CHAINS)


# catches: chains stuck in different places, or checking only one of the moves: here only the last move's
# gain depends on the chain. Also a check on the raw scores, which the second case would fail: there the
# deals differ in luck by chain, but every move gains the same.
def test_only_disagreement_about_a_gain_makes_a_position_unreadable():
    chains = chain_labels([200] * CHAINS)
    stuck_values = noisy_scores(len(chains))
    stuck_values[:, 2] += 2.0 * (chains % 2)
    assert not is_readable(chains, stuck_values, TOP_INDEX, CHAINS)

    shared_luck = noisy_scores(len(chains))
    shared_luck += 2.0 * (chains % 2)[:, None]
    assert is_readable(chains, shared_luck, TOP_INDEX, CHAINS)


# catches: comparing whole chains only. Every chain drifts the same way, so the chains' averages agree
# and only the first half against the second half shows it.
def test_chains_that_still_drift_are_unreadable():
    chains = chain_labels([200] * CHAINS)
    values = noisy_scores(len(chains))
    position_in_chain = np.arange(len(chains)) % 200
    values[:, 1] += 2.0 * (position_in_chain >= 100)
    assert not is_readable(chains, values, TOP_INDEX, CHAINS)


# catches: too few matching deals passing as good, and chains with no matching deal left out of the count.
# The gains are all equal, so only the counts can fail these positions.
def test_too_few_matching_deals_are_unreadable():
    enough = [4] * 12 + [3] * 4
    one_chain_short = [4] * 11 + [3] * 5
    assert is_readable(chain_labels(enough), np.zeros((60, 3)), TOP_INDEX, CHAINS)
    assert not is_readable(chain_labels(one_chain_short), np.zeros((59, 3)), TOP_INDEX, CHAINS)
    # 11 full chains out of 11 seen, but 16 were run.
    assert not is_readable(chain_labels([8] * 11), np.zeros((88, 3)), TOP_INDEX, CHAINS)


# catches: a late position with one possible outcome failed for having no spread (a division by zero), and
# chains that never move but sit in different places passed for the same reason.
def test_chains_without_any_spread():
    chains = chain_labels([DEALS_PER_CHAIN] * CHAINS)
    same_everywhere = np.zeros((len(chains), 3))
    same_everywhere[:, 1] = 1.0
    assert is_readable(chains, same_everywhere, TOP_INDEX, CHAINS)

    stuck_apart = np.zeros((len(chains), 3))
    stuck_apart[:, 1] = chains % 2
    assert not is_readable(chains, stuck_apart, TOP_INDEX, CHAINS)


# catches: luck counted as gain, by picking and scoring on the same re-deals or by splitting inside a
# chain. Every deal of a chain has the same luck here, and no move is better than another.
def test_pure_luck_averages_zero():
    positions = 4000
    chains = chain_labels([DEALS_PER_CHAIN] * CHAINS)
    generator = np.random.default_rng(NOISE_SEED)
    gains = []
    for _ in range(positions):
        chain_luck = generator.normal(size=(CHAINS, 3))
        values = chain_luck[chains]
        gains.append(split_half_gain(chains, values, values, TOP_INDEX))
    standard_error = np.std(gains) / np.sqrt(positions)
    print(f"mean gain on pure luck {np.mean(gains):+.4f}, standard error {standard_error:.4f}")
    assert abs(np.mean(gains)) < 4 * standard_error


# catches: only one direction of the swap used, the held-out scores used to pick the move, or a gain with
# the wrong sign. Worked by hand: the first half (chains 0 and 2) likes move 1, the second likes move 2.
def test_gain_matches_a_hand_worked_position():
    chains = np.array([0, 1, 2, 3])
    home_values = np.array([[0.0, 1.0, 0.0], [0.0, 0.5, 2.0], [0.0, 1.0, 0.0], [0.0, 0.5, 2.0]])
    # Move 1 scored by chains 1 and 3 gains 0.5; move 2 scored by chains 0 and 2 gains 0.
    assert split_half_gain(chains, home_values, home_values, TOP_INDEX) == 0.25

    # The held-out table likes move 2 everywhere, but must score the moves the home table picked:
    # move 1 by chains 1 and 3 (-1), move 2 by chains 0 and 2 (+3).
    held_out_values = np.array([[0.0, -1.0, 3.0]] * 4)
    assert split_half_gain(chains, home_values, held_out_values, TOP_INDEX) == 1.0


# catches: a tie going to the first listed move instead of the net's own move.
def test_a_tie_keeps_the_nets_move():
    chains = np.array([0, 1])
    pick_values = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
    measure_values = np.array([[-1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]])
    assert split_half_gain(chains, pick_values, measure_values, top_index=1) == 0.0


def small_position(home_table, deal, weight, readable, gain):
    """The fields points_per_hand reads."""
    return {"home_table": home_table, "deal": deal, "weight": weight, "readable": readable, "gain": gain}


# catches: wrong weights, deals with no positions left out, an unreadable position counted, or the home
# tables added up instead of averaged. Worked by hand over 4 deals.
def test_points_per_hand_matches_a_hand_worked_table():
    positions = [
        small_position(HOME_SELF, 0, 1.0, True, 0.4),
        small_position(HOME_SELF, 0, 10.0, True, 0.1),  # deal 0, home-self: 0.4 + 1.0 = 1.4
        small_position(HOME_STYLES, 0, 1.0, True, -0.2),  # deal 0 over both tables: (1.4 - 0.2) / 2 = 0.6
        small_position(HOME_STYLES, 2, 10.0, True, 0.2),  # deal 2: 2.0 / 2 = 1.0
        small_position(HOME_SELF, 3, 1.0, False, 5.0),  # unreadable: adds 0
    ]
    both = points_per_hand(positions, "gain", HOME_TABLES, 4, random.Random(0))
    assert both["mean"] == pytest.approx((0.6 + 0.0 + 1.0 + 0.0) / 4)
    assert both["low"] < both["mean"] < both["high"]
    one_table = points_per_hand(positions, "gain", (HOME_SELF,), 4, random.Random(0))
    assert one_table["mean"] == pytest.approx(1.4 / 4)


def interval(low, high):
    """The fields read_result reads."""
    return {"low": low, "high": high}


# catches: outcomes swapped or overlapping, a losing table missed when it is not the first, and each
# boundary (0, 0.015 and 80%) falling on the wrong side of the rule in the stage plan.
@pytest.mark.parametrize("main_result, last_table, readable_share, reading", [
    (interval(0.001, 0.015), interval(-0.01, 0.0), 0.5, GAIN),
    (interval(0.001, 0.015), interval(-0.02, -0.001), 0.9, STYLE_SPECIFIC),
    (interval(-0.01, 0.0149), interval(-0.01, 0.01), 0.80, NO_GAIN),
    (interval(-0.01, 0.0149), interval(-0.01, 0.01), 0.79, NO_GAIN_WHERE_READABLE),
    # A gain too small to matter is no gain, even when it is surely above zero.
    (interval(0.001, 0.0149), interval(-0.01, 0.01), 0.9, NO_GAIN),
    (interval(0.0, 0.015), interval(-0.02, -0.001), 0.9, UNCLEAR),
])
def test_reading_rule(main_result, last_table, readable_share, reading):
    fine_table = interval(-0.01, 0.03)
    assert read_result(main_result, [fine_table, fine_table, fine_table, last_table], readable_share) == reading


# catches: chains past the limit still read, tables mixed up, or a position with no matching deal
# crashing the whole reading. The first chains and the later ones say opposite things.
def test_position_summary_reads_the_chains_and_tables_asked_for():
    chains = chain_labels([4] * 4).tolist()
    home_values = [[0.0, 1.0]] * 8 + [[0.0, -1.0]] * 8
    record = {
        "home_table": HOME_STYLES, "deal": 3, "seat": 3, "turn_index": 9, "unseen_cards": 15,
        "flagged": True, "weight": 1.0, "moves": ["PASS", "3♦"], "top_index": 0, "real_values": [2, 1],
        "chains": chains,
        "values": {HOME_STYLES: home_values, HELD_OUT_NETS: [[0.0, 0.5]] * 16, HELD_OUT_NOISY: [[0.0, -0.5]] * 16},
    }
    summary = position_summary(record, num_chains=2)
    assert summary["matching_deals"] == 8
    assert (summary["gain"], summary[HELD_OUT_NETS], summary[HELD_OUT_NOISY]) == (1.0, 0.5, -0.5)
    assert summary["real_minus_redealt"] == 2.0

    # All four chains: they disagree, so nothing is read.
    assert not position_summary(record, num_chains=4)["readable"]

    record["chains"] = []
    record["values"] = {HOME_STYLES: [], HELD_OUT_NETS: [], HELD_OUT_NOISY: []}
    assert not position_summary(record, num_chains=4)["readable"]


# catches: step 1 ruling a gain out, step 2 judged on the looser 95% CI, or the stricter low end also
# moving the 0.015 bar.
@pytest.mark.parametrize("step, main_result, strict_low, last_table, reading", [
    (STEP_ONE, interval(0.004, 0.03), 0.001, interval(-0.01, 0.01), GAIN),
    (STEP_ONE, interval(0.004, 0.03), 0.0, interval(-0.01, 0.01), GO_ON),
    (STEP_ONE, interval(-0.01, 0.0149), -0.02, interval(-0.01, 0.01), GO_ON),
    (STEP_ONE, interval(0.004, 0.03), 0.001, interval(-0.02, -0.001), GO_ON),
    (STEP_TWO, interval(0.004, 0.03), 0.0, interval(-0.01, 0.01), UNCLEAR),
    (STEP_TWO, interval(-0.01, 0.0149), -0.02, interval(-0.01, 0.01), NO_GAIN),
])
def test_two_step_rule(step, main_result, strict_low, last_table, reading):
    fine_table = interval(-0.01, 0.03)
    assert read_step(step, main_result, strict_low, [fine_table, last_table], 0.9) == reading


def write_run(raw_dir, name, first_deal, deals, seed=44):
    """
    Saves a made-up run: at every deal, one flagged choice (weight 1) and one unflagged (weight 10). At
    both, the 2nd move gains 1 over the net's on every re-deal.
    """
    chains = chain_labels([4] * 4).tolist()
    values = [[0.0, 1.0, 0.0]] * 16
    with open(raw_dir / (name + ".jsonl"), "w") as raw_file:
        for deal in range(first_deal, deals):
            for flagged, weight in ((True, 1.0), (False, 10.0)):
                raw_file.write(json.dumps({
                    "home_table": HOME_SELF, "deal": deal, "seat": 0, "turn_index": 5, "unseen_cards": 39,
                    "flagged": flagged, "weight": weight, "moves": ["PASS", "3♦", "4♦"], "top_index": 0,
                    "real_values": [0.0, 0.0, 0.0], "chains": chains,
                    "values": {HOME_SELF: values, HELD_OUT_NETS: values, HELD_OUT_NOISY: values},
                }) + "\n")
    (raw_dir / (name + ".json")).write_text(json.dumps(
        {"deals": deals, "first_deal": first_deal, "seed": seed, "chains": 4}))


# catches: unflagged choices counted at step 1, or the deals of a joined run counted wrongly.
def test_step_one_reads_only_flagged_choices(tmp_path):
    write_run(tmp_path, "start", 0, 4)
    write_run(tmp_path, "rest", 4, 10)
    output_path = main(["--run", "start", "rest", "--step", "1", "--raw-dir", str(tmp_path), "--output-dir", str(tmp_path)])
    summary = json.loads(output_path.read_text())
    # One flagged gain of 1 per deal, at one of the two home tables. With the unflagged one it would be 5.5.
    assert summary["recoverable_points_per_hand"]["mean"] == pytest.approx(0.5)
    assert summary["deals"] == 10
    assert summary["reading"] == GAIN
    # The unflagged choices still count towards the checks.
    assert summary["positions"] == 20


# catches: two runs read as one although a deal is missing, repeated, or played under other settings.
def test_runs_that_do_not_fit_together_are_refused(tmp_path):
    write_run(tmp_path, "start", 0, 4)
    write_run(tmp_path, "gap", 5, 8)
    write_run(tmp_path, "overlap", 3, 8)
    write_run(tmp_path, "other_seed", 4, 8, seed=45)
    for wrong_run in ("gap", "overlap", "other_seed"):
        with pytest.raises(ValueError):
            load_runs(["start", wrong_run], tmp_path)
