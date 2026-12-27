"""Tests for scripts/match_aware/read_arms.py (stage plan `specialist_arms`, step 3a, piece 13)."""

import csv
import json
import sys
from pathlib import Path

import pytest

# The tested script lives in scripts/, which pytest does not put on the path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from match_aware import play_matches, read_arms
from match_aware.play_matches import ARM_CHECKPOINTS, MATCH_SEED, ROW_FIELDS, result_path
from match_aware.read_arms import (
    ARM_BLENDS,
    BOTH_TABLES,
    CONTROL_RUN,
    ELO,
    MEASURES,
    NOT_PROMISING,
    POINTS,
    PROMISING,
    WINS,
    pick_finalists,
    read_net,
    read_verdict,
)

NUM_MATCHES = 6
WIN_LOSS_WEIGHT = 1.0
# The control's results differ a lot from match to match and between the tables. An arm that beats it
# by the same amount in every match then has an interval of no width, but only if the right matches
# are compared. All numbers are eighths, so sums and averages are exact.
CONTROL_SCORES = {
    "nets": [0.0, 0.5, 0.125, 1.0, 0.25, 0.75],
    "styles": [1.0, 0.25, 0.75, 0.0, 0.875, 0.5],
}
NO_SWINGS = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
# Added at the nets table and taken off at the styles table. They cancel only if the two results that
# are averaged come from the same match.
SWINGS = [0.5, -0.5, 0.25, -0.25, 0.125, -0.125]


def save_result(
    run_name,
    blend,
    gaps,
    changed_settings=None,
    swap_rows=False,
    swings=NO_SWINGS,
    checkpoints=ARM_CHECKPOINTS,
    match_seed=MATCH_SEED,
):
    """
    Writes one net's .csv and .json at both tables, as play_matches.py does.
    gaps: {table: {measure: how far the net is above the control in every match}}.
    changed_settings: wrong entries for the .json. swap_rows: True puts match 1 before match 0.
    swings: per match, added to every measure at the nets table and taken off at the styles table.
    checkpoints, match_seed: the test the files belong to, the 32M arms' test by default.
    """
    for table, control_scores in CONTROL_SCORES.items():
        rows = []
        for match_index, control_score in enumerate(control_scores):
            row = {
                "match": match_index,
                "checkpoint": checkpoints[match_index % len(checkpoints)],
                "hands": 5.0,
            }
            if table == "nets":
                swing = swings[match_index]
            else:
                swing = -swings[match_index]
            for measure in MEASURES:
                row[measure] = control_score + gaps[table][measure] + swing
            rows.append(row)
        if swap_rows:
            rows[0], rows[1] = rows[1], rows[0]

        settings = {
            "run": run_name,
            "table": table,
            "matches": NUM_MATCHES,
            "match_seed": match_seed,
            "checkpoints": list(checkpoints),
            "points_only": False,
            "match_blend": blend,
            "win_loss_weight": WIN_LOSS_WEIGHT,
        }
        if changed_settings is not None:
            settings.update(changed_settings)

        path = result_path(run_name, checkpoints, table, match_seed, NUM_MATCHES, False)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as rows_file:
            writer = csv.DictWriter(rows_file, fieldnames=ROW_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        path.with_suffix(".json").write_text(json.dumps(settings))


def gaps_at(nets_wins, styles_wins, nets_elo, styles_elo):
    """The gaps save_result takes. Points are half a point up at both tables."""
    return {
        "nets": {WINS: nets_wins, ELO: nets_elo, POINTS: 0.5},
        "styles": {WINS: styles_wins, ELO: styles_elo, POINTS: 0.5},
    }


NO_GAPS = {
    "nets": {WINS: 0.0, ELO: 0.0, POINTS: 0.0},
    "styles": {WINS: 0.0, ELO: 0.0, POINTS: 0.0},
}


def test_five_arms_with_known_gaps(tmp_path, monkeypatch):
    # catches: a gap with the wrong sign, matches paired wrongly, one table counted twice, one match's
    # nets result averaged with another match's styles result, or a finalist that is not promising.
    monkeypatch.setattr(play_matches, "RESULTS_DIR", tmp_path)
    output_path = tmp_path / "reading.json"
    monkeypatch.setattr(read_arms, "OUTPUT_PATH", output_path)
    save_result(CONTROL_RUN, None, NO_GAPS)
    arm_gaps = {
        # Promising, with the most wins of the promising arms. Elo is down at one table only, which
        # the rule allows.
        "B": gaps_at(0.25, 0.125, -1.0, 3.0),
        # The most wins and Elo of all on average, but fewer wins against strong nets.
        "C": gaps_at(-0.125, 0.875, 5.0, 5.0),
        # Promising, with the most Elo of the promising arms.
        "D": gaps_at(0.125, 0.125, 2.0, 4.0),
        # More wins, less Elo.
        "E": gaps_at(0.25, 0.25, -1.0, -1.0),
        # Level with the control.
        "F": NO_GAPS,
    }
    run_names = []
    for arm, gaps in arm_gaps.items():
        if arm == "B":
            swings = SWINGS
        else:
            swings = NO_SWINGS
        save_result(f"run-{arm}", ARM_BLENDS[arm], gaps, swings=swings)
        run_names.append(f"run-{arm}")

    monkeypatch.setattr(
        sys, "argv", ["read_arms", "--matches", str(NUM_MATCHES), "--arms", *run_names]
    )
    read_arms.main()
    reading = json.loads(output_path.read_text())

    # On the average of the two tables, every match has the same gap, so the interval has no width.
    # Pairing the wrong matches, or treating the two tables as separate matches, would widen it.
    def interval_at(gap):
        return {"mean": gap, "low": gap, "high": gap}

    gaps_of_b = reading["gaps"]["B"]
    assert gaps_of_b["nets"][WINS]["mean"] == 0.25
    assert gaps_of_b["styles"][WINS]["mean"] == 0.125
    assert gaps_of_b[BOTH_TABLES][WINS] == interval_at(0.1875)
    assert gaps_of_b[BOTH_TABLES][ELO] == interval_at(1.0)
    assert gaps_of_b[BOTH_TABLES][POINTS] == interval_at(0.5)
    assert reading["verdicts"] == {
        "B": PROMISING,
        "C": NOT_PROMISING,
        "D": PROMISING,
        "E": NOT_PROMISING,
        "F": NOT_PROMISING,
    }
    assert reading["finalists"] == ["B", "D"]


CLEARLY_BETTER = {"mean": 0.02, "low": 0.01, "high": 0.03}
UNCLEAR_GAP = {"mean": 0.0, "low": -0.01, "high": 0.01}
CLEARLY_WORSE = {"mean": -0.02, "low": -0.03, "high": -0.01}


@pytest.mark.parametrize(
    ("wins", "elo", "nets_wins", "styles_wins", "expected"),
    [
        (CLEARLY_BETTER, UNCLEAR_GAP, UNCLEAR_GAP, UNCLEAR_GAP, PROMISING),
        (UNCLEAR_GAP, CLEARLY_BETTER, UNCLEAR_GAP, UNCLEAR_GAP, PROMISING),
        (UNCLEAR_GAP, UNCLEAR_GAP, UNCLEAR_GAP, UNCLEAR_GAP, NOT_PROMISING),
        (CLEARLY_BETTER, CLEARLY_WORSE, UNCLEAR_GAP, UNCLEAR_GAP, NOT_PROMISING),
        (CLEARLY_WORSE, CLEARLY_BETTER, UNCLEAR_GAP, UNCLEAR_GAP, NOT_PROMISING),
        (CLEARLY_BETTER, CLEARLY_BETTER, CLEARLY_WORSE, CLEARLY_BETTER, NOT_PROMISING),
        (CLEARLY_BETTER, CLEARLY_BETTER, CLEARLY_BETTER, CLEARLY_WORSE, NOT_PROMISING),
    ],
)
def test_verdict(wins, elo, nets_wins, styles_wins, expected):
    # catches: an arm passing with nothing clearly better, or with wins, Elo, or one table's wins
    # clearly worse; an arm needing both wins and Elo.
    gaps = {
        "nets": {WINS: nets_wins},
        "styles": {WINS: styles_wins},
        BOTH_TABLES: {WINS: wins, ELO: elo},
    }
    assert read_verdict(gaps) == expected


@pytest.mark.parametrize(
    ("wins_and_elo", "expected"),
    [
        ({}, []),
        ({"D": (0.02, 1.0)}, ["D"]),
        # B leads on wins and F on Elo.
        ({"B": (0.03, 0.5), "D": (0.02, 1.0), "F": (0.01, 2.0)}, ["B", "F"]),
        # E leads both, so the next on wins joins it, not the next on Elo.
        ({"B": (0.01, 1.5), "D": (0.02, 1.0), "E": (0.03, 2.0)}, ["E", "D"]),
    ],
)
def test_finalists(wins_and_elo, expected):
    # catches: the same arm picked twice, or the second place filled by Elo when it goes by wins.
    gaps_by_arm = {}
    for arm, (wins_gap, elo_gap) in wins_and_elo.items():
        gaps_by_arm[arm] = {BOTH_TABLES: {WINS: {"mean": wins_gap}, ELO: {"mean": elo_gap}}}
    assert pick_finalists(gaps_by_arm) == expected


@pytest.mark.parametrize(
    ("changed_settings", "swap_rows", "message"),
    [
        ({"match_seed": 52}, False, "match_seed"),
        ({"matches": 5}, False, "matches"),
        ({"checkpoints": [2500, 5000, 7500]}, False, "checkpoints"),
        ({"points_only": True}, False, "points_only"),
        ({"match_blend": ARM_BLENDS["C"]}, False, "match_blend"),
        ({"run": "another-run"}, False, "run"),
        ({}, True, "row 0"),
    ],
)
def test_wrong_files_are_refused(changed_settings, swap_rows, message, tmp_path, monkeypatch):
    # catches: nets compared on different cards or at different ages, a points-only test read as the
    # arm, or an arm read under another's letter.
    monkeypatch.setattr(play_matches, "RESULTS_DIR", tmp_path)
    save_result("run-B", ARM_BLENDS["B"], NO_GAPS)
    read_net("run-B", NUM_MATCHES, ARM_BLENDS["B"])

    save_result("run-B", ARM_BLENDS["B"], NO_GAPS, changed_settings, swap_rows)
    with pytest.raises(ValueError, match=message):
        read_net("run-B", NUM_MATCHES, ARM_BLENDS["B"])


def test_arms_with_different_win_weights_are_refused(tmp_path, monkeypatch):
    # catches: the arm B that lost the loss weight test read in place of the one that was kept.
    monkeypatch.setattr(play_matches, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(read_arms, "OUTPUT_PATH", tmp_path / "reading.json")
    save_result(CONTROL_RUN, None, NO_GAPS)
    run_names = []
    for arm, blend in ARM_BLENDS.items():
        run_names.append(f"run-{arm}")
        save_result(f"run-{arm}", blend, NO_GAPS)
    save_result("run-B", ARM_BLENDS["B"], NO_GAPS, {"win_loss_weight": 0.7})

    monkeypatch.setattr(
        sys, "argv", ["read_arms", "--matches", str(NUM_MATCHES), "--arms", *run_names]
    )
    with pytest.raises(ValueError, match="different win loss weights"):
        read_arms.main()
