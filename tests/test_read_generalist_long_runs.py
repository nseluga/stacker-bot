"""Tests of the long runs' reading (scripts/read_generalist_long_runs.py), on hand-made score files."""

import csv
import sys
from pathlib import Path

import pytest

# The tested script lives in scripts/, which pytest does not put on the path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import read_generalist_long_runs as reading

NUM_DEALS = 40
CONFIGS = ("3p1d", "4p1d")
# Half the deals sit this far above a gap's mean and half below, so its interval has a known center.
SPREAD = 0.1
SCRATCH_SCORE = 0.5
SPECIALIST_SCORE = 0.3
# Rows the reading must not use at 600M. Any one of them, averaged in, would move a gap far off.
WRONG_SCORE = 50.0
# The 300M start minus scratch at 600M. Each opponent has its own gap, so reading another
# opponent's rows or file shows. One clear win each way, and one interval that contains 0.
START_GAPS = {
    "random": 0.9,
    "greedy": 0.7,
    "heuristic": 0.2,
    "mixed-styles": -0.2,
    "mixed-generalist-nets": 0.01,
}


def spread_scores(mean):
    """One score per deal, half above the mean and half below."""
    scores = []
    for deal_index in range(NUM_DEALS):
        if deal_index % 2 == 0:
            scores.append(mean + SPREAD)
        else:
            scores.append(mean - SPREAD)
    return scores


def write_deals(path, scores_by_field_and_checkpoint):
    """Writes a _deals.csv. scores_by_field_and_checkpoint: {(field, checkpoint): score per deal}."""
    with open(path, "w", newline="") as file:
        rows = csv.writer(file)
        rows.writerow(["checkpoint", "field", "deal_index", "difference"])
        for (field, checkpoint), scores in scores_by_field_and_checkpoint.items():
            for deal_index, score in enumerate(scores):
                rows.writerow([checkpoint, field, deal_index, score])


def write_net_files(net_name, config, scores_at_end, scores_before_end):
    """
    Writes every score file of one net on one config, each under the name the reading looks for.
    scores_at_end, scores_before_end: {field: score per deal} at 600M and at 450M. Every earlier row
    holds WRONG_SCORE. The specialist has one checkpoint, so it takes scores_at_end only.
    """
    rows_by_path = {}
    for field in reading.ALL_FIELDS:
        rows = rows_by_path.setdefault(reading.deals_csv(net_name, config, field), {})
        if net_name == reading.SPECIALIST:
            rows[(field, reading.NET_CHECKPOINT)] = scores_at_end[field]
            continue
        scores_by_point = {
            "150M": [WRONG_SCORE] * NUM_DEALS,
            "300M": [WRONG_SCORE] * NUM_DEALS,
            "450M": scores_before_end[field],
            "600M": scores_at_end[field],
        }
        for point, scores in scores_by_point.items():
            # As in the real files: the nets table has no rows at 150M.
            if field == reading.NETS_FIELD and point == "150M":
                continue
            for checkpoint in reading.CURVE_POINTS[point]:
                rows[(field, checkpoint)] = scores
    for path, rows in rows_by_path.items():
        write_deals(path, rows)


@pytest.fixture
def score_files(tmp_path, monkeypatch):
    """
    Hand-made files for all three nets. Against every opponent, scratch gains 0.2 after 450M on 3p1d
    and loses 0.2 on 4p1d, except at the nets table, where it gains 0.4 on both. The 300M start
    gains 0.01, well inside its interval.
    """
    monkeypatch.setattr(reading, "NUM_DEALS", NUM_DEALS)
    for net_name in reading.RUNS:
        monkeypatch.setitem(reading.RESULTS_DIRS, net_name, tmp_path)

    for config in CONFIGS:
        scratch_gain = 0.2
        if config == "4p1d":
            scratch_gain = -0.2
        flat = dict.fromkeys(reading.ALL_FIELDS, [SCRATCH_SCORE] * NUM_DEALS)
        before_end = dict.fromkeys(
            reading.ALL_FIELDS, spread_scores(SCRATCH_SCORE - scratch_gain)
        )
        before_end[reading.NETS_FIELD] = spread_scores(SCRATCH_SCORE - 0.4)
        write_net_files(reading.SCRATCH, config, flat, before_end)

        from_300m = {}
        from_300m_before_end = {}
        for field, gap in START_GAPS.items():
            from_300m[field] = spread_scores(SCRATCH_SCORE + gap)
            from_300m_before_end[field] = [SCRATCH_SCORE + gap - 0.01] * NUM_DEALS
        write_net_files(reading.FROM_300M, config, from_300m, from_300m_before_end)
    specialist = dict.fromkeys(reading.ALL_FIELDS, [SPECIALIST_SCORE] * NUM_DEALS)
    write_net_files(reading.SPECIALIST, "4p1d", specialist, None)


def test_start_and_specialist_gaps_have_the_right_sign_and_source(score_files):
    """
    Catches: a gap's sign flipped, so the other net is named better; an opponent's rows read from
    another opponent's file; a checkpoint before 600M averaged in; a winner named from the mean when
    the interval contains 0.
    """
    starts = reading.read_starts(CONFIGS)
    for field, gap in START_GAPS.items():
        assert starts[field]["average"]["mean"] == pytest.approx(gap)
        assert starts[field]["configs"]["3p1d"]["mean"] == pytest.approx(gap)
    assert starts["heuristic"]["average"]["better"] == reading.FROM_300M
    assert starts["mixed-styles"]["average"]["better"] == reading.SCRATCH
    assert starts["mixed-generalist-nets"]["average"]["better"] == "no clear difference"

    specialist_gaps = reading.read_specialist()["gaps"]
    for field, gap in START_GAPS.items():
        expected = SCRATCH_SCORE + gap - SPECIALIST_SCORE
        assert specialist_gaps[reading.FROM_300M][field]["mean"] == pytest.approx(expected)
    assert specialist_gaps[reading.SCRATCH]["greedy"]["better"] == reading.SCRATCH


def test_equal_training_takes_the_earlier_nets_of_the_300m_start(score_files):
    """
    Catches: both nets read at 600M, which ignores the 300M samples one had before its run; the
    points of the two nets swapped; the sign flipped.
    """
    equal = reading.read_equal_training(CONFIGS)
    for field in reading.ALL_FIELDS:
        # Every row at 300M holds WRONG_SCORE, and scratch holds its own score at 600M.
        assert equal[field]["mean"] == pytest.approx(WRONG_SCORE - SCRATCH_SCORE)


def test_progress_is_the_gain_after_450m(score_files):
    """
    Catches: the gain measured from 150M or 300M, its sign flipped, one opponent's gain reported for
    another, or a config that got worse reported as no clear gain.
    """
    progress = reading.read_progress(CONFIGS)
    scratch = progress[reading.SCRATCH]["greedy"]
    assert scratch["configs"]["3p1d"]["mean"] == pytest.approx(0.2)
    assert scratch["configs"]["3p1d"]["progress"] == reading.CLIMBING
    assert scratch["configs"]["4p1d"]["progress"] == reading.WORSE
    assert scratch["average"]["mean"] == pytest.approx(0.0)
    nets_gain = progress[reading.SCRATCH][reading.NETS_FIELD]["average"]
    assert nets_gain["mean"] == pytest.approx(0.4)
    flat_gain = progress[reading.FROM_300M]["heuristic"]["configs"]["3p1d"]
    assert flat_gain["progress"] == reading.NO_CLEAR_GAIN


def test_file_names_match_the_scorers():
    """
    Catches: the reading looking for names the scorer never writes, which would only show after hours
    of scoring. The names here are written out by hand from evaluate_checkpoints.py's naming.
    """
    run = "mixed_dmc_teapot_a24_u187500_seed38_fast_long-from-scratch"
    start = f"{run}_eval_dev_n1000_seed59_on-8p2d"
    pilot = "mixed_dmc_teapot_a24_u18750_seed37_from-300m"
    names = {}
    for field in reading.ALL_FIELDS:
        names[field] = reading.deals_csv(reading.SCRATCH, "8p2d", field).name
    # Past 8 checkpoints the scorer writes the first, the last, how many, and a hash of the list.
    assert names["random"] == names["greedy"] == names["heuristic"]
    assert names["heuristic"].startswith(f"{start}_ckpt43750-187500_n12_")
    styles_start = f"{start}_mixed-styles_vs_{pilot}_ckpt18750"
    assert names["mixed-styles"].startswith(f"{styles_start}_ckpt43750-187500_n12_")
    assert names["mixed-generalist-nets"].startswith(
        f"{start}_mixed-generalist-nets_ckpt91250-187500_n9_"
    )
