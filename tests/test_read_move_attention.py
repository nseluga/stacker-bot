"""Checks the move-attention arm's reading against score files written by hand."""

import csv
import json
import sys
from pathlib import Path

import pytest

from stacker.cards import CONFIGS

# scripts/ is not a package, so the folder goes on the import path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import read_move_attention as reading  # noqa: E402
import score_arms_mixed_tables as scoring  # noqa: E402

FEW_DEALS = 20
ARM_LEAD = 0.1


@pytest.mark.parametrize("winning_table", [scoring.BLEND_TABLE, scoring.NETS_TABLE])
def test_only_a_win_on_blend_counts(monkeypatch, tmp_path, winning_table):
    # catches: the rule read from another table, a gap with its sign flipped, one save's gap read
    # from another save, and a reader that looks for other files than the job writes.
    monkeypatch.setattr(scoring, "RESULTS_ROOT", tmp_path)
    monkeypatch.setattr(reading, "RESULTS_ROOT", tmp_path)
    monkeypatch.setattr(scoring, "NUM_DEALS", FEW_DEALS)
    arm = scoring.MOVE_ATTENTION_ARM
    for table in (scoring.BLEND_TABLE, scoring.TRANSFORMERS_TABLE, scoring.NETS_TABLE):
        for run in (arm, scoring.BASE_ARM, scoring.MLP_RUN):
            for num_players in CONFIGS:
                path = scoring.scores_path(run, table, num_players)
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "w", newline="") as file:
                    rows = csv.writer(file)
                    rows.writerow(["checkpoint", "field", "deal_index", "difference"])
                    for save, checkpoint in enumerate(scoring.checkpoints_of(run)):
                        for deal in range(FEW_DEALS):
                            score = (deal % 5) / 10
                            # The lead grows from save to save, and its average is ARM_LEAD.
                            if run == arm and table == winning_table:
                                score += ARM_LEAD * save / 2
                            rows.writerow([checkpoint, f"mixed-{table}", deal, score])
    (tmp_path / reading.SLUG).mkdir(exist_ok=True)
    reading.main()
    record = json.loads((tmp_path / reading.SLUG / reading.OUTPUT_NAME).read_text())
    gap = record["tables"][winning_table]["minus_base"]
    assert gap["mean"] == pytest.approx(ARM_LEAD)
    assert gap["gap_at_each_save"] == pytest.approx([0, 0.05, 0.1, 0.15, 0.2])
    assert record["takes_bases_place"] is (winning_table == scoring.BLEND_TABLE)
