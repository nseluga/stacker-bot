"""The one-time results move sends each kind of file where the readers look for it."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import plot_arms  # noqa: E402
import reorg_results  # noqa: E402
from evaluate_agents import CHECKS_SUBDIR  # noqa: E402

RUN = "4p1d_dmc_teapot_a24_u37500_seed20_adam-lr3e-4"


def test_each_kind_of_file_lands_where_its_reader_looks(tmp_path):
    # catches: a run file or a check sent to the wrong folder, a top-level output moved, or the
    # mover and plot_arms disagreeing on a run's folder.
    curve_name = plot_arms.curve_path(Path("."), RUN).name
    names = [curve_name, f"{RUN}_same_curve_vs_other.json", "mutation_check_dmc.json",
             "arms_adam_verdicts.csv"]
    for name in names:
        (tmp_path / name).write_text("x")

    reorg_results.move_all(tmp_path, dry_run=False)

    assert plot_arms.curve_path(tmp_path, RUN).exists()
    assert (tmp_path / "runs" / RUN / f"{RUN}_same_curve_vs_other.json").exists()
    assert (tmp_path / CHECKS_SUBDIR / "mutation_check_dmc.json").exists()
    assert (tmp_path / "arms_adam_verdicts.csv").exists()
