"""
The BR scoring script's verdict (scripts/br_known_answer.py, gap_passes): the known-answer check
passes on a gain, the label-shuffle control (--expect-no-gain) passes only without one.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from br_known_answer import gap_passes

# The real BR's gap CI at 313 updates (results/specialist/checks/br_known_answer.json), and its
# CI low: the bound the shuffled BR must stay under.
REAL_GAIN_CI = [0.1125, 0.1495]
NO_GAIN_BOUND = 0.1125
# A shuffled BR that learned nothing: its gap CI straddles 0.
NO_GAIN_CI = [-0.02, 0.015]


def test_no_gain_control_fails_a_real_gain():
    """Catches: --expect-no-gain scoring a real gain as a pass (the direction not flipped)."""
    assert gap_passes(REAL_GAIN_CI, None)
    assert not gap_passes(REAL_GAIN_CI, NO_GAIN_BOUND)
    assert gap_passes(NO_GAIN_CI, NO_GAIN_BOUND)
