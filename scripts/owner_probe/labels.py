"""
Owner labels for the owner probe (stage plan `specialist_levers`, stage 2b).

Every unseen card gets its true owner, read from the real deal; the labels only grade the probe
and never enter the net. The code lives in stacker.oracle, which the oracle-input arms (stage 2c)
also use; this module keeps the probe's import path.
"""

from stacker.oracle import NOT_UNSEEN, owner_labels

# Names the probe scripts import from here.
__all__ = ["NOT_UNSEEN", "owner_labels"]
