"""
Loads the C version of heuristic.beat_chance's sampling loop (beat_chance.c), if it has been
compiled. It gives the same estimates and leaves the random generator in the same state, only much
faster, so results do not depend on whether it is there.

Compile it once per machine, from the repo root:
    PYTHONPATH=src .venv/bin/python -m stacker.fast_beat_chance
That writes build/beat_chance_<system>_<processor>.so, which git ignores. Delete the file to go back
to the Python loop.
"""

import ctypes
import os
import platform
import subprocess
from pathlib import Path

SOURCE_PATH = Path(__file__).resolve().parent / "beat_chance.c"
BUILD_DIR = SOURCE_PATH.parents[2] / "build"
LIBRARY_PATH = BUILD_DIR / f"beat_chance_{platform.system()}_{platform.machine()}.so"

# random.Random.getstate() holds 624 words and the position of the next one.
STATE_SIZE = 625


def compile_library():
    """Compiles beat_chance.c to LIBRARY_PATH with the machine's C compiler."""
    BUILD_DIR.mkdir(exist_ok=True)
    # Written under another name first, so a program starting now never loads half a file.
    unfinished_path = LIBRARY_PATH.with_suffix(f".{os.getpid()}.tmp")
    subprocess.run(
        ["cc", "-O3", "-shared", "-fPIC", "-o", str(unfinished_path), str(SOURCE_PATH)], check=True
    )
    os.replace(unfinished_path, LIBRARY_PATH)


def load_library():
    """Returns the compiled library, or None when it is not there or is older than its source."""
    if not LIBRARY_PATH.exists():
        return None
    if LIBRARY_PATH.stat().st_mtime < SOURCE_PATH.stat().st_mtime:
        return None
    return ctypes.CDLL(str(LIBRARY_PATH))


LIBRARY = load_library()


def count_deals_with_beater(pattern, unseen, opponent_sizes, rng, samples):
    """
    How many of `samples` random deals of the unseen cards give some opponent a hand that beats
    pattern: the loop of heuristic.beat_chance. Needs LIBRARY.
    pattern: a patterns.Pattern, not a bomb. unseen: list of Cards. opponent_sizes: list of ints.
    rng: a random.Random; left as the Python loop would leave it.
    """
    # C knows a card only by its number in `unseen`, its rank, and whether it tops the play.
    ranks = []
    above_top = []
    for card in unseen:
        ranks.append(card.rank)
        above_top.append(int(card > pattern.top_card))
    card_array = ctypes.c_int * len(unseen)
    opponent_array = ctypes.c_int * len(opponent_sizes)

    version, words, next_gaussian = rng.getstate()
    state = (ctypes.c_uint32 * STATE_SIZE)(*words)
    deals = LIBRARY.deals_with_beater(
        state, card_array(*range(len(unseen))), len(unseen), card_array(*ranks),
        card_array(*above_top), opponent_array(*opponent_sizes), len(opponent_sizes),
        pattern.group_size, pattern.num_ranks, pattern.top_card.rank, samples,
    )
    rng.setstate((version, tuple(state), next_gaussian))
    return deals


if __name__ == "__main__":
    compile_library()
    print(f"wrote {LIBRARY_PATH}")
