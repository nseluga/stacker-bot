"""Test for the blended-style guesser's pre-set rule (blend_report)."""

from oracle_arms.blend_report import (
    DECIDE_WITH_NATE,
    ONE_STYLE_TOO_BLURRY,
    PLAN_POINTS_EVAL,
    STOP_GUESSER_WORK,
    blend_verdict,
)

REACHES = (0.50, 0.60)
CROSSES = (0.45, 0.55)
MISSES = (0.30, 0.49)


# catches: a bar read from the wrong end of the CI (a CI across 0.5 counted as a pass or a miss),
# blend and told swapped, or a miss called at 200 steps that 400 steps does not confirm.
def test_verdict_gives_each_outcome_and_never_decides_on_a_ci_across_the_bar():
    # blend at 200 and 400 steps, then told at 200 and 400 steps
    assert blend_verdict(REACHES, REACHES, REACHES, REACHES) == PLAN_POINTS_EVAL
    assert blend_verdict(MISSES, MISSES, REACHES, REACHES) == ONE_STYLE_TOO_BLURRY
    assert blend_verdict(MISSES, MISSES, MISSES, MISSES) == STOP_GUESSER_WORK

    assert blend_verdict(CROSSES, CROSSES, REACHES, REACHES) == DECIDE_WITH_NATE
    assert blend_verdict(MISSES, MISSES, CROSSES, CROSSES) == DECIDE_WITH_NATE
    assert blend_verdict(MISSES, CROSSES, REACHES, REACHES) == DECIDE_WITH_NATE
    assert blend_verdict(MISSES, MISSES, MISSES, CROSSES) == DECIDE_WITH_NATE
