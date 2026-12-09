"""
The error tests of stage plan `specialist_analysis`: each looks for a decision the dev net gets
wrong over and over, on dev deals (seed 22). Diagnostic only, never evidence.

One module per test:
- sure_wins: leads that miss a certain win (stage 4).
- rare_cells: whether rare situations hold the errors (R1) and the worst Q calibration (R2).
- error_cells: the rank 2 - rank 1 and pass-swap gaps per situation cell (stage 3, A3).
- rank_value: the mean playout value of each net rank (stage 3, A2).
- behavior_tests: the command for the five behavior tests T1-T5, whose parts are
  common, replay, risky_leads, blocking, bomb_use, bomb_hand_value, pattern_bias and report.
Results: results/specialist_analysis/error_tests/<test>/.
"""
