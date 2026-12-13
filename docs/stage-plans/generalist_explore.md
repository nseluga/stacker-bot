# Stage plan — `generalist_explore`

Milestone: M6 `generalist` (explore) · planned 2026-12-07 · several sittings, one stage each

**Draft, on hold.** This is option (i), the RL generalist. The generalist approach (RL, `llm_tune`,
or a mix) is chosen at the generalist decision point after Phase A, improving the specialist
(decision log 2026-12-07, long-term order).

M6 (plan §5, amended by decision log 2026-12-07 "M6 `generalist` scope"): one net plays all six
configs (3p1d, 4p1d, 5p1d, 6p2d, 7p2d, 8p2d). Arms: an MLP generalist (the specialist net and
recipe on mixed configs), a transformer generalist over per-card tokens, and the 4p1d specialist
(native on 4p1d, zero-shot elsewhere). The final claim is a report-only per-config table; it
belongs to the `generalist` confirm stage, planned after explore.

Dev / test split (rules 1–2): explore uses dev deals (seed 22) and seeds ≥ 10 only. The dev net
(W1024 Adam 3e-4, seed 20, 300M, `checkpoint_093750`) is the warm start, the process-3 teacher and
the zero-shot column. Sealed deals and test seeds 0–2 wait for the confirm.

## Decisions (all in the decision log, 2026-12-07, titles starting "M6")
- Scope and arms; MLP generalist arms (scratch vs warm start, no aux heads, M3 recipe assumed).
- Transformer tokens (split location, seat / global / CLS tokens, specialist MLP head).
- History: window 15 vs the whole hand (arm); transcript deferred.
- Processes: (1) vanilla, (2) + owner aux head, (3) kickstart from the 4p1d specialist; 2b only if (2) wins.
- Size grid (d128 L2/L4/L8, d256 L4) at the lr picked from {3e-5, 1e-4, 3e-4} at (d128, L4).
- Block form (pre-LN vs GTrXL): open, decided at stage 4 after a deep dive with Nate.
- Mixed-config batches + padding mask; throughput floor 1/3 of the MLP actor rate per config.
- Config mix p ∝ 1 / moves per hand; cap 600M on the long run; warm start / teacher; eval; hours; no ExIt.

## Stages
1. **`mixed-config DMC`** — the MLP specialist loop trains on all six configs.
   Pieces (planned in detail at the start of the sitting):
   1. A config draw per hand (p ∝ 1 / moves) replacing the fixed `NUM_PLAYERS = 4` in
      `deal_slot`, `actor_loop` and `train_one_process`.
   2. Samples per config in the training log.
   3. Warm-start option for `train` (reuse the BR's start-checkpoint path).
   4. `scripts/evaluate_checkpoints.py`: score per config.
   5. Gates on every config: decode one batch, shapes, determinism, overfit, loss scale.
   6. 2-minute teapot probe per config (training + eval).
   Check: the gates pass on all six configs; the logged sample shares sit near equal.
2. **`ladder check + zero-shot table`** — eval only.
   - Heuristic vs greedy 1v(n−1) on every config, dev deals; a config where the CI lower bound
     is ≤ 0 loses the heuristic rung (logged as a Finding).
   - The dev specialist on all six configs. Check: its 4p1d row reproduces the logged dev number.
3. **`MLP generalist arms`** — the long run (cap 600M) that sets L, then scratch vs warm start at L,
   seeds ≥ 10. Curves graphed per config; Nate picks.
4. **`transformer`** — Mode 2 spec first (equations, shapes at every boundary, `model/main` on
   the tracker), the T5 deep dive, then one piece at a time: card / seat / global / CLS / move
   tokenizer → embeddings → encoder block → CLS pool → the existing head. Gates on every config
   plus the padding-invariance test. Throughput probe vs the floor.
5. **`transformer arms`** — lr sweep at (d128, L4) → size grid → history arm → processes 2 and 3,
   each against process 1 at equal samples on the same dev deals. Graphed; Nate picks.

**LLM arm (2026-12-06 candidate): open until `llm_play` finishes.** Whether a fine-tuned open
LLM joins M6, and whose decisions it learns from, is decided from `llm_play`'s results (decision log
2026-12-07 "M6 LLM arm"). The specialist plays 4p1d only, so its decision table alone cannot teach
the other configs. No stage is reserved; stages 1–5 do not depend on it.

Then: pre-register the `generalist` confirm (arms, N per config, 3 test seeds, seed k → seed k).

## Check that fails if the code is wrong
Per stage above. Overall: every arm's 4p1d score is on the same ladder as the specialist's, and
the dev specialist's zero-shot 4p1d row matches its M4 dev number.

## Budget
Per run, from 2-minute teapot probes (training + eval, every config), re-estimated before
launch; each launch needs Nate's yes (decision log 2026-12-07 "M6 teapot hours").

## Outcome
—
