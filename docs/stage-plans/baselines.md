# Stage plan — `baselines`

Milestone: M1 `baselines`, `harness`, second half · planned 2026-10-24 (draft; refined when
`harness` ends) · likely two sittings: build (pieces 1–8), then pilot → pre-register → confirm
(pieces 9–12)

## Goal
Greedy and heuristic agents are built and tested. σ measured on dev deals sets N. A
pre-registered confirm on sealed 4p/1d deals answers "heuristic beats greedy 1v3, CI lower bound
> 0", and the outcome is logged pass or fail.

## Decisions this plan builds on (settled 2026-10-24; decision-log entries offered)
- **Greedy = lowest everywhere.** Sort the plays by (is bomb, top card, card count) and take the
  first: non-bombs before bombs, then the lowest top card, then the fewest cards. When leading,
  that's the lowest single. It never passes when it has a play. Precedent: Patwa 2026 Alg. 1,
  "return min_{a∈B} a under the simulator's combination ordering" (library:
  `patwa-2026-big2-self-play-rl`).
- **N comes from a pilot.** Measure σ of the heuristic − greedy per-deal difference on dev deals
  (seeds ≥ 10, exploration). Then N ≈ (2.8 · σ / δ)², rounded up generously, capped at the sealed
  set size (library: `colas-2018-how-many-random-seeds`: "Use at least n=20 samples in the pilot
  study"; "Use larger sample size N than the one prescribed by power analysis"). M2
  `characterization` reuses this σ instead of measuring it again.

## Design
- **The heuristic is an ordered rule list, not weighted scores** (decision log 2026-10-31,
  "Heuristic is an ordered rule list…", amended 2026-11-01 for lead and 2026-11-02 for follow).
  Each rule either names an action or passes the decision on; the first rule that answers wins.
  It uses only what `Observation` exposes. The rules come from Nate's logged play and stated
  reasons; Patwa 2026's "Smart" scorer was the starting point and was superseded.
- **Agreement with Nate is a tuning aid only**, never reported as a result. Rules are frozen
  before pre-registration.
- **Exploration makes no claims.** Pilot runs use dev deals and seeds ≥ 10. Anything learned there
  is offered as a `Finding:` entry.

## Pieces
**Greedy.**
1. `greedy_agent` in `agents.py`.
2. Tests: scripted positions (leading → lowest single; following a pair → lowest beating pair;
   a bomb only when nothing else beats; never passes when it can play; passes only when PASS is the
   only action).

**Heuristic** (ordered rule list; decision log 2026-10-31, amended 2026-11-01 and 2026-11-02).
3. `scripts/play_human.py`: Nate plays dev 4p hands (seed ≥ 10) against 3 greedy seats in the
   terminal; each decision (observation, legal actions, choice, optional reason) goes to
   `data/human-play/` as JSONL. Done: seeds 1000–1005.
4. Rule list: each rule cites the logged decisions behind it; agreed before code. Done.
5. `src/stacker/heuristic.py` features and rules:
   - control: a play some opponent beats with estimated chance ≤ 0.2, by sampling the unseen
     cards into opponent hands (200 deals);
   - split and finish plan: losers ≤ single controls + 1;
   - `choose_lead`: out → R7 finish → R6b danger → R8 setup → R6 lowest, greedy as fallback;
   - `choose_follow`: out → danger → R1 free → R8 take the lead → R3 pass.
   Done; checked against Nate's decisions by `scratch/check_choose_follow.py` (follows 27/43).
6. `heuristic_agent` (lead or follow by table state), registered with greedy in
   `scripts/evaluate_agents.py` `AGENTS`. Done.
7. ~~Replay script + fresh hands vs heuristic seats~~ — skipped 2026-11-02, Nate's call: the
   rules stand as checked in piece 5. Agreement with Nate was only a tuning aid, so no claim
   depends on it.
8. Tests: hand-built scripted positions, one per rule, each beat chance far from 0.2
   (`tests/test_heuristic.py`).

**Pilot → pre-register → confirm.**
9. 2-minute probe: heuristic vs greedy 1v3 on dev deals on the laptop → deals/s → time estimate
   for the pilot and the confirm. Also run greedy vs random as a sanity rung (exploration).
10. Pilot: heuristic vs greedy 1v3 on ≥ 1,000 dev deals → σ → N for a δ that Nate picks. Colas
   gives no rule for δ, so it's a judgment call. Results go to `results/baselines/`.
11. Pre-registration entry in the decision log, written with Nate: hypothesis, metric (mean 1v3
   per-deal difference in points per hand), N, seeds, budget. **Seeds:** rule 4's "≥ 3 seeds"
   applies as written. Greedy is deterministic, but the heuristic samples hidden hands for its
   control estimates, so its choices depend on the agent rng. On sealed deals the seed drives only
   that rng (`evaluate.rotation_scores`), so the confirm runs at test seeds 0, 1 and 2.
12. Confirm: `scripts/evaluate_agents.py --confirm` on sealed `4p1d`, first N deals → per-deal CSV
   + summary in `results/baselines/`. The outcome is logged as pass or fail; a fail ends M1 with a
   report (rule 3, no rescue).

## Check that fails if the code is wrong
`.venv/bin/pytest -q` is green. Then, on a scratch copy, one break at a time. Each must turn the
suite red:
1. greedy's sort is reversed (highest first);
2. greedy prefers bombs over non-bombs;
3. one heuristic rule is broken (e.g. `choose_follow` skips danger, or controls are judged at
   chance ≤ 1 instead of ≤ 0.2), caught by the one-per-rule tests;
4. the heuristic reads a hidden hand (should be impossible after `harness`; the test proves it).

The confirm result is the milestone outcome, not a code check.

## Budget
- Training estimate: none (no training in M1).
- Eval estimate: confirm = N deals × 1 format (1v3) × 4 rotations, from the piece 9 probe on the
  laptop. The heuristic costs about 8 ms per decision (`scratch/check_heuristic_agent.py`), about
  0.07 s per 4p game. Pilot = 1,000+ deals × 4 rotations from the same probe.
- Re-estimated before launch: 2026-11-02; pilot 0.268 s per deal, so N = 150 × 3 seeds ≈ 2 min.

## Pre-registration (piece 11)
Hypothesis, metric, N, seeds, budget: copied into the decision log before the confirm starts.

## Outcome
**Pass, 2026-11-07.** Pre-registered confirm (decision log 2026-11-07), sealed `4p1d`, N = 150,
heuristic vs greedy 1v3, commit `afde2d7`: seed 0 +0.655 [+0.602, +0.708], seed 1 +0.657
[+0.603, +0.710], seed 2 +0.655 [+0.598, +0.712]; every CI lower bound > 0. 152 s of play
(budget about 2 min). Summary: `results/baselines/4p1d_heuristic-vs-greedy_seats0_sealed_n150_
summary.csv` (`scripts/summarize_confirm.py`). Suite 478 passed; mutation check 20/20 red.
Check 4 ("heuristic reads a hidden hand") has no mutation: `play_out` passes agents only an
`Observation`, so the structure rules it out. M1 review (fresh-context subagent, 2026-11-07):
sound with fixes; the fixes Nate chose are applied.
