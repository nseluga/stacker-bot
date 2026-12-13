# Stage plan — `characterization`

Milestone: M2 `characterization` · planned 2026-11-07 · two sittings: laptop measurements
(pieces 0–4), then throughput on laptop and teapot (pieces 5–6)

## Goal
Every M2 number from plan §5 is measured, not guessed, and is on disk in
`results/characterization/` with the script that made it: legal moves per turn, moves per hand,
pass rate, deal-luck share of variance, σ of the 1v3 metric → N, decisions/s on laptop and
teapot. Exploration only: dev deals, seeds ≥ 10, no sealed deals (rule 1), no seeds 0–2
(rule 2). Each number is logged as a `Finding:` entry and makes no claim.

## Decisions this plan builds on (settled 2026-11-07; decision-log entries offered)
- **Game-shape stats cover all six configs.** M3's history window and M6's generalist need
  them, and scripted agents make them cheap.
- **Two reference agents, each in every seat:** the heuristic (closest to real play) and greedy
  (a second style, so the dependence on play style shows). Random is left out: it makes hands
  unrealistically long.
- **Deal-luck share = the variance that duplicate pairing removes:**
  1 − Var(mean of the num_players rotations on one deal) / (Var(one rotation) / num_players).
  Averaging over independent deals divides variance by num_players. Any further drop comes from
  the deal's luck cancelling. §3a trigger: library (Burch 2017 AIVAT, Zha 2021) plus one web
  pass at piece 3, before it is logged.
- **σ → N is measured for 1v3 heuristic vs greedy only**, plus an N table over δ. σ belongs to a
  (agent pair, format, config). Each M3/M4 comparison measures its own σ in a dev pilot before
  any claim (rule 4). Open questions noted: strength against mixed fields; training against the
  heuristic as an M3 arm (rule 6 ablation).

## Pieces
One function or edit of that size each, in build order. Claude writes each; Nate checkpoints it.
0. `git_state` in `scripts/evaluate_agents.py`: flag uncommitted changes only under the code
   paths (`src/`, `scripts/`, `tests/`), so new result files stop setting the flag (M1 open
   item).
1. `counting_agent(agent, log)` in new `src/stacker/characterize.py`: wraps any agent and records,
   per decision, the number of legal actions, whether a pass was legal, and whether it passed.
   No engine change.
2. `game_shape(...)` plus `scripts/characterize_game.py`: N dev deals per config with one agent
   in all seats. Per hand: moves. Per decision: legal count. Pass rate = passes / decisions where
   a pass was legal. Writes `results/characterization/<config>_game-shape_<agent>_dev_n<N>_seed<s>.{csv,json}`.
3. `deal_luck_share(rotation_rows)` plus a script: 1v3 heuristic vs greedy, 1,000 dev 4p1d deals,
   seed 12, using `evaluate.rotation_scores` directly to keep the per-rotation scores. Also
   reports this run's σ.
4. `deals_needed(sigma, delta)` = ceil((2.8 · σ / δ)²) and a table over δ ∈ {0.03, 0.05, 0.10,
   0.20} → `results/characterization/4p1d_sigma-to-n.csv`.
5. `decisions_per_second(num_players, agent, seconds, processes)`: a multiprocessing pool running
   engine + scripted agent. No net exists yet, so this is the simulator ceiling; M3 adds net cost.
   Laptop at 1 process and at the core count.
6. Teapot: Nate mirrors the repo to `/teapot/cs152/individual/nseluga/stacker-bot/`; the same
   probe runs at 1, 8, 24 and 38 processes.

## Check that fails if the code is wrong
`.venv/bin/pytest -q tests/test_characterize.py`, then the full suite (478 + new):
- the counting log has one entry per trace action;
- the pass rate is in [0, 1];
- deal-luck share is 1 for constant-sum rotations and 1 − num_players for identical rotations
  (amended 2026-11-07: the draft said 1 for identical, which was wrong); seat + deal variance
  equals the pooled variance (added with piece 7). The "≈ 0 for independent noise" check was
  dropped (Nate, 2026-11-07): the hand-computed 19/23 case covers the formula;
- `deals_needed(0.366, 0.10) == 106` (amended 2026-11-07: (2.8·0.366/0.10)² = 105.02, rounded
  up; the decision log's "≈ 105" is the unrounded value).

## Budget (only for stages that run anything over a minute)
- No training. Pieces 2–3: laptop, each from a 2-minute probe before the full run. Prior: 0.268 s
  per 4p1d heuristic-vs-greedy deal (M1 pilot), so piece 3 ≈ 4.5 min.
- Pieces 5–6 are probes themselves: 2 minutes per setting.
- Re-estimated before launch: 2026-11-07, from probes in scratch/probe/.
  - Piece 2 game shape: 20-hand probes per config and agent, scaled to 1,000 hands, gave about
    70 min of play; the 12 runs took 129 min of play (7,725 s summed from the JSONs). Over by
    about 85%, likely because runs shared the laptop's cores; not checked.
  - Piece 3 deal luck: 300-deal probe 105 s → 349 s for 1,000; first run 348 s, rerun after
    piece 7 265 s (the 270 s M1 prior was right; the first run likely shared cores with piece 2).
  - Pieces 5–6: 10 s per row by design.

## Pre-registration (confirm stages only)
None: M2 is exploration.

## Outcome
PASS, 2026-11-07, after the research review (FAIL: 4 mistakes, 5 questions) was closed: M1–M4
and Q2–Q5 fixed in pieces 7–10 and decision-log corrections; Q1 (hyperthread gain) deferred to
M3's net throughput run (notebook). Suite: 493 passed.
- Real compute: game shape 129 min of play on the laptop, then about 20 min wall on teapot
  (12 runs in parallel, 6p2d heuristic slowest at 1,208 s); deal luck 348 s, 265 s (laptop) and
  256 s/1,000 deals (teapot); throughput 10 s per row on each box.
- Results: results/characterization/ — <config>_game-shape_{greedy,heuristic}_dev_n1000_seed13,
  4p1d_deal-luck_heuristic-vs-greedy_dev_n1000_seed12,
  4p1d_sigma-to-n_heuristic-vs-greedy_dev_n1000_seed12.csv, {4p1d,8p2d}_throughput_greedy_
  {laptop host,teapot}_dev_s10_seed14.json. Game shape and deal luck at commit 29e4701, clean.
