# Stage plan — `belief_search`

Milestone: M5 `belief_search` · planned 2026-12-02 · several sittings, one stage each

**Paused after stage 2** (k=64 ties the net). Stage 3 is a Phase A candidate, picked or not at the
review point (decision log 2026-12-07, long-term order).

M5 (plan §5): PIMC / IS-MCTS over sampled consistent deals on the frozen specialist, at 1×, 4×,
16×, 64× forward cost. The result is the paired score difference against the raw policy, with a
95% CI. H1: gain > 0 at ≥ 16×.

Dev / test split (rules 1–2, unchanged): exploration uses the dev net only (W1024 Adam 3e-4,
seed 20, 300M, teapot `stacker-bot-m4/runs/specialist/4p1d_dmc_teapot_a24_u93750_seed20_width1024-adam-lr3e-4/checkpoint_093750.pt`)
and dev deals (seed 22, 1,000 deals). The confirm runs on the 3 M4 confirm specialists, after M4's
outcome is logged. Sealed deals and test seeds stay untouched until then.

## Decisions settled with Nate (2026-12-02)
- Exploration starts before M4 is done, dev net only (decision log 2026-12-02).
- Cost unit: k× = k sampled deals per legal move, each rolled out to the end of the hand with
  the net in every seat. Net calls per decision are logged too (decision log 2026-12-02, once
  its sources are shelved).
- Stage 1 scores every legal move and logs the Q-rank of the rollout-best move. The pruning
  width n is decided from that log (decision log 2026-12-02).
- Compute: pytest on the laptop with a tiny untrained net. Every dev-net eval runs on teapot,
  each launch with Nate's OK and an M4 contention check.
- The first eval runs 1× and 4× together, whatever 1× shows. The experiment is the 1→64 curve.
- The chaining weakness (lab notebook 2026-12-02) gives known-answer positions. That evidence is
  from specialist-v0.1 (seed 23), so the dev net gets re-checked on those hands.
- Expert iteration is not in the plan. It becomes its own milestone only if M5 shows a gain and
  Nate amends the plan.

## Mode 1 review: which search
- **PIMC:** sample deals consistent with what the seat has seen. Score each legal move by
  rolling out each sample with the net in every seat, then play the best mean. Known flaws:
  strategy fusion and non-locality (Frank & Basin 1998, via Long et al. 2010).
- **IS-MCTS:** a search tree over information sets (Cowling et al. 2012). It removes strategy
  fusion, but costs a tree per decision and is harder to batch. In Dou Di Zhu, the closest
  game they test to Big Two, it tied determinized UCT (42.3% vs 43.6% over 5,000 deals; no
  significant difference at any time budget). Their own conclusion: no immediate benefit where
  information sets have many legal moves.
- **Depth-limited PIMC:** roll out only to the seat's next turn, then score with the net's Q.
  Less noise per call; the leaf is only as good as the net.
- **Choice:** stage 1 = PIMC with full rollouts. It is the simplest and reuses the batched
  actors. The rollouts in each seat play from that seat's own observation, so they do not
  cheat. This is Monte-Carlo rollout policy improvement over a sampled hidden deal (Tesauro &
  Galperin 1996). IS-MCTS or depth-limited PIMC come in only if the curve is flat or too noisy.
- Library notes: `long-2010-pimc-success`, `cowling-2012-information-set-mcts`,
  `tesauro-1996-online-policy-improvement-rollouts`. `solinas-2019-skat-supervised-pimc` body
  still owed.

## Roadmap (each stage is detailed once its inputs exist)
1. `sampler and pimc`: below.
2. `fan-out`: 16× and 64× on the dev net. Needs from stage 1: the Q-rank log (sets n), teapot
   throughput (budget), and the 1×/4× paired spread (deals needed for a tight CI).
3. `search variant`, conditional: depth-limited PIMC and/or IS-MCTS, only if stages 1–2 are flat
   or too noisy.
4. `confirm`: pre-registered; the 3 M4 confirm specialists, sealed deals, test seeds, ≥ 3 seeds,
   H1 at ≥ 16×. Waits for M4's logged outcome.

## Stage 1 — `sampler and pimc`

### Goal
A hidden-hand sampler that is provably consistent with the seat's observation, plus a PIMC
search agent at k samples per move, checked by tests; then a 1× and 4× dev eval on teapot.

### Pieces (one function each, `src/stacker/search.py`; Claude writes, Nate checkpoints)
Reuse `heuristic.unseen_cards`, `game.observe / apply_action / legal_actions / points`,
`dmc.choose_actions_batched / advance_slots / load_checkpoint_net`.
1. `sample_hidden_hands(observation, rng)`: shuffle the unseen cards and deal them to the
   opponents in their `cards_left` sizes.
2. `rebuild_state(observation, hidden_hands)`: a full `HandState` from the observation plus the
   sampled hands.
3. `move_values(observation, history, net, samples_per_move, rng)`: for each legal move and each
   of k samples, apply the move and roll out with the net in every seat, batched. Returns mean
   points per move and the net-call count.
4. `search_agent(...)`: same signature as `checkpoint_agent`. Plays the argmax of `move_values`;
   logs the Q-rank of that move.
5. Eval script: paired search-vs-raw on the 1,000 dev deals (seed 22) × 4 rotations, with
   bootstrap CI. Either `scripts/belief_search_eval.py` or a new agent kind in
   `scripts/evaluate_agents.py`, whichever is smaller once read. Output goes to
   `results/belief_search/`.

### Tests (`tests/test_search.py`)
- Round trip: for mid-hand states from several seeds, `observe(rebuild_state(obs, sample))`
  equals the real observation. catches: wrong hand sizes, dealing own or played cards, seat
  mix-up, lost table or history.
- Uniform deal: over many samples, each unseen card lands with each opponent at that opponent's
  hand-size share, within tolerance. catches: a biased or unshuffled deal order.
- No peeking: two states with the same observation but different true hidden hands give the
  same search choice for the same rng. catches: the true deal leaking into search.
  Not written (2026-12-02, gate audit): search_agent takes only the Observation, so equal
  observations give equal input and no plausible mutation of search fails this test. The guard
  is play_out, which hands every agent only the Observation; the gate audit ran the swap check
  on 20 positions (0 mismatches).
- Q + 2 endgame known answer: one opponent left, so nothing is hidden; a scripted rollout
  policy. Search plays the 2, then the Q. catches: scoring the wrong seat, an averaging error,
  the wrong move applied.

### Check that fails if the code is wrong
`.venv/bin/pytest tests/test_search.py`, plus the `/ml-engineer` gates before any recorded eval.

### Diagnostics (not evidence)
- Histogram of the Q-rank of the rollout-best move.
- The 3♣3♦3♥ 4♠4♣4♦ 5♠5♣5♦ 6♠6♣6♦ 2♥ hand and the Q + 2 endgame, on the dev net.

### Budget
- Training: none.
- Eval: 1,000 dev deals × 1 format (4p1d) × 4 rotations = 4,000 hands per multiplier, at 1× and
  4×. The estimate comes from a 2-minute probe on teapot (dev net, decisions per second at 1×
  and 4×). Unprobed guess: 1× ≈ 4.5M net calls.
- Re-estimated before launch (2026-12-02 probe, teapot, 1 worker, 8 deals): cuda 1.6 s/deal at
  1×, 3.7 s/deal at 4×; cpu 4–10× slower. Workers are CPU-bound (about 1 core each, GPU about
  half busy). Real: 2,398 s on 4 workers (first run), 1,998 s on 8 workers (re-run), both
  sharing teapot with M4 work.

### Pre-registration
None: exploration, dev only. The M5 confirm is pre-registered at stage 4.

### Outcome
Closed 2026-12-03. Sampler, rebuild, rollouts and search agent built and tested
(`tests/test_search.py`, 9 tests); `/ml-engineer` gate audit passed after 3 fixes.
- **Tie rule (design mistake, fixed in 335a874):** rollout points are 0, 1 or 2, so at small k
  many moves tie. The first eval gave ties to the lowest index: search played the net's top
  move on 39% of turns at k=1, and lost −0.48 [−0.50, −0.47] (k=4: −0.29 [−0.31, −0.28]).
  Kept as a negative result (`..._seed22_index-tiebreak*`). Ties now go to the higher net Q.
- **Re-run, net-Q tie rule (1,000 dev deals):** k=1 −0.12 [−0.14, −0.10], net-move agreement
  80.5%; k=4 −0.17 [−0.18, −0.15], 68.1%. Search still loses; departing from the net costs
  points.
- **k=16 (300 dev deals, run early as the noise-or-bias test, belongs to stage 2):** −0.07
  [−0.10, −0.04], agreement 65.0%. Paired on the same 300 deals: k16 − k4 = +0.09 [+0.05,
  +0.13]; k16 − k1 = +0.03 [−0.01, +0.08]. Verdict: rollout noise is real (more departures,
  smaller loss); bias (uniform guesses, strategy fusion) not ruled out, since k=16 is still
  below 0.
- Q-rank at k=16: the chosen move is in the net's top 1 / 3 / 8 on 65% / 90% / 98.6% of
  turns. Turns with > 16 legal moves are 7% of turns and 28% of rollout cost (max 126 moves).
- Diagnostics not run: the chaining hands on the dev net. Carried to stage 2.
- Results: `results/belief_search/runs/4p1d_dmc_teapot_a24_u93750_seed20_width1024-adam-lr3e-4/`
  (commits 335a874, 1074c5a).

## Stage 2 — `fan-out`

### Goal
Finish the dev curve at k=64, full width, on the same 300 dev deals as k=16, so the 1/4/16/64
curve says whether more samples close the gap to the net (noise) or level off below 0 (bias).
The result decides stage 3: k=64 ≥ 0 → depth-limited PIMC as a cost saving; k=64 flat below
0 → weighted guesses or depth-limited PIMC as a fix, chosen after a library pass.

### Decisions (Nate, 2026-12-03)
- **Full width:** every legal move is searched at k=64, as at k=1/4/16, so k is the only thing
  that changes along the curve. Pruning to the net's top 8 would cut about 28% of the cost but
  would change what search can choose.
- **Deals:** dev deals 0–299 (seed 22), paired with k=16 and with k=1/4's first 300 deals.

### Pieces (Claude writes, Nate checkpoints)
1. Chunked rollouts in `search.move_values`: `MAX_ROLLOUTS_PER_BATCH = 1024`; all rollouts are
   built as now, then played in groups of at most 1,024. Every turn with ≤ 1,024 rollouts runs
   as one group, as today. Why 1,024: k=16's largest turn (16 × 126 = 2,016 rollouts) peaked
   at 4.8 GB per worker; k=64 unchunked could reach about 19 GB, one whole GPU.
2. Both GPUs in `scripts/belief_search_eval.py`: worker i runs on `cuda:(i mod GPU count)`.
3. `scripts/belief_search_paired_compare.py`: paired difference between two k on their shared
   deals, bootstrap 95% CI; reproduces the stage 1 paired numbers above.
4. Teapot: 2-minute k=64 probe, then the 300-deal k=64 eval (Nate's OK, contention check).
5. Diagnostics: the chaining hands on the dev net at k=16 and k=64.

### Tests
- Chunking: on a mid-hand state, tiny CPU net, k=2, a cap of 3 gives the same `values` and
  `rollout_decisions` as no cap. catches: a rollout dropped, counted twice, or credited to the
  wrong move at a chunk boundary.
- GPU spread: none. A wrong device fails at once on the probe; no plausible bug passes the probe
  and changes the result.
- Paired compare: k16 − k4 on the committed deals CSVs reproduces +0.088 (CI within ±0.005 of
  [+0.045, +0.132]). catches: unpaired deals, wrong sign, deals from the wrong k.

### Check that fails if the code is wrong
`.venv/bin/pytest tests/test_search.py`, plus the paired-compare reproduction.

### Budget
- Training: none.
- Eval: 300 dev deals × 4 rotations at k=64. k=16 took 13 worker-seconds per deal on an idle
  teapot (1,057 s on 4 workers); k=64 is about 4–5× that, about 60 worker-seconds per deal, so
  about 40–60 min on 8 workers. Re-estimated from the 2-minute probe before launch (2026-12-05,
  teapot GPU 1, 1 worker, 2 deals, M4 BR training on 24 cores): 85 worker-seconds per deal, peak
  7.2 GB GPU memory per worker. Memory caps it at 3 workers per GPU (6 total): 300 × 85 / 6 ≈
  71 min, about 75–95 min with sharing.

### Pre-registration
None: exploration, dev only.

### Outcome
Closed 2026-12-05; M5 pauses for the M4 net analysis (decision log 2026-12-05).
- Pieces 1–4 built and shipped: chunked rollouts (328ad7f), both GPUs (0e839c2), paired compare
  (ed2c5c3, reproduces stage 1 exactly), k=64 eval (a995de3).
- **k=64, 300 dev deals:** −0.014 [−0.047, +0.019], agreement 66.5% (top 3 91.0%, top 8 99.0%).
  Paired: k64 − k16 +0.058 [+0.020, +0.095]; k64 − k4 +0.146; k64 − k1 +0.092. New from the
  paired script: k4 − k1 −0.046 [−0.069, −0.021] on 1,000 deals (the dip is real).
- Verdict: noise explains most of the loss; search reaches the net but does not beat it; bias
  not ruled out. Higher k is too costly for its shrinking gain.
- Cost: 5,046 s on 6 workers (3 per GPU) alongside M4 BR training, 85 worker-seconds per deal,
  as the probe said. Peak GPU memory 10.4 GB per worker, above the probe's 7.2 GB: a 2-deal probe
  misses the largest turns. A guard killed nothing (GPU 0 kill line 23,800 MiB).
- Gaps for the next eval: the script writes nothing until it ends (write per chunk); search
  builds training records it never reads (drop them to cut memory).
- Deferred: piece 5 (chaining hands on the dev net), per-turn departure logging.

## Stage 3 — `search variant` (waits for the M4 net analysis)
Candidates, chosen after the analysis and a §3a library pass:
- **Depth-limited rollouts:** roll out to our next turn, score with the net's Q. Less noise and
  about 10× cheaper per sample; only as good as the net's Q (the analysis measures how good).
- **Top-8 pruning:** search only the net's top 8 (99.0% of k=64 choices are there); about 28%
  cheaper. Leans on the net's ranking being reliable on its weak spots.
- **Uneven sample split:** successive halving; more samples on close moves, drop clear losers.
- **Weighted guesses:** weight guessed deals by how likely the net would have played that way;
  attacks the bias, costs more per guess.
- First step when this resumes: per-turn departure logging (chosen move, net move, both values,
  deal) on a 50-deal k=64 slice, to see whether search loses on close calls or confident ones.
