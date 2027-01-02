# Lab notebook — stacker-bot

One entry per working session. Format: research-standards §5 (Did / Why / Learned / Next).

## 2026-10-23 — M0a `engine_rules`: cards, deal, patterns, beats
- **Did:** Wrote the `engine_rules` stage plan (`docs/stage-plans/engine_rules.md`) and built all 11 pieces:
  `src/stacker/cards.py` (Card, build_deck, find_opening, CONFIGS, deal), `src/stacker/patterns.py`
  (Pattern, classify, beats), tests in `tests/` (helpers, test_cards, test_deal, test_patterns,
  test_beats), 52 passing. End-of-stage mutation check passed: all 4 deliberate rule breaks turned
  the suite red (Outcome section of the stage plan; script `scratch/mutation_run.py`). Tracker steps
  1-5 ticked. Committed by Nate through `1426c25`. Added "Plain control flow" (if/else, no ternaries,
  no comprehensions) to research-code-standards.
- **Why:** Rules ambiguities were settled with Nate before code (stage plan "Rules confirmed"): 6-7 on
  lead at every group size, K-A-2 multi-runs, bomb-sized groups inside multi-runs, bad copy of the lowest
  card leads, pass locks the seat. Card is a (rank, suit, deck) tuple so Python's tuple order is the
  game's card order, which makes the opening leader just min() over dealt cards. Pattern stores
  (kind, group size, ranks spanned, top card), so 6-7 is a 3-rank run topped by its 7 and 2-deck quads
  are ordinary sets; beats() then needs no special cases. Only classify sees the deck count.
- **Learned:** Tuple ordering as a free total order; dealing contiguous blocks from a uniform shuffle is
  as fair as round-robin; passing a seeded random.Random in (not creating it inside) is what makes later
  replay deterministic; a mutation check (break a rule on a scratch copy, the suite must go red) tests
  the tests.
- **Next:** Write the M0b `engine_play` stage plan: legal-move enumeration (opening must include the lowest
  card, leader can't pass, pass lock incl. bombs), hand loop to 2nd place with 2/1/0 points, deterministic
  replay from one seed, and the rest of the rules suite. Open: stale tracker text (step 1 names
  `engine.md`, step 3 says good copy leads, step 9 says Nate writes first tests); stale `tracker/state`
  doc in the tracker's database.

## 2026-10-23 — M0b `engine_play`: legal moves, hand loop, replay, rules suite (M0 done)
- **Did:** Wrote the `engine_play` stage plan (`docs/stage-plans/engine_play.md`), fixed three stale
  tracker texts (step 1 file names, step 3 bad copy leads, step 9 test authorship), and built all 13
  pieces: `src/stacker/moves.py` (rank-by-rank move generator, `legal_plays`), `src/stacker/game.py`
  (`HandState`, `legal_actions`, `next_seat`, `apply_action`, `points`, `play_hand`), tests
  `test_moves.py`, `test_game.py` (random sweep 50 seeds × 6 configs with per-step checks, plus 8
  scripted turn-order positions), `test_replay.py`, and 3 gap tests from the coverage pass. Suite: 392
  passed in ~5–8 s. Mutation check: 10/10 breaks red (4 engine_rules + 6 engine_play). Outcome,
  coverage table and mutation table are in the stage plan. No decision-log entries.
- **Why:** Testing every subset of a 17-card hand is 131k checks per decision, so moves are built rank
  by rank and checked against a slow brute force in the tests only. Pass lives in the game loop, not
  the move list, so a leader can never pass and a passed seat is never asked (bombs included). One
  `random.Random` drives the deal and the agent, so a seed replays the hand; the replay test also runs
  in two processes with different `PYTHONHASHSEED`s, because sealed deals must replay on any run.
- **Learned:** A fast generator plus a brute-force oracle on the same inputs, including on real game
  positions from the sweep, catches gaps a hand-written list misses (the bomb-sized multi-run hole
  showed only after the coverage pass). A full-circle `next_seat` checks its start seat last, which
  caused the one bug of the stage (round winner lookup, piece 8). `turn = None` as the end-of-hand
  marker keeps the loop to one condition. Mutation-check pitfalls: stale `.pyc` files with the same
  size and mtime survive a fresh copy (fix: `PYTHONDONTWRITEBYTECODE=1`), and a broken pass lock
  makes the hand loop hang (fix: per-break timeout counted as caught).
- **Next:** Plan stage 2, M1 `baselines` + `harness`: seal and hash deal sets, random / greedy /
  heuristic agents, paired duplicate-deal 1v3 eval with bootstrap CI. Open: agents currently see the
  full `HandState` (all hands), so M1 must define what an agent observes. Nate to tick tracker steps
  8–9 and commit `tests/test_replay.py` plus the `test_moves.py` / `test_patterns.py` additions.

## 2026-10-24 — M1 planning + `harness` pieces 1–6 (observation, per-seat play, sealed deals)
- **Did:** Wrote two stage plans, `docs/stage-plans/harness.md` and `baselines.md` (draft). Wrote five
  decision-log entries: observation contents, greedy = lowest legal, M1 N from a dev-deal pilot,
  sealed deals stored as card order + sha256, and a sealed cap of 50,000 for every config. Shelved
  `burch-2017-aivat-variance-reduction` and added citations to three shelf notes. Added the M1 steps
  and gate to the tracker. Built `harness` pieces 1–6: `Observation` + `observe` and `play_out`
  (per-seat agents that get only the observation) in `game.py`; `play_hand` is now `new_hand` +
  `play_out`; `src/stacker/agents.py` with `random_agent` (replaces `tests/helpers.choose_random`);
  `deal_from_order` split out of `deal`; `src/stacker/sealed.py` (`encode_deck` / `decode_deck`,
  `config_name`, `write_sealed` / `load_sealed`); `scripts/seal_deals.py`, run once: 6 configs ×
  50,000 deals, 45 MB, 41 s, `shasum -c` OK on all six, all 50,000 4p1d deals distinct. Suite: 392
  passed. Checks for each piece are in `scratch/check_*.py`; tests for them come at piece 11.
- **Why:** An agent that reads hidden hands makes every ladder result invalid, so agents get only the
  public observation. Sealed deals are stored as card order because Python does not guarantee
  `shuffle` across versions. The seal seeds are strings, so no integer dev seed can replay a sealed
  set. The cap covers every confirm through M6, not only M1: a cap that is too small forces an
  underpowered confirm or a second seal, and a cap that is too large costs only disk space.
- **Learned:** The pilot σ cannot set the sealed cap. It measures one comparison (heuristic vs greedy),
  and later comparisons between learned agents have smaller gaps (N grows with 1/δ²). Literature gives
  the method (N from σ and δ), not a test-set size. Under the strict reading of rule 1, all configs must
  be sealed before M3, so sealing them later gives no gain. Averaged over all seat rotations, an
  all-field table gives each seat exactly 3/n points, so the paired difference needs no second table.
- **Next:** `harness` pieces 7–11: `rotation_scores`, `paired_differences`, `bootstrap_ci`,
  `scripts/evaluate_agents.py` (sealed only behind `--confirm`), then `tests/test_harness.py` + the
  mutation check. Then `baselines`. Open: Nate to commit the sealed sets, `scripts/seal_deals.py` and
  the `src/` + test changes (the commit date proves sealing came before training); tick tracker M0
  steps 8–9 and M1 steps 1–3. At `baselines` piece 8: deterministic agents vs rule 4's "≥ 3 seeds".

## 2026-11-02 — M1 `baselines` pieces 5–10: heuristic follow rules, tests, probe + pilot, N
- **Did:** Finished the heuristic (`choose_follow`: out → danger → R1 → R8 → R3; `heuristic_agent`)
  and registered it in `scripts/evaluate_agents.py`. Skipped piece 7 (replay + fresh hands), Nate's
  call. Wrote `tests/test_heuristic.py`: 23 hand-built positions, one per rule, each beat chance at 0
  or near 1 so no answer depends on the sampling seed; passes under seeds 10–59. Added 4 heuristic
  breaks to `scratch/mutation_run.py`; all 20 breaks turn the suite red (baseline 478 passed). Ran
  on dev deals, 4p1d, 1v3, test seat vs a greedy field:
  probe heuristic vs greedy, seed 10, n=400: +0.669 [+0.634, +0.704], σ 0.361, 106 s;
  sanity greedy vs random, seed 10, n=400: +0.600 [+0.566, +0.634], σ 0.345, 3 s;
  pilot heuristic vs greedy, seed 11, n=1,000: +0.655 [+0.633, +0.678], **σ = 0.366**, 268 s
  (0.268 s per deal). Files in `results/baselines/`; chart `results/baselines/pilot.png` from
  `scripts/plot_pilot.py`. Nate chose **δ = 0.10 points per hand, N = 150** after viewing the chart.
- **Why:** The pilot measures σ, the spread of one deal's result, because N for the confirm follows
  from it: N = (2.8 · σ / δ)², where 2.8 = 1.96 (two-sided 5% false alarm) + 0.84 (80% power). At
  σ = 0.366 and δ = 0.10 that gives N ≈ 105. 150 rounds it up generously (Colas 2018: use a larger N
  than power analysis prescribes). Cost is small: 150 × 3 seeds × 0.268 s ≈ 2 min. δ = 0.10 is
  about 1/6 of the observed edge, so the confirm is powered even if the pilot overstates the edge
  several times over.
- **Learned:** σ is stable (0.361 probe vs 0.366 pilot, different seeds and sizes), so the N is not
  resting on a lucky sample. The heuristic beats a greedy field by +0.655 points per hand; greedy
  beats a random field by +0.600. The two are measured against different fields, so they don't
  compare. Per-deal differences move in steps of 0.25 (one rotation's point split over 4 rotations);
  about 8% of pilot deals are ≤ 0. Dev-deal numbers are exploration, not evidence: only the sealed
  confirm counts.
- **Next:** Piece 11, pre-registration in the decision log: hypothesis "heuristic beats greedy 1v3,
  95% CI lower bound > 0", metric = mean 1v3 per-deal difference (points per hand), N = 150, test
  seeds 0–2, sealed `4p1d` first 150 deals, budget ≈ 2 min. Then piece 12, `--confirm`. Open: the
  sampling ignores what passes reveal (known limit of the danger rule); 98 s seal load at 8p; Nate
  to delete `results/scratch-check/` and commit pieces 5–10.

## 2026-11-07 — M1 `baselines` pieces 11–12: pre-register, confirm, review (M1 done)
- **Did:** Wrote the pre-registration (decision log 2026-11-07; pass = CI lower bound > 0 at every
  test seed) and `scripts/summarize_confirm.py`. Ran the confirm at commit `afde2d7`: **PASS**,
  seeds 0/1/2 at +0.655 / +0.657 / +0.655, every CI lower bound about +0.60; sealed σ 0.342–0.352.
  Ran `/research-review` as a fresh-context subagent: sound with fixes. Applied fixes Nate chose:
  heuristic rationale (plays like Nate, not tuned to beat a field), references (DouZero quote;
  Maia and Sugiyanto logged unreachable), bootstrap wording for N = 150, the append-only override
  entry, `results/scratch-check/` removed, `bomb-rate.md` moved to `results/baselines/`,
  `play_human.py` comments, this notebook's field comparison.
- **Why:** Rule 5 fixes the test before any sealed deal is played; rule 3 needs the gate on sealed
  deals. The review is the phase-boundary check before M2.
- **Learned:** The seed only drives the heuristic's sampling, so 143 of 150 deals give the same
  result at every seed: the per-deal CI (about ±0.055) is the real uncertainty, not the 0.001 spread
  across seeds. `evaluate_agents.py` counts untracked result files as uncommitted changes, so seeds
  1–2 record `uncommitted_changes: true` though the code was unchanged.
- **Next:** M2 `characterization`: write its stage plan from plan §5/§7. Open (not done this
  session): narrow the `uncommitted_changes` flag to code paths; commit pre-registrations at future
  confirms; test the heuristic against a combo-leading field. Nate to commit the fixes.

## 2026-11-07 — M2 `characterization` pieces 0–6: game shape, deal luck, σ → N, throughput
- **Did:** Wrote `docs/stage-plans/characterization.md`. Piece 0: `git_state` counts only changes
  under src/, scripts/, tests/. Pieces 1–2: `counting_agent` and `game_shape` with
  `scripts/characterize_game.py`; 12 runs (6 configs × heuristic, greedy; 1,000 dev hands, seed 13).
  Piece 3: `deal_luck_share` with `scripts/deal_luck.py`; 1,000 dev 4p1d deals, seed 12. Piece 4:
  `deals_needed` with `scripts/sigma_to_n.py`. Piece 5: `decisions_per_second` with
  `scripts/throughput.py`, laptop probe. Piece 6: Nate mirrored the repo to teapot (rsync with
  .git, uv Python 3.15, 491 tests passed there) and ran the same sweep at commit `729dc32`.
  Findings logged in the decision log (2026-11-07). Research review (fresh-context subagent):
  FAIL with 4 mistakes, 5 questions; fixed in pieces 7–10 (seat/deal variance split, throughput
  context fields, forced vs choice decisions with p99/max moves, σ → N table named by pair) and
  correction entries. All 12 game-shape runs and the deal-luck run rerun on teapot at `29e4701`,
  no uncommitted code, every earlier number reproduced. Q1 (hyperthread gain) deferred to M3.
  Shelved OpenHoldem (Li et al. 2021); AAMAS 2013 duplicate-baseline paper logged unreachable.
- **Why:** Plan §5 M2: measure the game before M3 picks a history window, action batching and N.
- **Learned:** Hands run up to about 160 moves (2-deck, p90; p99 176, longest 189, so M3's window
  is about 190); a quarter to two-fifths of turns are forced (one legal action, no forward pass);
  real choices offer about 5–19 actions on average (p90 9–41) with a tail to 1,194. The heuristic
  passes on 42–54% of turns where it could play; greedy never does. Deal-luck share is about 0 for heuristic vs greedy, but not for lack of
  seat luck: seat luck is 74% of one hand's variance and pairing cancels it; deal luck (0.141) is
  as large as 4 unrelated hands would leave (correction entry, 2026-11-07; v1 saw about half). σ 0.376 replicates M1's 0.366.
  M1's N ≈ 105 is 106 rounded up. The engine runs about 37k decisions/s per core; teapot scales
  linearly to its 24 physical cores (about 726k/s) and hyperthreads add only 5%, so M3 plans about
  24 actors there and about 4 on the laptop.
- **Next:** `/research-review` on M2, then the M3 stage plan. Open: does the deal-luck share
  rise for near-equal agents (measure in the first net-vs-net pilot at M3)? How strong is a net
  against a mixed field, not a uniform one? Training against the heuristic as an M3 arm (rule 6
  ablation). Do teapot's hyperthreads add real throughput: the 24 → 38 process gain (+5%) is one
  10 s run each, run-to-run noise unmeasured, and per-worker rates at 24 spread 22.6k–31.6k
  (repeat 3×, maybe pinned with taskset, in M3's net throughput run).

## 2026-11-08/09 — M3 `specialist_explore` stage plan and stage 1 `encoding`
- **Did:** Wrote docs/stage-plans/specialist_explore.md (5 stages; stage 1 detailed). Built
  src/stacker/encode.py in 6 pieces: card_grid + relative_slot, encode_action, encode_history,
  played_by_seat + unseen_cards, encode_state, encode_decision; tests/test_encode.py (29 tests,
  522 total). Stage 1 check PASS. Five decision-log entries (2026-11-08): history window 15
  (190 an arm), transformer as stage 5 encoder arm, padded history + mask, factored action
  pattern one-hot, state scalars and move blocks.
- **Why:** Plan §6: one config-agnostic encoding, so the specialist's layout carries to the
  generalist. Every block has the same shape in all six configs; per-seat blocks are in
  relative slot order, padded to 8. Played-card memory lives in the state grids, so the
  history window only has to carry recent order.
- **Learned:** Relative slots (seat counted from the viewer) make "the player after me" one
  input across seats. Action-as-input: the net scores each legal action's vector next to the
  state, so a combinatorial move set needs no fixed output head. One-hot counts let the net
  treat "1 card left" as its own case. Card.deck stores good = 1, so the grid channel is
  looked up explicitly.
- **Next:** M3 stage 2: Q-net (state + LSTM(history) → MLP, per candidate action), torch
  added; /ml-engineer Mode 2 spec as the plan; gates (masking, overfit a tiny batch,
  gradient flow) before any training. Open: BOMB_CAP = 6 is a guess, so check bomb counts in
  stage 4 logs. Nate to commit encode.py + test_encode.py.

## 2026-11-09/12 — M3 `specialist_explore` stage 2 `net + gates`
- **Did:** Added torch 2.15.0 (pyproject.toml + uv.lock). Wrote the `/ml-engineer` Mode 2 spec
  into the stage plan (symbols, equations 1–5, term → module map). Built src/stacker/net.py in
  pieces: `collate_decisions`, `QNet.__init__`, `summarize_history`, `forward`, `q_loss`;
  tests/test_net.py (12 gates, 534 total). Stage 2 check PASS 2026-11-12. Decision-log entries:
  dependencies in pyproject.toml; control net (LSTM 128 + 6×512 MLP, concatenated input); MSE on
  Monte-Carlo returns as control; terminal 2/1/0/0 reward as control. Shelved Farebrother 2024
  (classification vs regression value heads).
- **Why:** Plan §6: a DouZero-shaped Q-net as the control, the same weights for every config,
  with the gates passing before any training exists to hide a wiring bug.
- **Learned:** 2,323,457 parameters. A padded action's Q is exactly 0, which is not a score:
  any argmax over a padded batch must apply the action mask. Q alone vs in a batch agrees to
  1e-6, not bit-exact (float rounding order changes with batch shape); masking is bit-exact.
  No dropout or normalization, so `train()` and `eval()` compute the same function. Initial loss
  1.284 against mean(return²) 1.25; 8 decisions overfit to 1.7e-08 in 200 Adam steps (lr 1e-3,
  the gate's tool only). Five planted bugs were each caught; the batch-independence,
  initial-loss, determinism and overfit gates were not mutation-checked.
- **Next:** M3 stage 3: DMC loop (planned 2026-11-12, stage plan). Open: auxiliary
  opponent-hand prediction loss for `belief_search` (unsourced; source it before that
  milestone's plan); reward-form arm candidates, to source at stage 5 planning; split-boundary
  gate due in stage 3, label-shuffle in stage 4; Mode 4 audit of net.py at the M3 phase boundary.

## 2026-11-12 — M3 `specialist_explore` stage 3 `DMC loop`
- **Did:** Wrote the Mode 2 loop spec (eq. 6–12) into the stage plan. Built src/stacker/dmc.py
  in pieces: `choose_action`, `self_play_hand`, `collate_samples`, `learner_step`,
  `train_one_process`, `actor_loop`, `train`, `hand_stream_name`; scripts/train_dmc.py;
  scripts/throughput.py `--agent net`, `--repeats`, learner timing. tests/test_dmc.py (16
  gates, 551 total). Ran the throughput probe on laptop and teapot, debugged its poor scaling,
  fixed the probe, reran. Results in results/specialist_explore/ (4 JSONs: shared and
  private-weights, per box); debugging notes in scratch/2026-11-12_teapot_*.txt. Decision-log
  entries: loop control (DouZero defaults); forced turns stored; loop plumbing; three findings
  (laptop, teapot, private weight copies); one correction (teapot's 39 CPUs). No training run.
- **Why:** Plan §6: Deep Monte-Carlo as the control. Actors play with a slightly random policy
  and label every decision with the hand's real final score; the learner fits Q to those
  labels. The probe sizes stage 4: how many samples per second each side of the loop makes.
- **Learned:** Storing only the taken action's row (K = 1) leaves the loss unchanged. One
  process is bit-repeatable; several are not (queue arrival order). A net decision costs about
  25× an engine decision, so the net sets the actor rate. Cache contention: teapot's cores share
  a 32 MB L3 cache in groups of 6; a private 9 MB weight copy per worker halves the rate at 24
  workers, one shared copy does not. A measuring tool can differ from the thing it measures:
  training already shared the weights, the probe did not. `nproc` 39 on teapot is a quota for
  all users. CPU time from `time` cannot show that workers wait; `top` per process can. Teapot,
  shared weights: 23,263 decisions/s at 24 actors, 26,512 at 38; learner alone 19,514
  samples/s. Laptop: 4,268 at 4 actors; learner about 15,900.
- **Next:** M3 stage 4: first real DMC run on 4p1d. Plan it first: 2-minute budget probe of
  `train` on teapot (actors and learner together), actor count, learner placement (CPU or
  GPU, needs a source), label-shuffle gate, dev-eval schedule. Open: clean rerun of the probe
  after the shared-weights commit; does the net's cost reopen the control net's D3 (separate
  state trunk); first learner repeat is slow on teapot (cause unknown); laptop learner read
  20,500 then 15,900 the same day (cause unknown); stage 3 gates not mutation-checked; stale
  "39 of 48" comment in scripts/throughput.py; RMSprop is built in four places (tidy);
  auxiliary opponent-hand loss for `belief_search` (unsourced); reward-form arm candidates and
  AdamW for the transformer arm, to source at stage 5 planning; Mode 4 audit of net.py and
  dmc.py at the M3 phase boundary.

## 2026-11-13/17 — M3 `specialist_explore` stage 4 `learning signal`
- **Did:** Pieces 1–15 of the stage plan. Code: batch to the learner's device, `train` with a
  device argument and checkpoint 0, `shuffle_returns`, `scripts/evaluate_checkpoints.py`,
  `scripts/plot_checkpoint_curve.py`, new gates and a mutation check of them (11 of 11). Runs on
  teapot at `7a4a9d5`: budget probe, 10M smoke run, 10M label-shuffle control, 60M run, each
  scored on 1,000 dev deals. Decision-log entries: three findings (budget probe, label-shuffle
  control, 60M run) and the actor-throughput stage. The tracker's Model page now shows, per
  module, a drawing of its insides and its control-run settings with the planned arm.
- **Why:** The milestone's first question: does the control net learn at all on 4p1d, or is it a
  Tier-1 stop. The label-shuffle control checks that the edge comes from the labels.
- **Learned:** The control learns: +1.08 against random and +0.81 against greedy at 60M. Random
  is beaten by 4M; the curve against greedy is still rising at 60M, so a comparison at 60M
  measures learning speed. The actors set the training rate: the learner waits about 70% of the
  time and could take about 3.2× more samples. An untrained net scores below random (−0.14) and
  a net trained on shuffled labels scores lower still (−0.49, it passes 61% of the time). Eval
  takes about 2× the probe's estimate. Multi-actor runs are not repeatable bit for bit.
- **Next:** Actor-throughput stage: the ceiling probe on teapot (15 min), then the design choice.
  Arms stage: the arm list and order are decided in a separate grilling session; it starts with
  a repeat of the control for the noise floor. Open: the older stage 4 decision entries are
  offered, not written (learner on GPU, run plan and flat rule, label-shuffle form, eval
  schedule, D3 deferred, CUDA-only device gate, teapot suite at the run's commit); the shuffled
  net's pass lean is untested; long-run results and the plot script are not committed; Mode 4
  audit of net.py and dmc.py at the M3 phase boundary.

## 2026-11-22/23 — M3 `specialist_explore` stage 5 `exploration arms`, Sitting A and the throughput ceiling probe
- **Did:** Sitting A pieces 1–9 of stage 5 (commits `d5f3da4`–`412911b`). `QNet` takes width,
  hidden layers and LSTM size as arguments; `train` takes learning rate, ε, optimizer
  (RMSprop | Adam), history window and the net sizes, all written to `config.json`;
  `scripts/train_dmc.py` gained the matching flags plus `--arm`. The history window runs end to
  end (window 0 gives no history rows; the LSTM accepts it). Checkpoints load the net their
  run's config names and refuse a config missing a flag. `scripts/evaluate_checkpoints.py`
  scores net against net (`--field-run`, `--field-checkpoint`), each net built from its own
  config and fed decisions at its own window. `src/stacker/arms.py` holds the arm rule
  (candidate / loses / tie); `scripts/plot_arms.py` draws the six plots. Mutation check
  (`scripts/mutation_check.py`): 39 bugs planted on laptop, 42 on teapot with CUDA, none missed
  (`6d3ae10`). Piece 13, the actor-throughput ceiling probe (`scripts/throughput_ceiling.py`,
  two gates), ran on teapot at `6d3ae10`; result at `594a8a0`. Decision-log Finding written.
  Stage plan amended with a round-trip probe (actor-throughput piece 1b, stage 5 step 13b);
  tracker step `m3-stage-5-roundtrip-probe` added. Explainer artifact on the batched-actor flow.
- **Why:** The arms need every setting they vary to be an argument, recorded in the run's config
  and honoured at eval, or an arm's result could come from the control's settings. The mutation
  check proves the gates fail when that wiring breaks. The ceiling probe asks whether a faster
  actor is worth building before the 300M arms burn teapot hours at today's speed.
- **Learned:** A mutation check plants one known bug per throwaway copy and requires a gate to
  fail; an anchor that no longer matches exactly once silently plants nothing, so it is checked
  first. Amdahl's law: only the part you speed up gets faster, so batching the net call (78% of
  an actor's time) is bounded by the 22% left over and by the learner cap, (wait + learn) ÷
  learn = ×3.56. CPU batching barely helps on one core (×1.23 at best); the GPU does (actor
  ×5.14 at B 256). Central GPU inference: actors send decisions to one server that scores them
  in a batch. Its gain depends on latency hiding: an actor with one hand idles for the whole
  round trip, so the projection (cost ÷ B) holds only if each actor plays several hands at
  once. Break-even round trip about 895 µs; ×3.56 needs about 110 µs; a B 32 GPU call alone is
  about 760 µs. The learner and server would share one GPU, an unmeasured slowdown.
- **Next:** Plan and build the round-trip probe (13b) one function at a time, run it on teapot
  (about 15 min), then the actor-throughput design choice with the SEED RL library step. Then
  budget probes (14) and the same-curve run (15). Open: walkthrough of the net-against-net eval
  changes; piece 9 checkpoint and plots review; whether the winner's second seed needs a
  mutation; older stage 4 decision entries still offered; M3 Mode 4 audit; os README next step
  is stale.

## 2026-11-23/25 — M3 `specialist_explore` stage 5 `exploration arms`, round-trip probes and the overnight plan
- **Did:** Built and ran the round-trip probe (`scripts/round_trip_probe.py`, commits
  `2becb70`–`55f257d`, gates and mutation checks with each design) on teapot, seed 14, 60 s
  rows. Designs, best learner-on run speedup each: one central server, one decision per message
  ×0.27 (`2becb70`); bulk messages ×0.46 (`fbf84e8`); several servers ×1.32 (`fda0886`); a net
  in each actor on 2 GPUs, no weight copy, ×3.07 (`fda0886`); the same with the learner's weights
  copied in, B (shared net read in place) ×2.21, C (private net, refreshed when the version
  moves) every update ×2.28, every 10 ×2.27, no-copy ceiling ×2.77 (`36ab286`); C every update
  at 64 hands by actor count: 24 ×1.98, 16 ×2.74, 12 ×2.18 (`55f257d`). Built
  `scripts/same_curve_check.py` with three tests (`1ee216d`). Set the overnight plan for pieces
  14–17 with Nate.
- **Why:** The ceiling probe said a faster actor could pay; the round-trip probe asks which
  design actually delivers it before the 300M runs burn teapot hours. The same-curve check is
  the plan's guard that a code change did not bend the learning curve.
- **Learned:** A central server loses: each actor idles for the whole round trip, and message
  cost eats the batching gain. A net in each actor wins because it removes the round trip. Run
  speedup = min(actor speedup, learner cap 3.56 ÷ learner slowdown): with 24 actors the actors
  are fast (×4.27) but crowd the learner (slowdown ×1.80), so the run is learner-bound; 16 is
  about where the two limits meet. Copying weights costs the learner mostly the write to GPU 1
  (about 2–3 ms per update). Same setting, two runs: ×2.28 then ×1.98, so treat ±0.3 as noise.
  Stage 4's 10M and 60M seed-20 runs agree at all 3 shared checkpoints (same-curve pass).
- **Decided (Nate):** Fast-actor build pick: C every update, 64 hands, 16 actors. Pieces 14–17
  run overnight on today's actor, by hand against a pre-agreed rule table: gates fail → stop; 14
  control probe under 15k samples/s → wait 30 min, re-probe once; 15+16+17 over 8 h → 15 and 16
  only; budget pre-approved at ≤ 8 h and under the 60 h cap; 15 strict (any point outside stage
  4's 95% CI → no 17; 16 still runs); 16 rescores the 60M run with random, greedy and heuristic
  into the same file, old random/greedy rows must come back identical; 17 checkpoints every
  1,250 updates, stopped only on a loss blow-up, relaunched once if the process dies and it
  still fits 8 h. Fast-actor smoke test: green (all four checks, run ×2.2 or better) → build it
  into `dmc.py` and use it for the arms; ×1.5–×2.2 → use it with a Finding; under ×1.5 → arms
  on today's actor.
- **Next:** Overnight 14 → 15 → 16 → 17; morning report artifact (what happened, diffs of any
  code written without Nate, next-step recommendation). Then plot 6 and Nate sets the arm
  length; build the fast actor piece by piece. Open: decision-log Finding for the round-trip
  probes and the overnight decision are recorded here instead, at Nate's call; piece 9 review;
  older stage 4 entries; M3 Mode 4 audit; os README next step stale.

## 2026-11-25 — M3 `specialist_explore` stage 5 `exploration arms`, overnight pieces 14–17 (set 1, the 300M control)
- **Did:** Ran pieces 14–17 by hand overnight on teapot at `1ee216d` (clean), each judged against
  the pre-agreed rule table. Gates 616 passed, 1 skipped. Piece 14: six 750-update probes, one
  per net shape, plus a heuristic eval probe; budget written to the stage plan ("Budget, piece 14
  probes"). Piece 15: 10M same-curve run `4p1d_dmc_teapot_a24_u3125_seed20_same-curve`, scored
  vs random and greedy, checked with `same_curve_check.py`. Piece 16: stage 4's 60M run
  `4p1d_dmc_teapot_a24_u18750_seed20` re-scored vs random, greedy and heuristic into its curve
  file. Piece 17 (set 1): `4p1d_dmc_teapot_a24_u93750_seed20`, seed 20, default settings,
  93,750 updates (300M samples), a checkpoint every 1,250, all 76 scored vs heuristic and
  greedy; plot 6 (`arms_6_repeat.png`) drawn from a hand-written `arms.json` (repeat pair
  only). Morning report: https://claude.ai/artifact/7GnwBSUmR1TQFd8Fivpifv.
- **Results:** Control probe 24,484 samples/s (width 256 ×1.27, width 1024 ×0.40, depth 3
  ×1.09, window 0 ×1.28, window 96 ×0.56). Heuristic eval about 12× greedy per deal, about
  13 min per checkpoint at 1,000 deals. Piece 15: 26/26 points inside stage 4's 95% CI (pass;
  closest 0.99 of the half-width at checkpoint 125 vs random); vs random only, since stage 4's
  10M curve has no greedy rows. Piece 16: 32/32 old random/greedy rows identical; heuristic at
  60M +0.015 [−0.007, +0.036]. Piece 17: no NaN, loss 1.19 → 0.28; training 4.6 h (estimate
  3.9 h; median samples/s 23.0k first quarter, 17.9–18.6k last half, shared box), eval 47 min on
  48 workers. vs heuristic: −0.70 at 0, +0.12 at 120M, +0.175 at 180M, +0.19 at 200M, +0.219
  [+0.199, +0.239] at 300M. vs greedy: about 0.85 from about 100M on, moving 0.81–0.91 between
  checkpoints. Extra checks, not in the rule table: piece 15 vs the 60M run 1/6 miss (greedy at
  2,500, by 0.008, new run higher); 300M vs 60M 2/32 misses (greedy at 13,750 by 0.004, at 16,250
  by 0.027).
- **Learned:** Greedy saturates near 100M and cannot rank arms past it; the heuristic still
  climbs at 300M (slower after 200M) and is the field that separates arms. Checkpoint-to-
  checkpoint jitter (greedy up to 0.09 between neighbours) is larger than one eval interval
  (±0.02), so a single end checkpoint is noisier than its CI shows. Mean-vs-other-run's-CI misses
  about 16% of points for identical code (the gap of two noisy means is √2 wider), so the extra
  checks' misses read as noise; same-seed runs differ because 24 actors race. Eval is
  deterministic (piece 16). No schedule in `dmc.py` depends on run length. The arms do not fit
  the 60 h cap at today's speed: about 54 h left after set 1 (5.4 h), about 2.1 h per 120M arm
  with heuristic eval, 27 runs ≈ 58 h before the slower wide and long-window arms.
- **Run-command change:** piece 15 used `--run-name`, not `--arm`: `--arm` needs `--base-run`,
  and the guard refuses stage 4 as a base because its config predates the new keys (None). A
  config diff vs stage 4 showed only the commit and the new keys, each at stage 4's built-in
  value. No code changed overnight.
- **Decided (Nate, 2026-11-25, from the morning report):** No redo. Arm length 37,500 updates
  (120M). Build the fast actor before the arms. Base-run guard: option A, arms launched with
  `--arm` re-base on the 300M run `4p1d_dmc_teapot_a24_u93750_seed20`, whose config has every
  new key; no code change. Cap eval workers at teapot's 39 usable cores for arm evals.
- **Next:** Fast-actor build piece by piece (C every update, 64 hands, 16 actors), then its
  smoke test on real actors and learner (same hands, no cross-talk, same curve, run speedup
  ≥ ×2.2). Set `arm_length_updates` in `arms.json`. Open: commit of the
  overnight results; decision-log Finding for set 1 not yet offered as an entry; teapot's
  pre-existing modified `mutation_check_arms_cuda.json`; piece 9 review; M3 Mode 4 audit; os
  README next step stale.

## 2026-11-25 — M3 `specialist_explore` stage 5 `exploration arms`, fast-actor checks and smoke test
- **Did:** Teapot full suite and mutation check on the fast-actor build (`def4e8b`); laptop
  mutation check finished on `45d71cb` with the new `--first-red` and `--resume-log` flags (the
  laptop crash had stopped it at 42 of 59). Smoke S1 on teapot at `45d71cb`: 300 updates, seed 20,
  `--fast-actor`, 2 GPUs, at 16 × 64, then 32 × 64 and 32 × 32 (actors × hands). S2 and S3 not run.
  Explainer: https://claude.ai/artifact/5tKkkuFaTiYDyeT6VVKowS.
- **Results:** Teapot suite 624 passed, 1 skipped. Mutation check: laptop 60 planted, 0 missed;
  teapot 63 planted, 1 missed ("fast actor's net left where its copy was made": the `.to(device)`
  at `dmc.py:721` is a no-op, since `make_shared_nets` already puts each shared net on its actor's
  device, so the mutation is equivalent). Smoke, updates 150–300, against today's actor at
  24,484 samples/s (learner waits 0.093 s, computes 0.039 s per update):

  | Actors × hands | Samples/s | vs today | Learner wait | Mean lag |
  |---|---|---|---|---|
  | 16 × 64 | 15,408 | ×0.63 | 0.183 s | 1.4 |
  | 32 × 64 | 16,798 | ×0.69 | 0.167 s | 1.7 |
  | 32 × 32 | 21,015 | ×0.86 | 0.131 s | 1.6 |

- **Learned:** Actors limit speed in every setup, today's included (learner idle about 70% of
  each update). The fast actor makes samples more slowly, not faster. Doubling actors added
  about 9%; halving hands per actor added about 25%, so whatever batching more hands costs grows
  with batch size. Where the time goes inside an actor pass is not measured. Candidate causes,
  untested: padding every hand's move list to the batch's longest; 16–32 processes
  time-slicing 2 GPUs (one also holds the learner); a weight refresh from the shared net every
  update; CUDA tensors sent between processes; per-process thread oversubscription; Python game
  logic per hand that batching does not touch. The ×2.7 ceiling probe left out some of these
  costs; the gap between it and the build is the open question.
- **Decided (Nate, 2026-11-25):** The arms run on today's actor (rule: under ×1.5). Fast-actor
  code stays, off unless `--fast-actor`. A timed actor pass, a revisit of the fast actor, or a
  DouZero-style actor is a later choice, not this stage.
- **Next:** A1 arm budget at today's speed for Nate's yes, then set 2 (control seeds 21, 23).
  Open: commit both mutation-check JSONs (teapot's is on teapot only); drop or mark the
  equivalent mutation; add `tests/test_mutation_check.py` to the gates list;
  `same_curve_check.py` fails on any miss vs the ≤ 2 decision (moot unless the fast actor
  returns); the web app is a separate add-on (handoff written).

## 2026-11-26 — M3 `specialist_explore` stage 5 `exploration arms`, Adam base, mixed tables, sample reuse, queue C
- **Did:** Landed Adam lr 3e-4 and W512 lr 1e-3 evals; built mixed-table eval (`--mixed-table
  styles|weak`, plots 7–8) and ran styles tables on 8 nets. Read the body of Fedus 2020 and
  updated its shelf note. Built sample reuse (set 12) in 4 pieces: `ReusePool`, the extra
  updates in `train()` (log `reuse_loss`, `reuse_gradient_norm`; `samples_total` counts fresh
  samples only), `--reuse-updates` / `--reuse-pool-samples`, 4 mutations (all red on laptop).
  Merged classifier head + sample reuse to main (`621afb9`, results committed). Queue C1 (depth
  3) and C2 launched on teapot; C2 runs from worktree `stacker-bot-queuec` at `621afb9`.
- **Results:** Laptop suite 644 passed, 3 skipped. 300M control vs heuristic: +0.068 from 140M
  to 188M, then +0.018 and +0.011 — bending, plateau call is Nate's. All 8 queue-C2 arm
  commands pass `check_against_base` against the Adam base config (dry run, train stubbed).
- **Learned:** Fedus 2020 holds total updates fixed: fresher data per update helps (Fig. 15),
  and a younger oldest policy helps (§3.2); it never tests reuse at a fixed amount of data
  (that is D'Oro 2023). Expected extra views per sample ≈ reuse_updates for any pool size; pool
  size only sets data age (1M ≈ 310 batches, ~15 GB). Adam runs' learner waits ~1.1 h and works
  ~0.42 h, so one reuse update should mostly hide in the wait.
- **Decided (Nate, 2026-11-26):** Base for sets 5–9 is W512 + Adam lr 3e-4, compared against
  the 3-seed Adam base (seeds 20, 21, 23). Final net trains at W1024 and must be shown to beat
  W512 at the 512-tuned settings. Weak table not needed now. Reuse: pool 1M, 1 extra update per
  fresh batch from the first batch, 37,500 fresh batches, fresh-sample x-axis; no decision-log
  entry for it. ε 0.05 and near-best exploration come after this queue.
- **Next:** Queue C2 order: CUDA gates (stops on any miss), Adam seeds 21 and 23, window 0,
  window 96, ε 0, heuristic chair, classifier head, reuse probe (runs reuse only if ≤ 3 h
  projected training), reuse arm; ALL_DONE ~tomorrow 15:30. Land W1024 seed 21 and depth 3
  (depth-8 decision), then every arm in `arms.json` vs the Adam base, replot, second seeds for
  winners, combined runs. Open: ε 0.05 / near-best design (needs a resume flag and a
  near-best picker); set-11 cap; stage-plan arms table update; os README next step.

## 2026-11-27/28 — M3 `specialist_explore` stage 5 `exploration arms`, Adam-base arms landed, styles tables, queue D
- **Did:** Queue C3–C5 finished on teapot (21:12 PST): Adam seeds 21 and 23, window 0, window
  96, ε 0, heuristic chair, classifier head, reuse 1 and depth 8 (added by Nate after depth 3
  lost). Each got heuristic and greedy at every checkpoint and the styles table at checkpoints
  35000/36250/37500. Review page (artifact `DugbiNLmcVv8oGs5EaU6sy`, built from
  `scratch/arms_review_template.html` + `scratch/arms_review_data.py`) now holds every Adam arm,
  with smoothed curves (score 5 checkpoints, loss 21 blocks of 100 updates; display only).
  Queue D launched 22:54 PST (`scratch/queue_d.sh`): styles at every checkpoint for the 11
  Adam-base nets, then seed 21 of chair and classifier head with heuristic, greedy and styles.
- **Results:** Arm minus the 3-seed base mean, end score = mean of the 3 end checkpoints,
  95% bootstrap CI over 1,000 dev deals (seed 22). One seed per arm; labels, not claims.

  | Arm | vs heuristic | vs greedy | vs styles | train h |
  |---|---|---|---|---|
  | Classifier head | +0.016 candidate | +0.006 tie | −0.004 tie [−0.012, +0.004] | 1.6 |
  | Chair | +0.033 candidate | +0.051 candidate | −0.022 loses [−0.031, −0.014] | 4.2 |
  | Window 0 | +0.002 tie | +0.012 candidate | −0.010 loses | 1.2 |
  | Depth 8 | −0.016 loses | +0.016 candidate | −0.009 loses | 1.9 |
  | Reuse 1 | +0.011 tie | −0.047 loses | −0.008 tie [−0.016, +0.000] | 1.9 |
  | Window 96 | −0.013 tie | +0.002 tie | −0.011 loses | 2.5 |
  | ε 0 | −0.013 tie | −0.023 loses | −0.008 loses | 1.6 |
  | Depth 3 | −0.007 tie | −0.017 loses | −0.017 loses | 1.4 |

  Base seed spread: 0.007 vs heuristic, 0.021 vs greedy, about 0.010 on styles. No arm beats
  the base on styles; 6 lose by 0.008–0.022. Chair wins per sample but costs 2.7× the hours.
  Styles setup check: every net played the same deals, seed and field net (seed-20 60M,
  checkpoint 18,750); base seed 20 ran at `a913b17`, the rest at `621afb9`, and the only eval
  change between them (head config) does not touch MSE nets.
- **Why:** Heuristic and greedy are single fixed opponents, so an arm can learn to exploit one
  style. The styles table seats heuristic, greedy and an older net together, which is closer to
  the deliverable (play against mixed humans). Chair is the clean example: trained against the
  heuristic, it beats both bots by the most and loses most on styles. So the styles table is
  the tiebreaker when the single-bot curves disagree, and it now gets a full curve (queue D).
- **Learned:** Paired arm comparison: every net plays the same deals, so the per-deal
  difference removes deal luck; the CI says nothing about training luck, which is what the
  3 base seeds and a second arm seed are for. Display smoothing: centered rolling mean whose
  window shrinks evenly at the ends, so the curve never shifts sideways; raw points stay faint
  underneath. `evaluate_checkpoints.py` runs one task per checkpoint × field and caps workers
  at the task count, so a 3-checkpoint styles table ran on 3 of 39 cores (~17 min per net);
  a full curve costs about the same wall time. Opponent quality matters (chair), but that is
  not expert iteration: ExIt imitates a search's moves, which belongs at `belief_search`.
- **Decided (Nate, 2026-11-28):** Styles tables go on the learning curves (every checkpoint,
  Adam nets). Second seeds (seed 21) for chair and classifier head. ε 0.05 and near-best
  exploration run once near-best is built.
- **Open questions:** Opponent mixing (heuristic + past checkpoints as training opponents) as a
  cheaper step than ExIt; does chair's styles loss mean it overfits the heuristic, or does it
  hold at seed 21? Does any arm's styles curve still rise at 37,500 when the base's has
  flattened? ε 0.05 / near-best design: resume from a plateaued checkpoint (decision log
  2026-11-22) or fresh from update 0 like the other arms.
- **Next:** Land queue D (styles curves ~3.3 h, then chair seed 21 ~5 h and classifier seed 21
  ~2.2 h; ALL_DONE ~09:15 PST): the 3 replayed end checkpoints must match C4 exactly; add a
  styles column to the page's learning curves. Plan the near-best picker as one piece with Nate.
  Finding entry for the Adam-arms run set in the decision log (offered, not written).
  `plot_arms.py --out-dir` for Adam repo plots (offered).

## 2026-11-28 — M3 `specialist_explore` stage 5 `exploration arms`, queue D/E landed, second seeds, final-combination page
- **Did:** Queue D finished 16:40 PST: styles at every checkpoint for the 11 Adam-base nets, then
  seed 21 of chair and classifier head (train, heuristic, greedy, styles curve). Queue E
  (`scratch/queue_e.sh`) ran reuse seed 21 after D, ALL_DONE 19:29 PST. Landed W1024 lr3e-4
  seed 21 from teapot (it had finished in queue 3b but was never copied). `arms_adam.json`
  `second_seed_run` set for chair, classifier and reuse. Review page v30 with a new
  `final.html` (final combination, setting by setting). Queue F launched 22:08 PST
  (`scratch/queue_f.sh`): window 0 seeds 21 and 23, same evals.
- **Results:** End score minus the 3-seed base mean, last 3 checkpoints, 95% bootstrap CI over
  1,000 dev deals (seed 22). Width rows against the RMSprop control.

  | Arm | Seed | vs heuristic | vs greedy | vs styles |
  |---|---|---|---|---|
  | W1024 lr3e-4 | 21 | +0.057 [+0.042, +0.071] | +0.023 [+0.011, +0.036] | – |
  | Chair | 21 | +0.052 [+0.036, +0.067] | +0.035 [+0.023, +0.047] | −0.014 [−0.023, −0.006] |
  | Classifier head | 21 | +0.008 [−0.006, +0.022] | −0.011 [−0.023, +0.001] | −0.005 [−0.013, +0.003] |
  | Reuse 1 | 21 | −0.014 [−0.029, +0.001] | −0.024 [−0.036, −0.013] | −0.014 [−0.021, −0.006] |

  Labels: chair WINNER (both seeds candidate on heuristic and greedy), loses styles on both.
  Classifier not a winner (seed 21 ties on all three). Reuse ties/loses on both seeds. W1024
  lr3e-4 repeats seed 20 (+0.062, +0.023), so the 1024 final stays on.
  Styles curves, arm minus base at updates 7,500 / 13,750 / 26,250 / 37,500: reuse seed 20
  +0.056 / +0.062 / +0.038 / −0.007, seed 21 +0.070 / +0.055 / +0.008 / −0.027; every other
  arm stays within about ±0.03 of the base throughout. Chair seed 21 trained about 7 h while
  another user loaded teapot (load ~51); its hours do not compare.
- **Why:** A second seed tests training luck, which the per-deal CI cannot see. Only an arm
  that passes twice is a winner, so seed-20 gaps near the base's seed spread (0.007 heuristic)
  are not trusted alone; the classifier's +0.016 was that case.
- **Learned:** Reuse (two passes per sample) speeds early learning and then caps it, on both
  seeds: it leads the styles table by +0.06 at 7,500 updates and ends below the base. Fits a
  net fitting its own recent samples harder (inference). It could suit a short budget, never
  the final. The styles table holds heuristic and greedy too, so chair's loss there is not
  explained by those two seats; the learned-net seat is the likely cause.
- **Decided (Nate, 2026-11-28):** Window 0 gets seeds 21 and 23; it goes in if all 3 seeds tie
  or beat the base on heuristic, styles and the nets table (drop the LSTM: decision-log entry
  then; nets added to the rule before its data, Nate). Chair
  goes in only if it holds on a learned-net table (decision log 2026-11-28). ε 0.05 is
  dropped (exploration is a small lever: ε 0 costs only 0.013–0.023). Near-best is forgone
  for this version (decision-log entry pending Nate's confirm of the revisit trigger).
  Classifier head and reuse are out.
- **Open questions:** Does the 28% window-0 speedup hold at width 1024, where the MLP share
  grows (2-minute probe)? 1024 vs 512 comparison at length L or at 120M. Checkpoint rule for
  the final (best on dev, or last).
- **Next:** Land queue F (~5.5 h, ALL_DONE about 03:30 PST). Plan the learned-net table piece
  in `evaluate_checkpoints.py` (3 net seats), its test, then run it on chair and base.

## 2026-11-29/30 — M3 `specialist_explore` stage 5 `exploration arms`, nets table, window 0 seeds, set 11 width check
- **Did:** Queue F (window 0 seeds 21, 23) and queue G (nets table: W1024 lr3e-4 s20, W512 lr3e-4
  s20 and the 300M control in the other seats, on the 3 Adam base seeds, chair s20/s21, window 0
  s20/21/23) landed. Arms page gained figure 1c (nets table, per seed). Queue H
  (`scratch/queue_h.sh`, teapot `stacker-bot-nets` at 53d3ba8): gates (649 passed, 1 skipped),
  a 2-minute probe (9,750 samples/s), then width 1024 + Adam 3e-4, base settings, seeds 20, 21,
  23 at 120M, each with heuristic, greedy, styles and nets. 08:33 → 23:28 PST, no FAIL.
  Real cost per seed: 3.9 h training, 1.0 h evals.
- **Results:** Arm minus the 3 Adam 512 base seeds' mean, last 3 checkpoints, 95% bootstrap CI
  over 1,000 dev deals (seed 22).

  | Run | Seed | vs heuristic | vs greedy | styles | nets |
  |---|---|---|---|---|---|
  | Window 0 | 20 | +0.002 tie | +0.012 cand. | −0.010 loses | −0.016 [−0.024, −0.008] loses |
  | Window 0 | 21 | +0.006 tie | −0.009 tie | +0.006 tie | +0.002 tie |
  | Window 0 | 23 | +0.009 tie | −0.023 loses | +0.003 tie | −0.016 loses |
  | Chair | 20 | +0.033 cand. | +0.051 cand. | −0.022 loses | −0.067 [−0.076, −0.057] loses |
  | Chair | 21 | +0.052 cand. | +0.035 cand. | −0.014 loses | −0.050 loses |
  | W1024 Adam | 20 | +0.016 [+0.002, +0.028] | +0.020 cand. | +0.013 cand. | +0.014 cand. |
  | W1024 Adam | 21 | +0.023 [+0.010, +0.037] | +0.011 tie | +0.017 cand. | +0.020 cand. |
  | W1024 Adam | 23 | +0.035 [+0.022, +0.048] | −0.021 loses | +0.019 cand. | +0.030 cand. |

- **Why:** The nets table tests play against learned opponents, which the deliverable faces;
  heuristic and greedy alone can reward a net tuned to simple bots. Set 11 compares the final
  config at both widths; with no arm winner, 512's side is the Adam base itself.
- **Learned:** Chair is the clearest case: best of any arm against heuristic and greedy, worst
  against learned nets. Training beside a fixed bot fits that bot (inference). Window 0 ties
  simple bots but loses to nets on 2 of 3 seeds, so history carries some value against learned
  play. Width 1024's gain under Adam is a quarter of its RMSprop gain (+0.016 to +0.035 vs
  +0.062 heuristic) but holds on every seed on heuristic, styles and nets. Greedy is the noisiest
  field: it splits 3 ways on W1024.
- **Decided (Nate, 2026-11-29/30):** Chair out, window 0 out, set 11 = base config at 1024 with
  no leave-one-out (decision log 2026-11-29). Width comparison at 120M; the 300M long run moves
  to the next stage. Width 1024 kept (decision log 2026-11-30). No teapot-hour cap for set 11
  (stage total about 74 h training against the 60 h placeholder).
- **Open questions:** Checkpoint rule for the final (best on dev, or last), set from the 300M
  curve. Is greedy worth keeping as a reported field? The set-11 verdicts come from
  `scratch/window0_verdicts.py` (gitignored); a committed producer is owed.
- **Next:** Stage outcome and stage-plan arms table with real hours; `/research-review` at the
  stage boundary (plus an `/ml-engineer` Mode 4 audit, since the stage changed model and
  pipeline code); then the 300M long run, pre-registration and confirm.

## 2026-12-01 — M3 `specialist_explore` stage 5 `exploration arms`, stage close
- **Did:** Stage-close review and `/ml-engineer` audit (fresh context), fixes for their findings
  (deal-index checks, nets self-seat guard, results folder reorg into `runs/` and `checks/`,
  M5/M6 and Adam mutations), paired width test (`scripts/width_paired.py`), decision-log
  Findings for every run set plus four corrections, tracker model page brought to the final
  config. Full suite 656 passed, 3 skipped; re-audit of the failed checks passes.
- **Results:** Set 11 paired by seed (W1024 sN − W512 sN, bootstrap over seeds then deals):
  heuristic +0.025 [+0.010, +0.041], greedy +0.003 [−0.029, +0.026], styles +0.017
  [+0.007, +0.025], nets +0.021 [+0.007, +0.034].
- **Learned:** Adam helps only at the higher rate (3e-4). Width 1024 gains about a quarter of
  its RMSprop gain under Adam, likely because Adam already raised the 512 base (inference).
  Chair beats simple bots and loses to learned nets. No other arm earned a place.
- **Decided (Nate, 2026-12-01):** Width 1024 kept, fields judged together with greedy least
  (decision log 2026-12-01). Final config: width 1024, Adam 3e-4, everything else at the base.
- **Open questions:** Styles verdicts lean on base seed 20: dropping it (`arms_adam_base2123`)
  flips 4 styles labels from loses to tie (depth 8, window 0 s20, window 96, ε 0) and one tie to
  candidate (window 0 s21). Nets labels do not change. Styles results are fragile; nets and
  heuristic carry the decisions. lr 3e-4 untuned at width 1024. Checkpoint rule for the final.
- **Next:** The 300M long run at the final config (sets L and the checkpoint rule), then
  pre-register with a W512 arm and confirm on seeds 0–2 and the sealed deals.

## 2026-12-01 — M7 `dashboard` (stackerbot.org), pieces 4–7
- **Did:** Piece 4 `net_bot.py` sidecar (encoder fingerprint, window read from the .onnx, error
  replies; seed 23 re-exported). Piece 5 `startNetBot` JS wrapper (lazy start, replies by id,
  rejects at once when the sidecar cannot answer, restart at most once per 10 s, fake Node
  sidecar for `npm test`). Piece 6 `models.json` entry `specialist-v0.1` (Nate's name), label
  "Specialist v0.1 · early training, not the final bot", 4-player only (server refuses it
  elsewhere, lobby hides it), greedy and random taken off the site, other sizes say bots are
  coming soon. Piece 7 `deploy.sh` ships `src/stacker`, `runs/web/` and builds the `web/net`
  venv; deploy from `web-net` launched, waiting on a live match.
- **Results:** Piece 4: 4,157/4,157 fixture decisions same move as torch through the running
  sidecar, 9 mutations caught; laptop median 0.5 ms a move. Piece 5: one 4-player hand on the
  real sidecar, 52 moves, 0 fallbacks; 5 mutations caught. Piece 6: `npm test` 34/34, `web/net`
  9 passed, 5 mutations caught.
- **Learned:** The first local hand on the real server fell back on every move after the first:
  the server keeps history in wire form and `sidecarMessage` converted it a second time. Every
  test passed because each one built history its own way (the piece 3 dump from engine objects,
  the piece 5 fake sidecar ignoring it). Tests at a boundary must feed what the real caller
  sends; the dump now mirrors the server and the fake sidecar rejects an unreadable history.
  Python run by a systemd service user cannot live in `/root` (uv's default).
- **Decided (Nate, 2026-12-01):** Agent name `specialist-v0.1` (M4's confirmed net becomes
  `specialist-v1`); site offers only served nets; non-4p tables humans only; deploy from
  `web-net` before the main merge, shipping the uncommitted client CSS edits. Software choices,
  no decision-log entries (research decisions only).
- **Open questions:** `/status` counts a table sitting between hands as playing, so an abandoned
  match can hold a deploy until its 30 min idle timeout. The "What the bot would play" panel now
  lists only `specialist-v0.1`, which has no `rank` and answers "no list"; give the net a `rank`
  (Q per move) or hide the panel. Leaderboard no longer reserves the names greedy and random.
- **Next:** Deploy finishes, probe hand on stackerbot.org, `journalctl` shows `net_bot ready`;
  then the stage gate (Nate plays a full 4-player hand vs the net), merge `web-net` into main,
  retire `web-app`.

## 2026-12-02 — M7 `dashboard` (stackerbot.org), hand strength, and a chaining weakness in specialist-v0.1
Software work plus an anecdotal finding. Web-app output is never evidence (plan §3): everything
below is a hypothesis for M5 `belief_search` and a possible expert-iteration (ExIt) milestone.
- **Did:** Built and deployed a blind hand-strength score (0–100) for the review and the editor.
  It is the mean best-Q at seat 0's first decision over 32 seeded openings, as a percentile
  against 1,000 random 4p hands (`web/server/strength.js`, ruler
  `web/strength/specialist-v0.1-4p.json`). It is on stackerbot.org from branch `web-review`,
  which merged `web-net` first. Nate flagged a hand the score called weak:
  3♣3♦3♥ 4♠4♣4♦ 5♠5♣5♦ 6♠6♣6♦ 2♥ (4p) scored 8/100. Probed why. Scripts are in
  `docs/probes/2026-12-02-chaining/` (run from the `stacker-bot-web-review` worktree):
  `sim-hand.mjs` compares scripted play with net play, `why.mjs` ranks the first move over the
  32 openings, `lead.mjs` ranks moves with the lead, and `rollout.mjs` compares Q with a rollout.
- **Results:** All results are for specialist-v0.1 (the seed-23 W1024 M3 net), with net
  opponents. Rollouts play on the sampled true deal, not a belief sample.
  - Playing out the hand, 300 deals:
    - Scripted plan (2♥ on any single, then the 12-card run): 1.83 points, first out 89%.
    - The net playing the seat: 0.97 points, first out 44%.
    - The net's own estimate: 0.23 points (8th percentile).
  - With the lead, the net ranks the 12-card run first of 302 moves, at Q 1.92.
  - 200 openings where a single was led to this hand (`rollout.mjs`, seed 11):

    | Move | Net Q | Rollout |
    |---|---|---|
    | 2♥ | 0.00 | 1.77 |
    | The net's choice | 0.17 | 1.00 |

    The net picks 2♥ in 49/200.
- **Learned (hypothesis, not tested):**
  - **The pattern: the net does not chain "spend the control card to take the lead" with "then
    go out".** It values the second move correctly once it holds the lead. It undervalues the
    first move, which looks costly on its own because it burns the top single.
  - **Second example**, from Nate's play on the site (not measured): with Q + 2 left at the end
    of a hand, the net plays the Q rather than the 2. Playing the 2 wins the trick and lets it
    lead the Q to go out.
  - **These are the cases we ran into.** They are likely not all the situations where the net
    acts wrong in this way.
  - **Suspected cause: rare situations get too little exploration under DMC.**
    - A move's Q is corrected only by returns from hands where that move was played.
    - In rare positions, the net seldom reaches the position and, at ε 0.01, seldom tries the
      alternative there. So it never sees which option is right.
    - A general rule learned from common positions ("don't spend the top single early") then
      carries over unchecked.
  - **Untested alternative:** the net may misjudge whether the top card actually wins the trick
    under pass-lock, not only the value of leading after it.
- **Why search and ExIt fit:**
  - The net already plays the follow-up correctly. So a one-move search that rolls out with the
    net finds the plan; the table above is a crude version of that.
  - Belief search (M5) does this over deals consistent with what the seat has seen.
  - ExIt trains the net toward the search's values, so the fix stays in the net without search
    at run time. It improves step by step, because each better net improves the next search.
  - **Limit:** search can only bring back what the net already plays correctly downstream.
    Chains with several wrong steps need repeated rounds.
- **Decided (Nate, 2026-12-02):** Nothing changes now: no targeted fine-tuning on these hands,
  and M4 stays as planned. ExIt is not in the plan. If M5 shows a search gain, ExIt would be its
  own milestone with a decision-log entry.
- **Open questions:**
  - Measure the Q + 2 case with `rollout.mjs`.
  - Collect a probe set of known failure positions, scored by rollout, and track it per
    checkpoint (diagnostic only). The 300M long run may close some of them.
  - How often these positions occur, and what they cost on the sealed deals.
  - Whether a higher ε, or starting training from rare positions, is a cheaper fix for the same
    cause.
  - The strength score shows the net's own estimate, so it inherits this weakness. Consider
    relabeling it "the bot's read of this hand".
- **Next:** The ExIt/M5 window references this entry. Before deploying from `web-net` again,
  merge `web-review` into it, or the hand-strength feature is lost.

## 2026-12-02 — M4 `specialist` stage 2 `exploitability rung`, known answer and budget probe
- **Did:** BR known-answer check vs greedy on teapot (3M samples, seed 33); M3 re-scored vs
  random and greedy; `scripts/br_known_answer.py`. Budget probe (piece 3) for the BR vs M3 nets
  and vs heuristic. Reviewed the earlier throughput findings, found the BR's frozen net was
  loaded once per actor, and shared it (`a3506fd`); re-probed.
- **Results:** Known answer passes: gap over M3 +0.151 [+0.133, +0.169], flat after 1M.
  BR vs M3 nets 798 → 1,543 samples/s with the shared frozen net (×1.93); vs heuristic 1,082.
- **Learned:**
  - Any net read by many actor processes must be one shared-memory copy on teapot, frozen nets
    included: private copies of a W1024 net do not fit in a 6-core L3 group (2026-11-12
    Finding, now hit a second time).
  - My earlier speed-up claims were wrong: more actors added nothing in M3 self-play, and the
    built fast actor ran slower (×0.63–0.86), so neither is a lever without a new measurement.
  - A best-response hand pays for 4 net seats and keeps 1 seat's samples, so its ceiling is
    about self-play ÷ 4.
- **Decided (Nate, 2026-12-02):** Share the frozen net. Dev BR to 20M, not 120M (decision log).
- **Confirmed:** alternated repeats on teapot reproduce it (833–836 vs 1,535–1,597, ×1.89);
  pinned to one cache group ×1.50; 36 actors add nothing; no effect on the laptop.
- **Open questions:** Pinned shared actors run at 101 samples/s each, unpinned at 65. Tested
  2026-12-03 (24 actors on CPUs 0–23, one thread per physical core, alternated ×2, GPU 1, box
  shared at load 4): 1,458 · 1,489 pinned vs 1,383 · 1,419 unpinned, +5%. Not the ×1.5; SMT
  sharing is not the main cause. Runs stay unpinned (`results/specialist/checks/br_pin_probes_teapot.json`). The remaining ~25% gap to self-play ÷ 4 is unexplained. Heuristic BR (1,082/s) has
  no net to share; its cost is the heuristic's Python per move.
- **Next:** The 20M dev BR on teapot (Nate's yes).

## 2026-12-03 — M4 `specialist` stage 2 `exploitability rung`, dev BR and the BR budget
- **Did:** Pinning probe (24 actors on physical cores vs unpinned, alternated ×2). Dev BR to 20M
  vs the M3 net on teapot GPU 1 (seed 33, 10:40–14:35 PST, 1,432 samples/s), beside Nate's M5
  eval on GPU 0. Scored every 2M checkpoint vs the M3 net field on the dev deals as it landed.
  Added tab 7 (curve + table) to the Exploration Arms Review artifact.
- **Results:** Pinning +5%, runs stay unpinned. Dev BR edge flat after about 8M: +0.0135 mean
  over 8–20M, points swing 0 to +0.027, about ±0.016 each; 3 of 10 trained points clear 0.
- **Learned:**
  - The M3 net is about 10× harder to exploit than greedy for this BR (+0.013 vs +0.151).
  - Single checkpoint CIs mislead on a flat curve: 10M looked like a real climb, 12M undid it.
    Read the run of points, not one point.
  - `evaluate_checkpoints.py` parallelizes per (checkpoint, field), so scoring one checkpoint at
    a time uses one worker (about 20 min each), whatever `--workers` says.
- **Decided (Nate, 2026-12-03):** BR budget 20M for all 6 confirm BRs (decision log).
- **Open questions:** The heuristic BR's own curve is unmeasured; it may flatten later than the
  specialist's. Stage 3 BR cost is about 27 h (both BR kinds), not the stage plan's 6.5 h.
- **Next:** Stage 3 pre-registration with Nate.

## 2026-12-03/05 — M5 `belief_search` stages 1–2 `sampler and pimc`, `fan-out`, pause
Exploration on the dev net (W1024 Adam 3e-4 seed 20, ckpt 93750) and dev deals (seed 22) only.
- **Did:** Fixed the rollout tie rule (ties to the net's Q, 335a874); re-ran k=1/4 on 1,000 deals
  and k=16 on 300. Stage 2: chunked rollouts (cap 1,024 per batch), workers spread over both
  GPUs, a paired-compare script, a 2-deal k=64 probe, then k=64 on deals 0–299 (6 workers, 3 per
  GPU, beside M4 BR training, with a guard that would kill the eval if GPU 0 passed 23,800 MiB).
  Curve plot `results/belief_search/runs/<dev run>/belief_search_curve.png`.
- **Results (search minus raw net, deals 0–299, 95% CI):** k=1 −0.106 [−0.138, −0.075], k=4
  −0.160 [−0.194, −0.127], k=16 −0.072 [−0.104, −0.038], k=64 −0.014 [−0.048, +0.019]. Paired:
  k4 − k1 −0.046 (1,000 deals), k16 − k4 +0.088, k64 − k16 +0.058 [+0.020, +0.095]. Net-move
  agreement 80.5 / 68.1 / 65.0 / 66.5%; k=64's choice is in the net's top 8 on 99.0% of turns.
  Cost grows linearly with k: 85 worker-seconds per deal at k=64.
- **Learned:**
  - With whole-number rollout scores, ties are common at small k; the tie rule decides whether
    search improves on the net or overrides it at random (−0.48 vs −0.12 at k=1).
  - The curve dips before it climbs: k=4 leaves the net more often but cannot yet tell real gains
    from lucky ones (winner's curse, inference). Noise explains most of the loss; search reaches
    the net at k=64 but does not beat it.
  - A 2-deal probe gets time per deal right (85 s predicted and measured) but not peak GPU memory
    (7.2 GB probed, 10.4 GB real): the largest turns are rare.
  - The eval writes nothing until it ends; an 84-minute run that crashes keeps nothing.
- **Decided (Nate, 2026-12-05):** M5 pauses; stage 3 waits for the M4 net analysis (decision log
  2026-12-05). No k=256.
- **Open questions (for the M4 net analysis, then M5 stage 3):**
  - How accurate is the net's Q as a value estimate (calibration of Q against realized points)?
    Depth-limited rollouts lean on it.
  - How reliable is the net's move ranking, especially where it is weak? Top-8 pruning leans on it.
  - Where does the net go wrong: which phases, hand shapes, legal-move counts? The chaining
    pattern (2026-12-02) is one; how common is it on dev deals?
  - When search departs from the net, does it lose on close calls or confident ones? Needs
    per-turn logging (chosen move, net move, both values, deal).
  - Does the dev net's search curve transfer to the M4 confirm specialists?
- **Next:** M4 net analysis (window `m4.5`), then M5 stage 3 with Nate.

## 2026-12-03/06 — M4 `specialist` stage 3 `pre-register, confirm, ladder`
- **Did:** Pre-registered the confirm (2026-12-03, clarified 12-04); built `train_dmc --confirm` (11f64a5) and `evaluate_checkpoints --confirm` (a116621); ran the queue on teapot: W1024 and W512 × seeds 0–2 to 300M, then a specialist BR and a heuristic BR per W1024 net (BR seeds 30–32, 20M); scored all 12 final checkpoints once on the first 1,000 sealed deals. Results in the tracker artifact tab "8 · Confirm".
- **Results:** Ladder pass at every seed: random +1.112, greedy +0.865, heuristic +0.256 (± sd 0.006 / 0.013 / 0.010). Rung 4 pass: +0.593, +0.578, +0.551; specialist BR edge −0.016 / +0.004 / +0.012, all CIs covering 0. Width no loss, no gain: heuristic −0.010 [−0.023, +0.003], styles +0.005, nets +0.012 [+0.001, +0.023]. About 75 teapot hours of 75 estimated (sealed scoring 6.3 h summed, not 1–2 h).
- **Learned:**
  - The dev width gain (+0.025 at 120M) did not hold at 300M on test seeds: a dev-only arm choice would have kept a 2.5× cost for nothing. The W512 arm earned its 12 h.
  - A 20M BR exploits the heuristic by about +0.57 but the specialist by about 0: at this BR budget, the specialist has no weakness a single learner finds.
  - Real teapot rate ran about 6% under the 2-minute probe on a shared box.
- **Decided (Nate):** pre-registration and its clarification (decision log 2026-12-03, 12-04).
- **Open questions:**
  - Final width (W1024 vs W512) for M5, the analysis and the dashboard: Nate's judgment call, to log.
  - Is the specialist's near-zero exploitability a BR-budget limit? Only a longer or stronger BR answers that; rung 4 claims 20M only.
  - The confirm summary tables come from a scratch script (no committed producer, Nate's call).
- **Next:** Phase boundary: `/research-review` walk and the `/ml-engineer` Mode 4 audit; then the width judgment call, then `specialist_analysis`.

## 2026-12-06 — M4 `specialist` phase-boundary review: PASS
- **Did:** `/research-review` walk with Nate on all three M4 stages, plus a fresh-context `/ml-engineer` Mode 4 audit (gates 674 passed, 3 CUDA skips; known-answer, mutation, claim→run, ablation, readability all pass). Fixed the three mistakes: confirm results uncommitted (73e57ef), no committed producer of the summary tables (`scripts/summarize_confirm_specialist.py`, 9c0a587, rerun byte-identical; decision-log Reference corrected), stale `model/main` (Model page version 72). Ran the BR label-shuffle control (Q3; 01e7556, a3bc808).
- **Results:** BR label-shuffle control, BR of the M3 W1024 seed-20 net vs 3 greedy seats, returns shuffled in every batch, 313 updates (about 1M samples), dev seed 34, laptop, 1,000 dev deals (seed 22): gap vs the base net −1.645 [−1.664, −1.626] (shuffled BR edge −0.746, base +0.900); the real BR at 313 updates gained +0.131. Pass (CI high < +0.1125). `results/specialist/checks/br_label_shuffle.json`.
- **Learned:**
  - Shuffled returns do not merely fail to gain: the BR unlearns toward chance-like play (inference; random vs greedy not scored on these deals). The BR's gains come from the real returns, not from the sample path's wiring.
  - The eval probe timed one field only; the heuristic and mixed fields are slower per deal, so sealed scoring took 6.3 h summed against 1–2 h estimated.
- **Decided (Nate):** decision log 2026-12-06: the eval probe times every field (Q2); W1024 is the final config, W512 the fallback (Q4, judgment call); the M3 post-hoc width Correction is closed by the pre-registered confirm (Q5).
- **Review answers:**
  - Q1, is rung 4 only a weak search? Partly answered: the dev BR curve is flat from about 8M to 20M (+0.0135, CI ±0.016), so rung 4's +0.58 margin is not a short-budget artifact for this BR method. One curve, one seed, one net; a stronger BR (e.g. with search) is untested. Claim wording from here on: "no exploit found by a 20M DMC BR".
  - Q3: answered by the control above.
- **Gaps carried (not blocking):**
  - `results/specialist/checks/br_loss_scale.json` was produced from a dirty tree (`uncommitted_changes: true`); its gate passed at 0.847.
  - Seed-0 specialist BR CI is borderline: the audit's bootstrap gave [−0.0320, +0.0000], the summary [−0.0315, +0.0005]. Reported as "covers 0"; the reading does not change.
  - The Model page's `fixed` draw line still says "on dev deals" for the BR score; fix at the next `model/main` rewrite.
- **Open questions:** Does a stronger best response (search-based, or longer than 20M) find an exploit? Deferred; not in M4's claim.
- **Next:** `specialist_analysis` (M4.5) on the W1024 confirm nets and the dev net, then M5 stage 3.

## 2026-12-05/07 — M4.5 `specialist_analysis` stage 1 `decision table`
- **Did:** Built the decision table (one row per decision: position, choice, pattern, Q per legal move, final points) in `stacker.decision_table` and `scripts/build_decision_table.py`; copied the six confirm nets and the dev net from teapot (sha256 match, the BR queue untouched); built 1,000-dev-deal tables (seed 22, agent in all four seats) for the 7 nets and the heuristic, plus the site rows. Commits b2a081c … ed96979.
- **Results:** heuristic 40,645 rows; nets 41,994–42,916 each; site 9,862 rows from 683 hands. Stage check passes: every row of all 8 tables matches a plain `play_out` replay, and on every turn with a choice the net plays its best-Q move. Every site move is legal in the Python engine, every hand's replayed points match, and 29 away seat-hands and 6,085 choices kept equal the census. Full suite 683 passed, 3 skipped. Build about 22 min, check about 14 min, laptop.
- **Learned:**
  - The Python and web engines agree on 683 human hands: same legal moves, same legal-move order (the away count matches the JS census), same points.
  - Per deal, W1024 costs about 3–4× W512 to play on the laptop; the heuristic costs as much as a W1024 net.
- **Decided (Nate):** decision log 2026-12-07: forced turns get Q; away seat-hands dropped; cards left in absolute seat order.
- **Open questions:** none new.
- **Next:** plan stage 2 (style: N1, N2, N5, N6).

## 2026-12-07 — M6 `generalist` spec walk (no code)
- **Did:** Specced M6 with /ml-engineer, one decision at a time, transformer basics first (tokens, attention, CLS, seat and global tokens, padding masks). Two explainer artifacts. Shelved Zhou 2022, Schmitt 2018, Rusu 2016, DouZero+ 2022; updated the Sudhakar 2025 and Patwa 2026 notes (App. B, C). Wrote 17 decision-log entries (titles start "M6"), `docs/stage-plans/generalist_explore.md` (5 explore stages, then confirm), the `generalist_explore` manifest slug, and the tracker M6 tab. Checked the plan against `llm_play`.
- **Results:** none (no runs). Planning inputs: moves per heuristic hand 32 / 41 / 48 / 79 / 86 / 102 (3p1d … 8p2d), giving the config mix 28 / 22 / 19 / 11.5 / 10.5 / 9%.
- **Learned:**
  - Window 15 was tested in M3 (my earlier claim that it wasn't was wrong): window 96 tied it vs heuristic and greedy and lost on nets at 1.6× the hours (2026-11-29 Finding, sets 5–9). The whole-hand arm is kept as a 2-deck / attention-extraction test; expect a tie on 4p1d.
  - Zhou 2022: Deep Sets extrapolate better than attention on most tasks. Dropping Deep Sets is the project's choice, not a sourced one.
  - Kickstarting evidence (Schmitt) is actor-critic with a PBT-tuned weight; Rusu is supervised distillation; DouZero+'s card prediction is a separate input model. None tests our exact processes, so each is an arm against vanilla.
  - The 2026-12-06 LLM arm's training data ("specialist decisions across configs") doesn't exist: the specialist plays 4p1d only.
- **Decided (Nate):** decision log 2026-12-07 M6 entries: scope (3 arms, report-only, no per-config specialists, plan §5/§10 reopened); MLP arms; tokens; history arm; processes 1–3; size and lr grid; T5 deferred to stage 4; slug; batching + padding-invariance gate; AdamW; throughput floor; config mix; 600M cap; warm start / teacher; eval + heuristic > greedy check; no hour cap; no ExIt; LLM arm open until `llm_play` finishes, rules prompt covers all six configs.
- **Open questions:**
  - T5: pre-LN vs GTrXL, deep dive at stage 4.
  - Kickstart τ needs a probe.
  - LLM arm and its teacher, after `llm_play`.
  - Nate amends plan §5 M6 and §10.
- **Next:** stage 1 `mixed-config DMC`, piece 1: the config draw per hand.

## 2026-12-07 — M4.5 `specialist_analysis` stage 2 `style`
- **Did:** Built the style analysis on 1,000 dev deals (seed 22), choices only (2+ legal moves): `stacker.style_profiles` (pattern labels, phase bins, ranks played, deal-bootstrap share CI and paired gap CI) and `scripts/plot_style_profiles.py` with three modes: `heuristic` (N1 pattern shares + per-play situation figures with the paired net − heuristic gap, N2 card timing, gap summary), `widths` (N6, W1024 vs W512), `seeds` (N5). N5 also needed `seed_agreement_rows` and `scripts/build_seed_agreement.py`: the dev net plays, and the dev net plus W1024 seeds 0–2 each score the same position. Commits ebd3d81, 5ec324f, 93a6b17, 73fa1dc, 60beab7.
- **Results** (diagnostic only; dev deals; the site copy is never evidence; no claims about the confirm nets):
  - N1, leads: the net's mix matches the heuristic (single 36 / 36%, pair 25 / 24%, run 31 / 32%). The site leads fewer singles (31%) and more pairs (30%).
  - N1, follows: the net passes 31% of choices, the heuristic 44%, the site 30%. The difference is late in the hand: with 1–3 own cards and the nearest rival on 4–13, the net plays a single where the heuristic passes (+56 to +61 pts single, −38 to −42 pass, CIs clear 0). The heuristic's n in those cells is small (41–241). 153 of 312 net − heuristic gap cells clear 0.
  - N2: the net plays 2s latest (mean 6.99 cards left vs heuristic 7.72, CIs apart) and holds aces longer (7.93 vs 8.57). It plays 3s earlier (10.42 vs 10.83). The site's 2s (6.93) sit with the net. Dropping the site's top player (40.7% of site choices) barely moves any site share or timing.
  - N6: W1024 and W512 play almost alike: 31 of 312 gap cells clear 0, all under 7 pts. The largest is +7 for W1024 on pair leads at own 1–3 / rival 1. Card timing is nearly identical; W1024 holds K and A slightly longer.
  - N5: every pair of the 4 nets agrees on 69.5–70.1% of choices (chance 25.3%); the dev net agrees with the seeds as often as they agree with each other. Agreement falls from 88% at 2 legal moves to 47% at 17+, rises from 55% on early leads to 89–92% with 1–3 cards, and goes from 38–45% when the dev net's top-2 Q margin is smallest to 97–98% when it is largest (≥ 0.22). The seeds disagree mainly where the dev net's two best moves score almost the same.
  - Build 375 s laptop; dev self-agreement 28,013 / 28,013; replay equals the stage 1 table 42,252 / 42,252. Full suite 709 passed, 3 skipped.
- **Learned:**
  - A share as a ratio of sums, bootstrapped over whole deals: one deal's cards shape all of its choices, so rows are not independent draws. A paired gap reuses the same resampled deals for both agents, so deal luck cancels out.
  - Chance agreement is the mean of 1/K over rows, not 1 over the mean K. Mixing 2-move and 20-move turns makes these very different.
  - Binning by one net's margin selects that net's near-coin-flips, so its own pairs read lower in the closest bin (38% vs 45%). That is a selection effect, not lower consistency.
- **Decided (Nate):** in the stage plan, 2026-12-07: own-cards 1 merged into 1–3; the per-play situation figures replace the pressure map; the site gets a second bar without its top player rather than dropping them; N5 bins are legal moves 2 / 3–4 / 5–8 / 9–16 / 17+ and margin quintiles. No decision-log entries.
- **Open questions:**
  - Does the late-hand "play a single, don't pass" habit win points, or is it a net error? This is a stage 3 value question.
  - Are close-call disagreements between seeds between moves of truly equal value (harmless) or between moves one seed misjudges? Stage 3 reliability (N3, A2) can tell.
  - Should the gap summary rank gaps by the CI edge nearest 0? Not answered.
- **Next:** plan stage 3 (value and ranking: N3, A2, A3).

## 2026-12-07 — Long-term plan reorg (planning sitting, no code)
- **Did:** Read the plan, manifest, decision log, stage plans and tracker against each other; Nate ranked aims and set the order (decision log 2026-12-07, long-term order). Updated plan §0/§1/§5/§10, the manifest slug map (Phase A row, `llm_tune` candidate, M7 row, header), status lines in `generalist_explore.md` (on hold) and `belief_search.md` (paused), the os project README, and the tracker (meta, M4.6, M5, M6, M7, new Review and Phase A stages; ticks untouched).
- **State at the sitting:** M4.5 stages 1–3 done, stage 4 unplanned. M4.6: Sonnet vs heuristic −0.002 [−0.061, +0.057]; Qwen3-8B untuned vs heuristic −0.538 [−0.576, −0.498]; Sonnet vs specialist running. M5 paused after stage 2.
- **Next:** finish M4.5 stage 4 and M4.6 in parallel, then the review point.

## 2026-12-08 — M4.6 `llm_play` stages 2–3 closed
- **Did:** Sonnet (`claude -p`, $0) and untuned Qwen3-8B (vLLM on one teapot 4090, thinking off) each played 144 dev deals (seed 10) on every ladder rung, 1v3 paired. Built `vllm_complete` (stdlib POST, reply schema enforced, 1,024-token cap) and `evaluate_llm.py --model`. Merged `llm_play` into main (`bad214d`, full suite 681 passed).
- **Results:** Sonnet: random +0.92, greedy +0.56, heuristic −0.00 [−0.06, +0.06], specialist −0.27 [−0.32, −0.22], 0 fallbacks in 16,945 calls. Qwen3-8B: random +0.65, greedy −0.19, heuristic −0.54, fallback < 0.1%. Order: specialist > Sonnet ≈ heuristic > greedy > Qwen > random (decision log 2026-12-08 Finding).
- **Learned:** An untuned 8B model follows the format (near-zero fallbacks) but plays below the one-line greedy bot: it leads its highest cards early and misreads who has passed. A reply without a token cap can run away inside its reasoning text; the cap turns that into a counted fallback.
- **Open:** M6 Qwen fine-tuning arm (promise criterion met, yet below greedy), `llm_tune`, and the stage 4 live LLM opponent: all go to the joint review. The paired Sonnet − Qwen gap needs a committed `--compare` script before it is quoted.
- **Next:** finish M4.5 `specialist_analysis`, then the joint review.

## 2026-12-08 — M4.5 `specialist_analysis` stage 3 + headroom closed
- **Did:** Stage 3 (4c5a231): N3 calibration, real-deal playouts (self 1,000 dev deals, heuristic 500 × 4), opening-strength add-on. Headroom: H1 skill ladder (27b36fb), H2 agency by hand strength (ead67e7), H3 hindsight headroom (d383e66). A2/A3 rebuilt as their own scripts with a stricter A3 flag rule; old copies removed (a4908da). Stage check passed; full suite 722 passed, 3 skipped.
- **Results** (diagnostic, dev deals): nothing built beats the net by more than about 0.014 per hand; rank 1 beats every lower rank; 0 error cells (both-fields rule); vs heuristics 1.00 points per hand against a fair 0.75.
- **Learned:**
  - A max picked in hindsight is inflated by luck, and summed one-decision swaps overlap, so H3 can pass the 2-point maximum. Means of (alternative − chosen) are unbiased: both moves meet the same hidden cards.
  - With about 190 cells per field, one-field flags at 95% are expected by chance; requiring both fields guards against that.
  - A2/A3 were rebuilt without first checking they already existed; the rebuild served as a replication.
- **Open questions:** does the net mis-plan across moves (the "connection between hands")? Does it fail in rare situations that the ≥ 100-decision rule skips? Tracker `active` is stale.
- **Next:** R1 and R2 (minutes), then plan the endgame two-move swap (stage 4 rescope).

## 2026-12-08 — M4.5 `specialist_analysis` stage 4: rare cells (R1, R2) and missed sure wins
- **Did:** Styles field playouts (1,000 dev deals × 4 seatings; net in one seat, styles table in three: heuristic, greedy, 60M seed-20 net), 34,455 choices, 10,232 s laptop. `build_rare_cells.py` (R1 gaps, R2 Q honesty) over self / heuristic / styles. `build_sure_wins.py`: sure-win spots (net lead, ≤ 6 cards, a line of unbeatable plays exists, and some legal lead would lose it), replayed per field. Fast `cannot_be_beaten` builds only beater shapes (one call was 24 s with 39 unseen cards via `legal_plays`; 3 deals now 0.6 s). Commit 8d34705 plus this sitting's results commit.
- **Results** (diagnostic, dev deals seed 22):
  - R1, negative: in rare cells (under 100 self-play decisions) the alternative scores 0.34–0.43 points *below* the net's choice; rare − common is below 0 in all 3 fields for both gaps (rank 2 − rank 1, pass swap). No weakness, no outright error.
  - R2, negative: Q's squared error is lower in rare cells (rare − common −0.06 to −0.18). Side finding: Q runs low against weaker fields (common-cell bias points − Q: self +0.01, heuristic +0.14, styles +0.27).
  - Sure wins: miss rate 7.8% [6.3, 9.4] self (95 of 1,217), 15.1% [12.3, 18.0] heuristic (121 of 799), 9.8% [8.4, 11.1] styles (214 of 2,189): the pre-set rule calls it a confirmed error. Cost is near zero: 0.0 / 0.5 / 0.8 points per 1,000 net seat-games; 2 of 430 misses lost a place. Replayed leads = playout run moves on every checked spot.
  - Full suite 742 passed, 3 skipped.
- **Learned:**
  - `legal_plays` on a large pooled hand explodes (3.5M plays from 39 cards, nearly all runs): a lead can only be beaten by a bomb or a same-shape play, so only those need building.
  - A spot where no lead can miss (one card left) only adds certain hits; counting it would pull the miss rate down.
  - The net gambles late in the hand (e.g. leads a low card before its unbeatable 2), and rivals almost never punish it. A confirmed error in rate, not in points.
  - Rare-by-bins is not "unusual hand": the coarse A3 grid may hide true oddities.
- **Decided (Nate):** a spot counts only when some legal lead would miss (2026-12-08, this sitting).
- **Open questions:**
  - Does the sure-win gamble cost points against stronger or exploitative players (humans online)?
  - Nate's leads: risky top leads (2♦ with 2♥ out), not blocking a rival near out, bomb use, bomb-hand value (T1–T4, planned, not approved).
  - Q too low vs weaker fields: does it change choices or only the scale?
- **Next:** discuss next-step options (T1–T4, other tests, stage 4 close and the joint review).

## 2026-12-08 — M4.5 `specialist_analysis`: behavior tests T1–T5, error search closed
- **Did:** Five pre-set behavior tests on dev deals (seed 22), self / heuristic / styles fields, gaps paired at the same decision: T1 risky leads, T2 blocking, T3 bomb use, T4 bomb-hand value, T5 pattern bias. Code split into `scripts/error_tests/` (one module per test, plus replay, report, CLI) with tests in `tests/error_tests/`; earlier error tests (sure wins, rare cells, error cells, rank value) moved in too. csv byte-identical to before the split; full suite 748 passed, 3 skipped. Figures in `results/specialist_analysis/error_tests/behavior_tests/`. Commit daa0f3a.
- **Why:** Nate's suspected habits were the last named candidates for a systematic error. A rate says whether the net does something; only the paired gap (alternative − chosen, same deal, same hidden cards) says whether it costs points.
- **Results** (diagnostic, not evidence):
  - T1, negative: risky leads are its normal play (52–69% of spots); the top-Q safe lead scores 0.32–0.33 less in every field.
  - T2, negative: the net blocks less than every other player (near − far pass rate −0.05 self vs heuristic −0.34, 60M −0.20, site people −0.13), yet its passes beat its best play by 0.08–0.16 (self, styles). When likely second, racing beats blocking.
  - T3: holding a bomb back is right (−0.25 to −0.31). Spending is field-specific, heuristic only: +0.30 [+0.02, +0.57], n = 44; likely chance among ~40 gap rows, and about 0.007 points per hand even if real.
  - T4, negative: no Q bias on bomb hands (+0.01, −0.00, +0.07; all CIs cross 0).
  - T5: no shift in both fields; 5 of 22 shifts clear 0 in one field only.
- **Section summary (stages 3–4 + T1–T5):** no systematic points-losing error found at a resolution of about 0.01–0.03 points per hand against bot fields. One confirmed rate error (missed sure wins, 8–15%) costs about 0 points because bots do not punish it. Headroom from fixing habits looks small; this agrees with M5 search not beating the net.
- **Learned:**
  - A habit that differs from people (light blocking) is not an error unless the gap says so; with 2/1/0/0 scoring, racing for second beats blocking.
  - With ~40 gap checks at 95%, about 2 clear 0 by chance; a lone one-field flag on a small n is the expected shape of noise.
  - Limits: alternatives are the net's own top-Q moves, playouts continue with the current policies, and every field is bots.
- **Open:**
  - Axis labels wrong in `blocking.png` (near − far rows are share differences) and `bomb_hand_value.png` (bias differences); fix in `report.py`.
  - T3 spent vs heuristic: real or chance? More deals would settle it.
  - Do the gambles and light blocking cost points against punishing players (humans, exploit bots)?
  - T1–T5 pre-set rules: decision-log entry not yet written.
- **Next:** phase-boundary research review, then choose between architecture changes and more analysis.


## 2026-12-08 — M4.5 `specialist_analysis`: review fixes, pooled verdicts, seed checks (corrects the T1–T5 entry)
- **Did:** Fresh-context research review of stages 3–4; fixed: verdicts no longer read the heuristic agent's pass-rate row as the heuristic field (M2; it was the bug, the verdicts did not change); one axis unit per panel (M1); per-hand columns and 80% MDE (M3); small-n flag (N4); pooled T1–T3 rows bootstrapped by deal (Q1); new `scripts/error_tests/seed_checks.py` (Q2). Per-field CIs unchanged.
- **Corrections to the T1–T5 entry:**
  - Claim restated: no one-move deviation gains more than about 0.015 points per hand in any cell, against bot fields (was "0.01–0.03").
  - T4 and T5 test Q calibration (playout − Q), not points lost.
  - Oracle scope: one move changed, then every seat plays on with its current policy; bot fields only.
  - T2 wording: in the heuristic field the net's near − far pass rate is −0.202, about the 60M net's −0.201; it is the self and styles fields where the net blocks least (−0.05). The heuristic-field gap with the rival on 1 card has n = 11.
  - T5 single-field rows clearing 0: follow single heuristic +0.028, lead multi-run styles +0.113, lead pair styles +0.023. Unresolved, not errors.
  - Provenance: results came from a dirty tree; replays at b5a7b83, self and heuristic playouts at 60beab7.
- **Results:** pooled T1–T3: no gap clears 0. Seed checks: seeds 0–2 disagree with the dev net on 30–32% of choices, and their moves score no better there (all 9 gaps ≤ +0.005, none above 0): the disagreements are near-ties, not a better policy the dev net misses. Q margin tracks the playout gap; at margins ≥ 0.3 Q overstates the loss vs weaker fields (styles −0.62 vs −0.78).
- **Next:** finish the stage; new window for the review check and the next-steps plan.

## 2026-12-11 — `specialist_levers` stage 2c: oracle arms, eval-path check, cheating search
- **Did:**
  - Oracle-all arm (seed 20, 120M samples, W512 Adam 3e-4): the specialist trained with the true owner of every unseen card appended to its state (block B_R, 104 × 8). End checkpoint vs control seeds 20/21/23 on 1,000 dev deals: heuristic +0.005 (tie), greedy +0.002 (tie), styles −0.011 (loses), nets −0.018 (loses). No play gain, so oracle-2s, oracle-ak and oracle-low were not run. Results in `results/specialist_explore/arms_oracle*`; commit e8b45dc.
  - Eval-path check (`scripts/oracle_arms/eval_path.py`, `run_eval_path.py`): per decision, the played move's Q vs the seat's final points (squared error) for the base net, the oracle net with the true block, and the oracle net with a fake block (hidden cards re-dealt by count). 200 dev deals seed 22, run once with each net playing every seat. Commits e8b45dc, c556a11.
  - Cheating search check (`scripts/oracle_arms/cheating_search.py`, `run_cheating_search.py`): a player that sees every hand, takes the specialist's top 3 moves by Q, plays the hand out after each with the specialist in every seat, and plays the best. Scored against the greedy specialist in the same seat, 4 rotations per deal, 200 dev deals seed 22. Then repeated against a noisy field that plays its 2nd or 3rd best move with probability ε, while the search's playouts still assume the greedy net. Commits 7303c16, 1b4ef46, 76bee3c, 0a0810a.
- **Why:** the owner probe showed the specialist barely knows where the hidden cards are. The oracle arm asked whether knowing them would make it play better if it learned to use them; the eval-path check asked whether the oracle net was actually using the block at eval; the cheating search asked what the same knowledge is worth to a player that plans with it, which bounds what `belief_search` could gain.
- **Results** (dev deals, diagnostic, not evidence):
  - Eval path, base plays: MSE base 0.290, oracle true 0.287, oracle fake 0.314; true − fake −0.027 [−0.034, −0.020].
  - Eval path, oracle plays: base 0.291, oracle true 0.270, oracle fake 0.304; true − base −0.022 [−0.030, −0.013]; true − fake −0.034 [−0.043, −0.027]. The block reaches the net and sharpens its value estimate by about 7%, but play does not improve.
  - Cheating search − specialist, points per hand (fair share 0.75):

    | Field noise ε | Gap | 95% CI | Overrides of the top move |
    |---|---|---|---|
    | 0 (playouts exact) | +0.544 | [+0.505, +0.583] | 6.3% |
    | 0.1 | +0.286 | [+0.241, +0.334] | 8.2% |
    | 0.25 | +0.108 | [+0.060, +0.155] | 10.1% |

    Pre-set reading rule (+0.05): "large" at every ε. Null check: with k = 1 the gap is exactly 0 on all 20 deals tried. At ε = 0, 191 of 200 deals gain and none lose.
- **Learned:**
  - Better information in the input does not mean better play: the oracle net predicts points better but picks the same moves. Card locations are not what limits the specialist's choices.
  - A Q value is only fairly judged on games its own net plays (on-policy), so the eval-path check ran once per playing net.
  - Perfect-information Monte Carlo search (Long et al. 2010): fix the hidden cards, play each candidate out, pick the best. With true hands and a deterministic field equal to the playout policy, each playout is the exact future, so the gap mixes knowing the hands with knowing the opponents exactly.
  - Most of the ε = 0 gain is the exact opponent model: 10% field noise removes about half, 25% removes about 80%. What remains (+0.11 at ε = 0.25) is the value of knowing the hands with a wrong opponent model.
  - Search gains come from a few turning points: about 1 searched turn in 10–16 changes the move.
- **Open:**
  - Averaging several playouts of a noisy opponent model, instead of one greedy playout, might recover part of the ε > 0 gain. Not tested.
  - The gap between true hands and guessed hands: M5 belief search (guessed hands, exact opponent model) tied the net at k = 64. How much of the remaining +0.11 a better hand guess could keep is unmeasured.
  - How far people deviate from the net (their ε) is unknown, so the ceiling against people is unknown; it is likely below the ε = 0.25 value.
  - No notebook entries yet for 2026-12-09 (match-aware check) and 2026-12-10 (owner probe); both are in the decision log and the tracker.
  - `pa-s2c-cheat-search` was ticked before the run; piece 8 is now done.
- **Next:** talk through next steps with Nate: `belief_search` with a learned hand guess, the generalist, or the stage 3 arm decision.

## 2026-12-09 — `specialist_levers` stage 1 match-aware check; stage 2b owner probe start (backfill, written 2026-12-11)
- **Did:** Match-aware check (`scripts/match_aware/`): on 373 sampled decisions of 200 dev deals, the top 3 moves by Q were rolled out (R = 512, uniform re-deal of hidden cards) and each move's finish orders priced at every match score under an equal-skill match model. Owner probe pieces 1–7 (`scripts/owner_probe/`): labels, row collection (2,000 dev deals), floor, linear probe, report; run (a) full width memorized; low-rank probe (A = L R) picked. Commits 68db439, acbf2e5, 4dccea0, f07954f.
- **Why:** match-aware asks whether playing for match wins instead of points changes picks enough to matter; the owner probe asks how much the net knows about who holds each hidden card, to size an aux-head arm.
- **Learned:** a held-out price is biased low when the choosing half is noisy, so the park rule became a bracket rule. Linear probes memorize at small data; a rank constraint is the control that works (Hewitt & Liang 2019 §3).
- **Results:** match-aware inconclusive: held-out 1.39 pp [0.53, 2.38], in-sample 2.44 pp [1.75, 3.20] per match; kept as a lever.
- **Next:** rerun all probe readings with the low-rank probe.

## 2026-12-10 — `specialist_levers` stage 2b owner probe readings; stage 2c oracle arms planned (backfill, written 2026-12-11)
- **Did:** All readings with the low-rank and MLP probes, slices by hand phase × card rank, learning curve (commits e698eca, 6b75bcf, 7d299a9, 0850364, ba4ce59, e0a8024, 057b713). Stage 2c planned: oracle-input arms; dmc.py default-off oracle path, oracle block and eval agent built and gated.
- **Why:** the probe gap tells what is observable; an oracle arm tells whether perfect knowledge would change play.
- **Results:** gain over the count floor in nats per card: raw-mlp −0.0135, state −0.0138, z −0.0054, h1 −0.0051, h3–h5 ≈ 0. Late-hand 2s carry most of it (raw-mlp −0.124, h1 −0.132). Argmax accuracy floor 0.443, raw 0.453. Learning curve still falling: data-limited.
- **Learned:** a probe reads what a layer holds, not what the net uses. A floor that starts the probe (log prior plus a zero-initialized map) makes "no signal" read exactly as the floor.
- **Next:** run oracle-all on teapot.

## 2026-12-11 (cont.) — `specialist_levers` stage 2c piece 9: honest search keep_true curve
- **Did:** `partial_redeal` and `HonestSearchAgent` in `scripts/oracle_arms/cheating_search.py`; run at k = 16, field ε 0.25, 200 dev deals seed 22, p ∈ {0, 0.25, 0.5, 0.75}. Curve in `results/specialist_explore/oracle_cheating_search/honest_curve_k16_field-eps0.25.{csv,png}`. Commits b2e2b21, 225b64c.
- **Why:** the cheating search keeps +0.11 at ε 0.25 with true hands. The curve asks how good a hand guess must be to keep it.
- **Results:** p 0 −0.030 [−0.089, +0.030]; 0.25 −0.004; 0.5 +0.034 [−0.023, +0.090]; 0.75 +0.100 [+0.044, +0.158]; 1 +0.108.
- **Learned:** keep_true is a knob, not accuracy: a shuffled card still lands right by chance at rate u. A real predictor is placed on the curve by its equivalent keep_true, p_eq = (m − u)/(1 − u), where m is its mean probability on the true owner.
- **Next:** owner probe → p_eq (floor); pre-register a reading rule; weighted-guess predictor (ceiling).

## 2026-12-12 to 2026-12-14 — `specialist_levers` prediction ceiling: how good can an honest hand guess get?
- **Did:**
  - Owner probe placed on the keep_true curve (`scripts/owner_probe/keep_true_scale.py`; be575d9–36ca5a6).
  - Weighted-guess ceiling built (`scripts/oracle_arms/weighted_guess.py`, `run_weighted_guess.py`): guesses weighted by how well they explain the rivals' past moves under the ε 0.25 field. Uniform guessing failed the ESS bar; replaced by MCMC (two-card swaps; d8f2fc2, 8c3e4c9).
  - Late-only check A and Dial 0 cutoff sweep (3aa5518, 3f9f0ab, 76d621b).
  - Speedups 1b (two batched net calls per guess, 287eb8b) and 1c (rescore only touched rivals, fdf912b); 1d skipped.
  - Sampler tuning (Dial 3) moved ahead of the build, pre-registered, run on teapot: `--max-unseen`, `tuning_report.py` (046fd2f, 5e156f5).
- **Why:** the honest search only pays when its hand guesses are about keep_true 0.5 or better; this measures whether a real guesser gets there, before building the search.
- **Results:**
  - Owner probe p_eq 0.016 (raw), 0.005 (z): the net's own knowledge of hidden hands is near the card-count floor.
  - Late-only search (≤ 15 unseen) pays: perfect hands +0.049 [+0.031, +0.068], p 0.5 guesses +0.034 [+0.011, +0.055] points per hand. ~85% of the perfect-hands gain lives at ≤ 25 unseen.
  - Tuning (64 dev deals seed 40, 16 chains): ≤ 15 p_eq 0.533 / 0.576 / 0.593 / 0.598 at S 100 / 200 / 400 / 800, settled at S 400, passes. ≤ 20 reaches 0.395, ≤ 25 0.277; neither settles, both fail.
  - Nate chose S 200 for the search (0.576 [0.528, 0.625], half the cost of S 400).
- **Learned:**
  - Uniform guesses die once rivals have made ~10 moves: almost no random deal explains them all. MCMC starts from a guess that works and changes it a little, so it stays among explaining deals.
  - For independent chains, ESS = feasible endpoints; 1/Σw² applies only to weighted samples.
  - Burn-in shows as p_eq still rising with S; a paired S vs 2S difference reads it with a tight CI because the same deals sit on both sides.
  - Guess quality falls fast with unseen cards (0.60 at ≤ 15, 0.28 at ≤ 25): the late cutoff is set by the sampler, not by where the gain lives.
- **Open:**
  - Whether a chain-start library pass (warm start, sequential construction) lifts ≤ 20 enough to pass; not planned.
  - Tuning plot labels x-ticks as powers of 2, not 100/200/400/800 (cosmetic).
  - A searched decision at S 200 costs ~76 s of one core; Dial 5's 200-deal eval needs an ETA from a probe.
- **Next:** Dial 2a–2c (build `MCMCSearchAgent`, cutoff 15, 16 chains × 200 steps), then Dial 4 pre-registration on eval seed 41 and the Dial 5 paired eval.

## 2026-12-19 to 2026-12-20 — `specialist_levers` honest late MCMC search: built, dev pass, confirm pass; how it holds up against people and other fields
- **Did:**
  - Dial 2a–2c: `mcmc_guessed_deals` (dff069d), `MCMCSearchAgent` in `scripts/oracle_arms/mcmc_search.py` with a no-leak test (5fbc461), `--sampler mcmc --chains --steps` (53c7671).
  - Dial 4 pre-registration (fdb9f5d); Dial 5 dev eval on seed 41 (7f7ede1) with the MCMC point on the keep_true plot (2895649).
  - Dial 6 confirm on sealed deals, nets 20/21/23 at test seeds 0/1/2 (`--net-seed`, `--confirm`, 70a7fab); `confirm_report.py` pools per deal (6d1e8ce).
  - Eval 2 (not gating): `--field {noisy, heuristic, styles}` (c5a7a75); heuristic and styles runs on teapot; `plot_field_robustness.py`.
  - Top-3 diagnostic: anonymized site extract (`scripts/site_play/extract_site_log.py`, 7d6b73d), `chosen_rank` and a `q_scorer` in `site_hand_rows` (bf0ad38), `run_top3_coverage.py` (0702c80, 61e12c1).
  - Decisions: shipping check moves to the net the site runs (v0.1, W1024 seed 23, 120M); next guesser change is a softmax play model with a tuned temperature, per-rival adaptation as backup (b3565fe).
- **Why:** the tuning showed the sampler gets good enough guesses at ≤ 15 unseen; the build and the paired evals ask whether that turns into points, and the diagnostic and eval 2 ask whether it survives opponents that do not play like the specialist.
- **Results:**
  - Dial 5 dev: +0.044 [+0.018, +0.071] points per hand, overrides 10.8%, fallback 2.5%.
  - Dial 6 confirm: pooled +0.038 [+0.025, +0.051], pass (nets +0.021, +0.030, +0.063). First confirmed gain over the M4 specialist family.
  - Top-3 diagnostic (W512 ranking): humans leave the top 3 on 14.6% of choices (41 regular players 11–21%), heuristic 20%, v0.1 7%; 53% of human seat-hands do so before late, heuristic 67%, v0.1 32%.
  - Eval 2: heuristic +0.004 [−0.006, +0.015] with 72% fallback; styles +0.014 [−0.001, +0.028] with 86% fallback.
- **Learned:**
  - The guesser is Bayes: P(hand | moves) ∝ P(moves | hand) × P(hand). Asking "given what you played, what do you hold" is the same question; what breaks is the play model inside it. A hard top-3 model gives a move outside the top 3 probability 0, so one such move removes the true deal for the rest of the hand.
  - People play near the net (54% its top move, against 66% between two strong nets) but not near enough for a zero-tolerance model: at a table of three people about 90% of late searches would see the true deal ruled out (rough: assumes independent seats).
  - "True deal ruled out" and "fallback" differ: chains often still find deals that explain every move under guessed hands, deals that exclude the truth by construction (heuristic probe: ~96% ruled out predicted, 67–72% full fallback).
  - With the wrong play model the search does not lose points here, it just stops gaining: uniform guesses keep almost none of the gain.
  - The probe underestimated the real per-turn cost by about 2× (57 s probe, 111 worker-s in the Dial 5 run).
  - A pool whose initializer fails restarts its workers forever; scripts now check checkpoints before starting the pool.
- **Open:**
  - Softmax play model: what T is tuned against (a mixed field: noisy specialist, heuristic, v0.1, maybe replayed human hands), the §3a library pass (Rebstock et al. 2019 softening, from memory, unverified), and the dev eval: plan with Nate before building.
  - Using site hands to fit or train the guesser needs its own decision (2026-12-05 allows diagnostics only).
  - The confirm's gain varies by net (0.02 to 0.06); the pooled CI covers deals, not nets.
  - Shipping check on the site's v0.1 net not run yet.
  - `pa-s3-decision` still open.
- **Next:** plan the softmax play model with Nate (tuning target, library pass, dev eval), then the shipping check with whichever guesser wins.

## 2026-12-20 to 2026-12-21 — `specialist_levers` soft and blended guessers; guesser work stops, next is ExIt
- **Did:**
  - Soft play model S1–S4: P(move | guessed hand) ∝ exp(Q / T), T fitted, tuned on a mixed table, then a dev eval (S3 run at 8123977, S4 at 2039e45).
  - Late search with true hands, and a guess-quality sweep (keep_true 0 / 0.25 / 0.5 / 0.75), both on the S4 deals (sweep 6c9fc5d).
  - Blended-style guesser: BotStyles play model (95a5b79), answer memory (dc8d7a1), styles table and `--slip` in `run_weighted_guess.py` (8cf52e4), `blend_report.py` with the pre-set rule (36585fa).
  - Slip tuning on teapot: 6 runs, 64 dev deals seed 40, 110 decisions from 39 deals, styles table, ≤ 15 unseen, 16 chains × 200 steps, clean commit 8cf52e4, 24 min, no failures.
  - Stopped the guesser work and set the next order (decision log 2026-12-21).
- **Why:** the confirmed search gain vanished against rivals the hard top-3 guesser does not model. These pieces asked whether a better rival model brings it back.
- **Results** (dev deals, not evidence; 95% deal-bootstrap CI):
  - Fitted T 0.063 was best on the mixed table: p_eq soft 0.271 / 0.256 / 0.184 at T 0.063 / 0.126 / 0.252, hard 0.096. On the ε 0.25 field soft was much worse (0.329 against 0.576), so S3 failed its rule; the gate was then moved to site-like fields (post hoc, logged).
  - S4 failed: heuristic −0.0025 [−0.0138, +0.0088], styles +0.0133 [−0.0008, +0.0267]; ε 0.25 readout +0.0413 [+0.0187, +0.0650].
  - True hands, late search: heuristic +0.0075, styles +0.0383, ε 0.25 +0.0550.
  - Guess-quality sweep on styles: keep_true 0 +0.016, 0.25 +0.025, 0.5 +0.037, 0.75 +0.042. The hard and soft guessers do no better than random guesses.
  - Slip tuning, pooled p_eq on styles:

    | slip | blend (one style for all) | told (knows each seat's bot) |
    |---|---|---|
    | 0.01 | 0.534 [0.457, 0.620] | 0.635 [0.544, 0.722] |
    | 0.05 | 0.530 [0.456, 0.611] | 0.620 [0.522, 0.710] |
    | 0.2 | 0.492 [0.423, 0.571] | 0.597 [0.509, 0.678] |

    Slip 0.01 is picked for both by the pre-set rule; 0.05 is a tie (paired difference: blend +0.004 [−0.028, +0.035], told +0.015 [−0.001, +0.033]); 0.2 is worse for both. Told − blend at 0.01: +0.101 [+0.040, +0.158]. Files: `results/specialist_analysis/weighted_guess/*styles_{blend,told}-slip*`.
  - The seed-42 reading run was **not run**: stopped by choice, not because the blend failed. Tuning deals only pick the slip, so 0.534 is not a pass either.
- **Learned:**
  - A better rival model does give better guesses: the blend's tuning p_eq is near the 0.5 that the sweep says late search needs on styles. But it is built from the exact bots at the table, so it cannot say how it would do against people.
  - Training on real deals needs no guesser. One deal's answer is partly luck; over many deals the net learns the best move given what it can see. Self-play already aims at that average; comparing moves on the same deal is a cleaner signal for it, not a new one.
  - The biggest misses between predicted and actual points are often luck. Spots to train on must be picked from what the seat can see and scored on new deals.
  - Where the net stands: W512 ties W1024 at 300M, true card locations as inputs lowered Q error without better play, and no error cell was found. More inputs or width look unlikely to help; a cleaner training signal is untested.
- **Open:**
  - Spot-finding check plan: rivals, playout rivals, sample size, budget, pass rule.
  - Two sources in the decision-log entry were UNVERIFIED when this was written (Go-Exploit, Regret-Guided Search Control); both read and shelved later on 2026-12-21.
  - A net trained only by self-play may have blind spots. The heuristic-chair arm tried one style mix and lost to styles and the strong nets; its heuristic gain does not count (it trains beside the heuristic).
  - Match-aware value is unproven: 1.39 pp [0.53, 2.38] held out to 2.44 pp [1.75, 3.20] in-sample match-win chance per match (2026-12-09).
  - Slip 0.01 is the edge of the tried range; moot unless guesser work reopens.
  - Site search speed; whether the shipping check on the site's v0.1 net still runs; which net a v0.2 ships on (W512 or W1024).
  - The full test suite has not been rerun since 8123977 (46 oracle_arms tests pass); the phase-boundary review is not done.
- **Next:** plan the spot-finding check in its own window (plan only), then build it one piece at a time.

## 2026-12-21 — `mistake_replay` planned (plan only, no code, no runs)
- **Did:** planned the check that gates the ExIt arm with Nate. It changed from a small model that spots mistakes to replaying positions on re-dealt cards (decision log 2026-12-21, stage plan `mistake_replay`).
- **Why:** one miss on one deal cannot be told apart from bad luck.
- **Results** (exploratory, throwaway code with no committed script, so not citable): on the saved seed-22 playouts of the 300M seed-20 W1024 net, choices were put in simple groups (leading or following, cards left, nearest rival, the two moves' types, Q gap). Groups where the 2nd move beat the top move on half the deals (≥ 30 choices) were checked on the other half. Points per choice, 2nd minus top, mean of 20 random splits of the same deals:

  | Table | Picking half | Other half |
  |---|---|---|
  | self-play | +0.033 | −0.024 |
  | styles | +0.032 | −0.020 |
  | heuristic | +0.064 | +0.014 (above 0 in 16 of 20 splits) |

- **Learned:**
  - The 2nd move beats the top move on about 10% of choices, but in simple groups that did not carry over to other deals on two of three tables.
  - Replaying the same hidden cards against new rivals does not remove the luck. The hidden cards must be re-dealt.
  - Early positions are easier to re-deal than middle ones, because rivals have made few moves that a deal must fit.
- **Open:** mid-hand re-deal quality; cost per position; whether every rival net is on teapot; full test suite not rerun since 8123977; phase-boundary review not done.
- **Open, only if we retrain (Nate, 2026-12-21): deal the net more bombs.** Nate sees the site's net spend bombs far too early, and on plays that do not need one. The idea is to force more bomb hands into training.
  - Earlier test, another net against bots (decision log 2026-12-08, T3): holding the bomb back scored +0.100 [−0.009, +0.212] points per spot where it was spent. Same direction, not proven, and at most about 0.005 points per hand because such spots are rare. It tested one move at a time and no human rivals, so it could miss what Nate sees.
  - To settle first: does v0.1 lose points this way? Then how many extra bomb hands. Any gain must be measured on normal deals.
- **Next:** build `mistake_replay` piece 1 (`top_moves` option on `move_playout_values`).

## 2026-12-21 to 2026-12-22 — `mistake_replay` built; three warm-ups compared
- **Did:** built the nine pieces, then three new ways to warm up a re-deal chain (`tighten`, `best-start`, `aimed`), and compared them with `plain` on teapot.
- **Why:** in the first teapot probe (12 dev deals, seed 43, 41 positions), only 70% of choices by weight were usable: at least 3 of 4 chains with 4 or more matching deals. A plain "no gain" needs 80%. Four times the warm-up (800 swaps) gave only 76%.
- **How:** 36 dev deals (seed 45), 115 positions, the same in every arm; 4 chains of 8 deals, 200 warm-up swaps. Only match counts were read, never gains.
- **Results** (`results/mistake_replay/warm_up_comparison.json`, commit 2e3b8ac, `compare_warm_ups.py`). Shares are by weight:

  | Warm-up | Chains with 4+ matching deals | Minus `plain`, 95% CI over deals | Usable | Early | Middle | Late |
  |---|---|---|---|---|---|---|
  | `plain` | 0.616 | – | 54% | 81% | 33% | 51% |
  | `tighten` | 0.612 | −0.004 [−0.089, +0.076] | 54% | 81% | 24% | 76% |
  | `best-start` | 0.674 | +0.058 [−0.014, +0.133] | 63% | 88% | 33% | 88% |
  | `aimed` | 0.663 | +0.047 [+0.003, +0.092] | 66% | 94% | 39% | 76% |

- **Learned:**
  - `aimed` passes the pre-set rule, but barely, and three arms were tried without correcting for it. It is not shown to be better than `best-start`.
  - The middle of the hand holds 46% of the weight and is the bottleneck. Counting a position as usable when `aimed` or `best-start` managed it gives 70% overall and 45% mid-hand, still under 80% (quick look, no committed script).
- **Open:**
  - Do re-dealt scores match real-deal scores? The pilot tests this first.
  - Under 80% readable, a low result can only read "no gain where we could look".
  - A combined arm (best of 50 starts, then aimed swaps) is untested. It would need new deals and its own pass rule.
- **Next:** the pilot with `aimed` (dev seed 43, about 200 positions, 16 chains), after a probe, a finish time and Nate's yes.

## 2026-12-22 — `mistake_replay` pilot is unclear; the joint warm-up narrowly misses its rule
- **Did:** ran the pilot on teapot (63 dev deals, seed 43, 229 positions, 16 chains of 8 deals, warm-up `aimed`; commit 2e3b8ac, 62 minutes on 36 workers). Built a joint warm-up arm, `best-start-aimed`, and compared it with `aimed` (72 dev deals, seed 46, 231 positions, 4 chains of 8 deals; commit 06d3e93, 32 minutes, both arms side by side).
- **Why:** the pilot checks that the re-deals are right and sizes the main run. The joint arm goes after the share of choices we can read.
- **Pilot results** (`results/mistake_replay/replay_dev_n63_seed43_c16x8_s200-50_keep0.1_aimed.json`; `_c8` is the same run read with 8 chains):
  - **Real-deal check: passes, but weakly.** Real minus re-dealt −0.162 [−0.504, +0.186] points per hand. An error of a few tenths of a point would not show.
  - **Recoverable points per hand:** +0.029 [−0.023, +0.081]. Reading: unclear. By table: self +0.003, styles +0.054, held-out nets −0.014, held-out noisy −0.053; every interval includes 0.
  - **Readable by weight:** 51% (early 69%, middle 19%, late 70%).
  - **Deals needed** for the 0.015 bar: 1,539, about 15 to 18 hours. The pilot's own hour spent long stretches waiting on a few slow games.
- **Joint arm results** (`results/mistake_replay/warm_up_comparison_joint.json`; match counts only, no gains read). Shares are by weight:

  | Warm-up | Chains with 4+ matching deals | Minus `aimed`, 95% CI over deals | Usable | Early | Middle | Late |
  |---|---|---|---|---|---|---|
  | `aimed` | 0.707 | – | 63% | 80% | 38% | 68% |
  | `best-start-aimed` | 0.748 | +0.041 [−0.003, +0.087] | 71% | 85% | 41% | 86% |

  The rule needed the interval above 0, so **the joint arm misses**. Nate chose it for the main run anyway, as the better bet at nearly the same cost (decision log 2026-12-22).
- **Learned** (the pilot items are quick looks, no committed script):
  - The joint arm is probably a little better, but not shown to be. The middle of the hand barely moved, and that is where most of the unreadable weight sits.
  - 16 chains are worth keeping. On the 99 positions readable at both, 8 chains give +0.034 and 16 give +0.037, but 8 chains would need about twice the deals (2,498 against 1,284).
  - Choices flagged on the real deal carry the signal: +0.035 [+0.013, +0.064] points per hand from 135 flagged choices, 64 of them readable. The unflagged sample gives −0.007 [−0.049, +0.037] and most of the noise, because each counts 10 times. This was seen after the fact, and two choices make up about half of it (+0.019 without them), so it is a lead to test on new deals, not a result.
- **Open:**
  - A plain "no gain" needs 80% readable, and we are at 51%.
  - A two-step main run (flagged choices first, on fewer deals) could give a clear gain sooner. It cannot show "no gain". It needs its own rule, logged before seed 44 is run.
  - The real-deal check stays loose even in the main run.
- **Next:** settle the main run with Nate (one step or two), then a speed test with the joint arm.

## 2026-12-22 — `mistake_replay` step 1 reads "gain", but most of it comes from knowing the rivals exactly
- **Did:** ran step 1 of the main run on teapot (456 dev deals, seed 44, 912 games, 1,714 positions, 1,123 flagged, warm-up `best-start-aimed`, early stop on; commit 818b8e1, 5.0 hours on 36 workers). Read it once by the two-step rule (decision log 2026-12-22).
- **Why:** it decides whether v0.1 has mistakes worth trying to fix with ExIt.
- **Result** (`results/mistake_replay/replay_dev_n456_seed44_c16x8_s200-50_keep0.1_best-start-aimed_stop_step1.json`):
  - **Real-deal check passes:** real minus re-dealt −0.001 [−0.225, +0.232]. Still loose.
  - **Reading: gain.** Recoverable points per hand +0.097, 95% CI [+0.072, +0.125], 97.5% CI [+0.068, +0.130]. Flagged choices only.
  - **By table:** self +0.086, styles +0.108, held-out nets +0.035 [+0.017, +0.055], held-out noisy +0.020 [+0.010, +0.030].
  - **Readable by weight:** 57% (early 69%, middle 21%, late 78%).
- **What drives it** (looked up after the reading, exploratory, no committed script):

  | Readable flagged choices | Count | Home tables | Held-out nets | Held-out noisy |
  |---|---|---|---|---|
  | Every re-deal scores the same (50 of 53 are late) | 53 | +0.063 [+0.042, +0.087] | +0.029 [+0.014, +0.045] | +0.017 [+0.009, +0.025] |
  | All others | 505 | +0.034 [+0.025, +0.045] | +0.007 [−0.003, +0.016] | +0.003 [−0.003, +0.010] |

  - In all 53, every re-deal also scores the same as the real deal. Re-drawing 12 of them gave 1 to 16 different deals each, the real one always among them; in 5 the real deal was the only one.
  - So late in the hand the re-dealing works out nearly all the hidden cards, because it knows exactly how each rival picks its moves. v0.1 has no such knowledge. This is the known limit in the stage plan, and here it covers about two thirds of the gain.
  - It is not a few lucky hands: without the 20 largest gains the total is still +0.070 [+0.051, +0.092].
- **Learned:**
  - The mistakes repeat, so the reading stands. The size does not carry over to ExIt: +0.097 is what a player who knows these exact bots could win back.
  - The held-out tables are weaker support than they look. Their gain comes mostly from the same 53 choices, where the home rivals' moves had already given the cards away.
- **Open:**
  - How much of the gain is left when the rivals are not known exactly.
  - Unflagged choices were not read, so nothing here is a whole-hand figure.
- **Next:** Nate decides whether to plan the ExIt arm now or first test the late choices with rivals that are not known exactly.

## 2026-12-23 — Check A, Check B and the practice check are read; three training arms are next
- **Did:** ran and read three diagnostics on teapot (dev deals, no claims), then replayed 19 bomb hands on the laptop with v0.1 and the 300M net.

  | Check | Question | Reading |
  |---|---|---|
  | A (`mistake_replay`, 14.5 h, `58535f5`) | Do v0.1's mistakes hold up without knowing the rivals exactly? | Gain: +0.074 [+0.047, +0.105] per hand on flagged choices |
  | B (`bomb_timing`, 38 min, `58535f5`) | Does v0.1 waste its bombs? | Real but small: +0.069 [+0.055, +0.083] per bomb hand |
  | Practice (`bomb_timing`, 56 min, `18b554c`) | Does the 300M net waste less? | Yes: +0.020 [+0.008, +0.032]; the rule says no bomb training |

- **Why:** each check was the gate for a training arm. Full tables are in the two stage plans.
- **Check A:** the same choices give +0.113 when the rivals are known exactly, so not knowing them costs 0.039 [0.012, 0.070]. About two thirds of the gain is late in the hand, from 59 choices. 64% of choices were readable.
- **Bombs, 120M against 300M** (looked up after the reading, exploratory, no committed script; both home tables together, 8,000 deals each; from the raw rows of `practice_dev_n8000-seed49`):

  | | seed 20, 120M | v0.1 (seed 23, 120M) | seed 20, 300M |
  |---|---|---|---|
  | Bombs while every rival has 8+ cards | 88% | 82% | 61% |
  | Bombs once a rival has 4 or fewer | 4% | 7% | 21% |
  | Of bombs that beat a play: a normal play would have beaten it too | 71% | 65% | 50% |
  | Cost of each of those | +0.052 [+0.032, +0.072] | +0.048 [+0.027, +0.068] | +0.067 [+0.046, +0.087] |
  | Bombs on a single below a 2, all rivals at 8+, normal play available, per 100 bomb hands | 25 | 22 | 14 |

  Cost is the score of the net's best non-bomb move minus the score of the bomb, on the same deal. That other move can be a pass.
- **Learned:**
  - More training makes the net wait longer and make fewer unneeded bombs. The ones it still makes cost at least as much each.
  - All of the drop in waste is at the self-play table. Against mixed styles it stayed at 0.067.
  - **Correction:** the first version of the "normal play" row, given to Nate in chat, was 69% and 56%. It wrongly counted bombs that opened a round, where there was nothing to beat. The right numbers are 65% and 50%.
  - Check A ran far longer than its estimate (14.5 h against 6 to 9 h), because a few slow games ran alone at the end. A probe needs all workers busy on spread-out deals.
- **Open:**
  - Which of Check A's mistakes the 300M net still makes.
  - Re-dealing costs over half a core-hour per choice, too slow to label training data as it is.
  - Nobody has measured how people punish an early bomb; every rival here is a bot.
- **Next:** Nate chose to build all three arms: ExIt, match-aware and bomb training (decision log 2026-12-23). All start from the 300M net (seed 20). The next window plans how.

## 2026-12-23 — Planning the training arms (`specialist_arms`)
- **Did:** planned the arms with Nate: `docs/stage-plans/specialist_arms.md`, manifest row, four decision-log entries, tracker tab. No code, no runs. Read two new sources (Suphx, PureTD) and shelved them.
- **Why:** the three arms do different jobs, so one shared starting net was the wrong frame. ExIt corrects a trained net. Match-aware is a new way to train, so it can start from scratch and use the three existing 120M nets as controls. Bomb waste is worth about 0.002 points per normal hand, so it waits.
- **Learned:**
  - One play-out on the true deal is a noisy but fair training label, as long as the choice to play out is picked only from what the player can see. The luck averages out over many hands. Picking by the result would teach luck.
  - The points/match mix cannot be learned from the net's own loss, because it is a rule for picking moves and not something the net predicts. It has to be tested by training.
  - Re-pricing saved play-outs gave match-win gains of +0.82 (¼), +1.21 (½), +1.40 (¾) and +1.39 pp (match only). This is exploratory: no net was trained and no script is saved yet (match piece 1 owes it). It chooses nothing.
- **Open:**
  - A plain `pytest` run stops at collection: three test folders each have a `test_report.py`, and Python confuses files with the same name.
  - Whether sealed deals used in the first confirm may be used again (to settle at pre-registration).
- **Next:** the remaining-mistakes check: which of Check A's 612 flagged choices the 300M net still gets wrong. It sets which arm is built first.

## 2026-12-24 — Remaining-mistakes check (`specialist_arms`, step 1)
- **Did:** wrote and ran `scripts/mistake_replay/remaining_mistakes.py`. It asks a net for its move at each of Check A's 612 choices, then prices that move with the saved re-deals. The 300M net has +0.032 [+0.016, +0.052] points per hand left, so the rule reads ExIt first. Full table: `docs/stage-plans/specialist_arms.md`, Outcomes.
- **Why:** Check A tested v0.1 only. If the 300M net had already fixed those mistakes, ExIt would have had little to correct.
- **Learned:**
  - **Choices picked for one net's misses flatter every other net.** v0.1's 120M siblings also drop, from 0.074 to about 0.048, with no extra training. So the fall to 0.032 mixes this effect with real improvement, and the two were not separated by a test.
  - Most of what is left (0.028 of 0.032) comes at 25 or fewer unseen cards, where ExIt trains.
  - One planted bug got past the first version of a test: the early choices it should have caught did not change the answer. The test data was changed so they do.
- **Limits:** the CI reaches below the 0.025 bar. 41 of the 300M net's picks were never played out and count as 0; at v0.1's full gain the total is +0.040, the same reading. Mistakes only the 300M net makes are not seen.
- **Open:** a plain `pytest` run still stops at the three `test_report.py` files.
- **Next:** fix that name clash, then the `/ml-engineer` spec for the ExIt arm.

## 2026-12-25 — ExIt arm: built, gates passed, runs launched (`specialist_arms`, step 2)
- **Did:**
  - Built ExIt in nine pieces: the close-choice rule, the 11% draw and extra rows, starting self-play from a saved net, the learning-rate ramp, the flags and the checks. 952 tests pass.
  - Ran the gates with the 300M net (`scripts/exit_gates.py`, `results/specialist/checks/exit_gates.json`). All three pass: starting loss 0.284 (allowed 0.21–0.38), one extra row decoded back to its real cards, and shuffled scores taught nothing (loss 1.002 of the variance, bar 0.95).
  - Timed both runs on teapot at `07a2813`, 400 updates each:

    | | Control | ExIt |
    |---|---|---|
    | Rows per second, 24 actors | 8,153 | 5,429 |
    | Rows per second, 36 actors | 8,966 | 6,049 |
    | Extra rows | 0 | 4.0% |

  - Launched the control at 2:41 AM PST: seed 24, 180M rows, `4p1d_dmc_teapot_a24_u56250_seed24_exit-control`. The ExIt arm (seed 24, 120M rows) starts when it ends.
  - Worked out the test size from the three plain 120M nets (`scripts/exit_test_size.py`, `results/specialist/checks/exit_test_size.json`).
- **Why:**
  - The control gets 180M rows because it can train that many in the hours ExIt needs for 120M. Its 120M checkpoint gives the equal-rows comparison, so one control run covers both.
  - 24 actors, not 36: 36 is about 10% faster and nearly fills the shared box.
- **Learned:**
  - **Draw per choice, not per hand.** Picking one close choice per hand plays out choices from short hands too often. The same 11% chance for every choice keeps the real mix, and the percentage only sets the cost.
  - The learner waits for the actors about 85% of the time, so ExIt's cost is the play-outs, not the extra rows.
  - **Averaging a net's last 3 checkpoints cuts the spread per deal by about a third** (0.149 to 0.101 on the four-table average). It narrows the interval as much as about twice the deals would.
  - Plain nets trained from different seeds agree on the four-table average (all gaps about 0.002 or less) but not table by table: against greedy they differ by up to 0.041 [+0.027, +0.055].
- **Limits:** the probe losses (control 0.287, ExIt 0.285) say only that neither run collapsed. The three nets behind the test size each started from scratch; the arm and its control share a start and may differ less.
- **Set before the arm is read:** 2,000 deals at seed 50, last 3 checkpoints averaged, and a greedy-only fail means a second seed (decision log 2026-12-25).
- **Next:** score the 300M net, the control at 120M and 180M rows, and ExIt on the four tables, then rerun the step 1 check on the new nets.

## 2026-12-25 — ExIt arm read: not promising, stopped (`specialist_arms`, step 2)
- **Did:**
  - Trained both runs on teapot at `07a2813`: the control (180M rows, 6.2 h) and ExIt (120M rows, 6.1 h).
  - Scored ExIt, the control at 120M and 180M rows, and the 300M net on 2,000 dev deals (seed 50) at the four tables (`scripts/exit_reading.py`).
  - Reran the step 1 check on the new nets (`scripts/mistake_replay/remaining_mistakes.py`).
  - Ran two exploratory checks of why it failed, on Check A's saved choices (`scripts/mistake_replay/exit_followup.py`).
  - Card-location check: read the LSTM summary z of one training line before training and at 120M, 300M and 480M rows with the owner probe, on the same 56,496 saved positions (`scripts/owner_probe/over_training.py`, `results/specialist_analysis/owner_probe/over_training.json`, 2 minutes). The recomputed 300M z matches the saved one.
- **Why:** ExIt was meant to fix wrong close choices late in the hand, by showing the net what its other top moves led to.
- **Learned:**
  - **ExIt did not help.** Average over the four tables, ExIt minus control: −0.003 [−0.006, +0.001] at equal rows, −0.007 [−0.011, −0.003] at equal hours. The table by table numbers are in the stage plan's Outcomes.
  - **It did not fix the flagged mistakes.** Points still to gain: ExIt +0.047 [+0.028, +0.070], control at equal rows +0.032 [+0.018, +0.049].
  - **That gap between the two may be checkpoint wobble.** ExIt's picks minus the control's are −0.002, −0.002 and −0.012 points per hand at the three checkpoints, and −0.006 [−0.014, +0.002] averaged. All four intervals include 0.
  - **The extra rows did not teach the gaps between moves.** ExIt's error minus the control's is +0.0015 [−0.0027, +0.0063] on all choices and +0.0018 [−0.0019, +0.0061] on late ones, where below 0 would mean ExIt is better.
  - **Plain training still helps, but more slowly.** Points per hand gained per extra 100M rows, seed 20's line:

    | Table | 120M to 300M | 300M to 480M |
    |---|---|---|
    | Heuristic | +0.040 | +0.018 |
    | Mixed styles | +0.037 | +0.009 |
    | Mixed nets | +0.039 | +0.012 |
    | Greedy | +0.031 | −0.014 |

  - **Longer training teaches the net a little more about the hidden cards.** 480M against 120M: +0.0020 [+0.0014, +0.0026] log-loss per hidden card, about ten times the largest gap between the 480M run's last three checkpoints. It passes the reading set before the run. Gain over guessing from the card counts alone, linear probe:

    | Net | Gain over the counts |
    |---|---|
    | Untrained | +0.0037 [+0.0031, +0.0042] |
    | 120M | +0.0042 [+0.0035, +0.0049] |
    | 300M | +0.0054 [+0.0045, +0.0063] |
    | 480M | +0.0062 [+0.0052, +0.0073] |

  - **Most of that is not learned.** An untrained net's z already holds more than half of what the 480M net's holds, because any memory of the moves carries some of it. The MLP probe agrees on 480M against 120M (+0.0023 [+0.0017, +0.0028]) but cannot separate 480M from 300M (+0.0003 [−0.0000, +0.0006]).
  - **Little room is left in z.** The same linear probe reading the last 15 moves directly gains +0.0056 [+0.0048, +0.0064] (2026-12-10 readings), about what the 480M net's z already holds. More training on this input is unlikely to add much card knowledge.
- **Limits:**
  - One seed and one starting net. This is a result about this version of ExIt, not about the idea.
  - A likely reason is that one deal's result is mostly luck, so 4% extra rows carry little signal. Nothing here tests that.
  - The two columns of the last table use different deals (seeds 22 and 50), the first uses single checkpoints with about ±0.02 of noise, and the second includes an optimizer restart. Compare them roughly. The first column comes from the decision log, 2026-12-02 "M4 long run".
  - The card-location check covers one training line and z only. It does not show that the net uses the knowledge, and the net trained with the true card locations played no better (2026-12-11).
- **Open:**
  - Would ExIt work if it trained on the difference between two moves on the same deal? The shared luck of the deal would cancel. It needs a literature search first.
- **Next:** the match-aware arm (step 3).

## 2026-12-27 — Match-aware arm: built, trained and closed (`specialist_arms`, step 3)
- **Did (2026-12-25 to 2026-12-27):**
  - Priced 12 blends of points, Elo and win on saved play-outs (`scripts/match_aware/mix_pricing.py`).
  - Built whole-match self-play, a net that reads the match scores and gives three outputs, its three-part loss, and a match-level test. The gates passed on the laptop and the GPU (`scripts/match_gates.py`).
  - Tested win's loss weight on arm B (`scripts/match_aware/loss_weight_test.py`).
  - Trained five blends to 32M rows from the 300M net, then B, E and F again to 60M rows. Each was tested over whole matches, 4,000 per table, against the ExIt control at the same rows.
  - At 32M, also tested the 300M start net, and arms D and E picking by their points output only.
- **Why:** The saved play-outs priced playing for the match at about 1.4 pp of match wins held out. The arms asked whether training could collect that.
- **Learned:**
  - **No blend helped.** At 32M all five arms win 1.0 to 2.3 pp fewer matches than the control. At 60M, B, E and F are still 0.9 to 1.6 pp behind. All intervals are below 0. The table is in the stage plan's Outcomes.
  - **More training did not close the gap.** The change from 32M to 60M is +0.42 pp [−0.05, +0.88] for B and about 0 for E and F. The rise between 28M and 32M, which was the reason to train on, did not carry on.
  - **The arms got worse than the net they started from.** At 32M they win 0.8 to 2.1 pp fewer matches than the 300M net. The control stays level with it: the 300M net minus the control is −0.15 pp [−0.47, +0.16].
  - **The blend is not the whole cause.** Picking by the points output only, D and E still win 1.8 and 1.6 pp fewer matches than the control. So the points output itself plays worse after match training.
  - **E's blend does what it should, but on a weaker net.** It wins 0.63 pp [0.38, 0.86] more matches than E picking by points only, with no change in Elo. D's blend loses 0.47 pp [0.19, 0.75] against its own points play.
  - **Win's loss weight did not matter on arm B.** 0.7 minus 1 is +0.0003 [−0.0005, +0.0011] on the blended error.
- **Limits:**
  - One training seed per arm, dev deals. The intervals cover luck in the matches, not luck in training.
  - The 32M and 60M runs are separate runs, so the change between them also holds luck in training.
  - The start net and points-only comparisons, and the 28M to 32M rise, come from saved match rows but have no committed script yet. They are exploratory.
  - Nothing here shows why the points output got worse. Sharing layers with two noisier targets is one possible reason, not tested.
- **Open:**
  - The plan also promised each arm's points error against the control's on the same hands. It was not run.
  - Would match training from scratch work? Not tested, and closed by the rule.
- **Next:** check whether 20M samples was long enough for the exploit nets (`specialist`, stage 2), then settle what the bomb recheck (step 4) is for, since no arm passed.

## 2026-12-28 — Exploit net carried to 60M: 20M samples was too short (`specialist`, stage 2)
- **Did (2026-12-27 to 2026-12-28):**
  - Trained one exploit net against three frozen copies of the seed-20 300M net, to 30M samples, scored every 2M on 2,000 dev deals (seed 54). Its rule read "unclear".
  - Carried the same net on to 60M with its saved optimizer. Scored 22M to 60M on 4,000 new dev deals (seed 55). The rule was set before each run.
- **Why:** The 20M budget of the confirm's exploit nets came from one curve against a 120M net. That curve could not tell a flat line from a slow climb.
- **Learned:**
  - **The edge still climbs after 30M.** It averages +0.0060 points per hand [+0.0005, +0.0116] over 22–30M and +0.0136 [+0.0076, +0.0196] over 52–60M. The gain is +0.0075 [+0.0024, +0.0127].
  - **The edge is small.** It is about 1/40 of the +0.57 that a 20M exploit net wins from the heuristic.
  - **The confirmed claim stands.** It says that a 20M exploit net finds nothing measurable, and it covers 20M only.
- **Correction to the 2026-12-06 review, answer Q1:** it called the curve against the 120M net "flat from about 8M to 20M". The data did not show that: the interval of ±0.016 also fits a slow climb. The answer's main point holds, since an edge of 0.014 hardly changes the +0.58 margin of rung 4.
- **Limits:**
  - One training run against one net, on dev deals. The intervals cover luck in the deals, not luck in training.
  - The rule had a rough 10% chance to read "climbing" on a flat edge.
  - The edge is a lower bound. A stronger attacker could win more.
- **Open:**
  - Did the exploit net find a weakness in the 300M net, or is it only a better player after 60M more samples? The edge alone cannot tell.
  - Where does the edge stop climbing? Not tested.
- **Next:** settle the first open question by scoring alone, with no training. Then settle what the bomb recheck (`specialist_arms`, step 4) is for.

## 2026-12-28 — Why the exploit net wins: a small hole. The specialist stage closes (`specialist` stage 2, `specialist_arms`)
- **Did:**
  - Scored the 60M exploit net and the ExIt control, which is the same 300M net plus ordinary self-play. Test 1: each against three copies of the 300M net, 8,000 new dev deals (seed 56). Test 2: each on the heuristic, greedy, styles and nets tables, 2,000 dev deals (seed 50).
  - Read both with a rule set before the scoring (`scripts/read_exploit_cause.py`). No training. 2.6 h on teapot.
  - Nate then closed Phase A (decision log, 2026-12-28).
- **Why:** The exploit net beats the 300M net, but the edge alone cannot tell a weakness in that net from a better player.
- **Learned:**
  - **It is a hole.** With the same extra training, the exploit net beats the 300M net by 0.0077 [+0.0031, +0.0122] more than the control does, and plays 0.0167 [0.0126, 0.0207] worse on the four-table average. This answers the first open question of the entry above.
  - **The hole is small.** It is about 1 point per 130 hands.
  - **"Gave up general strength" is mostly one table.** About 70% of the lost average is greedy. On the nets table the two are level.
  - **Ordinary self-play is the better use of the time.** The control at 180M samples beats the 300M net by +0.0212 after 6.2 h of training. The exploit net gets +0.0113 after 13.2 h.
- **Phase A in short:**

  | Tried | Result |
  |---|---|
  | ExIt | no better than its control, stopped after one seed |
  | Match-aware, five blends | all win fewer matches than the control, closed |
  | Late search with honest guesses | +0.038 [+0.025, +0.051] points per hand on sealed deals, against one modelled field |
  | Soft guesser | failed its rules |
  | Bomb recheck | not run |
  | 180M more samples of plain self-play (the ExIt control) | +0.0112 [+0.0060, +0.0164] over the 300M net on the four-table average; one run, dev deals |

- **Limits:**
  - One training run per net, on dev deals. The intervals cover luck in the deals, not luck in training.
  - The hole's size is a lower bound, because the exploit net was still improving at 60M.
- **Open:**
  - What the hole is, and whether the 180M control still has it.
  - Whether the new nets still waste bombs.
  - **The phase-boundary review and the code audit of Phase A are not done.** The review was already owed for `specialist_levers` (2026-12-21).
  - The two loose ends of the match-aware entry (2026-12-27): its points-error reading was not run, and some of its comparisons have no committed script.
  - Which net the generalist starts from. The plan names the 300M net (2026-12-07). The ExIt control at 480M samples in total scores higher on dev deals.
- **Next:** the generalist decision point with Nate: a net trained by self-play, a fine-tuned open-weight LLM, or a mix (decision log 2026-12-07, "Long-term order"). `generalist_explore.md` is a draft of the first option only.

## 2026-12-28 — Phase A review and code audit; the generalist approach and its first stage (`generalist_explore`)
- **Did:**
  - Walked the Phase A review with Nate: 3 mistakes, 3 questions, all answered. A separate agent audited the Phase A model, loss and data code against its spec.
  - Nate picked the generalist approach and approved the first stage's plan (`docs/stage-plans/generalist_explore.md`, step 1). No code was written and nothing was run on teapot.
- **Why:** Phase A closed without its two phase-boundary checks. The generalist builds on the same code and net, so an error there would carry over.
- **Review verdict: FAIL on one open item, mistake 1. It becomes PASS when the script exists** (piece 0 of the new stage plan). Everything else is settled.

  | Item | Settled as |
  |---|---|
  | Mistake 1: three match-aware comparisons have no script (the 28M to 32M rise, the start net, points-only play) | the script gets written as piece 0. Until then those numbers stay exploratory |
  | Mistake 2: the match-aware arms' points error against the control's was promised and never run | dropped: the arms are closed and the generalist trains on points only. Why the points output got worse stays unknown |
  | Mistake 3: the exploit net and its control were said to have "the same extra training" | corrected below |
  | Question 1: how far do one seed and one start net carry the Phase A result? | narrow claim: the arms were not worth more compute from this start net. It does not show that ExIt or match-aware training cannot work |
  | Question 2: does the generalist inherit the 300M net's hole? | tested on the pilot, reported only: the saved exploit net sits against it on 4p1d |
  | Question 3: what does the late-game search result show? | search helps when its model of the opponents is right, with no clear gain otherwise. Training on its moves (ExIt) gave no clear change at equal samples and was worse at equal hours |

- **Correction to the entry above, "Why the exploit net wins":** "With the same extra training" is wrong. The two nets had equal samples, but the control raised its learning rate slowly over its first 750 updates and the exploit net did not. The measured gaps stand, and a small hole is still the best reading. What cost the exploit net its general play is not settled: it could be the training target or the learning-rate start. The same wording in `docs/stage-plans/specialist.md` (stage 2) is read with this correction.
- **Audit verdict: no bug found that changes a Phase A result, but not a full pass.**
  - 262 tests passed and 3 were skipped. All 8 bugs planted on purpose were caught. The headline numbers were recomputed and match.
  - Not covered: the gates were not rerun, saving and resuming the optimizer was only read, and the trained match-aware and exploit nets are not on the laptop.
  - One stale comment: `scripts/match_aware/play_matches.py:62` names deal seed 52, and the plan says 53. Fixed in piece 0.
- **Learned:**
  - **Equal samples is not equal training.** Two runs from one net can differ by their learning-rate start alone. Every warm-started run now sets the ramp, and its config is compared with its control's.
  - **What fine-tuned LLMs do on card games** (Wang et al. 2025). They come close to the teacher they copy. Skill learned on one game moved to another in one direction only.
- **Open:**
  - The review covered `specialist_levers` (owed since 2026-12-21) only through its late-search claim.
  - The review checked that each cited source is on the shelf, not every quote.
- **Next:** piece 0, then pieces 1 to 3 (score the existing players on all six configs).

## 2026-12-28 — Match-aware follow-ups now have a script; two corrections to the 2026-12-27 entry (`generalist_explore`, piece 0)
- **Did:** `scripts/match_aware/read_followups.py` recomputes the start-net, points-only and rise comparisons from the saved matches (`results/specialist/checks/match_arm_followups.json`). All logged numbers reproduce. They stay exploratory.
- **Correction 1:** the "rise between 28M and 32M" is 32M against the average of 24M and 28M, measured against the 300M net. Against the control, only F's rise is clear on wins, and only E's and F's on Elo.
- **Correction 2:** "At 32M they win 0.8 to 2.1 pp fewer matches than the 300M net" is the average over 24M, 28M and 32M. At 32M alone the range is 0.2 to 2.1 pp, and E's gap is not clear on wins.
- **Why:** the Phase A review failed on these numbers having no script. The match-aware arms stay closed.
- **Phase A review verdict: PASS.** Mistake 1 is fixed.
- **Next:** piece 1, `--players` in `evaluate_checkpoints.py`.

## 2026-12-28 — Existing players scored on all six configs: the 4p1d net holds with one deck and fails with two (`generalist_explore`, step 1 part A)
- **Did:** scored the heuristic against greedy, and the 300M net (trained on 4p1d only) against random, greedy and the heuristic. 1,000 dev deals per config, deal seed 57, one test seat, every seat rotation. 2 h on teapot, commit `3517199`.
- **Why:** the pilot needs an opponent to be judged against on each config, and a starting score to beat.
- **Finding, the yardstick:** the heuristic beats greedy on every config (95% CI low > 0), so by the rule set in the stage plan it is the yardstick on all six.
- **Results:** points per hand above an equal share.

  | Config | Heuristic vs greedy | Net vs random | Net vs greedy | Net vs heuristic, 95% CI |
  |---|---|---|---|---|
  | 3p1d | +0.550 | +0.942 | +0.768 | +0.149 [+0.123, +0.174] |
  | 4p1d (trained on) | +0.646 | +1.116 | +0.882 | +0.260 [+0.238, +0.281] |
  | 5p1d | +0.416 | +1.071 | +0.726 | +0.235 [+0.216, +0.254] |
  | 6p2d | +0.862 | +0.566 | +0.030 | −0.237 [−0.251, −0.222] |
  | 7p2d | +0.588 | +0.477 | +0.040 | −0.185 [−0.198, −0.171] |
  | 8p2d | +0.763 | +0.451 | +0.028 | −0.186 [−0.197, −0.174] |

  - Average over the five new configs, each counted once: −0.045 [−0.052, −0.037] against the heuristic.
  - Files: `results/generalist_explore/existing_players.json`, made by `scripts/read_config_scores.py`.
- **Learned:**
  - The net beats the heuristic at 3 and 5 players with no training there.
  - With two decks it beats random, barely beats greedy, and loses to the heuristic.
  - Most of the room to improve is in the two-deck configs. The pilot's five-config average could pass on those alone while 3p1d or 5p1d gets worse, so the plan's per-config flag matters.
- **Limits:**
  - One training seed, dev deals. This sets the bar for the pilot and is not a claim.
  - The intervals cover luck in the deals, not luck in training.
- **Open:** why two decks break the net. Deck count and player count both change between 5p1d and 6p2d, so this run cannot separate them.
- **Next:** part B, training deals all six configs. Piece 4 draws the config of each hand.

## 2026-12-29 — Mixed-config pilot: one net learns all six configs; the rule says go on (`generalist_explore`, step 1 parts B and C)
- **Did:** trained the 300M net for 60M more samples with each hand dealt from one of the six configs. Scored it and the unchanged 300M net on the same 1,000 new dev deals per config, deal seed 58, average of the last 3 checkpoints. Training 1.9 h and scoring 3.1 h on teapot, commit `4ef6980`, training seed 37.
- **Why:** before paying for a long run, check that this training loop can teach one net the configs it has never seen.
- **Checks before launch:** full suite passed; the gates passed on all six configs (`results/generalist_explore/checks/generalist_gates.json`). In the 2-minute probe the config with the fewest samples had 12.9% (limit 10%). Over the whole run the lowest was 14.6%.
- **Finding, by the rule set before the run: learns.** The average gap over the five new configs is +0.283 [+0.274, +0.292] points per hand. No config is flagged.
- **Results:** points per hand above an equal share, against the heuristic, with 95% CIs.

  | Config | 300M net | Pilot | Pilot minus 300M net |
  |---|---|---|---|
  | 3p1d | +0.147 | +0.184 | +0.037 [+0.011, +0.063] |
  | 4p1d (already trained on) | +0.268 | +0.274 | +0.006 [−0.012, +0.024] |
  | 5p1d | +0.223 | +0.253 | +0.030 [+0.014, +0.046] |
  | 6p2d | −0.248 | +0.231 | +0.479 [+0.459, +0.499] |
  | 7p2d | −0.183 | +0.264 | +0.447 [+0.428, +0.465] |
  | 8p2d | −0.188 | +0.233 | +0.421 [+0.405, +0.437] |

  - Average gap at 12M, 24M, 36M, 48M, 52M, 56M and 60M samples: +0.185, +0.194, +0.232, +0.247, +0.281, +0.286, +0.282.
  - Exploit net on 4p1d, 8,000 deals of seed 56: it beats the pilot by +0.021 [+0.016, +0.025] and the 300M net by +0.011 [+0.007, +0.016]. The difference is +0.010 [+0.004, +0.016].
  - File: `results/generalist_explore/pilot_reading.json`, made by `scripts/read_generalist_pilot.py`. The headline was recomputed separately from the raw rows and matches.
- **Learned:**
  - Nearly all of the gain is on two decks, where the 300M net lost to the heuristic. The pilot now beats the heuristic there by about as much as it does on 4p1d.
  - No clear 4p1d loss shows against the heuristic. The exploit net does win more from the pilot than from the 300M net, so the hole was not closed. This cannot tell a bigger hole from slightly weaker 4p1d play.
- **Limits:**
  - One training seed, dev deals: a go or no-go, not a claim. The intervals cover luck in the deals, not luck in training.
  - Every opponent is a fixed simple player. Beating the heuristic does not show how close the pilot is to strong play on the new configs.
- **Open:**
  - Whether more samples would still help. The average is flat over the last three checkpoints, which span only 8M samples.
  - Why two decks broke the 300M net (carried over from part A).
- **Next:** Nate reviews this. By the rule, the transformer stage comes next; it is not started.

## 2026-12-31 — Both 600M generalist runs are trained; the scoring is built and waits for teapot (`generalist_explore`, step 2)
- **Did:** trained the MLP on all six configs twice, 600M new samples each, training seed 38: from scratch and from the 300M net. Built the scoring: mixed tables for 3 to 8 players, a table of learned generalists, and the reading script. Training ran on commit `4f93a57`; the scoring code is `c0927dd`.
- **Why:** these runs give the MLP the transformer must beat, and show how long training keeps paying off.
- **Results, training:** the loss is not a measure of play, because each run is measured on its own hands.

  | | From scratch | From the 300M net |
  |---|---|---|
  | Finished, PST | 2026-12-30 07:41 | 2026-12-31 04:15 |
  | Loss at 150M / 300M / 450M / 600M | 0.298 / 0.287 / 0.280 / 0.275 | 0.282 / 0.279 / 0.276 / 0.272 |
  | Smallest share of samples of any config | 15.4% | 15.4% |
  | Players lost, of 24 | 0 | 1 |

  - **No playing-strength result yet.** The scoring has not run.
- **What went wrong, and what it taught:**
  - **GPU memory of the player processes grows for an hour or more.** With 32 players both GPUs filled in about 10 minutes and three players died, so both runs were started again with 24. That slowed the growth but did not end it: both GPUs passed 23 GB after 35 minutes. The likely cause is that PyTorch keeps freed memory and every batch has another size. That was not tested. The next long run needs a cap on each player's memory.
  - **A short probe cannot show slow growth.** The probes before the launch ran 1,000 updates, under 3 minutes.
  - **A lost player does not spoil a run.** The learner takes hands from the players left. Player 8 of the run from the 300M net sent its last hand at update 36,026 of 187,500. The run was paused for 20 hours at update 37,187 and resumed in place: same update number, loss 0.284 before and after.
  - **Scoring beside training is not free.** 27 scoring processes cut two transformer arms from 13,500 to 5,000 samples/s for about 3 minutes. 8 cost them 20%. Teapot shows 48 processors but has 24 real cores. The scoring now waits for the arms.
- **Checks on the scoring code:**
  - Full suite: 1,079 passed, 4 skipped. 12 of 12 planted bugs were caught.
  - A 4-player mixed table gives the same numbers as the old code on 60 deals.
  - The C loop of the heuristic, taken from the `transformer` branch, plays the same moves as the Python loop.
  - Probe on teapot: all 39 scoring commands work. Full cost is 416 core-hours, most of it the two mixed tables (161 and 160).
- **Limits:** one training seed each, on dev deals. At the nets table both long runs meet their own net from 148M samples, and no other net does.
- **Open:**
  - Which start plays better, whether 450M to 600M still helped, and how both compare with the 300M specialist on 4p1d. The queued scoring answers these.
  - GPU players gave a slightly higher loss than CPU players in the probes (updates 351 to 400). Their effect on play is not measured.
  - The source of the memory growth.
  - Mixed tables run one game at a time. Playing them side by side on a GPU, as the `transformer` branch does for one scripted opponent, would save most of their time.
- **Next:** the scoring runs when the transformer arms leave teapot free (stage plan, section 2). Then Nate reviews the reading.

## 2026-12-31 — Transformer speed: 0.31 of the MLP, then 0.39 after two changes (`generalist_explore`, section 3)
- **Did:** ran 2 to 3 minute probes of the whole training loop on teapot's GPU 0 (d128, 4 layers, six configs), beside the long MLP run on GPU 1. The first missed the speed floor of 1/3. Nate gave up to 2 hours to gain 5 to 10%. It took about 20 minutes.
- **Results:** samples/s after the first third of each run. MLP = the W1024 net with 24 players of 16 hands, 22,738/s, its faster layout of the two tried.

  | Transformer setup | Samples/s | Share of the MLP | Learner time per update | Peak GPU memory |
  |---|---|---|---|---|
  | Before: 24 players × 16 hands | 7,064 | 0.31 | 0.36 s | 16.3 GB |
  | + batch sorted by length | 7,671 | 0.34 | 0.32 s | 16.3 GB |
  | + 12 players × 32 hands | 8,914 | 0.39 | 0.24 s | 10.5 GB |
  | The same, repeated | 8,944 | 0.39 | 0.23 s | 10.7 GB |

  - Whole-hand history (window 200): 3,648/s before, 4,493/s after both changes (0.20 of the MLP).
  - No help: parts of 800 (7,725/s, 4 GB more memory), 16 players × 16 hands (7,724/s). 8 players × 32 hands gave 8,540/s.
  - The MLP with 12 players × 32 hands is slower, 18,751/s.
  - File: `results/generalist_explore/checks/speed_probes.json`.
- **How it works:**
  - Sorting: the learner splits a batch of 3,200 into parts of 400 and pads each decision to the longest in its part, 73 tokens to 129 for a 4p1d decision beside an 8p2d one. `learner_step` now sorts the batch by table size, then by moves of history, before splitting (`padding_order` in `src/stacker/dmc.py`). The mean gradient is the same up to rounding: relative gap 3.5e-5 on a 1,600-sample batch.
  - Players: every player process scores its moves on the learner's GPU. Half as many processes with twice the hands keep the same 384 hands in play, in fewer and larger calls. Learner time fell by a quarter, which fits less competition for the GPU. That cause was not tested by itself.
- **Checks:** a new test fails if the batch is not sorted, or is sorted by table size only. With the new layout the samples are no older (mean 2.5 updates, before 2.8), and at 200 updates the loss is 0.86 of the score variance both ways. The MLP's training code path is unchanged.
- **Limits:** short scouting probes on a shared box, not the speed test. The comparison lets each net use its own best player layout; the logged floor says "the same players". Under equal layouts the ratio is 0.34 (24 × 16) or 0.48 (12 × 32).
- **Next:** Nate reviews both changes. The 10-minute speed test runs after the codenames runs.

## 2026-12-31 — Transformer speed, second round: 16-bit blocks give 0.51 of the MLP (`generalist_explore`, section 3)
- **Did:** Nate gave up to another hour for 10% more. It took about 35 minutes, with 1 to 6 minute probes on teapot's GPU 0. All runs: six configs, 12 players × 32 hands, sorted batches.
- **Results:** samples/s after the first third. Start: 8,944/s, 0.39 of the W1024 MLP (22,738/s).

  | Change | Samples/s | Gain |
  |---|---|---|
  | Learner's blocks in 16-bit numbers (bf16) | 11,648 (other two probes: 11,514 and 11,494, +28%) | +30% |
  | bf16 in the whole net, Q head too | 11,317 | +27% |
  | bf16 blocks, TF32 matrix products elsewhere | 11,693 | +31% |
  | TF32 only | 9,462 | +6% |
  | Fused AdamW | 8,923 | none |

  - With bf16 blocks, other sizes: 8 layers 8,782/s, width 256 9,461/s, whole-hand history 5,596/s (was 4,493).
  - File: `results/generalist_explore/checks/speed_probes.json`.
- **How it works:** the learner's time is nearly all GPU math: building the batch takes 0.017 s of 0.234 s. `half_precision_blocks` runs the matrix products of the blocks with 16-bit inputs, which the GPU does faster. Weights, optimizer, the running sum of tokens, LayerNorms and the Q head stay in 32 bits. The players, the saved weights and scoring are 32-bit too.
- **Checks:**
  - Gradient of one 3,200-sample batch, 16-bit blocks against 32-bit: 0.4% apart on a new net, 1.1% on a net after 400 updates. Half the batch instead of all of it: 4% and 12%.
  - 1,000 updates each way, same seed: loss over the last 200 is 0.60 of the score variance with 32 bits and 0.58 with 16-bit blocks.
  - A test caught a bug: the fast players copied the learner's switch and also played in 16 bits. Fixed, and the probes were run again.
- **Learned:** bf16 keeps the range of a 32-bit number and drops digits. Kalamkar 2019 (preprint, abstract) reports the same results as 32-bit "in the same number of iterations and with no changes to hyper-parameters". Its networks are convolutional, recurrent and recommendation nets, not transformers.
- **Limits:** one seed, 3.2M samples, training loss only. A small difference in final play would not show here.
- **Next:** Nate approved it the same night (decision log 2026-12-31, "M6 transformer blocks train in 16-bit numbers"). It is on by default for the transformer.

## 2026-12-31 — Transformer speed, third round: one GPU goes from 11,650 to 19,000 samples/s; scoring from 125 to 19 core-minutes per net (`generalist_explore`, section 3)
- **Did:** Nate asked for more speed until teapot is free, with round 1 under 3 hours in total. Same probes as before: GPU 0, six configs, 12 players × 32 hands, 16-bit blocks.
- **Results, training:** each row adds to the one above it.

  | Change | Samples/s | Same result as before? |
  |---|---|---|
  | Start: 16-bit blocks | 11,648 | |
  | 1. Hands packed into bits on their way to the learner | 13,738 | exactly |
  | 2. The last block updates only the summary token | 14,214 | up to rounding |
  | 3. Learner's blocks compiled | 15,467 | up to rounding |
  | 4. Parts of 800 samples, not 400 | 16,382 | up to rounding |
  | 5. NVIDIA's GPU sharing service (MPS) | 19,045 | yes: it only changes how programs share the GPU |

  - No gain: 6 to 16 players (13,169 to 13,980/s), no attention mask on full parts (13,698).
  - The MLP gains from change 1 too: 22,738 to 29,461/s with 24 players of 16 hands.
  - Several arms on one GPU, with change 5, 8 or 6 players each: two give 29,600/s together, three 33,800/s. Three of the largest arms (8 layers, width 256, whole hand) at once run out of memory with parts of 800, and use 23.1 of 24 GB with parts of 400.
- **Results, scoring:** one net on 300 deals of all six configs.

  | | Core-minutes |
  |---|---|
  | Before (estimated from 6 deals per config) | about 125 |
  | 6. Heuristic's sampling loop in C | not timed alone |
  | 7. Many games side by side, one GPU call for all waiting decisions | 19 with both |

  - 98% of the heuristic's time was one loop, `beat_chance`: 200 shuffles of the unseen cards per estimate, in Python.
- **How it works:**
  - 1: every number the net is fed is 0 or 1 but took 32 bits. `pack_hand` uses one bit each, so 3,200 samples shrink from 49 MB to 1.6 MB, and it refuses any other number.
  - 2: only the summary token is read after the last block, so the other tokens' last update was thrown away.
  - 3: PyTorch joins the blocks' small steps into fewer GPU programs. A profile showed the GPU busy for only 62 ms of a 115 ms update; the rest was Python launching steps.
  - 5: without it the learner and its players take turns on the GPU. With it their work runs at the same time.
  - 6: `beat_chance.c` draws the same random numbers in the same order.
- **Checks:**
  - Full suite passes. The generalist gates pass on a GPU with 16-bit blocks and changes 1 to 3: shuffled returns give a loss of 1.005 of the score variance, and the old 4p1d run is identical.
  - Change 2 matches PyTorch's own layer.
  - Change 6: 40 hands per config between heuristics are identical, the state of the random generator included, on the laptop and on teapot.
  - Change 7: scores equal one-at-a-time scoring for both nets in the tests, and on teapot for one saved net on 6 deals of 4p1d and 8p2d.
- **Audit (fresh agent, Mode 4):** no error in the net's maths or in a new training run. It failed three checks, now fixed: a continued transformer could start with a cold optimizer and no warmup (refused now); two planted bugs passed the tests (returns not sorted with their samples, weights not copied to the players; both caught now); and the gates did not use 16-bit blocks (they do on a GPU now).
- **Speed test** (two runs of 11 minutes on GPU 0, without change 5): transformer 16,742/s with 12 players × 32 hands, MLP 29,856/s with 24 × 16. Ratio 0.56, above the floor of 1/3. At the same time the gates passed again on GPU 1 with the final code. Files: `results/generalist_explore/checks/speed_test.json` and `generalist_gates_transformer.json`.
- **Launch of round 1:** the speed test ended at 5:02 AM PST, but round 1 started at 7:31 PM. The launch waited on a laptop connection that had dropped. Two starts were cut short: one because three scorings at once left GPU 0 at 22.7 of 24 GB (now two at once), one because the GPU sharing service was still shutting down. Round 1 now runs on teapot alone. Its diff is saved in its log folder.
- **Limits:** the steps in the first table are probes of 1 to 3 minutes on a shared box. Change 5 has no long run yet. The C loop has to be compiled once per machine; without it the Python loop runs.
- **Choice for round 1:** one arm per GPU and 12 × 32, as decided. Packing three arms per GPU would save more time but changes that layout.
- **Next:** round 1 is running. Nate reviews its results, and the changes here, before round 2.

## 2026-12-31 — Transformer round 1: 3e-4 is the best rate on average, reading the whole hand does not help, and the top five arms are too close to rank (`generalist_explore`, section 4)
- **Did:** Trained and scored the 11 arms of stage plan section 4, round 1, by the rule set before the run. Exploration on dev deals, one training seed (40). Score: points per hand above an equal share, one seat against heuristics, six configs equally, 300 deals each (deal seed 60).
- **Results:**

  | Arm | Early (8M, 12M) | Late (16M, 20M) | Rule |
  |---|---|---|---|
  | 8 layers, 3e-4 | -0.022 | +0.023 [+0.010, +0.037] | kept, late score |
  | 8 layers, 1e-4 | -0.048 | +0.020 [+0.006, +0.034] | kept, late score |
  | Width 256, 1e-4 | -0.017 | +0.018 [+0.004, +0.032] | kept, late score |
  | Base, 3e-4 | -0.006 | +0.016 [+0.003, +0.029] | kept, late score |
  | Width 256, 3e-4 | -0.012 | +0.015 [+0.001, +0.028] | dropped |
  | Whole hand, 3e-4 | -0.034 | -0.002 [-0.015, +0.012] | dropped |
  | Width 256, 1e-3 | -0.042 | -0.004 [-0.018, +0.009] | kept, climbed most of the rest |
  | Base, 1e-4 | -0.033 | -0.006 [-0.019, +0.007] | dropped |
  | 8 layers, 1e-3 | -0.012 | -0.016 [-0.029, -0.004] | dropped |
  | Base, 1e-3 | -0.008 | -0.020 [-0.034, -0.007] | dropped |
  | Whole hand, 1e-4 | -0.035 | -0.024 [-0.037, -0.010] | dropped |
  | MLP generalist, same samples | -0.020 | -0.015 [-0.028, -0.002] | comparison |

  - **Whole hand minus 15 moves, same deals:** -0.017 [-0.028, -0.006] at 1e-4 and -0.017 [-0.029, -0.006] at 3e-4. Clearly worse at both rates, so the rule drops it. By deck the two rates disagree: at 3e-4 the loss is all on two decks (-0.039), at 1e-4 it is mostly on one deck (-0.022).
  - **Learning rate:** average late score of the three sizes is +0.011 at 1e-4, +0.018 at 3e-4 and -0.014 at 1e-3. 1e-4 did not win, so the rule does not add 3e-5. No arm blew up (no NaN, largest gradient norm after the first fifth of training 8.8), so it does not ask for warmup or clip arms.
  - Files: `results/generalist_explore/transformer_round1.json`, and the score files in `results/generalist_explore/runs/`.
- **Looked at after the rule, not part of it** (one-off script, not committed yet):
  - On the same deals the best arm leads the other four of the top five by 0.004 to 0.009, and every one of those intervals covers 0. Width 256 at 3e-4 missed the cut by 0.001.
  - Those five beat the MLP at the same samples by 0.029 to 0.038, all intervals clear of 0.
- **By config:** every net, the MLP too, still loses to heuristics at 3 players (-0.07 to -0.14). The top five gain on 5 to 8 players (+0.02 to +0.09).
- **Learned:** the sizes cannot be told apart at 20M samples. The rate can: 1e-3 ends lowest at every size. The low rate starts slower and catches up, most of all with 8 layers.
- **Limits:**
  - The intervals cover luck in the deals, not in training. Another training seed could reorder close arms.
  - The transformer had 11 tries and the MLP one, at settings tuned on 4p1d. The MLP also trains faster per hour. So this is not a claim that the transformer is better.
  - Heuristics only. No mixed tables yet.
- **Run:** 7:31 to 10:12 PM PST, 2 h 41 min with scoring, 9,000 to 20,500 samples/s per arm. No arm or scoring failed. Another program's scoring slowed the two 8-layer arms that started at 8:09 PM from 13,500 to 5,000 samples/s for about 3 minutes, and less for 2 more. That changes speed, not samples.
- **Open questions:** whether the climber pick is real (it started lowest at 8M, and the other two 1e-3 arms fell); how the kept arms do at mixed tables.
- **Next:** Nate reviews before round 2.

## 2027-01-01 — Transformer round 2: at 100M samples the best arms and the MLP are level, and whole-hand history is still behind (`generalist_explore`, section 4)
- **Did:** Trained seven arms on from 20M to 100M samples (training seed 41) and read them by the rule set before the run. Score: points per hand above an equal share, one seat against heuristics, six configs equally, 1,000 new dev deals each (deal seed 61). Late score: the average of the nets at 96M and 100M. Exploration, not evidence.
- **Results:**

  | Arm | Late score | Minus the MLP, same deals | Rule |
  |---|---|---|---|
  | Width 256, 3e-4 | +0.095 [+0.087, +0.103] | -0.000 [-0.008, +0.007] | candidate |
  | 8 layers, 3e-4 | +0.092 [+0.085, +0.100] | -0.003 [-0.010, +0.005] | candidate |
  | 8 layers, 1e-4 | +0.087 [+0.079, +0.094] | -0.008 [-0.016, -0.001] | ties with the second place |
  | Width 256, 1e-3 | +0.082 [+0.074, +0.089] | -0.014 [-0.021, -0.006] | behind |
  | Base, 3e-4 | +0.082 [+0.075, +0.089] | -0.014 [-0.021, -0.006] | behind |
  | Width 256, 1e-4 | +0.074 [+0.067, +0.082] | -0.021 [-0.028, -0.013] | behind |
  | Whole hand, 3e-4 | +0.072 [+0.065, +0.079] | -0.023 [-0.031, -0.015] | behind |
  | MLP generalist | +0.095 [+0.088, +0.102] | | comparison |

  - **Whole hand minus 15 moves:** -0.010 [-0.016, -0.003]. One deck -0.007 [-0.017, +0.004], two decks -0.013 [-0.021, -0.004]. Not ahead, so the rule drops it for good. This is against heuristics only; learned opponents were not tried.
  - **8 layers minus 4, both at 3e-4:** +0.011 [+0.004, +0.017].
  - **Gate triggers:** none fires. No arm diverged, 8 layers are not worse than 4, and the best arm is level with the MLP.
  - **By config:** every net still loses a little at 3 players (-0.004 to -0.077) and wins everywhere else.
  - Files: `results/generalist_explore/transformer_round2.json`, by `scripts/read_transformer_round2.py`, and the score files in `results/generalist_explore/runs/`.
- **Learned:**
  - The lead of round 1 did not last. The top arms were ahead of the MLP by about 0.03 at 16M to 20M, and are level or behind at 96M to 100M.
  - Size pays off with more samples: base was level with the large nets at 20M and is 0.011 to 0.013 behind the two best now.
- **Limits:**
  - One net's score moves between two saves 4M samples apart: whole hand went from 0.054 to 0.090 from 96M to 100M, and the other runs moved by 0.003 to 0.013. The intervals cover luck in the deals only, so they are too narrow for ranking close arms.
  - One training seed per arm. The MLP had one try, with settings tuned on 4p1d.
  - Equal samples, not equal hours. In the speed test the MLP trained at 29,900 samples/s; the two best arms ran at about 13,100 to 13,500.
- **Run:** 11:16 AM to 6:53 PM PST, 7 h 37 min with scoring. Training ended at 5:35 PM.
  - A first start at 11:11 was stopped after 5 minutes: the launcher checked whole hand against the wrong base run and refused it.
  - One MLP scoring ran out of GPU memory. Workers kept about 2 GB each over 1,000 deals. Each worker now has a cap (`--worker-gpu-gib`); in a 30-deal test the scores were the same with and without one. That scoring was run again, but the launcher's log still counts it as failed.
- **Open questions:** do the two candidates still climb after 100M; are they better than the MLP against learned opponents, where the heuristics say level.
- **Next:** Nate reviews before round 3.

## 2027-01-01 — Five late saves, not two: whole hand stays dropped, and the larger nets' lead over base is gone (`generalist_explore`, section 4)
- **Did:** Scored the nets at 84M, 88M and 92M for four arms and the MLP, on the same 1,000 deals per config as round 2, and averaged the five saves from 84M to 100M. Nate asked for it because whole hand jumped from 0.054 to 0.090 between 96M and 100M. No training; 63 minutes on both GPUs. The rule was written after the first round 2 results and before these scores.
- **Results,** points per hand above an equal share, against heuristics:

  | Net, all arms at 3e-4 | 84M | 88M | 92M | 96M | 100M | Average of five |
  |---|---|---|---|---|---|---|
  | Width 256 | 0.077 | 0.077 | 0.101 | 0.096 | 0.093 | +0.089 [+0.082, +0.096] |
  | MLP | 0.085 | 0.076 | 0.089 | 0.099 | 0.092 | +0.088 [+0.081, +0.094] |
  | 8 layers | 0.071 | 0.092 | 0.080 | 0.090 | 0.095 | +0.086 [+0.079, +0.092] |
  | Base | 0.090 | 0.097 | 0.076 | 0.077 | 0.086 | +0.085 [+0.079, +0.092] |
  | Whole hand | 0.080 | 0.086 | 0.079 | 0.054 | 0.090 | +0.078 [+0.071, +0.085] |

  - **Whole hand minus base:** -0.007 [-0.012, -0.002]. All below 0, so by the rule whole hand stays dropped.
  - **Width 256 minus base:** +0.004 [-0.001, +0.009]. **8 layers minus base:** +0.000 [-0.004, +0.005].
  - **Minus the MLP:** width 256 +0.001 [-0.005, +0.007], 8 layers -0.002 [-0.008, +0.003], base -0.003 [-0.009, +0.003].
  - File: `results/generalist_explore/transformer_round2_extra_saves.json`, by `scripts/read_round2_extra_saves.py`.
- **Learned:**
  - **This corrects the entry above.** "Size pays off with more samples" rested on two saves where base was low. Over five saves, width 256, 8 layers, base and the MLP cannot be told apart.
  - The gap between two nets moves by 0.01 to 0.02 from save to save. That is larger than the gaps we are trying to rank.
- **Limits:** the intervals leave out that movement. Whole hand minus base at each save: -0.010, -0.011, +0.004, -0.023, +0.004. So "not ahead" is solid and "behind" is not. One training seed per arm, and heuristic opponents only.
- **Open questions:** does whole hand help against learned opponents; does the MLP flatten before 600M (its scoring is queued); what length should round 3 have.
- **Next:** talk through with Nate. No round 3 run is planned yet.

## 2027-01-02 — Against learned opponents the MLP beats every transformer arm, and base is the best transformer (`generalist_explore`, section 4)
- **Did:** Scored the seven round 2 arms and the MLP at the two mixed tables: 300 new dev deals per config (deal seed 62), every seat, three seatings, five saves from 84M to 100M samples. The rule was set before any score. 64 minutes on both GPUs, 96 scorings, none failed.
- **Results,** points per hand above an equal share. The mixed-nets table decides.

  | Net | Mixed nets | Minus base, saves ahead | Styles | Minus base |
  |---|---|---|---|---|
  | MLP generalist | -0.131 [-0.136, -0.125] | +0.026 [+0.020, +0.032], 5 of 5 | +0.111 [+0.105, +0.117] | +0.025 [+0.019, +0.031] |
  | Base, 3e-4 | -0.157 [-0.163, -0.151] |  | +0.086 [+0.080, +0.092] |  |
  | Width 256, 3e-4 | -0.163 [-0.169, -0.157] | -0.006 [-0.011, -0.002], 1 of 5 | +0.071 [+0.065, +0.077] | -0.014 [-0.019, -0.009] |
  | Width 256, 1e-4 | -0.166 [-0.173, -0.160] | -0.010 [-0.014, -0.005], 0 of 5 | +0.069 [+0.062, +0.075] | -0.017 [-0.022, -0.012] |
  | 8 layers, 3e-4 | -0.168 [-0.174, -0.163] | -0.012 [-0.016, -0.007], 0 of 5 | +0.079 [+0.073, +0.085] | -0.007 [-0.011, -0.002] |
  | Width 256, 1e-3 | -0.170 [-0.176, -0.163] | -0.013 [-0.017, -0.008], 0 of 5 | +0.068 [+0.062, +0.074] | -0.018 [-0.023, -0.013] |
  | Whole hand, 3e-4 | -0.171 [-0.177, -0.165] | -0.014 [-0.019, -0.010], 0 of 5 | +0.069 [+0.062, +0.075] | -0.017 [-0.022, -0.012] |
  | 8 layers, 1e-4 | -0.173 [-0.179, -0.166] | -0.016 [-0.021, -0.011], 0 of 5 | +0.068 [+0.061, +0.074] | -0.018 [-0.023, -0.013] |

  - **The rule:** no arm beats base, so base at 3e-4 is the transformer that goes on.
  - **Minus the MLP:** base -0.026 [-0.032, -0.020] at mixed nets and -0.025 [-0.031, -0.019] at styles. It is behind at all five saves at both tables. Every other arm is further behind.
  - **Whole hand:** behind base at all five saves at both tables. This was its test against learned opponents.
  - **By config, base minus the MLP at mixed nets:** -0.057 at 3 players, -0.038 at 4, -0.022 at 5, -0.027 at 6, -0.012 at 7, -0.001 at 8.
  - File: `results/generalist_explore/transformer_mixed_tables.json`, by `scripts/read_arms_mixed_tables.py`.
- **Learned:**
  - Heuristics hid this. There, base and the MLP were level (-0.003 [-0.009, +0.003] over the same five saves).
  - The gaps mostly keep their sign from save to save here, and the gap to the MLP always does. Against heuristics they did not. So this is a better test for choosing between nets.
  - Larger nets are behind base at both tables, by 0.006 to 0.018. Why is not known. They may need more samples.
- **Gate triggers:** round 2's reading against heuristics fired none. At these tables two of the three hold: the best arm trails the MLP at equal samples, and 8 layers are worse than 4. Whether that builds the gate is Nate's decision.
- **Limits:** one training seed per arm. All opponents at the deciding table are MLPs from the same family as the compared MLP, and one is its own later self, so it may know their play better. The styles table has one such net and shows the same gap. Equal samples, not equal tuning: the MLP's settings come from the specialist stage.
- **Scoring moved to the GPU:** the long MLP runs' scoring was stopped on the CPU with 13 of 39 commands done, and the rest runs on the GPU with Nate's yes. The 6-player bots command from scratch is played again, so both starts use the same hardware on every config and table.
- **Open questions:** does base catch the MLP with more samples; does the gate help; why is the gap largest at small tables.
- **Next:** read the long MLP runs, then talk through round 3 with Nate.

## 2027-01-02 — The long MLP runs: both still climb at 600M, and the 300M start's lead is mostly extra training (`generalist_explore`, section 2)
- **Did:** Scored both 600M runs at 150M, 300M, 450M and 600M against five kinds of opponent: 1,000 new dev deals per config (deal seed 59), every seat, three saves per point. The reading was fixed by Nate on 2026-12-31, before any score.
- **Results,** points per hand above an equal share, average of the six configs:

  | Opponent, start | 150M | 300M | 450M | 600M | Gain from 450M to 600M |
  |---|---|---|---|---|---|
  | Random, scratch | +1.139 | +1.179 | +1.181 | +1.176 | -0.005 [-0.009, -0.001] |
  | Random, from 300M | +1.178 | +1.176 | +1.182 | +1.187 | +0.004 [+0.001, +0.008] |
  | Greedy, scratch | +0.870 | +0.880 | +0.870 | +0.850 | -0.020 [-0.025, -0.015] |
  | Greedy, from 300M | +0.879 | +0.880 | +0.871 | +0.890 | +0.019 [+0.014, +0.023] |
  | Heuristic, scratch | +0.140 | +0.240 | +0.281 | +0.307 | +0.026 [+0.021, +0.032] |
  | Heuristic, from 300M | +0.289 | +0.299 | +0.313 | +0.330 | +0.018 [+0.012, +0.023] |
  | Styles, scratch | +0.163 | +0.247 | +0.277 | +0.291 | +0.014 [+0.011, +0.017] |
  | Styles, from 300M | +0.284 | +0.299 | +0.306 | +0.313 | +0.006 [+0.004, +0.009] |
  | Mixed nets, scratch |  | +0.018 | +0.056 | +0.071 | +0.015 [+0.012, +0.018] |
  | Mixed nets, from 300M |  | +0.073 | +0.086 | +0.094 | +0.008 [+0.005, +0.011] |

  | Opponent | 300M start minus scratch, both at 600M | The same at equal training in all |
  |---|---|---|
  | Random | +0.010 [+0.006, +0.014] | +0.000 [-0.004, +0.004] |
  | Greedy | +0.040 [+0.034, +0.045] | +0.031 [+0.025, +0.036] |
  | Heuristic | +0.024 [+0.017, +0.030] | -0.007 [-0.014, -0.001] |
  | Styles | +0.022 [+0.019, +0.025] | +0.008 [+0.005, +0.011] |
  | Mixed nets | +0.023 [+0.020, +0.027] | +0.002 [-0.001, +0.006] |

  "Equal training in all" is the 300M start at 300M minus scratch at 600M. The 300M start had 300M samples of 4p1d behind it before its run began, so each then has 600M. This comparison was added after the scores were read.

  | Opponent, on 4p1d | 300M start minus the 300M specialist | Scratch minus the 300M specialist |
  |---|---|---|
  | Random | -0.005 [-0.017, +0.007] | -0.005 [-0.017, +0.007] |
  | Greedy | -0.016 [-0.031, -0.000] | -0.051 [-0.068, -0.034] |
  | Heuristic | +0.067 [+0.046, +0.088] | +0.036 [+0.016, +0.056] |
  | Styles | +0.026 [+0.015, +0.037] | +0.002 [-0.009, +0.012] |
  | Mixed nets | +0.030 [+0.018, +0.040] | +0.010 [-0.001, +0.021] |

  - File: `results/generalist_explore/long_runs_reading.json`, by `scripts/read_generalist_long_runs.py`.
- **Learned:**
  - **The 300M start is the best MLP so far.** At 600M it leads scratch against all five kinds of opponent.
  - **Its lead is mostly extra training.** At equal training in all, the two are within 0.008 against the heuristic, styles and mixed nets, and the sign differs. Greedy is the exception: 0.031 for the 300M start.
  - **Neither run is flat at 600M** against the heuristic, styles or mixed nets. Scratch gains about twice as much as the 300M start over the last 150M at styles and mixed nets, as expected of a net with less training behind it.
  - **Learning all six configs did not hurt 4p1d.** The 300M start is ahead of the specialist it came from against the heuristic, styles and mixed nets, and slightly behind against greedy. It also has 600M more samples behind it, so this does not show what a specialist would reach with the same training.
  - **Scratch gets worse against greedy** while it improves against better opponents.
- **Hardware:** 7 and 8 players were scored on the CPU, the rest on the GPU. The one job played on both (6 players, scratch, scripted bots) gave the same score on 35,990 of 36,000 rows, and the means differ by 0.00004. So the two can be read together.
- **Limits:** one training seed each, on dev deals. At the nets table both runs meet their own earlier self. The pilot net came from the 300M net, so it may play more like the 300M start.
- **Open questions:** where the MLP flattens; why scratch falls against greedy.
- **Next:** base against the MLP at 300M, from the run now on teapot.
