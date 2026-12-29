# Stage plan — `specialist`

Milestone: M4 `specialist` · planned 2026-12-01 · several sittings, one stage each

M4 (plan §5): the pre-registered config trains on the 3 test seeds; the ladder (rule 3) runs once on
the sealed deals; the outcome is logged pass or fail. The manifest's explore → pre-register →
confirm order applies inside the milestone.

Dev / test split (rules 1–2, unchanged): dev = training seeds ≥ 10 (20, 21, 23 used) and dev deals
(seed 22, 1,000 deals); test = training seeds 0–2 and `data/sealed-deals/4p1d/` (50,000 deals,
hashed). Every choice below (L, checkpoint rule, BR settings) is made on dev. Test is touched once.

## Decisions settled with Nate (2026-12-01; decision-log entries offered)
- The 300M long run at the final config is M4 step 0, M4's explore step. Seed 20, dev deals, no claims.
- The long run trains W1024 only. Both confirm arms (W1024, W512) train to the same L. The confirm's
  W512 arm answers the 2026-11-30 revisit-if ("1024 stalling below 512").
- Checkpoint rule: each confirm seed is scored at its final checkpoint, at a fixed L. No selection
  step. Weight averaging is deferred (rule 6 would need its own ablation).
- The long run scores every 2nd checkpoint (every 2,500 updates, about 38 checkpoints).
- The exploitability rung runs on the 3 W1024 confirm nets only. The W512 arm gets only the paired
  width comparison.
- Expert iteration is not part of M4. It stays the open decision at `belief_search` (2026-11-28).

## Stage 1 — long run (step 0)

### Goal
One W1024 run at the final config to 300M samples on dev, scored by checkpoint, so Nate can read L.

### Pieces (one function or one run each; Claude writes, Nate checkpoints)
1. Slug argument: runs and their results land under `runs/specialist/` and
   `results/specialist/`, not `specialist_explore`. Plumbing only, no ML gates.
2. Budget probe on teapot: 750 updates at W1024 (training) and an eval probe (heuristic and greedy,
   100 dev deals). Nate's yes before step 3.
3. Long run: W1024, Adam 3e-4, seed 20, 24 actors, 93,750 updates (300M), checkpoint every 1,250.
   Config only, so gates are exempt.
4. Score every 2nd checkpoint vs heuristic, greedy, the styles table and the nets table on 1,000
   dev deals (seed 22), plot the curves (`scripts/evaluate_checkpoints.py --checkpoints`,
   `--mixed-table`, `scripts/plot_checkpoint_curve.py`). Styles and nets added 2026-12-01 (Nate):
   learned-play tables split the M3 arms, and L read from heuristic alone could be too long or
   too short. Their M3 opponent nets are symlinked read-only into the worktree's `runs/`.
   Caveat: the nets-table opponents are 120M–300M RMSprop nets; a flat nets curve late in the
   run may mean the opponents are beaten, not that learning stopped.
5. Nate reads L (≤ 300M), mainly from heuristic and nets, greedy weighed least. Decision-log
   Finding for the run and an entry for L.

### Check that fails if the code is wrong
Piece 1's test (a run named under a slug lands in that slug's folder). The full suite stays green.
The curve at the end has scored checkpoints from 0 to 93,750.

### Budget
- Training estimate: about 9.8 h (W1024 Adam 3.9 h per 120M, M3 set 11, real). Replaced by the probe.
- Eval estimate: 38 checkpoints × 2 fields × 1,000 deals, 1v3 with seat rotations, 39 workers:
  about 0.8 h. Replaced by the probe.
- Re-estimated before launch: 2026-12-01, piece 2 probes on teapot at `206de97` (worktree
  `stacker-bot-m4`; suite 659 passed, 1 skipped). Logs: `scratch/probe_*.out`,
  `runs/specialist/probe_m4_w1024adam_a24_u750_seed20/`.
  - Training probe: 750 updates, W1024 Adam 3e-4, seed 20, 24 actors, GPU learner. Median
    9,729 samples/s over updates 51–750, 255 s wall, no NaN (M3 probes: 9,736 and 9,750).
  - Eval probe: checkpoints 0 and 750, 100 dev deals (seed 22), one checkpoint per worker.
    Heuristic 79 s per checkpoint (0.79 s/deal), greedy 16 s (0.16 s/deal).
  - Training: 300M ÷ 9,729/s = 8.6 h at the probe rate; 9.8 h at set 11's real rate (3.9 h per
    120M, same config and box). Planned at 9.8 h.
  - Eval: 39 checkpoints (0 to 92,500 every 2,500, plus 93,750) × 1,000 deals. Heuristic 13 min
    per checkpoint, one wave on 39 workers; greedy about 3 min more. About 0.3 h, planned 0.5 h.
  - Styles and nets tables (added after the probe): 20-deal smoke runs on checkpoint 750 pass
    (styles 24 s, nets 18 s, one worker). M3 W1024 timings per checkpoint per worker: styles
    about 19 min, nets about 14 min; 39 checkpoints in one wave each, about 0.6 h.
  - Total: about 10.9 h; about 12 h if the box is shared as in M3's 300M run (+18%).

## Stage 2 — exploitability rung
Best response (BR): a DMC learner in one seat, trained against 3 frozen copies of the specialist.
Settled 2026-12-01 (decision log: "ladder rung 4 …" and "BR settings"):
- Rung 4 passes if (heuristic BR's edge − specialist BR's edge), paired per deal on the same deals,
  has a 95% CI lower bound > 0. Non-gating: M4 rests on rungs 1–3; a fail is noted as a limitation.
- BR starts as a copy of the specialist; frozen seats greedy (ε = 0); BR seeds 30–32, one
  specialist BR and one heuristic BR per seed.
- BR budget from one dev curve: BR to 120M vs the M3 W1024 seed-20 net (checkpoint 37500),
  pre-registered where its edge flattens.

### Mode 2 spec (agreed 2026-12-01; model page module `fixed`)
- π₀: the policy attacked: frozen net Q_θ₀ greedy (a = argmax_k Q_θ₀(s, a_k)), `heuristic_agent`,
  or `greedy_agent` (known-answer check only; amended 2026-12-02, Nate: was `random_agent`,
  which leaves M3 too little room, +1.102 of +1.25, and has no fixed habits to exploit).
- Learning seat i ~ uniform {0..3} per hand, drawn after the deal from the hand rng.
- BR net Q_φ, φ = θ₀ at start, fresh Adam, ε 0.01. Samples (s_t, a_t, G_i) from seat i only;
  eq. 5 MSE loss unchanged. Shapes unchanged at every boundary.
- ê = BR 1v3 duplicate-deal edge vs π₀ (`evaluate_checkpoints.py`).
- Code pieces: (a) move `load_checkpoint_net`, `checkpoint_agent` into `src/stacker`;
  (b) `self_play_hand` `chair_seat` → `fixed_seats` + `fixed_agent`, chair tests unchanged;
  (c) `actor_loop` `fixed_policy` (None | heuristic | random | checkpoint path), frozen net loaded
  once per actor in eval + no_grad, i drawn per hand; (d) `train` / `train_dmc.py`
  `--best-response-of` (π₀) and `--start-from` (θ₀), required together, so the three runs can
  pair any θ₀ with any π₀; net shape and window read only from θ₀'s config.json (net flags
  refused with it); θ₀ into both nets, `fast_actor` refused. (Amended 2026-12-02, Nate: was
  `--best-response-of` alone.)
- Gates (rules for 3 and 6, dev BR seed 33: decision log 2026-12-02): shapes; overfit (re-run);
  loss scale within 2× of θ₀'s last-10-update mean, over 2,048 samples; determinism incl. frozen seats;
  split (BR seeds ≥ `DEV_SEED_MIN`, not 0–2); frozen weights bit-identical after 100 hands, in one process; decode
  (every sample from seat i, count = seat i's turns). Known answer: BR of the M3 net vs 3 greedy
  seats beats the M3 net's own edge vs greedy (3M samples, teapot; final checkpoint's paired
  95% CI above 0; 1M and 2M checkpoints are trend only).
- Risks: slow path at ~¼ samples per hand (fast-actor path only if the probe demands); fresh Adam
  on warm weights may dip ê early (lr warmup as config if so).

### Pieces (planned one at a time)
1. `/ml-engineer` Mode 2 spec: equations, shapes, how 3 frozen seats generalize the heuristic chair
   (today 1 fixed seat, slow actor path only), `model/main`. Nate agrees before code.
2. Code pieces from the spec, then all 7 gates and the known-answer check (BR vs 3 greedy
   seats beats the specialist's own score there).
3. Budget probe on teapot (specialist BR and heuristic BR; heuristic seats may be the slow side).
4. Dev BR to 20M vs the M3 net (amended 2026-12-02 from 120M; decision log), edge scored by
   checkpoint (`evaluate_checkpoints.py --field-run`); extended only if still rising at 20M.
   Nate reads the budget. **Done 2026-12-03:** edge rises by about 8M, flat after (+0.0135 mean
   over 8–20M, about ±0.016 per point); not rising at 20M. Budget: 20M per confirm BR (decision
   log 2026-12-03).
Budget, probed 2026-12-02 on teapot (24 actors, GPU 0, 120 s): BR vs M3 nets 798 samples/s with
per-actor frozen copies, 1,543 with one shared copy (`a3506fd`); BR vs heuristic 1,082. Dev BR
20M about 3.6 h; one checkpoint vs the M3 field about 6 min on 39 workers. Real 20M run
2026-12-03: 3.9 h at 1,432 samples/s; one checkpoint scored on 12 workers took about 20 min
(the scorer splits work per checkpoint, so one checkpoint uses 1 worker).

### Was 20M samples enough? (added 2026-12-27, after the confirm; exploratory)
**Why:** the 20M budget came from one curve, against the 120M net. Its trend over 2–20M is +0.005
points per hand per 10M samples [−0.004, +0.014], which fits a flat line and also a slow climb.
The three exploit nets that attacked the 300M nets were scored only at their final checkpoint.

**What is run (Nate, 2026-12-27):** one new exploit run of 30M samples, with a score at every 2M.
- Target: the seed-20 300M net, the start net of the training arms. No exploit net has attacked it.
  The confirm nets of seeds 0–2 are test-seed nets, so they stay out (frozen rule 2).
- Recipe: as in the confirm's exploit runs (Adam, lr 3e-4, ε 0.01, 24 actors, starts as a copy of its
  target). Training seed 35, 9,375 updates, a checkpoint every 625 updates (2M samples).
- Test: each checkpoint plays 1v3 against the target on the same 2,000 new dev deals, seed 54, while
  the training goes on (`evaluate_checkpoints.py --field-run`). `scripts/read_exploit_curve.py` prints
  the curve so far, and gives a verdict only when all 15 checkpoints are scored.

**Two readings, both with a 95% bootstrap CI over deals:**
- **Trend:** the slope of a straight line through the 15 checkpoints, in points per 10M samples.
- **Gain after 20M:** the average edge over 22–30M minus the average over 12–20M. An early rise that
  then stops tilts the line too, so the trend alone cannot show a climb after 20M.

**Rule, set before the run:**
- **Both CIs above 0:** 20M was too short. Nate then decides on a longer run. The optimizer's memory
  is saved with each checkpoint, so this run can continue from 30M.
- **Neither above 0:** it closes as "no clear sign that the edge climbs past 20M". The top of the
  trend's CI is recorded as the fastest climb this run could not rule out.
- **Only one above 0:** unclear, and Nate decides.
- The average edge over 22–30M is reported beside the verdict: it says whether a weakness was found.

**Limits:** diagnostic only, no claims, and the confirm's rung 4 result stands. One run against one
target. The CIs cover luck in the deals, not luck in training. The edge is a lower bound.

**Outcome at 30M (2026-12-27): unclear.** Trend +0.0034 per 10M samples [+0.0003, +0.0065], above 0.
Gain after 20M +0.0012 [−0.0050, +0.0074], not above 0. Average edge over 22–30M +0.0067 [−0.0008,
+0.0142]. 5.8 h of training, 6.0 h with the scoring
(`results/specialist/checks/exploit_curve_30m.json`). Nate chose to carry the run on.

**Carried on to 60M (Nate, 2026-12-27; rule set before the run):** 30M more samples from the 30M net.
- Why 30M: at the measured trend it adds about +0.010. A shorter run adds too little to see.
- Training: the same target and settings, with the optimizer's memory loaded from the 30M checkpoint
  (`--continue-optimizer`). Training seed 36, because seed 35 would replay the deals of the first
  30M. 9,375 updates, a checkpoint every 625.
- Test: the checkpoints from 22M to 60M (5 old, 15 new), all on the same 4,000 new dev deals, seed 55.
  New deals, because the first ones are why the run was carried on. `scripts/read_exploit_climb.py`
  reads them.
- **Rule:** the gain is the average edge over 52–60M minus the average over 22–30M. Its 95% bootstrap
  CI above 0 → still climbing, and Nate decides what is next. Otherwise the question closes, with
  the 52–60M edge recorded as the size found, and there is no third extension: a run extended until
  it looks positive will look positive by luck.
- Rough chance that the rule reads "climbing": 95% if the climb holds its trend, 55% at half the
  trend, 10% if the edge is flat. Estimated from the scatter of the first 30M, not measured. The
  flat case is above 2.5% because the CI covers the deals, not the wobble from one checkpoint to
  the next.
- Budget: about 6 h of training from the first run's speed, plus the last scoring. Probed again
  before launch.

**Outcome at 60M (2026-12-28): still climbing after 30M.** 20M samples was too short for this exploit net.
- Average edge over 22–30M: +0.0060 points per hand [+0.0005, +0.0116]. Over 52–60M: +0.0136
  [+0.0076, +0.0196]. Gain: +0.0075 [+0.0024, +0.0127], above 0.
- The edge is small: about 1/40 of what a 20M exploit net wins from the heuristic (+0.57).
- The confirm's rung 4 result stands, because it claims only 20M samples.
- 7.4 h of training, 7.8 h with the scoring (`results/specialist/checks/exploit_climb_60m.json`).
- Not yet known: whether the exploit net found a weakness in the 300M net, or only became a better
  player by training longer.

**Why does the exploit net win? (Nate, 2026-12-28; rule set before the scoring)** Three explanations: it
found a weakness of the 300M net (a hole), it became a better player, or it only trained longer. The
last one has a net to compare with: the ExIt control, which is the same 300M net plus ordinary self-play.
- Nets: the exploit net and the control, each averaged over its 52M, 56M and 60M checkpoints, so both
  had the same extra training. The control's 172M, 176M and 180M checkpoints are read beside them as
  context: they took 6.2 h of training against the exploit net's 13.2 h.
- Test 1: each net against three copies of the 300M net, on 8,000 new dev deals, seed 56.
- Test 2: each net on the heuristic, greedy, styles and nets tables, on 2,000 dev deals, seed 50. The
  300M net and the 180M control already have scores there. Neither rule net has been scored on them.
- **Rule**, on the exploit net minus the control, 95% bootstrap CI over deals:

  | Test 1 | Test 2, four-table average | Reading |
  |---|---|---|
  | not above 0 | any | longer training is enough to explain the edge: the question closes |
  | above 0 | below 0 | a hole: it gave up general strength to beat this net |
  | above 0 | includes 0 | unclear, leans hole: no more training |
  | above 0 | above 0 | a better player: attacking frozen copies may be a training method |

- "A better player" must also beat the 180M control before it is worth its cost, and training on it needs
  its own literature search first.
- Expected error: about ±0.004 on test 2 (from the ExIt reading), ±0.004 to ±0.006 on test 1 (an
  estimate). A test 1 gap under about 0.005 can be missed, so "not above 0" does not prove there is no hole.
- Limits: one training run per net, dev deals. The CIs cover luck in the deals, not luck in training.
- `scripts/read_exploit_cause.py` reads both tests. Budget: scoring only, roughly 1.5 to 2 h on
  teapot, probed before launch.

**Outcome (2026-12-28): a hole.** The exploit net found a small weakness of the 300M net, and it paid for it in
general strength. This closes the question. No more exploit training.

| Exploit net minus | Test 1: against the 300M net | Test 2: four-table average |
|---|---|---|
| Control, same extra training (60M) | +0.0077 [+0.0031, +0.0122] | −0.0167 [−0.0207, −0.0126] |
| Control at 180M | −0.0099 [−0.0146, −0.0053] | −0.0193 [−0.0234, −0.0154] |

- **How big:** the first gap is about 1 point per 130 hands. It is a lower bound, because the exploit net was
  still improving at 60M.
- **Where the strength went:** about 70% of the lost average is the greedy table alone (−0.0464 [−0.0550,
  −0.0379]). On the nets table the two are level (+0.0011 [−0.0047, +0.0068]).
- **Not a training method:** 180M samples of ordinary self-play took 6.2 h against 13.2 h, and beat the 300M net
  by about twice as much (+0.0212 against +0.0113).
- **Not tested:** which situations the weakness is in, and whether the 180M control still has it.
- 2.6 h of scoring against 1.5 to 2 h planned, because teapot was busier than in the probe
  (`results/specialist/checks/exploit_cause.json`).

**Not run:** scoring the saved checkpoints of the three confirm exploit runs (59 min on teapot for 30
checkpoints, probed 2026-12-27). Those runs attacked nets of seeds 0–2, so it needs Nate's call.

## Stage 3 — pre-register, confirm, ladder (outline)
Pre-registration in the decision log with Nate: hypothesis, metric (1v3 per-deal paired, 95%
bootstrap CI), N (`results/characterization/4p1d_sigma-to-n_heuristic-vs-greedy_dev_n1000_seed12.csv`, σ = 0.376), seeds 0–2, L,
final-checkpoint rule, W512 arm, ladder rungs and pass rules, budget (re-probed). Then the confirm
runs and the ladder, once, on sealed deals; summary across seeds (pattern:
`scripts/summarize_confirm.py`). The test-seed guard (`DEV_SEED_MIN`) gets its confirm path here.
Phase boundary: `/research-review` and a fresh-context `/ml-engineer` Mode 4.

Budget (placeholders, re-probed before launch):

| What | Hours |
|---|---|
| Confirm W1024 × 3 seeds at L (120M–300M) | 11.7–29.3 |
| Confirm W512 × 3 seeds at L | 4.8–12.0 |
| Ladder random / greedy / heuristic, sealed, 6 final checkpoints | under 1 |
| Specialist BR × 3 (seeds 30–32), 20M at 1,432/s = about 3.9 h each | about 11.7 |
| Heuristic BR × 3 (seeds 30–32), 20M at 1,082/s = about 5.1 h each | about 15.4 |
| BR eval, 6 final checkpoints on sealed deals | to probe |

BR rows re-estimated 2026-12-03 for the 20M budget, and the heuristic BRs added (the earlier
"about 2 h × 3" counted specialist BRs only). Both BRs of a seed start from that seed's W1024
confirm net (decision log "BR settings"), so they run after the confirm training, not beside it.
Confirm training at L = 300M is about 46 h (decision log "run length L").
Stage 3 about 75 teapot hours; M4 total with stages 1–2 (about 20 h spent) about 95. Re-probed before launch.

Re-probed 2026-12-03 on teapot at `11f64a5` (clone `stacker-bot-br`, clean; `scratch/confirm_probe.json`),
24 actors, GPU learner, median over updates after the first 5: W1024 9,159 samples/s (300M ≈ 9.1 h
each), W512 24,246 samples/s (300M ≈ 3.4 h each). BR probes: `scratch/br_confirm_probes.log`
(shared frozen net, `a3506fd`).

Real hours (queue `scratch/confirm_queue.sh`, launched 2026-12-03 17:56 PST):

| Run | Hours | Samples/s | Final loss |
|---|---|---|---|
| W1024 seed 0 | 10.1 | 8,528 | 0.267 |
| W1024 seed 1 | 9.9 | 8,651 | 0.287 |
| W1024 seed 2 | 9.9 | 8,682 | 0.336 |
| W512 seed 0 | 4.0 | 21,960 | 0.277 |
| W512 seed 1 | 4.0 | 22,041 | 0.319 |
| W512 seed 2 | 4.0 | 22,048 | 0.255 |
| Specialist BR of seed 0 (BR seed 30) | 3.8 | 1,479 | 0.290 |
| Heuristic BR of seed 0 (BR seed 30) | 5.2 | 1,064 | 0.414 |
| Specialist BR of seed 1 (BR seed 31) | 3.6 | 1,569 | 0.253 |
| Heuristic BR of seed 1 (BR seed 31) | 5.3 | 1,059 | 0.382 |
| Specialist BR of seed 2 (BR seed 32) | 3.5 | 1,571 | 0.292 |
| Heuristic BR of seed 2 (BR seed 32) | 5.2 | 1,063 | 0.356 |

Real rate is about 6% under the probe (shared box). All runs done 2026-12-06; sealed scoring at `a116621`.

## Pre-registration (confirm stages only)
Stage 3. Copied into the decision log before any confirm run starts.
Logged 2026-12-03: decision log "Pre-registration: M4 confirm, ladder, width arm and rung 4 on 4p1d" (Nate agreed in session).

## Outcome
**Pass (2026-12-06).** Ladder passes every rung at every seed (heuristic +0.256 ± 0.010); rung 4
passes (+0.55 to +0.59; specialist BR edge CIs all cover 0); width passes as no loss but shows no
gain (worst field heuristic −0.010 [−0.023, +0.003]). Real hours: training 41.9, BRs 26.6, sealed
scoring 6.3 summed over 24 parallel jobs; about 75 of 75 estimated. Results: `results/specialist/runs/` (12 run folders),
tables `results/specialist/confirm_summary.json`. Decision log 2026-12-06 Finding. Final width:
Nate's judgment call, open.
