# Stage plan — `specialist_levers`

Milestone: Phase A `specialist_levers` · planned 2026-12-08 · three stages, each fits one sitting

## Goal
Pick and test the training levers that came out of the specialist_analysis review: first a cheap
match-aware check (diagnostic), then a rival-hand auxiliary (aux) head on the MLP specialist, with
match-aware play kept only if the check says it is worth anything. Longer training stays a maybe.

Context: specialist_analysis found no confirmed weakness (T1–T5 gaps near 0, about 0.015 points
per hand; R1/R2 negative; missed sure wins negative). So no ExIt targets were named, and the
review picks levers instead (Nate, 2026-12-08: aux head + match-aware, longer training maybe).

## Stage 0 · Part A close-out of specialist_analysis (done 2026-12-08)
- (a) T5 rows get their own row type `bias` (relative Q error), their own axis label, and no
  per-hand columns; test `test_pattern_bias_rows_are_never_points_gaps`. Report rebuilt from the
  saved json, no re-run.
- (b) Provenance: seed_checks rebuilt on a clean tree, byte-identical apart from the git stamp.
  behavior_tests rebuilt again on the clean tree after the (a) commit.
- Still open, Nate's or later: tick m45-s4-review-fixes; m45 gate note "no ExIt targets named,
  no weakness confirmed"; os README bump; walkthrough artifact republish (optional).

## Stage 1 · match-aware check (diagnostic only, dev deals seed 22, laptop)
Question: how often does the move that wins the match differ from the move that maximizes
expected hand points, and what does that cost in match-win chance per match?

Replanned 2026-12-08 (Nate agreed). Mechanism: the net does not see the match score, so each
move's finish-order distribution (which seat goes 1st, which 2nd: 12 orders) is the same at every
score. It is computed once per decision by rollouts on re-dealt hidden cards, then priced at every
unfinished score vector with plain arithmetic. The outcome is the finish order, not only the net's
points, because who takes the 2 and the 1 changes who wins the match.

Match model: equal-skill players, each finish order 1/12 per hand. End rule from the stackerbot.org
server: top score ≥ 6 held by one seat alone; ties play on; tied seats split at a cap of 10.

Pieces (one function each; plan → code → checkpoint), in `scripts/match_aware/`:
1. `match_model.match_win_table()`: P(each seat wins) at every reachable score vector (2,380). Done.
2. `match_model.score_visits(table)`: expected hands played at each unfinished vector (sum 5.14
   hands per match). Done.
3. `rollouts.redeal_rivals(state, seat, rng)`: rivals' hands and the aside pooled, shuffled, dealt
   back by count. No M5 imports. Done.
4. `rollouts.finish_order_counts(state, trace, move, seat_agents, rng, rollouts)`: (1st, 2nd)
   counts after a move, every seat the net, real history carried on. Done.
5. `compare.compare_picks(...)`: points pick vs match pick per score vector, chosen on rollout half
   A, priced on half B; ties to the higher-Q move. Done.
6a. `run_check.py` collect_rollouts: self-field dev games (the stage 1 games), every Kth net
   decision with ≥ 2 moves, top 3 moves by Q, R/2 + R/2 rollouts per move on two rngs; raw counts
   to `runs/specialist_analysis/match_aware_rollouts_dev_n{N}_seed22.jsonl`; self-check: the
   played move is the top-Q move every time.
6b. `match_cost_summary(rows, table, visits)`: cost per hand at v = summed decision costs in a deal
   × K ÷ 4 seats; cost per match = Σ_v visits(v) × mean over deals; close-spot cost (vectors with
   someone ≥ 4 and the seat within 1 of the leader) and visit-weighted disagreement rate beside it;
   deal bootstrap 95% CI (2,000 resamples, visits fixed) →
   `results/specialist_analysis/match_aware/{summary.json, by_score.csv, cost_by_score.png}`.
7. 2-minute laptop probe → ETA (PST/EST) → Nate's yes → run → brief.

Known limits (go into the results): equal-skill match model; uniform re-deal ignores what play
reveals; decision costs summed within a hand (first order); top 3 moves only; 16-rollout choosing
half makes the cost a floor for a noisy re-picker; a net trained on matches could change its whole
style, which this does not measure.

## Check that fails if the code is wrong (stage 1)
`PYTHONPATH=src:scripts .venv/bin/python -m pytest tests/match_aware`
- win chances sum to 1 at every vector, 0.25 each at the start (catches: lost probability)
- summed visits equal the mean length of 20k simulated matches within 2%, end rule restated in the
  test (catches: wrong transition or end rule)
- re-deal keeps counts, own hand, public state and the card pool, and shuffles (catches: leaks)
- a leader's last card goes out 1st in every rollout; agents see the real history then the move
  (catches: a dropped move or history)
- known answer: sure 2nd vs 45% 1st / 55% out at (4,3,1,1): points pick sure 2nd, match pick the
  gamble (catches: swapped outcomes or picks)
- same rollouts choosing and scoring: cost never negative, 0 when picks agree (catches: argmin,
  flipped sign). Replaces "far from the end disagreement = 0", which is false: who takes the points
  matters even at (0,0,0,0).
- 6b known answer: one 13.4 pp decision at one vector → visits(v) × 13.4 × K ÷ 4 (catches: wrong
  sampling scale, seat divisor or visit weighting)

Park rule (agreed before running, Nate 2026-12-08; applies to the all-match cost, Nate
2026-12-08): park match-aware play if the upper end of the 95% CI on match-win cost per match is
below 1 pp. Otherwise it becomes a lever beside the aux head.

## Stage 2 · library pass (§3a), aux prediction of hidden information
| Source | Finding | Fit |
|---|---|---|
| Zhao 2022 DouZero+ (shelved) | separate hand predictor, output fed in as input | not a shared-trunk aux loss |
| Hu & Foerster 2020 SAD §6.2 | aux card head helps 2-player only; hurts 3–5 players | closest analog (4p): negative |
| Lample & Chaplot 2017 §3.1, §5.4 | shared-trunk enemy head: K/D < 2 → > 4; as input it does not help | positive, perfect-info FPS |
| Yang 2022 PerfectDou §3.1 | others' hands to the critic only, no aux head | alternative route |
| Li 2020 Suphx §3.3, §4.2 | oracle features dropped out gradually; gain, no number | alternative route |

No consensus: the aux head is a hypothesis that must win its own ablation (§2 off-consensus
note, not a mistake). Sources shelved in `~/os/knowledge/library/big-two-ai/`; SAD §6.2 tables
verified before citing.

Stage 1 result (2026-12-09): inconclusive under the bracket rule that replaced the park rule
(held-out 1.39 pp [0.53, 2.38], in-sample 2.44 pp [1.75, 3.20] per match). Match-aware stays a
lever (Nate, option A). Decision-log Finding 2026-12-09.

## Stage 2b · owner probe (diagnostic only, dev deals seed 22, laptop)
Planned 2026-12-09. Both levers go to the next phase as two arms; this probe only says how much
room the aux arm has. It never parks the aux arm: an aux loss can help as a training signal even
when the information is already there. Only the ablation decides.

Question: how much of what can be known about who holds each unseen card does the frozen dev net
already carry in its hidden layers?

Mechanism: freeze the dev net. At each of its decisions in self-field dev games, read its hidden
activations for the move it played. A linear probe (one weighted sum per card per owner, then a
softmax over owners) learns to predict the true owner of every unseen card from those activations.
A linear map cannot compute anything new, so what it reads is what the layer already holds.
Revised 2026-12-09 (Nate): no ceiling model and no cutoffs; measure, plot, judge. Three readings on
the same held-out decisions, log-loss and accuracy each with a deal bootstrap 95% CI:
- floor: guess from card counts alone, P(owner j) = cards left j ÷ unseen total (no fitting)
- linear probe on the raw inputs (state + flattened history): what is readable without the net
- linear probe on z and on each hidden layer 1–5: what each layer of the net holds
A layer that beats linear-on-raw means the encoder computed something about rival hands. A ceiling
(small MLP on raw inputs) is added later only if the plot leaves the scale unclear.

Pieces (one function each; plan → code → checkpoint), in `scripts/owner_probe/`:
1. `labels.owner_labels(observation, deal)`: per card in the unseen grid, the owner as a slot
   relative to the deciding seat (rival 1–3, aside if the config has one), -1 where not unseen.
2. `collect.collect_probe_rows(...)`: plays the stage 1 self-field dev games; at every net decision
   stores z, the 5 hidden activations for the played move, raw state + history, cards left per
   rival, labels, deal index → `runs/specialist_analysis/owner_probe_rows_dev_n{N}_seed22.npz`.
   Self-check: the played move is the top-Q move; activations recomputed from the stored inputs
   match.
3. `fit.floor_log_loss(cards_left, labels)`: closed-form count prior, mean log-loss per unseen card.
4. `fit.fit_owner_probe(features, labels, train_deals)`: linear head, card × owner logits,
   masked softmax per unseen card. Split by deal (train 80% / test 20%); weight decay and early
   stop on a validation slice of the train deals only.
5. `report.probe_summary(...)`: floor, linear-on-raw, z and hidden 1–5: test log-loss and
   accuracy with a deal bootstrap 95% CI (2,000) → `results/specialist_analysis/owner_probe/
   {summary.json, by_input.csv, probe_by_input.png}`.
6. 2-minute laptop probe → ETA (PST/EST) → Nate's yes → run → brief.

## Check that fails if the code is wrong (stage 2b)
`PYTHONPATH=src:scripts .venv/bin/python -m pytest tests/owner_probe`
- labels match the real deal; own and played cards are -1; per-owner label counts equal that
  rival's cards left (catches: wrong seat rotation, leak of seen cards)
- control task: labels shuffled across deals → linear probe within noise of the floor (catches:
  train/test leakage, a mask that lets the probe read the answer)
- planted signal: features that hold the labels linearly → probe log-loss near 0 (catches: a
  fitting or masking bug that hides real signal)
- floor known answer: counts (6, 3, 3) → owner 1 at 0.5, loss on a hand-built label set (catches:
  wrong normalizer)

Known limits: readable is not used (the net may hold it and not act on it); only the played move's
activations; no ceiling, so no scale for how much is knowable; dev net only.
Library: linear probes (Alain & Bengio 2016) and control tasks (Hewitt & Liang 2019), read and
shelved in stage 2 before the result is cited.

## Stage 2c · oracle arms and search checks (done 2026-12-11)
Planned 2026-12-10; pieces 7–9 added 2026-12-11. Decision log 2026-12-10 and the 2026-12-11 Findings.
- Pieces 0–5: oracle input built (oracle_owner_block, encode_decision, dmc oracle_ranks, eval agent), gates passed.
- Piece 6: oracle-all ties heuristic (+0.005) and greedy (+0.002), loses styles and nets → no play gain; group arms not run.
- Piece 7: eval-path check: the block lowers Q error (0.291 → 0.270) but play does not improve.
- Piece 8: cheating search vs the greedy specialist: ε 0 +0.544, ε 0.1 +0.286, ε 0.25 +0.108; mostly the exact opponent model.
- Piece 9: honest search keep_true curve (k 16, ε 0.25): p 0 −0.030, 0.5 +0.034, 0.75 +0.100 [+0.044, +0.158], 1 +0.108.

Check that failed if the code was wrong: oracle default-off byte-identical; top_moves 1 null gives exactly 0; p 1 plays as the cheating search; at p 0 who holds the unseen cards never changes a pick.

Next (prediction ceiling window): place real predictors on the curve by equivalent keep_true. The owner probe is the floor; the likelihood-weighted guesses are the ceiling.

## Stage 3 · two arms vs vanilla: aux head and match-aware (detailed when reached)
**Superseded 2026-12-21 (decision log):** no aux head is built. New order: a spot-finding check, then
an ExIt arm if it passes, a match-aware arm either way, and a combined arm only if both win. The
spot-finding check gets its own plan; the aux pieces below are kept as history.
**The arms are planned in `specialist_arms.md`** (2026-12-23).

Each arm gets its own paired ablation against the same vanilla net. The pieces below are the aux
arm; the match-aware arm (score features + match-win reward, and a match-level paired eval on
sealed deals strung into matches) gets its pieces when reached.
Needs its own decision-log entry: the M6 entry put the owner head on transformer process 2 and
kept it off the MLP generalist; putting it on the MLP specialist is new.
1. owner-label builder: for each unseen card, its true owner from the deal (label only, never input)
2. owner head on the shared encoder (`/ml-engineer` Mode 2 spec first; model/main updated)
3. loss L = MSE + λ·CE
4. λ probe on teapot (2-minute training + eval probe; Nate's OK)
5. paired ablation vs vanilla on dev seeds; confirm on seeds 0–2 only after pre-registration

Check that fails if the code is wrong: at λ = 0 gradients equal vanilla exactly; labels equal the
true deal with own and played cards masked; all `/ml-engineer` gates pass before any real run.

Match-aware lever (if not parked) and longer training (config only, gates exempt) get their pieces
when picked.

## Budget
- Stage 1: 2-minute laptop probe first (about 0.3 s per choice per playout today), estimate in
  PST/EST, Nate's yes before the full run. Laptop only.
- Stage 3: training + eval from a 2-minute teapot probe, re-estimated before launch.

## Pre-registration (stage 3 confirm only)
Hypothesis, metric, N, seeds 0–2, budget, written in the decision log before any confirm run.

## Outcome
Written 2026-12-22 from the decision log. The lever work ended 2026-12-21 ("Guesser work stops; next is
a spot-finding check, then an ExIt arm and a match-aware arm"). The phase-boundary review is not done
(notebook 2026-12-21), so the stage is not formally closed.
**Closed 2026-12-28 with the whole of Phase A** (decision log). The phase-boundary review is still not done.

- **Match-aware check:** inconclusive; kept as a lever (2026-12-09). It gets its own arm.
- **Aux owner head:** not built (2026-12-11). The pieces above are history.
- **Late search with honest guesses**, added after this plan: passed on sealed deals, +0.038
  [+0.025, +0.051] points per hand against the ε 0.25 field (2026-12-20, Dial 6). No clear gain on the
  heuristic or styles fields (2026-12-20, dev).
- **Soft guesser:** failed its rules, S3 and S4 (2026-12-21, dev). The blended guesser was tuned, but
  its reading run was stopped by choice, so it has no result.
- **Not in this plan:** the hand-guess ceiling, late search and guesser work has no section above. Its
  record is the notebook, 2026-12-12 to 2026-12-21, and the decision log.
- **Next:** `mistake_replay.md`, which decides on the ExIt arm; the arms belong to `specialist_arms`.
