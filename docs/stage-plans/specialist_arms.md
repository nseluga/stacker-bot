# Stage plan — `specialist_arms`

Milestone: Phase A (arms) `specialist_arms` · opened 2026-12-23 · status: closed 2026-12-28, no arm won

## Goal
Find out which of three training changes makes a better specialist than the 300M net (W1024, seed 20), and train the final net with the ones that do. Every arm's result is recorded, win or loss.

| Arm | Goal | Evidence so far |
|---|---|---|
| **ExIt** | fix wrong close choices | +0.074 [0.047, 0.105] points per hand on flagged choices, measured on v0.1 only |
| **Match-aware** | win matches, not just hands | 1.39 [0.53, 2.38] to 2.44 [1.75, 3.20] pp of match-win chance per match |
| **Bombs** | stop wasting bombs | +0.067 per bomb hand vs mixed styles, about 0.002 per normal hand |

Decisions and reasons: decision log, the 2026-12-23 entries on the training arms.

## Steps
| Step | Status |
|---|---|
| 1. Remaining-mistakes check (sets which arm is built first) | done 2026-12-24: ExIt first |
| 2. ExIt arm: 1 arm + 1 control, from the 300M net | done 2026-12-25: not promising, stopped after one seed |
| 3. Match-aware arm: 5 small mix arms, then 1 full arm from scratch | done 2026-12-27: no arm promising at 32M or 60M rows, closed; the full arm (3b) was not run |
| 4. Bomb recheck on the new nets | not run: Nate closed the stage first, 2026-12-28 |
| 5. Joint run, only if both arms pass | not needed: neither arm passed |
| 6. Final recipe, pre-registered, seeds 0–2 | not needed: no arm to confirm |

## Rules for all steps
- Explore runs: dev deals, seeds ≥ 10, no claims. Seeds 0–2 and sealed deals only in step 6.
- Pass rules here are fixed before any run. Nulls are kept.
- One function at a time, plan first, Nate's checkpoint after.
- **New features off = today's training.** A short fixed-seed run must match the old code exactly. The existing 120M nets are valid controls only if this holds.
- `/ml-engineer` spec before any net, loss or data change, and its gates before any training run.
- Every planned test must fail on its planned bug.

## Step 1 · Remaining-mistakes check

Ask the 300M net for its move at the 612 choices Check A flagged for v0.1, and price it with the saved move values.

- **Rule:** at least a third of the +0.074 remains (≥ 0.025) → ExIt first. Less → match-aware first. No arm is cancelled.
- If the net picks a move outside the saved top 3, count it separately; it has no price.
  The total is also shown with each of these choices still costing v0.1's full gain.
- **Context, not judged:** v0.1's two 120M siblings (seeds 20, 21) are read too. The choices were kept because v0.1 did badly there, so any other net looks better on them; the siblings show how much of the drop that alone gives.
- It also sets ExIt's "close" cutoff: the smallest top-two gap that covers two thirds of the remaining gain at ≤ 25 unseen cards.
- **Limit:** these positions came from v0.1's play, so mistakes only the 300M net makes are not seen.
- **Pieces:** (a) the net's pick per saved choice, (b) the price and reading.
- **Reuse:** `rebuild_position` (`scripts/mistake_replay/redeal_position.py`), `split_half_gain` and `points_per_hand` (`read_mistake_replay.py`), `net_q_values` (`src/stacker/decision_table.py`).
- **Check:** given v0.1's own picks, it must return Check A's +0.074.

## Step 2 · ExIt arm

**Change (data only).** Every close late choice in self-play has the same 11% chance of being played out. When it is, the other two of the net's top 3 moves (one if only two are legal) are each played to the end on the same true deal, with the current net in every seat and the usual 1% random moves. Each gives one extra training row: that move and the score it led to.

- **Close late choice:** at least 2 legal moves, not a random exploring move, ≤ 25 unseen cards, and a top-two gap of at most 0.098 (from step 1).
- **Why every choice has the same chance:** hands hold 0 to about 29 close choices. Picking one per hand would play out a choice from a short hand far more often than one from a long hand, so the net would learn from an unreal mix. With the choice as the unit, the mix stays real at any percentage. The percentage only sets the cost; 11% averages one per hand.
- **Rows:** about 1.8 extra per hand, 4% of all rows. They count toward the 120M and are logged separately.

- **Why the true deal is fair:** the choice is picked only from what the player can see (cards unseen, net scores). One deal's result is partly luck, and it averages out over many hands. Check A's re-deals are far too slow for this: 42 choices an hour.
- **Why ≤ 25:** about 85% of search's measured value sits there (+0.090 of +0.108, older 120M net), and play-outs are short.
- Only the branched move is stored. Later moves in a play-out are thrown away, because rivals would learn wrong reads of a player who made an unusual move.
- The chance is drawn from its own random stream, so the main hand is the same with or without play-outs.
- Same net, same loss (MSE), same weight per row. An extra row has the same five parts and shapes as a plain one.
- Plain CPU actor only, as in the 300M run. ExIt is refused with the fast actor, the heuristic chair, best-response training and the oracle input.

**Start and control.** Both start from the 300M net and train 120M more. The control is plain self-play. Both use training seed 24, because reusing seed 20 would replay the same deals. Adam's memory was not saved, so both ramp the learning rate from 10% to full over the first 750 updates (PureTD, a preprint in another game, reports this helps).

**Fair compute.** If ExIt takes more hours for 120M rows, the control trains on to the same hours. ExIt is read against both.

**Reading.** Points per hand on the heuristic, greedy, styles and nets tables, same deals, 95% CI, plus the step 1 check rerun on the new net. The 300M net is scored as the start line.
- **Test size (set 2026-12-25, before the arm was read):** 2,000 new dev deals, seed 50. A trained net's score on a deal is the average over its last 3 checkpoints: 35,000, 36,250 and 37,500 updates for ExIt and for the control at equal rows; 53,750, 55,000 and 56,250 for the control at equal hours. The start line is the 300M net's one checkpoint. Expected error bar on the four-table average: ±0.004 (`scripts/exit_test_size.py`).
- **Promising:** CI above 0 for the four-table average, and no table clearly worse than −0.02, meaning its whole CI is below −0.02.
- **Greedy alone:** if greedy is the only table that fails, the result is unclear and a second seed runs. Plain nets differ there by up to 0.041 from training luck.
- Nate looks at the CIs and picks the number of extra seeds. Each extra seed brings its own control.
- **Limit:** every seed here starts from one net, so this shows ExIt helps *that net*. The final runs test it on three.

**Pieces**

| # | Piece | Planned test catches |
|---|---|---|
| 1 | The close-choice rule: which moves, if any, to play out | wrong side of 25 or of 0.098; gap taken between the wrong two moves |
| 2a | Split `choose_action`: a helper returns the move and the net's scores, or no scores on a forced or exploring turn, so late turns do not run the net twice. `choose_action` itself behaves as today | an exploring move treated as the net's own pick; scores that do not match the move picked |
| 2b | Add the 11% draw and the extra rows in `self_play_hand`, using `replay_moves` (`src/stacker/decision_table.py`, already tested) | main hand changed by play-outs; wrong seat's score; later play-out moves stored; off-switch not identical to today |
| 3 | Allow a self-play run to start from a checkpoint (`train` refuses it today) | silently starting from random weights |
| 4 | Learning-rate ramp | ramp never reaching full rate |
| 5a | `train` gets the ExIt switch and hands it to every actor. Each hand's ExIt draws come from its own stream; the log counts the extra rows | ExIt changing the deals or the play; every hand repeating the same draws; a wrong count; an "ExIt" run that is really the control |
| 5b | Flags in `scripts/train_dmc.py` for ExIt, the ramp and a plain self-play start net; ExIt's settings go in the config record. The ExIt arm is refused unless every setting but ExIt's own, the arm and base-run names, `updates` and `device` equals its control's | arm and control differing in anything else; a flag saved but never handed to `train`; a mistyped setting let through because its flag was typed; a start net with no arm name |
| 6a | `tests/test_exit_gates.py`: the automatic gates, on batches that hold extra rows | extra rows built differently from plain ones; a batch that averages wrongly over them; a tried move or its score swapped with the played one; hidden randomness in the play-outs |
| 6b | `scripts/exit_gates.py`: the gates that need the 300M net or minutes of training, saved to `results/specialist/checks/` | the 300M net not loaded; wrong scores; a row that does not say what the seat saw; a loss that falls when there is nothing to learn |

**Gates before the run**
- **6a, automatic:** shapes; eight rows memorized, one choice among them stored with two moves and two scores; same seed, same losses.
- **6b, on the laptop:** starting loss 0.21–0.38 over 12,800 rows (the 300M net ended near 0.29, random weights start near 1.15); one extra row decoded back to cards beside the move really played; shuffled scores teach nothing. The shuffle check trains a new net for 150 updates and passes if the loss is at least 0.95 of the variance of the scores over the last 50. In the 2026-11-17 runs, at the same settings, that ratio was 1.00 shuffled and 0.66 with real scores over updates 101–150.
- **Already covered by older tests, whose code ExIt did not change:** training deals never overlap test deals (`tests/test_dmc.py`); scoring the same data twice is identical (`tests/test_net.py`).

## Step 3 · Match-aware arm

**Change**
- **Whole matches.** Each worker carries four scores from hand to hand and resets when someone wins (first to 6 alone, ties play on, cap 10). Dealing is unchanged. About 15% of decisions land on tight scores, roughly 17M of 120M.
- **Input:** all four scores, own seat first, one-hot.
- **Three outputs, trained on every row:** *points* (2/1/0/0, as today), *Elo* (change in expected site rating over the hand) and *win* (change in match-win chance over the hand). Elo and win come from the tables in `src/stacker/match_model.py`: value after the hand minus value before it. Suphx uses the same before-and-after difference as its reward. Elo is multiplied by 0.497 and win by 5.63, so all three spread equally between moves.
- **Loss:** the three squared errors on the played move, added, the same in every arm. Points and Elo have weight 1. Win's weight is 1 unless the loss weight test (3a) picks 0.7.
- **Picking a move:** a fixed blend of the three outputs. The blend is the only thing that differs between the small arms.
- **Assumption:** the tables treat players as equal. True in self-play, only roughly true against other bots.

**Spec: the match net (pieces 4a to 7)**

B decisions in a batch, K legal moves in the longest one. The match head is one switch: it turns on the score inputs and the three outputs together. Every other net is unchanged.

1. **Input.** For move k: x_k = [z ; s ; m ; a_k] = 128 + 1,984 + 40 + 129 = 2,281 numbers. z is the history summary, s the state, m the match scores (`encode_match_scores`), a_k the move. The scores travel at the end of the state, so the batch keeps its five parts and its state is [B, 2024].
2. **Outputs.** o_k = MLP(x_k), [B, K, 3], in the order points, Elo, win. Each predicts its target below, given everything the player sees and the move played. Hidden layers are unchanged, 5 × 1,024 for these arms. The net has 6,662,659 weights, 43,010 more than the 300M net.
3. **Pick.** Q_k = c_k × (w_P·o_k,P + w_E·o_k,E + w_W·o_k,W), [B, K]. w is the arm's fixed blend and is never trained. c_k is 1 for a real move and 0 for padding. The player takes the highest Q_k, with the same 1% random moves as today.
4. **Targets and loss.** For the seat that decided, with match scores S before the hand and S′ after it:
   - y_P = the hand's points: 2, 1, 0 or 0
   - y_E = 0.497 × (EloTable[S′] − EloTable[S])
   - y_W = 5.63 × (WinTable[S′] − WinTable[S])
   - L = the average over the batch of (o_P − y_P)² + (o_E − y_E)² + v·(o_W − y_W)², read at the played move only. v is win's loss weight, 1 by default and one number for the whole run. The blend does not enter the loss.
   - The logged "learned nothing" loss is Var(y_P) + Var(y_E) + v·Var(y_W) over the batch: the loss of a net that answers each target's average every time.
   - The tables hold a finished match's real result, so the last hand of a match needs no special case. Every decision of a hand gets the same three targets.
5. **Start from the 300M net.** All weights are copied. The first layer gets 40 new columns between the state and the move, all zero. The points output is copied into all three outputs, and 0.75 is subtracted from the Elo and win biases. Points average 0.75 per seat per hand (3 points, 4 seats), but Elo and win changes average 0. A plain copy would start 0.75 too high, and training would have to correct that through layers the points output shares. The shift is the same for every move, so the picks do not change.
6. **Refused with the match head:** the classifier head, the oracle input, ExIt, the fast actor, the heuristic chair and best-response training.

**3a · Small mix test.** Five arms, 32M rows each, seed 24, from the 300M net, with the ExIt control's learning-rate ramp. Score inputs start at zero weight, so points estimates are unchanged at the start. The Elo and win outputs start as copies of the points output minus 0.75, so every blend starts with the 300M net's picks (spec, part 5).

| Arm | Points / Elo / Win | Question |
|---|---|---|
| Control: the ExIt control's 32M checkpoint, already trained | 1 / 0 / 0 | |
| B | ½ / 0 / ½ | does caring about winning help? |
| C | 0 / ½ / ½ | is Elo a better partner than points? |
| D | ¼ / 0 / ¾ | does more weight on winning help? |
| E | ⅓ / ⅓ / ⅓ | is an even blend of all three better? |
| F | 0 / 1 / 0 | does training for Elo raise Elo? |

- **Test:** whole matches from 0–0–0–0, the tested net in every seat, rivals from the nets and styles tables, same deals for every net. Matches take the 24M, 28M and 32M checkpoints in turn, in the same order for every net, so a match always compares nets of the same age. The deals use seed 51. 4,000 matches per table, about ±0.4 pp of match wins (set 2026-12-25). If the teapot probe puts the control plus five arms above 8 hours, Nate picks from options before any arm is tested. Reported per match: wins, site Elo, points.
- **Two tables, one score:** a match's nets and styles results are averaged with equal weight. The gap to the control is taken match by match, and whole matches are resampled for its 95% CI.
- **Promising:** against the control, on that average, 95% CI above 0 on match wins or on Elo, and the other one's CI not wholly below 0. An arm is also not promising if its match wins are clearly worse at either table alone (95% CI wholly below 0), so a gain against weak bots cannot hide a loss to strong nets. All five arms face this same bar; none is the default.
- **Recheck:** up to two finalists, the promising arms with the most match wins and the most Elo (if that is one arm, the next on wins). Both are replayed on fresh deals (seed 52) and trained again on seed 25, beside a plain seed-25 control.
- **Pick:** the finalist with more match wins, averaged over both seeds and measured against each seed's own control.
- **Stop:** if no arm is promising, or the pick does not clearly beat the control on match wins over both seeds, talk to Nate before 3b, even if Elo is up.
- **What caused the gain:** the control never sees scores and has one output. So the best arm is also played picking by points only (the match runner's `--points-only`), which separates the blend from the extra inputs and outputs.
- **One arm trains at a time,** 24 actors each. The control trained alone, and two arms together would need 48 processes on 40 cores.

**Loss weight test, before arms C to F** (decision log 2026-12-25, "Match-aware arm: win's loss weight is tested on arm B first"). Win's targets spread more, so its error is the largest part of the loss and could crowd points out of the shared layers. Arm B is trained twice, with win's loss weight at 1 and at 0.7, and nothing else different.
- **Measure:** the squared error of the blended guess, (½·o_P + ½·o_W − ½·y_P − ½·y_W)², at the move played. Points error or win error alone would mislead: a smaller win weight should help one and hurt the other.
- **Hands:** new dev matches played by the 300M net in all four seats, so neither net made them. It makes 1% random moves, as in training. Both nets read the same decisions, and every decision counts the same. Each net's error is averaged over its 24M, 28M and 32M checkpoints. 2,000 matches, set by the dry run before either net is read.
- **Rule:** use 0.7 only if its error is (1) clearly lower, 95% CI of 0.7 minus 1 wholly below 0, resampling whole matches, and (2) lower by at least 0.002, about 0.5% of the error. Otherwise use 1. The interval covers luck in the matches; the minimum covers luck in training (decision log 2026-12-25, "Loss weight test: 0.7 also needs an error at least 0.002 lower"). The chosen weight goes into arms C to F, the seed-25 runs and 3b.
- **The other B is dropped.** It is not a sixth arm, and neither B is scored on match wins before the weight is chosen.
- **Limits:** one seed per weight, and two runs of one recipe also differ by chance. Lower error does not promise more match wins. The answer from B is assumed to hold for the other blends.
- **Also reported, not judged:** each output's own error for every arm, and the points error against the control's on the same hands. If an arm's points error is clearly worse, tell Nate.

**Tuning the mix.** At most one round of two arms, and only if one finalist's lead over the other (1) is clear on match wins or Elo and not clearly worse on the other, (2) repeats on fresh deals, (3) repeats on seed 25, and (4) comes from training: the other net does not match it when played with the winner's blend. A lone finalist is compared with the next-best arm. One exception: if C and D finish level, the blend between them may run. A tuned mix must pass 1 to 3 against its parent.

| Leader | Next arm (points / Elo / win) |
|---|---|
| B | ¾ / 0 / ¼ |
| C on wins, or C and D level | 0 / ¼ / ¾ |
| C or F on Elo | 0 / ¾ / ¼ |
| D | 0 / 0 / 1 |
| E on wins | ¼ / ¼ / ½ |
| E on Elo | ½ / ¼ / ¼ |

**3a at 32M, read 2026-12-26: no arm is promising.** Match wins against the control, in pp: B −1.3, C −2.0, D −2.3, E −1.0, F −1.6 (`results/specialist/checks/match_arm_reading.json`). Win's loss weight stays at 1.

**3a, longer runs: B, E and F to 60M** (decision log 2026-12-26, "Match-aware arm: B, E and F are trained to 60M"). C and D stop.
- **Training:** each arm starts again from the 300M net and trains 60M rows (18,750 updates), seed 24, with the same settings as before. They cannot continue from 32M, because the optimizer's memory was not saved. These runs save it (piece 15). One arm trains at a time.
- **Test:** the same match test on new deals, seed 52, 4,000 matches per table. Matches take the 52M, 56M and 60M checkpoints in turn (updates 16,250, 17,500 and 18,750). The control is the ExIt control at the same three checkpoints.
- **Rules, set before the runs, in this order:**
  1. An arm that is promising by the 3a rule earns a second training seed, 25, beside a plain seed-25 control. The recheck's limit of two finalists stands. The recheck's fresh deals are now seed 53.
  2. If no arm is promising: an arm goes on if it ties the control on match wins (95% CI includes 0) and its gap is clearly smaller than its 32M gap. "Clearly" means the 95% CI of the change is wholly above 0, with each test's matches resampled on their own. The arm with the most match wins among these trains to 120M.
  3. Anything else closes match-aware: no more blends and no separate match part.
- **Budget:** about 6.3 h of training and 4.3 h of testing, from the 32M arms' speed. A 2-minute probe comes first.
- **Limits:** one training seed per arm. The 32M gaps come from the earlier runs of the same recipe, so the change also holds luck in training.

**3a at 60M, read 2026-12-27: match-aware closes by rule 3.** Numbers are in Outcomes. 3b, the recheck and the tuning round are not run.

**Prior from saved play-outs** (exploratory, `results/specialist_analysis/match_aware/mix_pricing.json`; it tested picking, not training, so it chooses nothing). Match-win gain in pp, points / Elo / win: B +1.21, C +1.16, D +1.40, E +0.96, F −0.05. No blend clearly gained Elo.

**3b · Full arm.** From scratch, 120M, seed 20, at the chosen mix, random start as for the plain nets.
- **Controls:** the three existing plain 120M nets (seeds 20, 21, 23). No new controls.
- **Primary test:** matches won with the tested net in one seat, rivals from the nets and styles tables, same deals, every seat.
- **Pass:** 95% CI above 0 against the controls' average, and above all three controls. A pass earns seed 21, which must also pass.
- **Guard:** points per hand at 0–0 not clearly worse than the controls by 0.02.
- **Second reading:** the same net with its match goal on, then off. Two plain runs can differ by roughly 1.7 pp of match wins (rough estimate), about the whole prize. If the arm misses the bar but on beats off, Nate decides on another seed.
- Also reported, not judged: the site's Elo result, and checkpoints over training.

**Pieces**

| # | Piece | Planned test catches |
|---|---|---|
| 1 | Save the mix pricing as a script: `scripts/match_aware/mix_pricing.py` | not reproducing 1.39 pp [0.53, 2.38]; multiplier missing or upside down (match only gives 1.39 either way) |
| 2 | Move `match_model.py` into `src/stacker/` | training and testing using different rules |
| 3 | Score input block | own seat not first |
| 4a | The net: score inputs, three outputs, the blend | blend weights on the wrong outputs; default net changing at all |
| 4b | Load the 300M net into it (spec, part 5) | points estimates changing at any score; move inputs in the wrong columns; the 0.75 shift missing |
| 5 | Self-play, testing and `net_q_values` give the scores to match nets; a saved net's blend is read from its run config | scores missing, misplaced or from another seat's view; a points-only blend not playing exactly like the plain net it was loaded from; blend not read from the config |
| 6 | Elo and win targets: `match_targets`, used by `self_play_hand` for match nets | a whole match's targets not adding up to the site's Elo change and the match result (wrong seat, before and after swapped, multipliers swapped or missing); a training row given another seat's targets |
| 7 | Three-part loss with win's weight as a setting, and the logged "learned nothing" loss per target | an error missing or on the wrong move; the weight on another output; an average where the sum belongs; an output that does not learn; the three targets pooled into one variance |
| 8 | Match loop in `actor_loop`, for match nets only | scores not carried to the next hand; scores not reset after a win; a tie at 6 or more ending the match; points to the wrong seat |
| 9 | Match-level test, paired and rotated: `play_match` and `match_table_results` in `evaluate.py`; wins, site Elo, points and hands per match | tested net not in every seat; a win lost or counted twice; the win credited to a rival's seat; cards that change with the play; scores not shown to the bots, or out of date |
| 10 | Flags and config record: `--match-blend` and `--win-loss-weight` in `train_dmc.py`, used by `train` for the learner's net, the workers' net, the start weights, every update and the log | arm and control differing in anything else; a setting saved but not used in training; a mistyped setting, a bad blend, or a win weight with no blend let through; starting from random weights; workers playing another blend; win's weight missing from an update or the log |
| 11 | Loss weight test: `scripts/match_aware/loss_weight_test.py`, written before either B is read; a dry run on the ExIt net and its control sets the number of matches | blended error on the wrong move, outputs or weights; the nets judged on different decisions, or every hand at 0–0–0–0; 0.7 chosen on an unclear, worse or too small gap; the two B runs swapped, or different in anything but win's weight |
| 12 | Match runner on many cores: one saved row per match, the 24M, 28M and 32M checkpoints in turn; `--points-only` picks by the points guess alone | a match lost, repeated or given to the wrong checkpoint; the switch ignored; a test seed used or a saved result replaced |
| 13 | Reading script `scripts/match_aware/read_arms.py`, written before any arm is tested: the gaps to the control, "promising" and the finalists. The match runner also saves each net's blend and win loss weight. The recheck, pick and tuning rules are coded only if an arm is promising, before any seed-25 net is scored | wrong sign, matches paired wrongly, one table counted twice; an arm passing with one measure, or one table's wins, clearly worse; the same arm picked twice, or one that is not promising; nets compared on different cards, or arms mixed up |
| 14a | Automatic gates, `tests/test_match_gates.py`, on real self-play rows | shapes that let the loss pair rows wrongly; score inputs that never learn; hidden randomness, or scores leaking between runs; a net that changes itself while it plays |
| 14b | Gates with the 300M net, `scripts/match_gates.py` (its old-code run is `scripts/plain_training_run.py`): old code against new code on a plain net, starting loss, one mid-match row as cards, shuffled targets | the ExIt control no longer being a fair control; the 0.75 shift missing or the net not loaded; scores or targets of another seat; a loss measured wrongly |
| 14c | The match net on a GPU, one test in `tests/test_dmc.py`; it runs on teapot and is skipped on the laptop. Then the 2-minute teapot probe | the blend or win's loss weight left on the CPU; a GPU loss that is not the CPU's |
| 15 | Save the optimizer's memory beside each checkpoint, `optimizer_<updates>.pt`, so a later run can continue from it. Continuing itself is a later piece | the file missing at a checkpoint, or holding another update's memory |
| 16 | Reading script for the 60M arms, `scripts/match_aware/read_longer_arms.py`, written before any of them is tested: the three rules of "3a, longer runs" in order, and one outcome. `read_arms.py` learns to read other checkpoints and test seeds | 32M and 60M swapped, or the two tests' matches paired; rules applied out of order; an arm going on with only half of rule 2; the wrong arm sent to 120M; an arm from another recipe. Check on real data: `read_arms.py` still gives its saved 32M result |

**Gate ranges (piece 14b), set 2026-12-25 before the gates ran.** The start loss is read per output on fresh self-play rows from the 300M net. Expected values are its known points error plus the part of each target that points cannot explain (0.04 for Elo, 0.45 for win, from simulated matches with random finishing orders).

| Output | Expected | Allowed | If the 0.75 shift is missing |
|---|---|---|---|
| Points | 0.29 | 0.21 to 0.38 | not affected |
| Elo | 0.33 | 0.25 to 0.45 | about 0.89 |
| Win | 0.73 | 0.55 to 0.95 | about 1.29 |

- **Old code against new:** commit `07a2813`, which trained the control, and the current code play the same plain hands and make the same updates in one process. Every hand and every final weight must be identical. The timing between training processes is random in both and is not covered.
- **Shuffled targets:** over the last 50 of 150 updates the loss is at least 0.95 of the "learned nothing" loss.

**Reuse:** the `oracle_dim` pattern in `src/stacker/net.py`; `mixed_table_agents` and `bootstrap_ci` (`evaluate.py`); `arm_verdict` and `paired_seed_gaps` (`arms.py`).

## Step 4 · Bomb recheck

No bomb arm for now. Rerun the existing bomb check (`scripts/bomb_timing/run_bomb_practice.py`, 56 min last time) on the ExIt net, its control and the match net. Neither arm passed (2026-12-27), so which nets to check, and why, is settled with Nate first. If the waste against mixed styles is still there, Nate decides.

If it is built later, two facts carry over: the 300M net already beats the hold rule against 120M nets, so older nets probably won't teach it; and the heuristic bot in every hand cost −0.067 and −0.050 against strong nets.

## Step 5 · Combining

- **Both pass:** start from the match arm's net and train 120M more with ExIt, against the same net with 120M plain match training. It must beat that control *and* keep the match gain over plain nets.
- **One passes:** it goes to the final alone. **None:** no final run; the nulls are recorded.

## Step 6 · Final recipe (pre-registered first)

- Match winner: fresh 300M runs on seeds 0, 1, 2, against the existing plain 300M nets of those seeds.
- ExIt winner: 120M on top of each seed's 300M net, with its own control.
- **To settle at pre-registration:** whether sealed deals already used in the first confirm may be reused, and that the seed 0–2 weights are still on teapot.

## Budget (training only, at the old 9,159 decisions/s)

| Run | Hours |
|---|---|
| ExIt arm + control (same hours each) | about 12–15 |
| Five mix arms, 32M each | about 5.5 |
| Arm B's second run, for the loss weight test | about 1.1 |
| Seed-25 recheck: two finalists and a control | about 3.3 |
| Tuning round, only if earned | about 2.2 per seed |
| Match arm | 3.6 (+3.6 for seed 21) |
| **Explore, minimum still to run** | **about 13.5** |
| Joint run + control, if both pass | about 12–15 |
| Final, three seeds: match / ExIt + controls | 27 / about 35–45 |

ExIt rows were raised 2026-12-24: play-outs add about 29 moves to a 43-move hand (a laptop count, no saved script), so ExIt takes up to about 1.6–1.7 times as long, and its control trains for the same hours. The teapot probe replaces these numbers.

**Probe, 2026-12-25 (24 actors, 400 updates each):** control 8,153 rows/s, ExIt 5,429. With 6% added for a real run, ExIt's 120M rows take about 6.5 h. The control trains 180M rows (56,250 updates) in the same time, and its 37,500-update checkpoint gives the equal-rows comparison.

**Match arms probe, 2026-12-26 (teapot, commit `89afa96`):** arm B trains at 8,147 rows/s with 24 actors, the control's speed (8,153), so one 32M arm takes about 67 minutes. With 36 workers, 360 matches took 228 s at the nets table and 123 s at the styles table; the match net plays as fast as the control. 4,000 matches at both tables take about 65 minutes per net, so the control plus five arms need about 6.5 hours, under the 8-hour limit: 4,000 stands. The loss weight test takes about 4 minutes.

Every run first gets a 2-minute training and testing probe on teapot, an ETA in PST and EST, and Nate's yes. Test sizes are set from the spread between control nets, before any arm is read. New dev deals use seeds 50 and up.

## Outcomes
Filled as each step closes: pass or fail, result path, real hours.

**Step 1, 2026-12-24 (43 seconds on the laptop, commit `7d7dfee`): ExIt first.** The 300M net still has +0.032 points per hand to gain on the 612 choices, against a bar of 0.025. Its 95% CI reaches below the bar; the rule reads the average only.

| Net | Gain left | At ≤ 25 unseen cards | Picks with no price | Total if those keep v0.1's gain |
|---|---|---|---|---|
| v0.1 (known answer) | +0.074 [+0.047, +0.105] | +0.057 [+0.032, +0.086] | 0 | +0.074 |
| 120M sibling, seed 20 | +0.045 [+0.028, +0.065] | +0.038 [+0.021, +0.056] | 44 | +0.053 |
| 120M sibling, seed 21 | +0.051 [+0.032, +0.072] | +0.038 [+0.021, +0.058] | 47 | +0.059 |
| **300M, seed 20** | **+0.032 [+0.016, +0.052]** | +0.028 [+0.013, +0.047] | 41 | +0.040 |

- **ExIt's "close" cutoff:** a top-two gap of at most 0.098 points. It rests on few choices, so it is rough.
- **The fall from v0.1 is not all skill.** The siblings fall to about 0.048 without extra training, because the choices were kept for being v0.1's misses.
- `results/mistake_replay/replay_dev_n228_seed44_c16x8_s200-50_keep0.1_best-start-aimed_stop_six-rivals_flagged_remaining.json`

**Step 2, 2026-12-25 (6.2 h training for the control, 6.1 h for ExIt, 70 min scoring on teapot, commit `07a2813`): not promising.** ExIt is no better than its control on the four-table average, at equal rows or at equal hours. No table fails the −0.02 limit, so the greedy exception does not apply. No second seed.

ExIt minus its control, points per hand, 2,000 deals, 95% CI:

| Table | Equal rows (120M each) | Equal hours (control 180M) |
|---|---|---|
| Heuristic | −0.004 [−0.014, +0.005] | −0.011 [−0.021, −0.001] |
| Greedy | −0.010 [−0.018, −0.002] | −0.004 [−0.012, +0.005] |
| Mixed styles | −0.004 [−0.010, +0.002] | −0.012 [−0.017, −0.006] |
| Mixed nets | +0.008 [+0.002, +0.013] | −0.001 [−0.007, +0.005] |
| **Average** | **−0.003 [−0.006, +0.001]** | **−0.007 [−0.011, −0.003]** |

- **Step 1 check on the new nets, points still to gain:** ExIt +0.047 [+0.028, +0.070], control at equal rows +0.032 [+0.018, +0.049], 300M net +0.032 [+0.016, +0.052]. ExIt did not fix the mistakes it was built for.
- **Why it failed (exploratory):** the extra rows did not make the net better at predicting the gaps between moves. Its error minus the control's is +0.0015 [−0.0027, +0.0063].
- **Limit:** one seed, one starting net, one version of ExIt.
- `scripts/exit_reading.py` → `results/specialist/checks/exit_reading.json`; `scripts/mistake_replay/exit_followup.py` → `results/mistake_replay/exit_followup.json`; `results/mistake_replay/replay_dev_n228_seed44_c16x8_s200-50_keep0.1_best-start-aimed_stop_six-rivals_flagged_remaining_exit.json`

**Side check after step 2, 2026-12-25 (2 minutes on the laptop): longer training teaches the net a little more about the hidden cards.** 480M against 120M rows: +0.0020 [+0.0014, +0.0026] log-loss per hidden card. It changes nothing in this plan. Numbers and limits: lab notebook, 2026-12-25. `scripts/owner_probe/over_training.py` → `results/specialist_analysis/owner_probe/over_training.json`

**Step 3, 2026-12-27 (about 6.7 h training for the six 32M runs and 6.6 h for the three 60M runs, 4.3 h for the 60M match test, on teapot): closed.** No arm is promising at 32M or at 60M rows. At 60M no arm ties the control on match wins and no gap clearly shrank, so rule 3 of "3a, longer runs" applies.

Arm minus its control at the same rows, average of the two tables, 4,000 matches per table, 95% CI. Match wins in pp, Elo per match:

| Arm (points / Elo / win) | Wins, 32M | Elo, 32M | Wins, 60M | Elo, 60M | Change in the wins gap |
|---|---|---|---|---|---|
| B (½ / 0 / ½) | −1.30 [−1.61, −0.97] | −0.22 [−0.25, −0.20] | −0.88 [−1.21, −0.55] | −0.18 [−0.20, −0.16] | +0.42 [−0.05, +0.88] |
| C (0 / ½ / ½) | −2.05 [−2.37, −1.72] | −0.30 [−0.32, −0.28] | not run | not run | |
| D (¼ / 0 / ¾) | −2.29 [−2.61, −1.96] | −0.42 [−0.45, −0.40] | not run | not run | |
| E (⅓ / ⅓ / ⅓) | −0.99 [−1.31, −0.68] | −0.14 [−0.16, −0.12] | −1.03 [−1.36, −0.71] | −0.18 [−0.20, −0.15] | −0.04 [−0.50, +0.42] |
| F (0 / 1 / 0) | −1.62 [−1.95, −1.30] | −0.18 [−0.20, −0.16] | −1.60 [−1.92, −1.28] | −0.18 [−0.20, −0.16] | +0.02 [−0.43, +0.46] |

- **Loss weight test:** 0.7 minus 1 on the blended error is +0.0003 [−0.0005, +0.0011], so win's weight stayed at 1.
- **Limit:** one training seed per arm, dev deals, all arms started from a net trained on points. The arms from scratch (3b) were never run.
- `scripts/match_aware/read_arms.py` → `results/specialist/checks/match_arm_reading.json`; `scripts/match_aware/read_longer_arms.py` → `match_arm_reading_60m.json`; `scripts/match_aware/loss_weight_test.py` → `loss_weight_test.json`

**Stage close, 2026-12-28: no arm won, so there is no final run.** The confirmed specialist stays the 300M recipe of the 2026-12-06 confirm.
- **Bomb recheck (step 4): not run.** It is unknown whether the new nets still waste bombs. No bomb arm was built.
- **What did help was ordinary training.** The ExIt control, which is the 300M net plus 180M samples of plain self-play, beats the 300M net by +0.0112 [+0.0060, +0.0164] on the four-table average. This is one run on dev deals, so it is a lead and not a confirmed result (`results/specialist/checks/exit_reading.json`).
- Decision: decision log, 2026-12-28.
