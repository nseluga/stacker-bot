# Stage plan — `generalist_explore`

Stage: M6 (explore) · drafted 2026-12-07 · opened 2026-12-28 · status: open

## Goal
One self-play network that plays all six configs (3p1d, 4p1d, 5p1d, 6p2d, 7p2d, 8p2d), first with
the specialist's network (an MLP), then with a transformer. The picks from this stage go into the
pre-registered `generalist` confirm. Everything here uses dev deals and training seeds ≥ 10, so
nothing here is a claim.

## Steps
| Step | Status |
|---|---|
| 1. `mixed-config pilot`: can one network learn all six configs? | done 2026-12-29: learns |
| 2. `long runs`: from scratch vs from the 300M net | both runs finished 2026-12-31; scoring is queued on teapot behind the transformer arms |
| 3. `transformer`: spec, build, gates, speed test | planning opens now, in its own window and branch, alongside step 2 |
| 4. `transformer arms` | planned later |

## 1. Mixed-config pilot

**Goal.** A score for the existing players on all six configs, a self-play loop that deals all six,
and one short run read by a rule set in advance.

**Design.**
- Approach, start net, scope and reading rule: decision log 2026-12-28, the two entries on the
  generalist.
- Kept from the 2026-12-07 entries that start with "M6": config drawn per hand with p ∝ 1 / moves
  (28 / 22 / 19 / 11.5 / 10.5 / 9%, 3p1d to 8p2d, so about equal samples per config), history window
  15, 2/1/0 points, MSE, ε 0.01. Adam 3e-4 is the specialist's recipe.
- Start net, and the control: the 300M dev net (W1024, seed 20, `checkpoint_093750`).
- Already built: starting from a saved net (`--start-from` with `--arm`, `scripts/train_dmc.py`), and
  an encoding with the same shapes on every config (`src/stacker/encode.py`).
- A warm-started run must set `--ramp-updates`. Without it the loaded net starts at the full
  learning rate, which is how the exploit net and its control came to differ.
- Reused: `scripts/evaluate_agents.py` (already takes `--players`), `paired_differences` and
  `bootstrap_ci` (`src/stacker/evaluate.py`), `check_against_base` (`scripts/train_dmc.py`), the
  layout of `scripts/exit_reading.py`.

**Pieces.** One at a time, each agreed before it is written. A piece larger than one function is
split when it is reached.

| # | Piece | Its test catches |
|---|---|---|
| 0 | Phase A cleanup: `scripts/match_aware/read_followups.py` recomputes the match-aware comparisons with no script: the rise (32M against the average of 24M and 28M, measured against the 300M net and against the control), the start net, the points-only net. In three parts: 0a, `read_arms.py` reads points-only files, and the seed comment at `scripts/match_aware/play_matches.py:62` is fixed (52 should be 53); 0b, the rise function and its test; 0c, the script | a reversed difference, or matches put under the wrong checkpoint (hand-made rows) |
| **A** | **Score the existing players, no training** | |
| 1 | `scripts/evaluate_checkpoints.py`: `--players`, also in the output file name; refused with `--confirm` and with the 4-player mixed tables | the flag ignored, so 4p1d deals carry an 8p2d label |
| 2 | Run slugs: add `generalist_explore`; let the base run and the field net come from another slug | results filed under, or nets loaded from, the wrong stage |
| 3 | Reader: a table per config, and the average of the paired gaps over the five new configs | configs weighted by deal count; pairs misaligned; sign flipped |
| **B** | **Training deals all six configs** | |
| 4 | Config draw per hand (`src/stacker/dmc.py`), from a random stream of its own | wrong shares: equal picks, or weights turned upside down |
| 5a | `actor_loop` takes `mixed_configs`: each hand is dealt as the config piece 4 picks | the setting ignored, or a hand dealt as another config than the one picked. A 4p1d-only run whose deals changed is caught by a test that already exists |
| 5b | `train` hands `mixed_configs` to every actor, and refuses it with the fast actor, heuristic chair, best response, oracle input, ExIt and match play, which were built and tested on 4p1d only | the setting lost on the way, so the actors deal 4p1d; one of the six combinations allowed to run |
| 5c | `scripts/train_dmc.py --players mixed`, saved in `config.json`; the same six refusals and `--confirm`, before a run folder exists | the config file says mixed but training gets 4p1d, or a default run's config changes; a refused run that starts or leaves a folder |
| 6 | Samples per config in the training log, read from each state's player-count bits | samples credited to the wrong config; hands counted instead of samples; a total that restarts each update; waiting samples counted as trained |
| 7a | Fast gates as tests: each move carries its own seat's score in every config; a new net memorizes one batch holding all six; the same mixed hands and seed give the same losses | scores given to the wrong seat; configs that break each other in one batch; unseeded randomness |
| 7b | Slow gates, `scripts/generalist_gates.py`: start loss, one row per config as cards, shuffled scores, an old 4p1d run unchanged (pass lines under "Checks") | wrong score scale or net not loaded; wrong seat order or a lost second deck; leaks; changed old behaviour |
| **C** | **Pilot run and reading** | |
| 8 | Reading script for the rule below, `scripts/read_generalist_pilot.py`, committed before the run | the rule applied to the wrong checkpoints or deal seed; 4p1d counted in the average; an outcome read off the mean, not the interval |

**A. Score the existing players.**
- Heuristic against greedy. Then the 300M net as it is, against random, greedy and heuristic.
- One test seat against a field of one kind, every seat rotation, 1,000 dev deals per config, deal
  seed 57.
- Yardstick rule: heuristic is a config's yardstick if it beats greedy there (95% CI low > 0).
  Otherwise greedy is. Logged as a Finding before run C.
- This sets the bar for C. It cannot pass or fail the approach.
- **Outcome (2026-12-28, 2 h on teapot):** done. Heuristic is the yardstick on all six configs. The
  300M net averages −0.045 [−0.052, −0.037] against it over the five new configs: ahead on 3p1d and
  5p1d, behind on all three two-deck configs. Numbers: `results/generalist_explore/existing_players.json`
  (`scripts/read_config_scores.py`); lab notebook 2026-12-28, "Existing players scored".

**C. Pilot.**
- Run: 60M samples (18,750 updates), about 10M per config, from the 300M net, fresh Adam, learning
  rate ramped over 750 updates, training seed 37, a checkpoint every 1,250 updates.
- Control: the 300M net as it is, scored on the same deals.
- Reading: 1,000 new dev deals per config, deal seed 58, average of the last 3 checkpoints. Score =
  points per hand against the config's yardstick. Gap = pilot minus control, paired by deal. The
  deals of each config are resampled separately for the 95% CI.

| Average gap over the five new configs | Outcome |
|---|---|
| CI low > 0 | **Learns.** Go on to the transformer; plan the long run |
| CI contains 0 | **Unclear.** Show the curves; Nate decides on one extension |
| CI high < 0 | **Fails.** Stop, and check the loop before any more training |

- A config whose own CI is wholly below 0 is flagged, even on a pass.
- Reported, not judged: every config's score against random, greedy and heuristic; the 4p1d loss
  (some loss is expected, so no fail line); curves by samples; the saved exploit net seated against
  the pilot on 4p1d, compared with its edge over the 300M net.
- What gets scored, set before the run:
  - The pilot at 12M, 24M, 36M, 48M, 52M, 56M and 60M samples (checkpoints 3750, 7500, 11250, 15000,
    16250, 17500, 18750), and the control, against random, greedy and heuristic on all six configs,
    deal seed 58. The rule reads the last three. The other four are only for the curve.
  - The exploit net's checkpoints 6875, 8125 and 9375 against three copies of the pilot's last
    checkpoint, on the 8,000 deals of seed 56, because its edge over the 300M net was measured there.
    A bigger edge can also mean the pilot is weaker on 4p1d, so it does not prove the same hole.
- Limits: one training seed on dev deals. A go or no-go, never a claim.

**Checks that fail if the code is wrong.**
- A: with `--players 4`, the first 200 deals of seed 50 match the logged per-deal rows of the 300M
  net exactly.
- B: the gates pass (piece 7). Shapes, repeated scoring and separate training deals are older tests.
  The slow ones, written to `results/generalist_explore/checks/generalist_gates.json`:
  - Start loss of a new net: in each config within 0.1 of the loss of always answering 0.
  - Start loss of the 300M net: 4p1d within 0.21 to 0.38, the range used for ExIt. The other five
    are reported with no pass line: it never trained on them, so the right value is not known.
  - One row per config turned back into cards equals the game: hand, unseen cards, play to beat,
    last lap of moves, cards left per seat, move and score. A person reads them too.
  - Shuffled scores: 150 mixed updates, loss at least 0.95 of the score variance over the last 50.
  - Old 4p1d run: the code from before piece 4 (`70be647`) and today's give the same hands and the
    same losses.
- B, before the launch: in the pilot's teapot training probe, every config gets at
  least 10% of the logged samples (an equal share is 17%). Below that, stop and fix the pick odds
  before the launch: they assume the heuristic's hand lengths, and the net's may differ.
- C: the reading script gives the right outcome on hand-made rows for each line of the table.

**Budget.** Rough guesses. 2-minute teapot probes of training and eval, on every config, replace them
before each launch. Each launch needs an ETA in PST and EST and Nate's yes.

| Run | Guess | Basis |
|---|---|---|
| A, scoring | a few hours, configs in parallel | 2,000 4p1d deals took about 40 min per field; 8p2d has twice the rotations and about 2.5 times the moves |
| C, training | 2 to 6 h | the ExIt control did 180M in 6.2 h on 4p1d; two-deck hands take longer |
| C, scoring | a few hours | as A, with 3 checkpoints and the control |

**Outcome (2026-12-29, 1.9 h training and 3.1 h scoring on teapot, commit `4ef6980`): learns.** The
average gap over the five new configs is +0.283 [+0.274, +0.292]. No config is flagged, and 4p1d shows
no clear loss (+0.006 [−0.012, +0.024]). Result: `results/generalist_explore/pilot_reading.json`; full
table in the notebook entry of 2026-12-29. By the rule, the transformer is next.

## 2. Long runs
**Goal.** The MLP baseline the transformer must beat, the best MLP bot so far, and the run length for
the transformer steps.

**Design.** Decision log 2026-12-29, the two entries that start with "Generalist long runs".
- Two runs, one difference: the start (scratch, or the 300M net). Both use training seed 38, W1024,
  Adam 3e-4, a 750-update ramp, 187,500 updates (600M new samples) and a checkpoint every 1,250
  updates.
- Both use GPU players: 24 processes, 16 hands each (`--fast-actor`), on the GPU the learner uses.
  Changed from 32 by Nate, 2026-12-30: with 32, GPU memory grew to the 24 GB limit within about 10 minutes and
  players died (one in the 300M run, two in the scratch run). Both runs were stopped and restarted from zero; the
  stopped `a32` runs are kept and are not results. With 24, a 4,500-update probe from the 300M net lost no
  players, at about 21,400 samples/s and 19.8 GB at the last reading, still rising slowly.
- Lost players (rule approved by Nate, 2026-12-30: a run goes on with up to 3 of its 24 players lost, and stops
  at a fourth or if the learner fails; the learner takes hands from the players left). Scratch: none, finished
  2026-12-30 07:41 PST. From the 300M net: player 8, out of GPU memory at about 02:06 PST. That run was
  paused at update 37,187 from 02:07 to 22:23 PST and resumed in place; loss before and after matched
  (0.284). It finished 2026-12-31 04:15 PST with no further losses.
- The scratch run ramps too, so the learning-rate start is not a second difference.
- One run per GPU at the same time if GPU 1 is free and a probe shows both keep their speed. If not,
  one at a time, scratch first.
- Launch script: `scratch/teapot_long/train_n.sh` with `ACTORS=24`.

**Reading (Nate, 2026-12-31, before any scoring; replaces the 2026-12-29 rule).** The specialist's approach:
several kinds of opponent, read side by side. None is gating, because they will likely disagree. 1,000 new
dev deals per config, deal seed 59, points per hand. A net's score is the average of 3 checkpoints.

Every kind of opponent is played along the whole curve, at 150M, 300M, 450M and 600M, as it was for the
specialist's 300M run.

| Opponents in the other seats | Why |
|---|---|
| random; greedy | floor |
| heuristic | the strongest scripted bot, comparable with the pilot |
| `mixed-styles`: heuristic, greedy, the pilot net | a mix of play styles |
| `mixed-generalist-nets`: the pilot net, and each long run's own net at 148M | learned opponents only. No 150M point, because those exact nets sit in it |

- The mixed tables run on all six configs. The 3 opponents repeat around the table to fill its seats, and
  each deal is replayed with the tested net in every seat and the 3 opponents shifted.
- The pilot net (60M, all six configs) replaces the 60M specialist, which is weak on the two-deck configs.
- **Reported for each opponent:** each start's score on each config; the paired gap between the starts, per
  config and averaged over the six; on 4p1d, each start minus the 300M specialist.
- **Progress:** the gain from 450M to 600M against each opponent, per config and averaged, called climbing, no clear gain
  or worse by its 95% CI. Going by the pilot, 1,000 deals can miss a gain under about 0.011 to 0.017.
- Checkpoints come every 4M samples, so the 150M and 450M points end at 148M and 448M.
- **Limits.** At the nets table each long-run net meets its own earlier self. Both starts do, so their gap is
  fair, but a net from outside (the specialist, later the transformer) does not. The pilot was trained from
  the 300M net, so it may play more like the 300M start. One training seed each: a direction, not a claim.

**Pieces.** 1 and 2 are built together (Nate, 2026-12-29).

| # | Piece | Its test catches |
|---|---|---|
| 1 | GPU players deal all six configs: `fast_actor_loop` and `deal_slot` take `mixed_configs`; `train` and `scripts/train_dmc.py` stop refusing the pair | GPU players dealing other hands than the CPU players for the same seed |
| 2 | GPU players start from a saved net: `train` and `scripts/train_dmc.py` stop refusing the pair | GPU players playing with random weights instead of the saved net |
| 3 | Mixed tables at 3 to 8 players, and the `generalist-nets` table: `mixed_table_agents` and `mixed_table_differences` (`src/stacker/evaluate.py`), `scripts/evaluate_checkpoints.py` | an opponent missing from a seat; the wrong fair share; a net scored against its own copy; the table's nets loaded from the wrong stage |
| 3b | The heuristic's sampling loop in C, copied unchanged from the `transformer` branch (`src/stacker/fast_beat_chance.py`, compiled once per machine) | any move that differs from the Python loop |
| 4 | The reading script, `scripts/read_generalist_long_runs.py`, written before any scoring | a gap's sign flipped; the wrong checkpoints, opponent or file read; the gain measured from the wrong point; a falling config called flat |

**Checks before launch.** The generalist gates (step 1, piece 7), with shuffled scores also run
through the GPU players. Then a teapot probe of the finished code, from both starts: at least ×1.5 the
CPU players' speed, at least 10% of samples per config, and a loss in the CPU players' range.

**Check results, 2026-12-29.** Gates passed on the laptop and on teapot's GPU
(`results/generalist_explore/checks/generalist_gates_fast_actor.json` and `..._teapot.json`). Probes of
the finished code, 1,000 updates each, speed taken after the first third:

| Probe | Samples/s | Against CPU players | Smallest config share | Loss, updates 251 to 350 (CPU players) |
|---|---|---|---|---|
| Scratch, alone | 25,704 | ×2.8 | 15.5% | 0.387 (0.383) |
| Scratch, both runs at once | 22,696 | ×2.4 | 15.5% | 0.389 (0.383) |
| From the 300M net, both at once | 22,170 | ×2.7 | 13.4% | 0.343 (0.346) |

The standard error of each loss is about 0.003, so these gaps are within noise. Over updates 351 to
400, the last ones the CPU probes reached, GPU players' loss is higher from both starts: 0.381 against
0.371 from scratch (2.1 standard errors) and 0.346 against 0.332 from the 300M net (2.9). These probes
are too short to say whether that gap is real. Playing strength with GPU players is not measured yet.

Two runs at once cost the scratch run about 12% of its speed, and both still finish far sooner than
one after the other.

**Budget.** From those probes, with both runs at once, one per GPU.

| Run | Time | Basis |
|---|---|---|
| Training, both at once | about 8 h | 600M samples at the 24-player probe's 21,400/s is 7.8 h |
| Scoring, all five opponents along the curve | about 15 to 16 h on 27 cores | 416 core-hours, from a probe of every kind of game, 8 deals each of seed 98, C heuristic (2026-12-31) |

**Scoring, launched 2026-12-31 20:14 PST, commit `c0927dd`, then paused.** Beside the transformer arms it cut
their speed from 13,500 to 5,000 samples/s, and 8 workers still cost them 20%: teapot has 24 real cores and
the arms use about 20. So `gate.sh` pauses the scoring while any program of the transformer window runs on
teapot, and lets it go on after 5 quiet minutes. All of this is in `scratch/teapot_long/` of teapot's
`stacker-bot-generalist` copy, which must stay on `c0927dd` until the scoring ends.
- Progress: `score/done.txt` (39 commands), `score/log.txt`, `gate.log`.
- The reading runs by itself after the last command: `score/reading.txt` and
  `results/generalist_explore/long_runs_reading.json`.
- If teapot restarts: run `score_and_read.sh` again, which skips finished commands, and start `gate.sh`
  with its new process group.
- Then: copy the reading and the seed-59 score files to the laptop, commit them, write the notebook entry,
  and add the results to the "Exploration Arms Review" page (claude.ai/artifact/DugbiNLmcVv8oGs5EaU6sy).

**Outcome.** —

## 3. Transformer
**Goal:** a transformer that plugs into the same training loop as the MLP, correct on all six configs
and fast enough to train. No training arm runs in this step.

**Runs alongside step 2.** Own window, branch `transformer`, laptop only, so it cannot slow or change
the long runs. The transformer window edits sections 3 and 4 of this file; the long-run window edits 2.

**Already decided** (decision log 2026-12-07, "M6 transformer" entries, "M6 throughput floor" and "M6
run length"): the tokens, history window 15 first, mixed batches with a padding mask, AdamW, the size
grid, the Q head, and the vanilla / owner head / kickstart order.

**Still open, Nate decides**
- Block form: pre-LN or GTrXL gating. Settled before the encoder is written.
- Speed floor baseline: the logged floor is 1/3 of the MLP actor rate on the same config. If step 2
  moves to GPU actors, that rate changes, so Nate restates the floor before the speed test.

**Order:** written spec and model page, then one function at a time, then the gates on every config
plus the padding test, then the speed test.

**Waits on step 2:** the teapot speed test needs a gap between runs. The arms need the run length,
which is read from the long runs. If step 2 changes the actors in `src/stacker/dmc.py`, that change
lands first and this branch takes it in before wiring the transformer into training.

**Pieces, budget, outcome:** — (filled when the plan is approved)

## 4. Transformer arms
Learning-rate sweep, size grid, history arm, then the owner aux head and the kickstart from the
specialist (decision log 2026-12-07, "M6" entries).

## Stage outcome
—
