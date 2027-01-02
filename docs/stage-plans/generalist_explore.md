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
| 2. `long runs`: from scratch vs from the 300M net | both runs finished 2026-12-31; scoring is running on teapot |
| 3. `transformer`: spec, build, gates, speed test | built and passed 2026-12-31, in its own window and branch |
| 4. `transformer arms` | rounds 1 and 2 and the mixed tables done 2027-01-02; round 3 to be planned |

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
`stacker-bot-generalist` copy.
- 2027-01-02: stopped after 13 of the 39 commands, and the rest were played on the GPU with Nate's yes.

**Outcome (2027-01-02).** Both runs still climb at 600M. The 300M start is the best MLP so far, ahead of scratch
against all five kinds of opponent. Most of that lead is its 300M extra samples: at equal training in all, the
two are about level, except against greedy. Result: `results/generalist_explore/long_runs_reading.json`; lab
notebook 2027-01-02.

## 3. Transformer
**Goal:** a transformer that plugs into the same training loop as the MLP, correct on all six configs
and fast enough to train. No training arm runs in this step.

**Runs alongside step 2.** Own window, worktree `~/stacker-bot-transformer`, branch `transformer`,
laptop only, so it cannot slow or change the long runs. The transformer window edits sections 3 and 4
of this file; the long-run window edits 2. Base: `4f93a57`, which already has step 2's GPU players.

**Already decided** (decision log 2026-12-07, "M6 transformer" entries and "M6 run length"): the
tokens, history window 15 first, mixed batches with a padding mask, AdamW, the Q head, and the
vanilla / owner head / kickstart order.

**Decided with Nate, plan approved 2026-12-30**

| # | Decision |
|---|---|
| 1 | **Block form:** pre-LN. Build and race the GTrXL gate only if (a) a pre-LN arm diverges, (b) the best pre-LN arm trails the MLP at equal samples, or (c) 8 layers score worse than 4. Judged from round 2 of the search in section 4, never from the short round |
| 2 | **Speed floor:** 1/3 of the W1024 MLP's samples/s, timed on the **whole training loop**, six-config mix, back to back on the same box with the same player design, at least 10 minutes each. Replaces "player rate per config" (log 2026-12-07) |
| 3 | **Tokens:** built inside the net, no `encode.py` change. Own played cards = deck − hand − unseen − opponents' played. Unseen cards get no owner vector. The last-move block is dropped |
| 4 | **Sizes:** 4 heads × 32, feed-forward 512, no dropout, summary 128, Q head 512 wide |
| 5 | **AdamW weight decay:** 0.01 |
| 6 | **Every setting is a starting point to tinker with, not a final pick.** Section 4 opens with a wide round of short runs, then gives longer runs to the survivors. Replaces "learning rate at (d128, L4), then the size grid" (log 2026-12-07) |

**Set by convention, approved with the plan:**
- GELU inside the blocks. The Q head keeps ReLU, like the MLP.
- Starting weights in the transformer part: normal with standard deviation 0.02, biases 0 (the BERT/GPT-2 habit). With PyTorch's own start the embeddings are so large that the layers hardly change the tokens (log 2026-12-30). The Q head keeps PyTorch's start, like the MLP.
- The 1,000-update warmup reuses `ramped_learning_rate`, which starts at 10% of the full rate, not 0.
- Weight decay applies to every weight.

### Spec
B = decisions, K = legal moves, T = tokens, d = 128, L = layers (2, 4 or 8). Width d = 256 also has to work, with 8 heads × 32.

**Tokens**
```
card c   = E_rank[c] + E_suit[c] + E_copy[c] + E_kind[mine|unseen|played]
           + E_slot[owner]   (mine and played only)
           + E_table         (only if c is on the table now)
seat k   = E_slot[k] + W_seat · [cards left 18, passed 1, finished 1, owns table 1]          (21)
global   = W_glob · [players 6, decks 2, bombs 7, leading 1, kind 3, group 8, span 13]       (40)
move j   = W_move · move row (113) + E_slot[mover] + E_age[14 − j]       (newest has age 0)
CLS      = one learned vector
```
Mask: True = real token. 3p1d has 72 tokens, 4p1d 73, 8p2d 129. Columns that no decision in the batch uses are cut.

**Block, L times** (LN = layer norm, 4 heads side by side)
```
x = x + Attention(LN(x), mask)        softmax(Q·Kᵀ / √32)·V per head, joined to 128, then mixed
x = x + FF(LN(x))                     128 → 512 → GELU → 128
```
**Output:** `h = LN(x_L)[CLS]`; `Q(s, a) = MLP5([h ; a])`, 257 → 512 ×5 → 1. Padded moves get exactly 0.
**Loss:** unchanged `q_loss`, the mean over the batch of (Q(s, a taken) − return)².

| Term | Module or function | Shape out |
|---|---|---|
| card facts | `sort_cards` | exists, kind, owner, on_table: [B, 104] each |
| seat and global facts | `sort_seats_and_table` | [B, 8, 21], [B, 8], [B, 40] |
| tokens and mask | `TokenBuilder` | [B, T, d], [B, T] |
| one layer | `TransformerBlock` | [B, T, d] |
| h and Q | `TransformerNet` | [B, d], [B, K] |

Size at L = 4: 2,005,249 weights (token builder 28,672; blocks 793,088; final norm 256; Q head 1,183,233).

`TransformerNet` keeps `QNet`'s call, `forward(state, history, history_mask, actions, action_mask) -> Q [B, K]`, and has `.head = HEAD_MSE`.

### Pieces
One function at a time: plan, write, Nate checks. Tests come with their piece.

**The net: `src/stacker/transformer_net.py`, `tests/test_transformer_net.py`**

| # | Piece | Its test catches |
|---|---|---|
| 1 | `sort_cards` | Turns the facts back into cards and compares them with the real game, all six configs. Catches a wrong slice, swapped decks, an owner off by one, own played cards missing |
| 2 | `sort_seats_and_table` | Same comparison for seats and table. Catches a wrong block, wrong seat order, an empty seat marked real |
| 3 | `TokenBuilder` | The 7♠ token equals its hand-added vectors; an unseen card has no owner vector; the newest move gets age 0. Catches a missing or extra term and reversed ages |
| 4 | `TransformerBlock` | Same output as PyTorch's `nn.TransformerEncoderLayer(norm_first=True)` with copied weights and a mask. Catches a misplaced norm, wrong scaling, a flipped mask, mixed-up heads |
| 5 | `TransformerNet.__init__` | Weight count matches the spec at L = 2, 4, 8, at d = 256, and with every setting changed. Catches an extra, missing or wrongly sized layer, or an ignored setting. Starting weights have the planned spread. Catches a weight left at PyTorch's start, or a redrawn Q head |
| 6 | `TransformerNet.forward` | The net tests below |

Lazier option for piece 4: use PyTorch's layer directly. I'd write our own (about 25 lines) because you can read it and the gate can be added to it later. PyTorch's version then serves as the answer key.

**Net tests with piece 6**

| Test | Catches |
|---|---|
| A 4p1d decision scores the same alone (73 tokens) and beside an 8p2d one (129), within float rounding | padding leaking into real tokens |
| Junk in padded moves or masked history changes nothing | a missing mask |
| Every weight gets a gradient on a six-config batch | a term built but never used |
| Starting loss is near the mean squared return | bad starting scale |
| Same seed gives identical losses; two eval passes are bit-identical | hidden randomness |
| Memorizes one batch covering all six configs | a net that cannot learn, or cannot tell decisions apart |
| With 0 layers, Q equals the Q head run by hand on [LayerNorm(CLS vector); move] | reading a token other than CLS, a skipped final norm, moves in the wrong place |

**Early memory check, after piece 6.** On the laptop, measure how much one 3,200-sample mixed batch keeps in memory. My rough estimate is 12 GB at L = 4, and the MLP's 24 players already reached 19.8 of 24 GB. **It may well not fit on one GPU.** If the measurement agrees, we stop and pick a fix together (split the learner's batch, lower precision, or players on the second GPU) before any teapot slot.

**Wiring: `src/stacker/dmc.py`, `scripts/train_dmc.py`**

| # | Piece | Its test catches |
|---|---|---|
| 7 | `build_net`: one place that builds either net from a run's config. `load_checkpoint_net` and `train` use it. A config with no net-kind key is an MLP | a saved transformer that plays differently after loading; an old config no longer giving the same MLP |
| 8 | `build_optimizer` takes `"adamw"` | weight decay silently missing (a weight with no gradient must shrink by lr × 0.01) |
| 9 | `learner_step` takes the clip length; default stays 40.0 | the 1.0 setting not reaching the clip |
| 10 | `train` and `train_dmc.py` take the transformer's settings. Every setting in the section 4 table except the last row is a flag, saved in the run's config. Refused with the match and classifier heads, oracle, ExIt and best-response arms | players using a different net from the learner's, with CPU and GPU-style players |

Every default stays bit-identical: same starting-weight draws, and gate 4 still matches `70be647`. `scripts/mutation_check.py` matches `dmc.py` text, so its patterns change in the same piece as the code.

**Gates and speed test**

| # | Piece | Check |
|---|---|---|
| 11 | `scripts/generalist_gates.py --net transformer` | start loss, decoded rows and shuffled scores on the new net; the old 4p1d run unchanged |
| 12 | `scripts/read_speed_test.py`: reads two training logs, gives samples/s after the first third, the ratio, pass or fail at 1/3, and shares per config | a hand-made pair of logs just above and just below 1/3 |
| 13 | `scripts/throughput.py`: choice of net, per-config player speed (reported only, not pass/fail) | none: it only times existing code |

The teapot launch script goes in `scratch/`. It also records GPU memory.

**Check that fails if the code is wrong**
- Full suite: `PYTHONPATH=src ~/stacker-bot/.venv/bin/python -m pytest` in the worktree. All old tests pass, plus the new file.
- `scripts/generalist_gates.py` for the MLP (unchanged result) and with `--net transformer` (all six configs pass).
- `scripts/mutation_check.py` still finds its patterns, and planted bugs in the new net (dropped mask, owner off by one, missing age) each fail a test.
- A 2-update laptop training run of the transformer through both kinds of player, then load its checkpoint and play a hand.
- Speed test: ready to launch, and run only in an approved slot. Pass is at least 1/3 of the MLP's samples/s in the same session (about 7,100/s against 21,400/s).

**Budget:** laptop only. The speed test is two back-to-back runs of at least 10 minutes in a gap
between step 2's runs, with Nate's yes.

**Outcome (speed test and gates, 2026-12-31):** pass. 16,742 samples/s against the MLP's 29,856, a ratio
of 0.56 (floor 1/3), each with its own faster player layout. All six configs pass the gates
(`results/generalist_explore/checks/speed_test.json`, `generalist_gates_transformer.json`). Still
open: the research review with Nate, and a re-check of the three audit checks that failed.

## 4. Transformer arms
Round 1 was fixed with Nate on 2026-12-31 and is below. Rounds 2 and 3 are planned after it. Then the
owner aux head and the kickstart from the specialist (decision log 2026-12-07, "M6" entries).

### Round 1: 11 arms of 20M samples
| Net | LR 1e-4 | LR 3e-4 | LR 1e-3 |
|---|---|---|---|
| Base: 4 layers, width 128 | yes | yes | yes |
| 8 layers, width 128 | yes | yes | yes |
| 4 layers, width 256 (8 heads × 32, feed-forward 1024) | yes | yes | yes |
| Base with the whole hand as history (window 200) | yes | yes | |

- **Same for all:** new weights, training seed 40, six-config mix, start settings of section 3, 16-bit blocks, 12 players × 32 hands. One arm per GPU, two at a time.
- **Scoring:** nets saved at 8M, 12M, 16M and 20M samples. 300 new dev deals per config (deal seed 60), one seat against heuristics. The six configs count equally.
- **Rule, set before the run:** late score = the average of 16M and 20M. Early score = the average of 8M and 12M. Keep the 4 arms with the best late score, and of the rest the one that climbed most from early to late.
- **History:** each whole-hand arm is compared with its 15-move twin on the same deals, also for one-deck and two-deck configs apart. Whole-hand history is dropped only if it is clearly worse at both learning rates.
- **Follow-ups:** if 1e-4 wins, round 2 adds 3e-5. If an arm at 1e-3 blows up, warmup and clip are tested.
- **Then stop.** Nate reviews before round 2.
- **Scripts:** `scripts/run_transformer_arms.py`, then `scripts/read_transformer_arms.py`.
- **Limits:** one training seed per arm. The best of 11 is partly luck.
- **Outcome (2026-12-31):** run and scored in 2 h 41 min. The rule keeps 8 layers at 3e-4 and 1e-4, width 256 at 1e-4, base at 3e-4, and width 256 at 1e-3 as the climber. Whole-hand history is dropped. Neither follow-up applies. Result: `results/generalist_explore/transformer_round1.json`, lab notebook 2026-12-31 "Transformer round 1".

### Round 2: 7 arms trained on to 100M samples
| Arm | Why it goes on |
|---|---|
| 8 layers at 3e-4 and at 1e-4, width 256 at 1e-4, base at 3e-4 | round 1's rule: the four best late scores |
| Width 256 at 1e-3 | round 1's rule: climbed most of the rest |
| Width 256 at 3e-4 | Nate: missed the cut by 0.001, which 300 deals cannot tell apart |
| Whole hand at 3e-4 | Nate: history may matter more once the net is stronger (decision log 2027-01-01) |

- **Training:** each arm goes on from its 20M net with its own settings and its optimizer's memory, so there is no new warmup. 25,000 more updates, training seed 41.
- **Scoring:** nets at 40M, 60M, 80M, 96M and 100M samples. 1,000 new dev deals per config (deal seed 61), one seat against heuristics, six configs equally. The from-scratch MLP long run plays the same deals at the same sample counts.
- **Rule, set before the run:** late score = the average of 96M and 100M. The two best late scores are the candidates for round 3. Every gap is read on the same deals, and an arm whose gap to the second place covers 0 is named as a tie for Nate to settle.
- **Whole hand:** compared with base at 3e-4, late scores, same deals. If it is not ahead, it is dropped for good. Learned opponents are the better test of history, but mixed tables cannot be scored on the GPU yet. If they can before these results are read, their rule is written here first.
- **Gate triggers** (section 3, decision 1), read from late scores: the best arm against the MLP, and 8 layers against base, both at 3e-4.
- **Then stop.** Nate reviews before round 3.
- **Script:** `scripts/run_transformer_arms.py --round 2`.
- **Limits:** still one training seed per arm.
- **Outcome (2027-01-01):** run and scored in 7 h 37 min. Candidates: width 256 at 3e-4 and 8 layers at 3e-4; 8 layers at 1e-4 ties with the second place. The best arm is level with the MLP at 100M samples. Whole-hand history is dropped. No gate trigger fires. Result: `results/generalist_explore/transformer_round2.json`, by `scripts/read_transformer_round2.py`; lab notebook 2027-01-01 "Transformer round 2".
- **Three more saves, asked for by Nate after the results (2027-01-01):** whole hand went from 0.054 to 0.090 between 96M and 100M, so two saves are too few to judge it. The nets at 84M, 88M and 92M are scored for whole hand, base, width 256 and 8 layers, all at 3e-4, and the MLP, on the same deals. No training.
  - **Rule, written before these scores exist but after the first round 2 results:** average the five saves from 84M to 100M, whole hand minus base, deal by deal. If the 95% interval is all below 0, whole hand stays dropped. If it reaches 0 or above, whole hand trains on beside base. This replaces "dropped for good" above.
  - The five-save averages of the other nets are reported, and do not change the two candidates by themselves: Nate decides.
  - **Outcome (2027-01-01):** whole hand minus base -0.007 [-0.012, -0.002], so it stays dropped. Width 256, 8 layers, base and the MLP cannot be told apart over the five saves. Result: `results/generalist_explore/transformer_round2_extra_saves.json`.
- **Width 256 with 8 layers, both at 3e-4:** saved for the final combined run (Nate, 2027-01-01). Not trained as an arm now.

### Round 2 nets at the mixed tables

No transformer arm has met a learned opponent yet. No training: the saved nets are scored. Plan and rule approved by Nate on 2027-01-01, before any of these scores exist.

- **Nets:** the seven round 2 arms and the MLP, at the five saves from 84M to 100M samples.
- **Tables:** `mixed-styles` (heuristic, greedy, the pilot net) and `mixed-generalist-nets` (the pilot net and both long runs at 148M samples), on all six configs.
- **Deals:** 300 new dev deals per config, deal seed 62. Each deal is played from every seat with each of the 3 seatings. Scores move more between saves than between deals, so saves come before deals.
- **Score:** points per hand above an equal share, the six configs equally, averaged over the five saves. Arms are compared on the same deals and seatings.
- **Rule:** `mixed-generalist-nets` decides; `mixed-styles` is reported beside it. An arm beats base at 3e-4 only if the 95% interval of its gap is all above 0 and it is ahead at 4 or more of the 5 saves. Whole hand comes back only this way.
- **If no arm beats base:** base at 3e-4 goes on to long training, because it is the fastest transformer.
- **Limits:** one training seed per arm. The opponents are MLPs that trained longer than the arms, so scores can be below 0; only the gaps are read. Two of the three opponents come from the MLP's own family, and one is its later self.

- **Outcome (2027-01-02):** no arm beats base, so base at 3e-4 is the transformer that goes on. The MLP beats every arm at both tables: base is behind it by 0.026 at mixed nets and 0.025 at styles. Whole hand stays dropped. Result: `results/generalist_explore/transformer_mixed_tables.json`; lab notebook 2027-01-02.

| # | Piece | Its test catches |
|---|---|---|
| 1 | Merge `generalist`: six-config mixed tables, the heuristic's loop in C | the two branches' tests, run together |
| 2 | `batched_mixed_table_differences` in `scripts/evaluate_checkpoints.py`: many mixed-table games side by side, one net call per net and pass | scores that differ from `mixed_table_differences` on the same deals: a wrong seat, seating, random stream, fair share, or one net answering for another |
| 3 | `--device` with `--mixed-table`; the scoring job; the reader with the rule above | the option ignored; the rule read from the wrong table or without the 4-of-5 check |
| 4 | 2-minute timing probe on teapot, ETA, Nate's yes, launch | |

### Two fairer tables, and base to 300M samples

The opponents at `mixed-generalist-nets` are all MLPs, which may favour the compared MLP. Plan and quitting rule approved by Nate on 2027-01-02, and queued ahead of every other teapot job. Written before any of these scores exist.

**New tables** (six configs, 300 deals, deal seed 62, every seat, three seatings; the old tables stay):

| Table | Opponents | Use |
|---|---|---|
| `blend` | heuristic; the pilot MLP; width 256 at 1e-4, 100M samples | the yardstick from now on: one of each kind |
| `transformer-nets` | width 256 at 1e-4, 8 layers at 1e-4, whole hand at 3e-4, each at 100M samples | favours the transformer on purpose. If the MLP still wins, its lead does not come from knowing its opponents |

No opponent is a net that is compared, or comes from its training run. The transformer opponents are arms that no longer train.

**Scorings**

| Set | Nets | Saves | Tables |
|---|---|---|---|
| `families` | base, width 256 and 8 layers at 3e-4, and the MLP | 84M to 100M, five | `blend`, `transformer-nets` |
| `history` | base and the MLP | 16M, 20M, 36M, 40M, 56M, 60M, 76M, 80M | `blend`, `mixed-generalist-nets` |
| `long-base` | base and the MLP | 284M to 300M, five | `blend`, `transformer-nets`, `mixed-generalist-nets` |

**Training:** base at 3e-4 goes on from its 100M net to 300M samples: 62,500 more updates, training seed 42, its own settings, optimizer memory kept, no warmup.

**Quitting rule,** read on `blend`, base minus the MLP, each averaged over its five saves:
- Base is clearly behind at 100M (the 95% interval is all below 0): it goes on to 600M only if the gap at 300M is at most half the gap at 100M.
- Base is not clearly behind at 100M: it goes on to 600M only if it is not clearly behind at 300M either.
- Otherwise the plain transformer stops, and Nate decides whether the GTrXL gate gets a try.

**Reopening arms (Nate's idea, 2027-01-02):** width 256 and 8 layers at 3e-4 are considered again if base passes the quitting rule, or is not clearly behind the MLP on `blend` at 100M. Then an arm is proposed for more training only if it is not clearly behind base on `blend`. `transformer-nets` alone reopens nothing, because it favours the transformer. Nate approves any such run.

- **Limits:** one training seed per arm. The rule compares two gaps, each with its own luck, so a result near the line is not firm.

### Arm: each legal move attends to all tokens

Nate's idea (2027-01-02): one 128-number summary may be too little for the Q head. Approved by him the same night, before any code or score. The Q head of today's net sees only the summary token `h`, which is made before the net knows which move it scores. This arm gives each move its own view of every token.

```
X = final_norm(tokens after layer 4)            T × d, all tokens
h = X[summary]                                  d, as in base
u = norm(W_move · move)                         K × d
c = cross-attention(Q from u; K and V from X)   K × d, 4 heads × 32, empty tokens masked
Q = MLP([h ; c ; move])                         2d + 129 = 385 → 512 ×5 → 1
```

148,480 new weights, 2,153,729 in all. Everything else is base. Of the three parts of a decoder layer, self-attention between moves is left out because training stores only the move that was played, and the feed-forward part because the Q head already has five layers. Encode-decode attention: Vaswani 2017, section 3.2.3. No paper found tests this part alone for a Q-learning card net, so the arm is a guess.

| # | Piece | Its test catches |
|---|---|---|
| 1 | `MoveCrossAttention` | any difference from PyTorch's own attention layer with copied weights: wrong scaling, a flipped mask, queries and keys swapped, mixed heads |
| 2 | `move_attention` setting of `TransformerNet` | off: any change to base's net. On: a score that changes with the other moves or with padding; a Q head fed in the wrong order |
| 3 | `--move-attention`, saved in the run's config | a saved net built as the other kind; an old transformer config no longer loading |
| 4 | Rounds `move-attention-20m` and `move-attention-100m` of the launcher, and the scoring set `move-attention` | seeds, lengths, learning rate or saves that differ from base's |

Before the launch: the generalist gates with the block on, the full test suite, and a 2-minute speed and memory check on teapot.

**Training:** the same two legs as base, from new weights. 20M samples with seed 40, then on to 100M with seed 41, learning rate 3e-4.

**Rule:** the arm wins if, on `blend`, its gap to base over the five saves from 84M to 100M is clearly above 0 (95% interval) and it is ahead at 4 or more of the 5. `mixed-generalist-nets` and `transformer-nets` are reported beside it.
- **It wins:** it takes base's place. It trains on to 300M and meets the same quitting rule against the MLP. Base does not go on to 600M, even if base passes its own rule.
- **It does not win:** it is dropped, and base's own rule stands.

**Queue:** the `history` scorings are paused and run last, so that the arm can train on GPU 0 beside base's run on GPU 1.


**The GTrXL gate** is built and raced only on the triggers in section 3, decision 1.

### Settings to tinker with
| Priority | Setting | Start | Values to try |
|---|---|---|---|
| High | Learning rate | 1e-4 | 3e-5 to 1e-3, drawn on a log scale |
| High | Layers | 4 | 2, 4, 8 |
| High | Width | 128 | 128, 256 |
| Medium | Warmup updates | 1,000 | 300, 1,000, 3,000 |
| Medium | Gradient clip | 1.0 | 0.5, 1, 10 |
| Medium | Q head width | 512 | 256, 512, 1024 |
| Medium | History window | 15 | 15, longer |
| Low | Heads | 4 × 32 | 2, 4, 8 |
| Low | Feed-forward | 4× | 1×, 2×, 4× |
| Low | Weight decay | 0.01 | 0, 0.01, 0.1 |
| Needs new code first | Dropout, GTrXL gate | none | only if a result points at them |

The priorities are my judgment. Learning rate comes first because our library's largest study of these settings found it had a very strong effect (Andrychowicz 2021).

**Shape of the search** (sizes are a sketch; fixed with Nate when section 4 is planned, from the measured speed)

| Round | Runs | Samples each | Job |
|---|---|---|---|
| 1. Wide | 11 arms (grid above) | 20M | drop clear losers |
| 2. Narrow | 7 arms, continued | 100M | find the 2 best |
| 3. Repeat | 2 best, 3 new training seeds each | set later | check that the win was not luck |

Rounds 1 and 2 are about 720M new samples: about 28 GPU-hours at the speed floor.

- **A small grid, not random mixes** (Nate, 2026-12-31). Every size is tried at the same learning rates, so a size is never judged at a rate that does not suit it.
- **Guard against fast starters.** High learning rates and small nets often lead early. Our W1024 net led W512 by 0.025 points per hand at 120M samples and that lead was gone at 300M. So round 1 only drops clear losers, and round 2 always keeps at least one slow starter (low rate or 8 layers) that is still improving.
- **Luck.** The best of 16 runs is partly lucky, which is why round 3 uses new seeds. All of this uses dev deals and dev seeds. Test seeds 0 to 2 stay untouched.
- **Fairness.** This is more tuning than the MLP had on six configs. Any claim that the transformer wins states both tuning budgets, or the MLP gets a matching search.

## Stage outcome
—
