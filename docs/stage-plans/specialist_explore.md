# Stage plan — `specialist_explore`

Milestone: M3 `specialist_explore` · planned 2026-11-08 · five stages, one or more sittings each.
Only stage 1 is planned in detail; each later stage is detailed when it is reached (manifest:
stage size).

## Goal (milestone)
A DMC net trains on 4p1d and beats random, then greedy, on dev deals (plan §5). "No learning
signal" is a Tier-1 stop. Then exploration of net size, lr, optimizer, history window, reward
form, and history encoder; every result is a `Finding:` entry. Exploration only: dev deals,
seeds ≥ 10, no sealed deals (rule 1), no seeds 0–2 (rule 2), no claims.

## Decisions this plan builds on (settled 2026-11-08; decision-log entries offered)
- **Five stages**, each ending in a check that fails if the code is wrong (below).
- **History window starts at 15 moves; 190 is an exploration arm.** DouZero uses the last 15
  moves (Zha 2021 App. C.1, a design choice it did not ablate); v1's window-15 vs full-hand run
  tied (prior, plan §8); M2's longest hand is 189 moves.
- **Transformer is a stage 5 arm, not an alternative to DMC.** It would replace the LSTM history
  encoder inside DMC. It is tested only after stage 4 shows the LSTM baseline learns, and is
  reported only with an ablation win against the LSTM (rule 6). Ni 2023 §5.1: LSTMs "start to
  falter at a memory length of 250"; Parisotto 2020 §3: the canonical transformer is
  "significantly difficult to optimize", so the arm is GTrXL-style.
- **The history encoding is encoder-agnostic:** a padded [H, MOVE_DIM] sequence plus a mask, with
  no LSTM-specific grouping (DouZero groups 3 moves per LSTM step). Any encoder reads it.
- **Encoding is numpy, not torch.** The engine and actors stay torch-free until stage 2 needs it.

## Stages
1. **`encoding`** (detailed below) — observation and actions → fixed-shape arrays, the same
   shapes in every config.
2. **net + gates** — Q-net (state grids + LSTM(history) → MLP, scored per candidate action),
   torch added. `/ml-engineer` Mode 2 spec is the plan; gates pass before any training (masking,
   overfit a tiny batch, gradient flow). No training run.
3. **DMC loop** — ε-greedy actor (forced turns skip the net), Monte-Carlo return targets, MSE
   learner; one process first, then multiprocess actors. Net throughput probe on laptop and
   teapot, repeated 3× to settle Q1 (hyperthreads). Check: actors write correct returns on a
   scripted hand; loss falls on a fixed toy batch.
4. **learning signal** — 2-minute teapot probe → budget; one dev 4p1d run, seed ≥ 10; checkpoint
   evals vs random, then greedy (paired, own σ pilot). Flat → Tier-1 stop, logged.
5. **exploration arms** — net size, lr, optimizer (Adam vs the RMSprop control), history window (15 vs 190), reward form,
   loss form (MSE vs classification head), history encoder (LSTM vs GTrXL), training against the
   heuristic, forced-turn samples (store vs drop). Planned after stage 4.
   Conditional arm (added 2026-11-13): actor random rate ε, 0 / 0.01 (control) / 0.05, same seed.
   Run only if the stage 4 curve plateaus early or beats random but not greedy. Config-only.
   Unverified: no source on ε for DMC beyond DouZero's 0.01 default; search before a log entry.
   Replaced 2026-11-22 by "Stage 5 — exploration arms" below: reward form, window 190 and
   forced-turn samples are no longer arms; ε = 0 runs unconditionally.

## Stage 1 — `encoding`

### Goal
New `src/stacker/encode.py` turns an Observation and its legal actions into fixed-shape float32
numpy arrays, identical in shape for all six configs (plan §6: config-agnostic from day one).

### Layout (plan §6; exact block list fixed at each piece's plan)
- **Card grid:** [2, 4, 13] = (deck: good, bad) × suit × rank over the 52-card universe. One-deck
  games leave the bad channel at 0.
- **State:** own hand; unseen cards (universe − own hand − every card played; includes other
  hands and the aside); played cards per opponent, 7 slots in relative seat order (slot k = k
  seats after me), empty slots 0; table play; last action per opponent slot. Scalars: cards left
  per seat (8 relative slots), player-count one-hot (3–8), deck-count one-hot (1–2), bombs played,
  round state (leading flag, passed flag per slot), finished flag per slot.
- **Action:** card grid + pass flag + pattern one-hot.
- **History move:** relative seat one-hot (8) + card grid + pass flag; window H, oldest first,
  padded at the front, mask True for real moves.

### Pieces
One function each, in build order. Claude writes each; Nate checkpoints it.
1. `card_grid(cards)` → [2, 4, 13]; plus `relative_slot(seat, me, num_players)`.
2. `encode_action(action)` → [ACTION_DIM]: grid, pass flag, pattern one-hot.
3. `encode_history(observation, window)` → ([window, MOVE_DIM], mask [window]).
4. `played_by_seat(observation)` and `unseen_cards(observation)`: card sets read from history.
5. `encode_state(observation)` → [STATE_DIM], with named slice constants for every block
   (research-code-standards: packed layouts).
6. `encode_decision(observation, actions)` → (state, history, mask, actions [K, ACTION_DIM]): the
   one call actors and the learner use.

### Check that fails if the code is wrong
`.venv/bin/pytest -q tests/test_encode.py`, then the full suite (493 + new):
- `card_grid` puts each card in its (deck, suit, rank) cell, and the sum equals the card count;
- hand + unseen + all played covers the universe exactly once, in 1- and 2-deck configs;
- a hand-built 4p1d observation gives the expected bits in each named block;
- state, history and action shapes are the same for all six configs on real dealt hands;
- relative slots: in a 4p game slots 3–6 are always 0;
- history: the last real row is the latest move; padded rows are 0 and masked.

### Budget
No runs over a minute.

### Pre-registration
None: M3 is exploration.

### Outcome
2026-11-09 — PASS. `encode.py` pieces 1–6; STATE_DIM 1,984, MOVE_DIM 113, ACTION_DIM 129 in all
six configs; 29 encode tests, 522 total. Decision-log entries: action pattern one-hot (factored);
state scalars and move blocks.

## Stage 2 — net + gates (planned 2026-11-09)

### Goal
New `src/stacker/net.py` (torch): a Q-net that takes a batch of decisions and returns one Q value
per candidate action, `Q [B, K]`, with the same weights for every config. No training run.

### Interface (fixed here; internals fixed by the Mode 2 spec below)
`forward(state [B, 1984], history [B, H, 113], history_mask [B, H], actions [B, K, 129],
action_mask [B, K]) → Q [B, K]`. History is summarized once per decision, then shared across that
decision's K actions.

### Pieces
One function each, in build order. Claude writes each; Nate checkpoints it.
1. Torch install (no code).
2. `/ml-engineer` Mode 2 spec, written into this section (no code).
3. `collate_decisions(decisions)`: list of `encode_decision` outputs → padded tensors plus
   `action_mask [B, K]` (K padded to the longest in the batch).
4. `QNet.__init__`: the modules named in the spec.
5. `QNet.summarize_history`: history + mask → one vector per decision `[B, hidden]`.
6. `QNet.forward`: combine state, history summary and each action → `Q [B, K]`.
7. `q_loss(q_values, taken_index, returns)`: MSE between the taken action's Q and its return.
8. `tests/test_net.py`, one gate per piece.

### Check that fails if the code is wrong
`.venv/bin/pytest -q tests/test_net.py`, then the full suite (522 + new):
- shapes: asserted at every module boundary, in all six configs on real dealt hands;
- action masking: changing a padded action row leaves every real Q unchanged;
- history masking: changing a masked history row leaves Q unchanged;
- batch independence: a decision's Q is the same alone and inside a batch, within 1e-6 (not
  bit-identical: a different batch shape changes the float rounding order; seen 1e-8 at piece 6);
- initial loss: untrained loss on fixed returns is close to mean(return²) (Q starts near 0);
- overfit a tiny batch: loss falls to about 0 on 8 fixed decisions;
- determinism: the same seed gives identical losses for the first N steps;
- eval hygiene: two `eval()` + `no_grad()` passes are bit-identical;
- gradient flow: every parameter gets a nonzero gradient from one loss;
- decode one batch: collated rows equal the `encode_decision` rows they came from.

Not applicable yet: split-boundary (no data until stage 3); label-shuffle (needs training).

### Budget
No runs over a minute; the overfit gate runs in seconds on the laptop CPU.

### Pre-registration
None: M3 is exploration.

### Mode 2 spec
Written with Nate, one part at a time. Decision-log entry: "M3 control net: DouZero-shaped, LSTM
128 + 6×512 MLP, concatenated input" (2026-11-09).

#### Part 1 — symbols and inputs
One **decision** is one turn where a player must choose a play. The net sees a batch of them.

| Symbol | Meaning | Shape | Source |
|---|---|---|---|
| B | decisions in the batch | — | — |
| H | history window, in moves | 15 | `HISTORY_WINDOW` |
| K | candidate actions, padded to the longest list in the batch | — | `collate_decisions` |
| s | state: what the player sees now | [B, 1984] | `STATE_DIM` |
| h_t | history row t, one move; t = 1 is the oldest, t = H the latest | [B, H, 113] | `MOVE_DIM` |
| m_t | history mask: 1 for a real move, 0 for a padded row | [B, H] | `encode_history` |
| a_k | candidate action k | [B, K, 129] | `ACTION_DIM` |
| c_k | action mask: 1 for a real candidate, 0 for a padded one | [B, K] | `collate_decisions` |
| Q_k | predicted return if the player takes action k | [B, K] | net output |
| j | index of the action the player took | [B] | actor (stage 3) |
| G | return: the hand's final score for this player, γ = 1 | [B] | actor (stage 3) |

Padding is in two places and they are different. History is padded at the **front** (m_t), per
decision, by `encode_history`. Actions are padded at the **back** (c_k), per batch, by
`collate_decisions`, because decisions have different numbers of legal plays.

#### Part 2 — history summary (`QNet.summarize_history`)
1. h̃_t = m_t · h_t — every padded row is forced to zero, whatever it held.
2. z = LSTM(h̃_1, …, h̃_H), output at step H, zero initial state → z [B, 128].

- The LSTM reads the rows oldest to latest and keeps a memory; its output after the latest move
  is the summary z. Padding is at the front, so step H is always the latest real move.
- Padded rows are not skipped: the LSTM still steps over each zero row. So z depends on how many
  padded rows there are, never on their content. Step 1 is what guarantees the second half.
- A decision with no history (first move of a hand) has all rows zero; z is then one fixed vector.

#### Part 3 — join and score (`QNet.forward`)
3. x_k = [z ; s ; a_k] — concatenation → x [B, K, 2241] (128 + 1984 + 129). z and s are computed
   once per decision and repeated across its K actions.
4. Q_k = c_k · MLP(x_k) → Q [B, K]. MLP = five layers of (Linear → ReLU), 512 wide, then
   Linear 512 → 1 with no activation.

- The same MLP weights score every action, so K can be any size.
- A padded candidate gets Q = 0. That 0 is not a score: anything that picks the best action
  (argmax) must apply c_k itself. Stage 3's actor never pads, so it is unaffected.

#### Part 4 — loss (`q_loss`)
5. L = (1/B) · Σ_b (Q_{b, j_b} − G_b)² — mean squared error between the taken action's Q and the
   return the hand really gave.

- Only the taken action has a target; the other K − 1 Q values get no gradient from this decision.
- G is the Monte-Carlo return: the real final score, not a bootstrapped estimate. γ = 1.

#### Part 5 — term → module map and size
| Term | Module / code | In | Out |
|---|---|---|---|
| eq. 1 | `history * history_mask.unsqueeze(-1)` | [B, H, 113], [B, H] | [B, H, 113] |
| eq. 2 | `nn.LSTM(113, 128, batch_first=True)`, output `[:, -1, :]` | [B, H, 113] | [B, 128] |
| eq. 3 | expand z and s to [B, K, ·], `torch.cat(dim=-1)` | [B, 128], [B, 1984], [B, K, 129] | [B, K, 2241] |
| eq. 4 | `nn.Linear` ×6 with ReLU between, `squeeze(-1)`, `* action_mask` | [B, K, 2241] | [B, K] |
| eq. 5 | `q_values.gather(1, taken_index)`, squared error, mean | [B, K], [B], [B] | scalar |

Parameters: LSTM 124,416; first layer 1,147,904; layers 2–5 1,050,624; last layer 513; total
2,323,457 (plan: 1–3M). Initialization: PyTorch defaults. No dropout, no normalization layers, so
`train()` and `eval()` compute the same function.

### Outcome
2026-11-12 — PASS. `net.py`: `collate_decisions`, `QNet` (2,323,457 parameters), `q_loss`. 12 gates
in `tests/test_net.py`, 534 total. Initial loss 1.284 against mean(return²) 1.25; overfit of 8
decisions reaches 1.7e-08 in 200 Adam steps (lr 1e-3, the gate's tool only); Q alone vs in a batch
within 1e-6; masking gates bit-exact. Five in-memory mutations (no action mask, no history mask,
loss on the wrong column, loss on every column, LSTM detached) were each caught; the
batch-independence, initial-loss, determinism and overfit gates were not mutation-checked.
Decision-log entries: MSE on Monte-Carlo returns is the control (classification head is a stage 5
arm); terminal 2/1/0/0 reward is the control (reward form stays a stage 5 arm).

## Stage 3 — DMC loop (planned 2026-11-12)

### Goal
New `src/stacker/dmc.py`: ε-greedy self-play actors that record one sample per decision, labelled
with the hand's real final score, and a learner that fits `QNet` to those labels. One process
first, then actors in separate processes. Ends with a net throughput probe on laptop and teapot,
3 repeats, to settle Q1 (hyperthreads) and name the bottleneck. No training run.

### Decisions this stage builds on (settled 2026-11-12; decision-log entries offered)
- **Control loop settings = DouZero's code defaults** (`arguments.py`, `dmc.py`, `utils.py`,
  `models.py`, read 2026-11-12): RMSprop lr 1e-4, alpha 0.99, eps 1e-5, momentum 0; ε = 0.01;
  gradient clip at norm 40; 3,200 samples per update (32 buffers × 100 steps), each used once;
  actor net in shared memory, `load_state_dict` after every update. Optimizer and lr stay stage 5
  arms.
- **Forced turns are stored as samples.** The actor skips the net on them, and no one reads their
  Q, but DouZero stores every step and the control copies it. Whether they help is not sourced:
  "drop forced samples" is a stage 5 arm.

### Files
- New: `src/stacker/dmc.py`, `tests/test_dmc.py`, `scripts/train_dmc.py`.
- Edit: `scripts/throughput.py` (`THROUGHPUT_AGENTS` gains `"net"`; `--repeats`).
- Reused, unchanged: `encode_decision`, `encode_action` (`encode.py`); `collate_decisions`, `QNet`,
  `q_loss` (`net.py`); `play_out`, `new_hand`, `HandState`, `points` (`game.py`);
  `decisions_per_second`, the `counting_agent` wrapper pattern (`characterize.py`);
  `DEV_SEED_MIN`, `RESULTS_ROOT`, `git_state` (`scripts/evaluate_agents.py`);
  `real_decisions`, `seeded_net` (`tests/test_net.py`).

### Pieces
One function each, in build order. Claude writes each; Nate checkpoints it.

**Sitting A — one process**
1. Mode 2 spec (below; no code).
2. `choose_action(q_net, decision, epsilon, rng)` → index. One action → 0, no net call. Else with
   probability ε a uniform index; else argmax of Q under `no_grad` on a batch of one.
3. `self_play_hand(state, q_net, epsilon, rng)` → list of samples. Every seat plays the same net
   through `play_out` with a recording agent; after the hand each sample gets `points[seat]`.
   Takes a `HandState`, so a hand-built hand tests it.
4. `collate_samples(samples)` → net inputs with K = 1, plus returns `[B]`. Wraps
   `collate_decisions`.
5. `learner_step(q_net, optimizer, samples)` → loss. Forward, `q_loss`, backward, clip at 40, step.
6. `train_one_process(seed, num_updates, samples_per_update)` → losses. Plays hands until a batch
   is full, updates, repeats; leftover samples start the next batch.
7. `tests/test_dmc.py`, gates for pieces 2–6.

**Sitting B — processes and probe**
8. `actor_loop(actor_id, seed, actor_net, sample_queue, epsilon)`: process target. One torch
   thread; rng per hand from `f"train:{seed}:{actor_id}:{hand}"`; puts each finished hand's
   samples on a bounded queue (a full queue blocks the actor).
9. `train(seed, num_actors, run_dir, num_updates)`: starts the actors, fills 3,200-sample batches
   from the queue, `learner_step`, copies weights into the shared actor net, logs loss and
   samples/s, saves checkpoints under `runs/specialist_explore/<run-name>/`.
10. `scripts/train_dmc.py`: CLI over `train`; refuses a seed below `DEV_SEED_MIN`.
11. Throughput: module-level `net_agent` (untrained net, ε = 0.01) so `decisions_per_second`
    measures real actor cost; learner samples/s timed on one fixed 3,200 batch; `--repeats 3`.
12. Gates for pieces 8–10 in `tests/test_dmc.py`.
13. Run the probe on laptop (1, 4, 8 processes) and teapot (1, 8, 24, 38); `Finding:` entries.

### Check that fails if the code is wrong
`.venv/bin/pytest -q tests/test_dmc.py`, then the full suite (534 + new).

Sitting A:
- forced turn: a net that raises when called is never called, and the index is 0;
- ε = 0 picks the argmax of a hand-set Q; ε = 1 picks every index about equally over many draws;
- scripted hand: on a hand-built `HandState` with a known finish order, every sample's return is
  its own seat's 2 / 1 / 0 / 0, and the sample count equals the decision count, forced included;
- decode one batch: each stored action row equals `encode_action` of the action in the trace;
- shapes: `collate_samples` gives K = 1, returns `[B]` (not `[B, 1]`);
- loss falls on a fixed toy batch over repeated `learner_step` calls with the real optimizer;
- one step moves every parameter; a gradient above norm 40 is clipped to 40;
- determinism: two `train_one_process` runs with one seed give identical losses.

Sitting B:
- two actors, small batch, a few updates: loss finite, samples arrive from both actors, actor net
  equals learner net after the copy;
- split boundary: seed below 10 refused; training rng strings differ from every eval stream;
  `dmc.py` never opens `data/sealed-deals/`.

Deferred: label-shuffle, to stage 4 (needs a real run). Multi-process runs are not bit-repeatable
(queue arrival order); the determinism gate covers the one-process path.

### Budget
Tests: seconds on the laptop (the determinism gate uses a small `samples_per_update`). Probe:
about 5 minutes per box (rows × 3 repeats at the script's per-row seconds), re-estimated from one
row before launch. No training, no eval.

### Pre-registration
None: M3 is exploration.

### Mode 2 spec — the loop
Continues the stage 2 symbols and equations 1–5.

#### Part 6 — symbols
| Symbol | Meaning | Shape / value |
|---|---|---|
| θ | learner weights | — |
| θ′ | actor weights: a copy of θ, at most one update old | — |
| A | legal actions of one decision, K = \|A\| | K ≥ 1 |
| ε | exploration rate | 0.01 |
| i | the seat deciding | — |
| P_i | seat i's points when the hand ends | 2, 1 or 0 |
| N | samples per update | 3,200 |
| g | gradient of L with respect to θ | — |

#### Part 7 — acting (`choose_action`)
6. K = 1: play the only action. The net is not called.
7. K > 1: with probability ε, a uniform over A; otherwise a = argmax_k Q_θ′(s, h, a_k).

- Batch of one, so no padded actions and no mask needed in the argmax.
- Ties go to the lowest index (`torch.argmax`).
- All seats share θ′: seats are encoded relative to the player, so one net plays every seat.

#### Part 8 — targets (`self_play_hand`)
8. G = P_i for every decision seat i made in the hand. γ = 1, no reward before the end.
9. Sample = (s, h, m, a_taken, G). Forced decisions are stored too.

- Deviation, stated: only the taken action's row is kept, not all K. Equation 5 gives the other
  K − 1 rows no gradient, so the loss is unchanged. Collated with K = 1 and j = 0.

#### Part 9 — learning (`learner_step`, `train`)
10. L = equation 5 over N samples.
11. g = ∇_θ L; if ‖g‖ > 40, scale g to norm 40; RMSprop step (lr 1e-4, alpha 0.99, eps 1e-5,
    momentum 0).
12. θ′ ← θ after every update. Each sample is used once.

#### Part 10 — term → module map
| Term | Code | In | Out |
|---|---|---|---|
| eq. 6–7 | `choose_action` | one encoded decision, K actions | index in [0, K) |
| eq. 8–9 | `self_play_hand` | `HandState` | list of (state [1984], history [15, 113], mask [15], action [1, 129], G) |
| eq. 9 collate | `collate_samples` → `collate_decisions` | B samples | [B, 1984], [B, 15, 113], [B, 15], [B, 1, 129], [B, 1]; j [B] zeros; G [B] |
| eq. 10 | `QNet.forward`, `q_loss` | above | Q [B, 1] → scalar |
| eq. 11 | `clip_grad_norm_(…, 40)`, `torch.optim.RMSprop` | scalar | θ updated |
| eq. 12 | `actor_net.load_state_dict(q_net.state_dict())` | θ | θ′ |

### Outcome
2026-11-12 — gates PASS, probe recorded; Nate ticks the closing step. `dmc.py`: `choose_action`,
`self_play_hand`, `collate_samples`, `learner_step`, `train_one_process`, `hand_stream_name`,
`actor_loop`, `train`; `scripts/train_dmc.py`; `scripts/throughput.py` gained `--agent net`,
`--repeats` and the learner timing. 16 gates in `tests/test_dmc.py`, 551 total. No training run.

Probe (4p1d, seed 14, 10 s rows, 3 repeats, decisions per second, median):
| Box | Processes | Net actors | Learner alone (samples/s) |
|---|---|---|---|
| laptop | 1 / 4 / 8 | 2,289 / 4,268 / 4,405 | 15,940 (4 threads) |
| teapot | 1 / 8 / 24 / 38 | 1,424 / 10,125 / 23,263 / 26,512 | 19,514 (24 threads) |

- Q1: hyperthreads add about 14% on teapot (38 against 24 processes).
- Bottleneck on teapot: actors and the CPU learner are roughly balanced when measured apart. The
  combined rate (shared cores, weights rewritten each update) is not measured: stage 4's budget
  probe measures it.
- The first probe gave each worker a private copy of the weights and read half the teapot rate
  at 24 processes. Fixed: one shared copy, checked by the script. Private-copy files kept.
- Not done: a mutation check of the stage 3 gates; a clean rerun of the probe after the
  shared-weights change is committed (the two JSONs flag uncommitted changes).
- Carried to stage 4 planning: learner placement (CPU beside the actors, or teapot's GPU); actor
  count; whether the net's share of actor cost (about 25× the engine's) reopens the control
  net's D3 (separate state trunk).

Decision-log entries (2026-11-12): loop plumbing; Finding: throughput, laptop; Finding:
throughput, teapot; Finding: private weight copies; Correction: teapot's 39 CPUs.


## Stage 4 — learning signal (planned 2026-11-13)

### Goal
Stage 3 (DMC loop) is closed: gates pass, 551 tests, throughput probed, no training run yet.
Stage 4 answers the milestone's first question: does the control net learn at all on 4p1d
(beats random, then greedy, on dev deals), or is it a Tier-1 stop. Exploration only: dev seeds ≥ 10,
sealed deals untouched, no claims.

### Decisions settled with Nate (2026-11-12/13; decision-log entries offered at execution)
1. **Learner on teapot's GPU now**, actors on CPU. Same setup as stage 5 and M4, gates rerun once.
   Ref: Zha 2021 §5.1 "We use 45 actors, which are allocated across three GPUs. We run a learner
   in the remaining GPU"; code `--training_device default='0'`, `--num_threads 4`.
2. **Run length: 10M-sample smoke run, then one 60M-sample run.** Ref: searched, nothing found on
   time-to-beat-random (Zha 2021 §5.4 only: "outperforms SL in one day and two days"); 60M is v1's
   prior. **Flat = CI vs random includes 0 at every checkpoint of the 60M run → Tier-1 stop.**
   Beats random but not greedy at 60M is a `Finding:`, not a stop; next move is Nate's call.
3. **Label-shuffle control:** 10M run identical to the smoke run except returns are permuted
   inside each batch. Pass = shuffled loss stays near the logged `return_variance` (spec part 13; corrected
   2026-11-13 from an assumed 0.6875) while the real run goes below its own, AND shuffled net ≈ untrained net vs random while the real smoke run is clearly above both.
4. **Loose ends folded in:** mutation check of the stage 3 gates; fix the "39 of 48" comments
   (`scripts/throughput.py`, `scripts/train_dmc.py:80`). Not now: clean throughput rerun, os README.
5. **Defaults I set (say so if wrong):** eval is offline on saved checkpoints (DouZero saves every
   30 min and evaluates offline); 1,000 fixed dev deals per point (σ 0.376 → detects ~0.033), 1v3,
   all rotations, bootstrap CI, fields random and greedy; train seed 20, eval-deal seed 22; actor
   count picked by the probe (24 / 32 / 38); D3 (state trunk) stays deferred to stage 5 planning.

### Mode 2 spec — device, shuffle control, eval policy (agreed 2026-11-13)
Continues the stage 3 symbols and equations 1–12. The loss (equation 5) is unchanged.

#### Part 11 — symbols
| Symbol | Meaning | Shape / value |
|---|---|---|
| d | device the learner's weights θ live on | GPU on teapot, CPU on the laptop |
| π | a permutation of one batch's N sample indices | uniform, drawn per batch |
| G̃ | shuffled returns, G̃_n = G_π(n) | [N] |
| Var(G) | variance of the returns in one batch, mean (G − mean G)² | scalar, logged per update |

#### Part 12 — device (`learner_step`, `train`)
13. θ lives on d. Each batch is built on the CPU and moved to d; L and g are computed there.
    θ′ lives on the CPU in shared memory; θ′ ← θ after every update, copied d → CPU in place.

- float32 on both sides, so the copy is exact: θ′ = θ bit for bit.
- Checkpoints are saved from θ′, so they load on a box with no GPU.
- d is read from the net (`next(q_net.parameters()).device`); `learner_step` gets no new argument.
- The loss and the gradient norm are returned as Python floats, as before.

#### Part 13 — shuffle control (`shuffle_returns`, in `train` only; off by default)
14. G̃ = G[π]. State, history, mask and taken action stay with their sample.

- Applied to the N samples after the batch is cut and before the update.
- π comes from its own stream, `random.Random(f"shuffle:{seed}")`: not the name of any hand
  stream (`train:…`) or evaluation stream.
- Off: the batch is handed to `learner_step` untouched.
- The "learned nothing" line. With G̃ nothing in a sample predicts its return, so the best
  output is one number for every sample, the batch mean, and its loss is Var(G). Var(G) is not
  0.6875: that value needs a quarter 2s, a quarter 1s and half 0s, and a seat that goes out
  early makes fewer decisions, so batches lean toward 0. Measured instead: `train` logs
  `return_variance` per update (π does not change it: same multiset of returns).

#### Part 14 — eval policy (checkpoint agent)
15. K = 1: the only action, the net is not called. K > 1: a = argmax_k Q_θ(s, h, a_k). ε = 0.

- Ties go to the lowest index, as in equation 7.
- `net.eval()` and `torch.no_grad()`. The net has no dropout or batch norm, so `eval()` changes
  nothing today; it is there so an arm that adds one cannot leak training behaviour into eval.

#### Part 15 — term → module map
| Term | Code | In | Out |
|---|---|---|---|
| eq. 13 | `learner_step`; `train(…, device)` moves `q_net` to d before the optimizer is built | CPU batch: [B, 1984], [B, 15, 113], [B, 15], [B, 1, 129], [B, 1]; j [B]; G [B] | the same on d → Q [B, 1] → loss, float |
| eq. 13 copy | `actor_net.load_state_dict(q_net.state_dict())` (exists); checkpoints from `actor_net.state_dict()` | θ on d | θ′ on CPU |
| eq. 14 | new `shuffle_returns(samples, rng)` in `dmc.py`, called in `train` before `learner_step` | list of B samples | list of B samples, G permuted |
| Var(G) | `return_variance` in the log line, in `train` | G [B] | float |
| eq. 15 | checkpoint agent → `choose_action(net, decision, 0.0, rng)` (exists); `scripts/throughput.py` `net_agent` is the pattern | observation, legal actions | one legal action |

### Pieces (one function each; Claude writes, Nate checkpoints)
**Sitting A — laptop, code and gates**
1. Housekeeping: update the DouZero shelf note with today's quotes; fix the two stale comments.
2. Mutation check of stage 3 gates, in memory (wrong seat's return, no weight copy, no clip, wrong
   action row, samples reused). Each must fail a gate; a miss gets a new gate. Recorded in Outcome.
3. Spec parts 11–15 above into the stage plan; `/ml-engineer` updates `model/main` + `active`.
4. `learner_step`: batch to the net's device (no new argument).
5. `train`: `device` argument; `checkpoint_000000.pt` (untrained) before the loop; checkpoints from
   the CPU copy; `samples_total` and `return_variance` in each log line.
6. `shuffle_returns(samples, rng)` + `train(..., shuffle_returns=False)`.
7. `scripts/train_dmc.py`: `--device`, `--learner-threads` (DouZero: 4), `--shuffle-returns`; all
   written to `config.json`.
8. `scripts/evaluate_checkpoints.py`: for chosen checkpoints of a run × fields, `select_deals` →
   `paired_differences` → `bootstrap_ci` (all from `evaluate_agents.py` / `evaluate.py`), one task
   per (checkpoint, field) in a process pool, one torch thread each. Writes
   `results/specialist_explore/<run-name>_eval_dev_n<N>_seed<S>.csv` (+ `.json` with git state):
   checkpoint, samples, field, mean, ci_low, ci_high, sd, seconds.
9. Gates in `tests/test_dmc.py` (below), full suite, then push to teapot and run the suite there
   (the CUDA gate only runs on teapot).

**Sitting B — teapot, probes and runs**
10. Check `torch.cuda.is_available()` and `nvidia-smi` (GPU free?). No CUDA → stop and ask.
11. Budget probe: 3 × 2-minute `train_dmc.py` runs (24 / 32 / 38 actors, GPU learner, 4 learner
    threads) → samples/s, `wait_seconds` vs `learner_seconds`. Eval probe: untrained checkpoint,
    100 deals vs random and vs greedy → seconds per deal. `Finding:` entry.
12. Budget written out (training + eval; eval = 1,000 deals × 2 fields × 4 rotations × points),
    re-estimated, Nate says yes.
13. Smoke run (10M, seed 20, 5 checkpoints) and shuffle run (same, `--shuffle-returns`). Eval:
    untrained, smoke checkpoints, shuffled final, vs random. Label-shuffle verdict; brief.
14. 60M run (seed 20, checkpoint every 1,250 updates = 4M samples, 15 points). Eval every
    checkpoint vs random and greedy on the same 1,000 deals; curve plot to
    `results/specialist_explore/`; σ per point checked against the N.
15. `Finding:` entries, stage Outcome with real hours, notebook entry, os README offer.

### Check that fails if the code is wrong
`.venv/bin/pytest -q tests/test_dmc.py`, then the full suite (551 + new), laptop and teapot:
- device: on CPU the existing learner gates pass unchanged; on CUDA (skipped without it) one
  `learner_step` gives the CPU loss within 1e-5 and the shared actor net equals the learner after
  the copy, on CPU, still in shared memory;
- checkpoint 0 equals a `QNet()` built after `torch.manual_seed(seed)`; a saved checkpoint loads
  on CPU;
- shuffle: same multiset of returns, states and actions untouched, pairing changed, same rng →
  same permutation; flag off → batch untouched;
- eval hygiene: the same checkpoint evaluated twice gives identical per-deal differences; the
  agent never draws ε moves; forced turn → no net call;
- split boundary: the eval script refuses seed < 10 and has no confirm path; never opens
  `data/sealed-deals/`;
- teapot suite green at the run's commit: before every probe and run on teapot (pieces 11, 13,
  14) the full suite passes there at the exact commit `config.json` will record (added 2026-11-13);
- stage check proper: smoke run loss < its logged `return_variance` and beats the untrained net; shuffled run does
  neither; 60M curve on disk with CI lower bound > 0 vs random then greedy, or the Tier-1 stop.

### Budget (from the 2026-11-17 probe on teapot at `7a4a9d5`; Nate's yes 2026-11-17)
Probe: 750 updates (2.4M samples), seed 20, GPU learner, 4 learner threads. 24 / 32 / 38 actors
gave 24,846 / 24,026 / 23,610 samples/s; the learner waited about 73 s and computed about 30 s
in each. Actors set the rate and 24 give all of it: runs use 24 actors. Eval probe (checkpoints
0 and 750, 100 deals, seed 22): 4.6–6.5 s per (checkpoint, field), about 0.065 s per deal.
Logs: `runs/specialist_explore/probe_a{24,32,38}_u750_seed20/`; eval:
`results/specialist_explore/probe_a24_u750_seed20_eval_dev_n100_seed22_ckpt0-750.*`.

| Run | Samples | Training | Eval |
|---|---|---|---|
| Smoke, seed 20 | 10M (3,125 updates) | 7 min | about 1.5 min with the shuffle run |
| Shuffle control, seed 20 | 10M | 7 min | (same) |
| Long run, seed 20 | 60M (18,750 updates) | 40 min | about 1.5 min |

Total about 1 h; up to 1.5 h allowed, teapot is shared. Overruns logged with real hours.
Changed from the plan: smoke and shuffle runs save a checkpoint every 125 updates (0.4M
samples), not every 625: the probe net beat random and greedy by 2.4M samples, so 2M steps
would show only the flat part. The long run keeps every 1,250 updates.

### Pre-registration
None: M3 is exploration.

### Records
- Tracker `stages/m3`: keep `m3-stage-4-learning-signal` as the closing check; add one step per
  piece above (`m3-stage-4-<slug>` ids), staged in `.tracker/`. Never write `tracker/ticks`.
- Offer decision-log entries: learner on GPU; run plan and flat rule; label-shuffle form; eval
  schedule; D3 deferred.

### Outcome
Closed 2026-11-17. The control net learns on 4p1d: no Tier-1 stop.

- Checks: 19 gates and the full suite green on laptop and teapot at `7a4a9d5`; mutation check
  11 of 11 caught on both (`results/specialist_explore/mutation_check_dmc.json`, `…_cuda.json`).
- Label-shuffle control: pass. Real 10M run +1.003 [+0.987, +1.020] against random, loss 0.330;
  shuffled run −0.494, loss 0.641 = its return variance; untrained net −0.141.
- 60M run: +1.077 [+1.062, +1.091] against random, +0.809 [+0.789, +0.829] against greedy.
  Random saturates by 4M; greedy is still rising at 60M. Curve:
  `results/specialist_explore/4p1d_dmc_teapot_a24_u18750_seed20_eval_dev_n1000_seed22.png`.
- Three `Finding:` entries in the decision log (2026-11-17): budget probe, label-shuffle
  control, 60M run.
- Real time against the budget: smoke 7.4 min training (budget 7), shuffle 8.5 min (7), long run
  46 min (40); long-run eval 3.5 min (1.5: 32 evaluations, about 2× the probe's estimate).
  About 1.2 h of teapot time, inside the 1.5 h allowed.
- Open: one seed, so run-to-run noise is not measured (the arms stage starts with a repeat of
  the control); multi-actor runs are not repeatable bit for bit; the shuffled net's lean to
  passing is untested; the long run's result files and `scripts/plot_checkpoint_curve.py` are
  not committed.

- 2026-11-13, piece 2, mutation check (`scripts/mutation_check.py` →
  `results/specialist_explore/mutation_check_dmc.json`): 11 bugs planted in `dmc.py`, one at a
  time, in a copy. First run: 8 caught, 3 missed (every actor on one random stream; old
  gradients not cleared; one-process loop reuses its samples). Three gates added to
  `tests/test_dmc.py`: `test_actor_plays_the_hands_its_stream_names`,
  `test_old_gradients_are_cleared_before_an_update`,
  `test_one_process_loop_trains_on_each_sample_once`. Rerun: 11 of 11 caught. 19 gates, 554
  tests. The JSON flags uncommitted changes: rerun after the commit.

## Stage — actor throughput (added 2026-11-17; runs after stage 4, before stage 5; not yet planned in pieces)

### Goal
Actors supply samples faster; the net learns the same thing. Decision log: "An actor-throughput
stage is added to `specialist_explore`" (2026-11-17).

### Pieces (outline; each is planned with Nate before it is written)
1. Ceiling probe on teapot (extends `scripts/throughput.py`): where one actor's time goes; net
   decisions per second on one core at batch 1 / 8 / 32 / 128 and on the GPU at 32 / 256 / 1024;
   an actor with the net call removed; time actors spend blocked on the sample queue.
   Stop rule: projected gain under 1.5× → Finding, no build.
   Done 2026-11-22: ×3.56 projected (learner-capped; actor ×5.14 on the GPU at B 256), CPU
   batching ≤ ×1.23. The projection charges each decision its share of a batched call, so it
   holds only if an actor keeps working while it waits; it leaves out the send-and-reply trip
   and the GPU shared with the learner.
1b. Round-trip probe on teapot (added 2026-11-23, Nate): 24 actor processes replaying the stored
   decision pool, a 129 µs spin in place of engine + encoding, real queues to one GPU server
   process. Hands per actor 1 / 4 / 16; learner off / dummy learner (real update size) on the
   same GPU. Reports decisions/s and round-trip µs per setting. Stop rule: best learner-on
   setting under 1.5× today's rate → Finding, no build. Gate: no cross-talk (each actor gets
   the answers to its own decisions, matching `batched_choices`).
2. Design choice from the probes, with the library step, Nate's call: server placement (thread
   in the learner or its own process), hands per actor, batch wait timeout.
3. Mode 2 spec addendum (`/ml-engineer`): same Q, same ε rule per decision; batching and its
   padding mask are the only new terms. Model map updated.
4. Build, one function per piece.
5. Gates and mutation check.
6. Baseline run and comparison.

### Check that fails if the code is wrong
- Same hands: frozen weights and the same hand streams give the same actions and samples as
  today's actor (Q within 1e-5; a rule for near-ties is owed after the probe).
- No cross-talk: a planted bug that gives one hand another hand's answer fails a gate.
- Same curve: a 10M run, seed 20, lands inside stage 4's smoke-run CIs at matching checkpoints.
- Faster: samples per second at least the round-trip probe's rate for the chosen setting, less a
  stated margin.

### Budget
Ceiling probe about 15 min (done). Round-trip probe about 15 min. Build: estimated at piece 2.

## Stage 5 — exploration arms (planned 2026-11-22)

### Goal
Stage 4 is closed: the control net learns on 4p1d and is still rising against greedy at 60M
samples. This stage finds which changes to the control make the specialist stronger, one stated
hypothesis per arm, a few targeted values each, no broad sweep. Its output is a short list of
winners that Nate picks from graphs, and one combined run. Exploration only: dev seeds ≥ 10,
training seeds ≥ 20, dev deals seed 22, seeds 0–2 and `data/sealed-deals/` never touched, no
claims. This section replaces item 5 of the stage list above. Grilled with Nate 2026-11-18 to
2026-11-22; every decision below has a decision-log entry dated 2026-11-22 ("Arms: …").

### Decisions settled with Nate (2026-11-18 to 2026-11-22; decision-log entries written 2026-11-22)
**Arms, in run order**

| # | Set | New runs | Hypothesis | Kill result |
|---|---|---|---|---|
| 1 | Control, 300M samples, seed 20 | 1 | Shows where the curve bends; sets the arm length | none: measurement |
| 2 | Control repeats, seeds 21 and 23, at arm length | 2 | Gives the control band (3 seeds) | none: measurement |
| 3 | Width {256, 512, 1024} × learning rate {1e-4, 3e-4} | 5 | 1024: 512 features are too few. 256: 512 is more than needed. 3e-4: the net is short of movement per update | the cell ends inside the control band |
| 3b | Learning rate 1e-3, width 512 | 1, only if 3e-4 beats 1e-4 at 512 | Finds where larger steps stop helping | none: it bounds the rate |
| 4 | Re-base | 1 seed, only if the grid has a winner | Later arms are tested on the net we would keep | no grid winner: the control stays the base |
| 5 | Depth 3 hidden layers (base 5) | 1 | Scoring a play is a chain of about 4 steps, so 3 layers fall behind (unsourced, judgment call) | 3 matches 5: reopens the late-fusion trunk. Deeper (8 plain, then residual) only if 3 loses |
| 6 | History window 0 and 96 (base 15) | 2 | 0: recent move order matters at all. 96: earlier rounds matter | 0 ties: the history is not used. 96 ties: no gain from older moves |
| 6b | LSTM summary 256 at window 96 | 1, only if 96 wins | 128 numbers are too few for a long history | none |
| 6c | GTrXL history encoder at window 96 | 1, only if 96 beats 15 and 256 beats 128 at 96 | Attention reads a long history better than the LSTM | else moves to the generalist milestone |
| 7 | Actor random rate 0 (base 0.01) | 1 | The deal gives enough variety; random moves only add noise (unsourced, judgment call) | 0 ends below the control band |
| 8 | One heuristic chair, a random seat, every hand | 1 | Meeting a different style improves play against it without losing to self-play nets | judged on greedy and net against net; the heuristic field is contaminated for this arm |
| 9 | Classifier head (1st / 2nd / neither), cross-entropy | 1 | A classification loss fits a noisy 2/1/0 outcome better than squared error | tie: squared error stays |
| 10 | Adam at 1e-4 and 3e-4, original 512 net | 2 | Adam beats RMSprop at a matched rate | inside the control band at both rates |
| 11 | All winners combined | 1 | The gains hold together | loses to the best single winner: leave-one-out runs, one per winner |

Conditional sets, built and run only on their trigger:
- **Random rate 0.05, and near-best exploration** (the actor sometimes plays its 2nd or 3rd
  ranked move, plus a little random), continued from the plateaued checkpoint against the
  control continued the same length. Trigger: the control curve plateaus against the heuristic.
  No numeric plateau rule is set: Nate reads it from the 300M curve.
- **Sample reuse:** a pool of about 1M recent samples, each seen about twice. Trigger: 3e-4
  beats 1e-4 in the grid. Before its design, the body of Fedus 2020 is read and its shelf note
  updated (the note is abstract-only today).

**Fixed, and why**
- Batch 3,200: DouZero's default (32 × 100), never tuned there; steps are calm in the 60M run
  (gradient norm p50 0.53, p99 1.21, max 4.25). Revisit only if steps turn extremely noisy.
- Gradient clip 40: never fired in 18,750 updates.
- Constant learning rate, no weight decay (no AdamW): nothing to anneal while the curve rises;
  each sample is used once.
- Reward 2/1/0/0: the reward-form arm is dropped from this stage and moves to the generalist
  milestone. This departs from plan §6; Nate amends the plan.
- Forced turns stay stored: no arm.
- LSTM summary 128, ReLU, no normalization layers, default initialization, 24 actors, 4p1d.
- Not in this stage: window 190, hand-saved pass-memory features, the late-fusion state trunk,
  a Gaussian mean-and-variance loss, tanh, layer normalization. Exact layer-1 caching of the
  state goes to the actor-throughput stage as a candidate (same net, same scores).

**Measurement**
- **Run length:** set by Nate from the 300M control curve, at the point the curve has bent;
  capped at 180M samples; 120M if it never bends.
- **Repeats:** 3 control seeds (20 from the 300M run, read at arm length; 21; 23). Arms run
  seed 20. A candidate gets a second seed (21) before it is called a winner.
- **Metric:** mean over the last 3 checkpoints of the paired difference against the
  **heuristic**, 1,000 dev deals (seed 22), 1v3, all rotations, ε = 0. Greedy is scored and
  plotted beside it. The heuristic-chair arm is judged on greedy and net against net.
- **Rule:** an arm is a *candidate* when (a) the 95% bootstrap interval over deals of [arm −
  mean of the 3 control seeds], last 3 checkpoints, has its lower bound above 0, and (b) its
  end score is above every one of the 3 control seeds. A candidate whose second seed also
  passes is a *winner*. Below the worst control seed (same interval test, mirrored) = *loses*.
  Anything else = *tie*; the control setting stays. Nate chooses from the graphs; the rule
  labels, it does not decide.
- **Net against net:** the arm's net in one seat, the control's net (seed 20, arm-length
  checkpoint) in the other three, same deals. For the heuristic-chair arm and for winners.
- **Mixed table (added 2026-11-22, Nate):** for every candidate at step 27 only. The three
  opponent seats hold the heuristic, greedy and the control's net, their order rotated over the
  deal so no style keeps a seat. Scored as arm minus control in the same seat, same deals, same
  opponents (the one-field share does not hold at a mixed table). Reported beside the
  `arm_verdict` label; it does not feed the label. Built just before step 27 (on piece 6's
  field net) and budgeted in the piece 14 rewrite, where conditional runs are cut first. Every
  current field is one style in all three seats; real tables mix styles. Open for the
  `specialist` pre-registration: a mixed-table check of the final net, with its own σ pilot
  (decision log 2026-11-07, σ → N entry).
- **Base:** after the grid, if it has a winner, that width and rate become the base for sets
  5–9 and 11, with one more seed so the new base has 3. Adam (set 10) stays on the original
  512 net so it matches the grid's RMSprop runs. Depth and history arms run at the base rate
  only, with no retuning.
- **Timing:** the arms start after the actor-throughput ceiling probe and do not wait for a
  build. Ceiling under 1.5×, or the round-trip probe's best learner-on setting under 1.5×: no
  build. Else sets 1–3 run during the build, and that
  stage's same-curve check decides whether old-actor and new-actor runs may share a plot.
- **Stops:** 60 teapot hours at today's speed, conditionals cut first. One run is stopped
  early only if its loss blows up; that is recorded as a loss for the setting.

**Plotted** (`results/specialist_explore/`, from one rerunnable script)
1. Score against the heuristic by samples: control band (3 seeds), arm curves, deal-interval
   bars; one panel per arm family.
2. The same against greedy.
3. The same against wall-clock hours.
4. Training loss and gradient norm by update.
5. End score of every arm against the control band, one chart.
6. The 300M seed-20 curve over stage 4's 60M seed-20 curve (same-seed repeatability).

**Defaults I set (say so if wrong):** checkpoints every 1,250 updates (4M samples), as in stage
4, so "last 3 checkpoints" spans 12M samples; control seeds 20 / 21 / 23 (22 is the dev-deal
seed); arms on seed 20, second seed 21; random is no longer scored (saturated by 4M).

**Still open, settled when the piece is planned:** the numeric form of "plateau"; the residual form if depth 8 is reached.
Settled since (decision log, 2026-11-25): chair decisions are not stored; classifier labels are HL-Gauss, σ = 0.75.

### Pieces (one function or one run each; Claude writes, Nate checkpoints)
**Sitting A — laptop, code and gates (model or pipeline changes pass the `/ml-engineer` gates)**
1. `QNet(width, hidden_layers, history_hidden)`: the three sizes become arguments; defaults are
   the control. Mode 2 spec addendum and model map updated.
2. `train(...)`: `learning_rate`, `epsilon`, `optimizer` ("rmsprop" | "adam"), `history_window`
   and the net sizes as arguments, defaults the control; all in `config.json`.
3. `scripts/train_dmc.py`: `--width`, `--layers`, `--history-hidden`, `--history-window`,
   `--lr`, `--epsilon`, `--optimizer`, `--arm` (a tag in the run name).
4. History window end to end: actor and learner encode with the run's window; window 0 gives
   the net no history rows.
5. `load_checkpoint_net(path, config)`: builds the net the run's `config.json` names.
6. `scripts/evaluate_checkpoints.py`: a second checkpoint as the field agent (`--field-run`,
   `--field-checkpoint`), for net against net.
7. `arm_verdict(arm_deals, control_deals)`: the rule above, from the `_deals.csv` files →
   candidate / loses / tie, with the interval.
8. `scripts/plot_arms.py`: the six plots, from result CSVs and run logs only.
9. Gates below, full suite, laptop then teapot.

Built later, each just before its run and planned with Nate first:
10. Heuristic chair in the actor (set 8).
11. Classifier head and its loss (set 9); Mode 2 spec addendum.
12. Only on their triggers: GTrXL encoder; replay pool; near-best exploration; residual MLP.

**Sitting B — teapot, probes and runs**
Every run that lands from step 15 on is added by hand to `results/specialist_explore/arms.json`
(control seeds, repeat pair, family and label, second-seed run, and `arm_length_updates` once
Nate sets it) before `scripts/plot_arms.py` is rerun; added 2026-11-22, Nate.
13. Actor-throughput ceiling probe (that stage's piece 1). Under 1.5× → `Finding:`, no build.
13b. Round-trip probe (actor-throughput stage piece 1b; added 2026-11-23, Nate). Runs before 14
    so the two never share teapot. Does not gate 14–17.
14. Budget probes: a 2-minute training probe per distinct net shape (control, 256, 1024,
    depth 3, window 0, window 96) and an eval probe against the heuristic. Budget below
    rewritten, re-estimated, Nate says yes.
15. Same-curve run: 10M, seed 20, default arguments. Must land inside stage 4's smoke-run
    intervals at matching checkpoints.
16. Score stage 4's 60M checkpoints against the heuristic (no training).
17. Set 1: the 300M control. Eval every checkpoint against heuristic and greedy. Plot 6.
    Nate sets the arm length.
18. Set 2: control seeds 21 and 23. Control band drawn.
19. Set 3: the five grid runs. Verdicts, plots 1–5, brief. Set 3b if triggered. Second seeds
    for candidates. Nate picks.
20. Set 4: re-base seed, if the grid has a winner.
21. Set 5: depth 3. Follow-ups per the table.
22. Set 6: windows 0 and 96. Sets 6b, 6c if triggered.
23. Set 7: random rate 0.
24. Set 8: heuristic chair; net against net.
25. Set 9: classifier head.
26. Set 10: Adam at two rates.
27. Second seeds, net against net and the mixed table for every remaining candidate (mixed-table
    eval built first, before this step's runs). Nate picks the winners.
28. Set 11: the combined run; leave-one-out runs if it loses to the best single winner.
29. Conditional sets, if triggered and inside the cap.
30. `Finding:` entry per set, stage Outcome with real hours, notebook entry, os README offer.

### Check that fails if the code is wrong
`.venv/bin/pytest -q`, laptop and teapot, green at the exact commit each run's `config.json`
records:
- default arguments are the control: `QNet()` has 2,323,457 weights, and after
  `torch.manual_seed(20)` its weights equal stage 4's `checkpoint_000000.pt`;
- each net shape (256, 1024, depth 3, summary 256) passes the stage 2 gates: boundary shapes,
  overfit one batch, masking, gradient reaches every module;
- window: a decoded batch at window 96 holds the 96 most recent moves in order; at window 0
  the Q values do not change when the history is changed;
- config: an arm's `config.json` differs from its base's only in the keys the arm names
  (asserted by the launch script, not by eye);
- optimizer and rate: the optimizer built is the one named, at the rate named;
- net against net: a checkpoint played against itself gives exactly 0.0 on every deal; the
  script still refuses seed < 10 and never opens `data/sealed-deals/`;
- `arm_verdict`: known-answer cases (clear win, clear loss, win on the interval but below the
  best control seed → tie);
- classifier head, when built: loss of an untrained net ≈ ln 3; Q = 2·P(1st) + P(2nd) on a
  hand-computed case; overfit one batch;
- heuristic chair, when built: the chair's moves equal `heuristic_agent`'s on the same
  observations; the seat is uniform over the four seats; a planted bug that lets the net play
  that seat fails a gate;
- mutation check extended to each new code path before its first run;
- stage check proper: the same-curve run (piece 15) lands inside stage 4's smoke-run
  intervals. A miss means the refactor changed the control, and no arm runs until it is found.

### Mode 2 spec — arm sizes (agreed 2026-11-22)
Continues the stage 2–4 symbols and equations 1–15. No equation changes form; three fixed sizes
become symbols.

#### Part 16 — net sizes (`QNet.__init__`)
| Symbol | Meaning | Control | Arms | Argument |
|---|---|---|---|---|
| W | width of every hidden MLP layer | 512 | 256, 1024 | `width` |
| L | hidden MLP layers before the output layer | 5 | 3 | `hidden_layers` |
| D | size of the history summary z | 128 | 256 (conditional) | `history_hidden` |

- eq. 2: z [B, D] (was [B, 128]).
- eq. 3: x [B, K, D + 1984 + 129] (was [B, K, 2241]).
- eq. 4: MLP = L layers of (Linear → ReLU), W wide, then Linear W → 1.
- Weights = 4D(113 + D) + 8D + (D + 2114)·W + (L − 1)(W² + W) + W + 1. Control 2,323,457;
  W 256: 961,793; W 1024: 6,619,649; L 3: 1,798,145; D 256: 2,644,481.
- `QNet()` is the control. Layers are created in a fixed order (LSTM, then the MLP front to
  back), so under one seed the default net's starting weights equal stage 4's checkpoint 0.
- Module map: unchanged from part 5; `nn.LSTM(113, D)`, `nn.Linear` × (L + 1).

#### Part 17 — optimizer and rate (`build_optimizer`, agreed 2026-11-22)
Eq. 11 keeps its form: clip at norm 40, then one optimizer step at rate η.
| Name | Step rule | Fixed settings | η |
|---|---|---|---|
| `"rmsprop"` (control) | RMSprop | alpha 0.99, eps 1e-5, momentum 0 | 1e-4; arms 3e-4 (1e-3 conditional) |
| `"adam"` (set 10) | Adam | β1 0.9, β2 0.999, eps 1e-8, no weight decay | 1e-4, 3e-4 |

- Adam's β2 and eps are PyTorch's defaults: an unsourced judgment call (Nate, 2026-11-22).
- Any other name raises; no fallback to the control.
- `history_window` and `config.json` moved out of piece 2: the window lands with its wiring in
  piece 4, the config with the script in piece 3.

#### Part 18 — classifier head (`QNet.head_outputs`, `forward`, `placement_loss`; set 9, agreed 2026-11-25)
`QNet(head="classifier")`; `head="mse"` (default) is the control, unchanged.
| Symbol | Meaning | Shape |
|---|---|---|
| ℓ | last-layer output for action k: logits (ℓ_0, ℓ_1, ℓ_2) for neither / 2nd / 1st | [B, K, 3] |
| p | softmax(ℓ): placement probabilities | [B, K, 3] |
| c | class index; equals the placement's score, so a return r is class r | int in {0, 1, 2} |
| y | label for the taken action: HL-Gauss over the three classes | [B, 3] |

- eq. 4′: MLP as part 16, last layer Linear W → 3 (was W → 1). Weights: control + 2W + 2.
- eq. 4″: Q[b, k] = Σ_c c · p[b, k, c] = 2·p_1st + p_2nd, masked to 0 at padded slots.
- eq. 5′: L = −(1/B) Σ_b Σ_c y[b, c] · log p[b, a_b, c], a_b the taken action.
- HL-Gauss label (Farebrother 2024 eq. 3.3): bins of width 1 centred on 0, 1, 2, support
  [−0.5, 2.5]; y_c = (Φ((c + ½ − r)/σ) − Φ((c − ½ − r)/σ)) / (Φ((2.5 − r)/σ) − Φ((−0.5 − r)/σ)),
  σ = 0.75 (σ/bin width 0.75, the source's default). r = 0 → [0.663, 0.308, 0.030];
  r = 1 → [0.241, 0.519, 0.241]; r = 2 → [0.030, 0.308, 0.663].
- Consequence: a fully fit Q is 0.367 + 0.633·E[r], a rising straight line in the expected score,
  so the argmax (the action played) is the same as for E[r]; Q is not on the control's 0–2 scale.
- Untrained: logits near 0, p ≈ ⅓ each, Q ≈ 1, loss ≈ ln 3 for any label (−Σ y·log ⅓, Σ y = 1).
- Lowest loss is the labels' mean entropy H(y), not 0: the overfit gate's target.
- Module map: `head_outputs` = eqs. 2–4′; `forward` = eq. 4″; `placement_loss` = eq. 5′ and y.

### Budget, piece 14 probes (2026-11-25, teapot at `1ee216d`; Nate's yes given in advance for ≤ 8 h for 15–17)
Probes: 750 updates (2.4M samples), seed 20, 24 actors, GPU learner, 4 learner threads, one at a
time; median samples/s over updates 51–750 (wall s incl. start-up). Logs on teapot:
`runs/specialist_explore/probe14_*_a24_u750_seed20/`, `scratch/overnight/probes14.log`.

| Shape | Samples/s | Wall s | vs control |
|---|---|---|---|
| control | 24,484 | 111 | 1.00 |
| width 256 | 31,158 | 89 | 1.27 |
| width 1024 | 9,736 | 258 | 0.40 |
| depth 3 | 26,747 | 101 | 1.09 |
| window 0 | 31,226 | 90 | 1.28 |
| window 96 | 13,768 | 187 | 0.56 |

Eval probe (control probe, checkpoints 0 and 750, 100 deals, seed 22, 4 workers): heuristic
65–81 s per (checkpoint, field), greedy 6 s. The heuristic field costs about 12× greedy: about
0.7–0.8 s per deal, so about 13 min per (checkpoint, heuristic) at 1,000 deals on one core.

| Piece | Training | Eval | Total |
|---|---|---|---|
| 15, 10M, 26 checkpoints × random, greedy | about 7 min | about 5 min | about 15 min |
| 16, 60M's 16 checkpoints × 3 fields | none | about 30 min (16 heuristic tasks in one wave) | about 30 min |
| 17, 300M, 76 checkpoints × heuristic, greedy | about 3.9 h (stage 4's real 47 min per 60M) | about 1–1.5 h (76 heuristic tasks over 39 cores, 2 waves of about 15–25 min plus greedy) | about 5–5.5 h |

15–17 about 6 h, under the 8 h rule: 17 runs if 15 passes. The arms rows above do not yet
carry the heuristic eval: at 120M and a checkpoint every 1,250 updates it adds about 0.5 h per
run, about 14 h over 28 runs, so at today's speed the stage total passes 60 h and the plan's cut
order applies; on the fast actor (×2.7 probe) training drops by about half or more and the
total fits. Wider and longer-window arms train at 0.40× and 0.56× the control's rate.

### Fast actor smoke (2026-11-25, teapot at `45d71cb`)
16 × 64 at ×0.63, 32 × 64 at ×0.69, 32 × 32 at ×0.86 of the 24,484 control: under ×1.5, so the
arms run on today's actor (Nate, 2026-11-25). The rows below stay at today's speed.

### Budget, queue A and sets 4–9 (2026-11-25; Nate's yes 2026-11-25)
Unit: set 2's seed 21 at `45d71cb`, 120M samples, real: 1.61 h training (6.5 updates/s) +
0.33 h eval (heuristic and greedy, 39 workers) = 1.95 h. Shapes scaled by the piece 14 probes.
Sets 4–9 assume the control as base; each row is re-estimated before launch, and sets 8 and 9
get their 2-minute probes on teapot after the grid (the GPU is busy until then).

| Set | Runs | Speed vs control | Per run | Total |
|---|---|---|---|---|
| 3 grid (256, 256 at 3e-4, 3e-4, 1024, 1024 at 3e-4) | 5 | 1.27 / 1.27 / 1.0 / 0.40 / 0.40× | 1.6 / 1.6 / 1.95 / 4.4 / 4.4 h | 13.9 h |
| 10 Adam at 1e-4 and 3e-4 | 2 | about 1.0× | 1.95 h | 3.9 h |
| 4 re-base, only if the grid has a winner | 0–1 | 0.40–1.27× | 1.6–4.4 h | 0–4.4 h |
| 5 depth 3 | 1 | 1.09× | 1.8 h | 1.8 h |
| 6 windows 0 and 96 | 2 | 1.28 / 0.56× | 1.6 / 3.2 h | 4.8 h |
| 7 random rate 0 | 1 | about 1.0× | 1.95 h | 1.95 h |
| 8 heuristic chair | 1 | not probed (heuristic seat moves) | about 2.0 h + net-against-net eval | about 2.5 h |
| 9 classifier head | 1 | not probed; last layer 3 outputs, about 1.0× | 1.95 h | 1.95 h |

Spent through set 2 (teapot logs): piece 14 probes 0.26 h, piece 15 0.27 h, piece 16 0.27 h,
piece 17 5.37 h, smoke and gates about 0.5 h, set 2 3.9 h (seed 23 estimated): about 10.6 h.
Queue A about 17.8 h, sets 4–9 about 13–17.5 h: about 41–46 h of the 60 h cap. The remaining
14–19 h cover set 11, second seeds (about 2 h each) and conditional runs; a width-1024 base
costs about 2.2× per later run, and then the cut order applies (conditional runs first).

### Budget (placeholders at today's speed, 24 actors, about 25,000 samples/s; replaced by the piece 14 probes before launch)
Training 46 min per 60M samples (stage 4, real). Eval about 6.6 s per (checkpoint, field)
against random or greedy; the heuristic field is not timed yet.

| Group | Runs | At 120M | At 180M |
|---|---|---|---|
| Set 1, 300M control | 1 | 4.5 h | 4.5 h |
| Sets 2, 3, 5–11 (settled runs) | 15 | 27 h | 41 h |
| Second seeds and the re-base seed | up to 5 | 9 h | 14 h |
| Conditional runs (3b, 6b, 6c, deeper, reuse, 0.05, near-best) | up to 7 | 13 h | 19 h |
| **Total** | up to 28 | **about 54 h** | **about 78 h** |

Cap: 60 teapot hours. At 180M the conditional runs are cut first, then second seeds of the
weakest candidates, Nate's call. Wider nets and longer windows run slower than the control:
each gets its own probe, and its row is re-estimated before launch. A fast actor would cut
every row. Teapot is shared; overruns are logged with real hours.

### Pre-registration
None: `specialist_explore` is exploration. No result of this stage is a claim.

### Records
- Decision log: 27 entries dated 2026-11-22, titled "Arms: …". Seven amend earlier entries and
  name them: window 190 (2026-11-08), the Transformer arm (2026-11-08), Adam's rates (2026-11-12 loop control), the loss arm's
  two label variants (2026-11-12 loss), the reward arm and plan §6 (2026-11-12 reward), the
  forced-turn arm (2026-11-12 forced turns), stage order (2026-11-17 actor throughput).
- Owed at execution: one `Finding:` entry per run set; the Fedus 2020 body read before any
  reuse design; plan §6 amended by Nate for the reward arm.
- Tracker `stages/m3`: updated 2026-11-22 at Nate's request (27 steps `m3-stage-5-<slug>` added, one
  per piece or run set; `m3-stage-5-exploration-arms` kept as the closing check). Nate ticks;
  never write `tracker/ticks`.
- Results: `results/specialist_explore/<run-name>_eval_dev_n1000_seed22.*` per run; plots from
  `scripts/plot_arms.py`.

### Outcome
Done 2026-12-01. 30 runs (300M control plus 29 at 120M), about 72 teapot hours of training (cap
60 h; overrun from chair s21 on a shared box, the reuse and second-seed runs, and set 11 at
3.9 h × 3); eval hours not summed. Final config: width 1024, Adam lr 3e-4, depth 5, history 15,
ε 0.01, MSE head, no chair, no reuse, today's actor. No arm besides width and Adam earned a place.
Checks: full suite 656 passed, 3 skipped; `/ml-engineer` audit re-run on its failed checks
(tracker map, mutations) passes. Next stage: the 300M long run at that config (sets L and the
checkpoint rule), then pre-register (with a W512 arm) and confirm on seeds 0–2 and the sealed
deals.
