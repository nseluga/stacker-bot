# Stage plan — `specialist_analysis`

Milestone: M4.5 `specialist_analysis` · planned 2026-12-05 · several sittings, one stage each

Diagnostic stage between M4 and M5 (decision log 2026-12-05, two entries). It looks inside the nets:
what they like to play, how they use each card, how honest their Q is, and which concepts they lack.
Outputs aim a possible ExIt milestone and feed the M5 stage 3 choice. **No claims**: dev deals
(seed 22) only. Any sealed-deal use, or any number meant as evidence about the confirm nets, needs a
pre-registration with Nate first.

Nets: the six M4 confirm nets (`4p1d_dmc_teapot_a24_u93750_seed{0,1,2}_w{1024,512}`, final checkpoint
93750, on teapot in `stacker-bot-br/runs/specialist/`, copied down read-only) and the dev net
(`4p1d_dmc_teapot_a24_u93750_seed20_width1024-adam-lr3e-4`, checkpoint 93750).
Comparisons: the heuristic (main, paired on the same dev deals) and site play as an extra row
(`data/site-play/4p1d_site_2026-12-05.jsonl`, gitignored, anonymized; two rows: all players, and all
players without person 0, who made 39% of choices).
Work: worktree `~/stacker-bot-specialist-analysis`, branch `specialist_analysis` off `specialist`.
Laptop compute; teapot only with Nate's OK (the rung-4 BR queue runs until about 2026-12-06 14:30 PST).
Results: `results/specialist_analysis/` (tracked plots and tables); raw decision tables
`runs/specialist_analysis/` (gitignored, rebuilt by script).

## Question list (agreed 2026-12-05)
| # | Question | Feeds | Stage |
|---|---|---|---|
| N1 | Which pattern types it plays, by phase and lead/follow | style, ExIt targets | 2 |
| N2 | When each card leaves the hand; does it hoard control cards | ExIt (chaining) | 2 |
| N3 | Q calibration vs realized points, by phase and legal-move count | M5 depth-limited rollouts; dashboard strength score | 3 |
| N4 | Concept probes: does it rank the right move first | ExIt targets | 4 |
| N5 | Seed agreement across the 3 W1024 nets | config-wide weakness vs seed noise | 2 |
| N6 | W1024 vs W512 behavior | writeup context | 2 |
| A2 | Move-ranking reliability, where weak | M5 top-8 pruning | 3 |
| A3 | Where it goes wrong (phase, hand shape, legal-move count); chaining prevalence | M5 uneven split / weighted guesses; ExIt | 3–4 |
| A4 | Search departures: close calls or confident ones | M5 | 3 (needs M5 per-turn logs; may defer) |
| A5 | Does the dev net's search curve transfer to the confirm nets | M5 | deferred to M5 (runs M5 code) |

Already on disk: `_qrank.csv` (k=1–64, dev net, M5 results), the chaining probes
(`docs/probes/2026-12-02-chaining/`), dev BR curve (`results/specialist/runs/…seed33_br/`).
Data census of the site copy (2026-12-05, `scratch/site_play_census.mjs`): 683 hands, 10,189 human
decisions, 3,844 forced, 6,345 choices; 29 seat-hands (260 choices) look away all hand and are
dropped; 24 people, top 1/3/5 share 39/59/76%.

## Stage 1 — decision table

### Goal
One table, one row per decision, for each net and the heuristic playing the 1,000 dev deals in all
four seats, plus the site plays in the same row format.

### Pieces (one function each; Claude writes, Nate checkpoints)
1. `decision_row`: one decision → one flat row: deal, seat, turn index, cards left per seat, lead or
   follow, passed seats, legal-move count, chosen action and its pattern type, and (net seats) the
   full Q vector, chosen Q, best Q and the top-1 − top-2 gap.
2. `play_deal_recording_decisions`: plays one deal through `game.play_out` with each seat's agent
   wrapped to record a row per decision (net seats score every legal action once via the same
   encoding as `checkpoint_agent`); fills in the hand's final points per seat.
3. Copy the six confirm checkpoints and configs down from teapot (read-only `scp`, Nate's OK first).
4. `scripts/build_decision_table.py`: dev deals (seed 22, `evaluate_agents.select_deals`), N deals,
   one agent in all seats (a checkpoint or `heuristic`), writes the table under
   `runs/specialist_analysis/`. Timed on 20 deals first; full run after Nate's yes.
5. `site_play_rows`: the site export → the same rows (no Q), replayed with the Python engine; the web
   card integers mapped to `stacker.cards`; forced moves flagged; the 29 away seat-hands dropped;
   person id kept for the without-person-0 row.

Tracker: `stages/m4_5`, step ids `m45-s1-*` (written 2026-12-05).

### Check that fails if the code is wrong
- Final points in the table equal `game.play_out`'s points for the same deal and agents (every
  deal, every agent), and the net seats' chosen action equals `checkpoint_agent`'s.
- Every site move is legal in the Python engine and each hand's replayed points equal the
  recorded `points` (catches a wrong JS→Python card mapping).
- Full suite stays green.

### Budget
Laptop. Net in all 4 seats ≈ 45k decisions per net per 1,000 deals; 7 nets + heuristic. Estimate
from the 20-deal timing (piece 3) before the full build.

20-deal timing, laptop, 2026-12-05 (scripts/build_decision_table.py, dev seed 22, two runs each):
| agent | s / 20 deals | rows / 20 deals | → 1,000 deals |
|---|---|---|---|
| W1024 net (dev seed 20) | 6.1, 5.4 | 833 | ≈ 290 s, ≈ 22 MB |
| W512 net (confirm seed 0) | 1.2, 1.2 | 853 | ≈ 60 s, ≈ 22 MB |
| heuristic | 4.8, 5.0 | 794 | ≈ 245 s, ≈ 15 MB |
Full build, run one after another: 4 W1024 + 3 W512 + heuristic ≈ 1,160 + 180 + 245 s ≈ 26 min;
≈ 175 MB under runs/specialist_analysis/. Rows ≈ 42k per 1,000 deals, near the 45k guess. No training.
Actual full build (2026-12-05): ≈ 22 min one after another, 169 MB. Stage check replay: ≈ 14 min,
4 at a time.

## Stage 2 — style (planned 2026-12-07)
Choices only (≥ 2 legal moves). Noise: 95% bootstrap CI over deals (hands for the site), share = ratio of
sums. Rows: W1024 seeds 0–2 pooled (per-seed dots), heuristic, site all, site without the top player (id 14,
40.7% of choices; ids are numbered by first appearance, so the plan's "person 0" meant the top player).
Module `stacker.style_profiles`, one function per piece:
1. `pattern_label` — pass, single, pair, triple, run, multi-run (engine name; group size 2+), bomb. catches: multi-run labelled run; triple labelled pair.
2. `phase_cells` — own cards (9–13 / 4–8 / 1–3) × fewest cards of any other seat still playing (9–13 / 4–8 / 2–3 / 1), 12 cells; own 1 merged into 1–3 because one-card turns are nearly all forced (Nate 2026-12-07). catches: acting seat in the opponent minimum.
3. `ranks_played` — action text → rank indices. catches: "10" parsed by its first character.
4. `share_with_bootstrap_ci` — per group n, share, CI. catches: mean of per-deal shares.
5. `seed_agreement_rows` (N5) — replay with the dev net choosing; each scorer's top move and top-2 margin. catches: scorer sees another observation (self-scorer must agree 100%).
Scripts: 6. `plot_style_profiles.py` — N1 `pattern_shares` (stacked, lead/follow × own phase), situation figures
(replace the pressure map, 2026-12-07: `situation_<play>` × 7, each play's share by lead/follow × own cards ×
nearest rival's cards per agent plus the paired net − heuristic gap with CI-covers-0 greyed, n per cell; and
`situation_top_play`, hue = most common play, lightness = its share), N2 `card_timing` (rank × cards left heatmap, mean cards left at departure per rank); N6 `--compare widths`.
7. `build_seed_agreement.py` (dev net + W1024 seeds 0–2, 20-deal probe then 1,000 with Nate's OK). 8. N5 figure
`seed_agreement` (pairwise agreement by legal-move bin and phase with 1/K chance line; vs top-2 margin;
disagreements by pattern).
Check: self-scorer agrees 100% and equals the dev-net table's action at each (deal, turn_index); pattern counts
sum to choice rows; N2 card counts equal Σ num_cards of choice plays; shares sum to 1; pytest green.
Order: 1 → 2 → 3 → 4 → 6 (N1, N2 shown) → N6 → 5 → 7 → 8 → check. Graphs shown before any reading is written.
Budget (N5, laptop, no training): 20-deal probe 2026-12-07 = 6.3 s (0.32 s/deal, 833 rows; self-agreement
563/563; moves equal stage 1 dev table 833/833) → 1,000 deals ≈ 5.5 min + net loading.

## Stage 3 — value and ranking (outline)
N3 reliability plot (Q bin vs mean realized points) per phase and legal-move count; A2 ranking
reliability (does the net's top-k contain the move the outcome favors; uses the existing
`_qrank.csv` too); A3 where errors concentrate. Feeds the M5 stage 3 choice.

### Stage 3 plan (2026-12-07)
Goal (Nate): systematic errors to fix, for play against people online and against the arms.
- **N3 calibration:** dev net + W1024 seeds 0–2 pooled (seed dots), from the stage 1 tables. Q is
  trained on the hand's final points (0/1/2, dmc.py Eq. 8), so the reliability diagram is Q decile
  vs mean final points with a deal-bootstrap CI (Guo 2017, regression form); bias and squared error
  (Gneiting & Raftery 2007) per cell; forced turns split out (decision log 2026-12-05).
- **Oracle for A2/A3, real-deal playouts:** at a net choice, every legal move is played on the real
  deal from a copy of the state and rng, then every seat plays on from its own observation (no
  clairvoyance); greedy play makes one playout per move exact for that deal. The real hidden hands
  are one draw from what the net could not see, so averages over decisions are unbiased. Read only
  as averages (no single-decision verdicts, no max over moves). Rejected: belief rollouts (M5
  search does not beat the net, so they cannot judge its mistakes); `_qrank.csv` (same reason).
- **Fields:** self-play (net all seats, the stage 1 games) and heuristic ×3 (net one seat, 4
  rotations). An error in both fields is likely general, so likely costly against people too.
- **Pieces:** 1 N3 `calibration_table` + figure (`scripts/plot_value_profiles.py`); 2
  `move_playout_values` (decision_table.py); 3 `scripts/build_playout_values.py` (20-deal probe per
  field first); 4 A2 `rank_value_table` (mean value by net rank 1–8 and 9+, gap vs rank 1); 5 A3
  `error_cell_table` (rank 2 − rank 1 and pass ↔ play swaps per situation cell, both fields).
  The deal-bootstrap mean is `share_with_bootstrap_ci` with a numeric value (no new helper).
- **Check:** chosen-move playout = final points on 100% of rows in both fields; self replay equals
  the stage 1 dev table; bins hold every row once; pytest green.
- **Deferred:** hand shape (needs a definition); chaining prevalence → stage 4.

- **Replication (piece 5c) dropped (Nate, 2026-12-07):** on the full runs (self 1,000 deals, heuristic
  500) only 1 of 163 cells with ≥ 20 deals is flagged, against about 8 expected by chance; it is a
  heuristic-field cell (follow with a bomb where pass scored +0.32 [+0.05, +0.58], 42 deals, 0.007
  points per game), which a self-field seed 23 run cannot recheck. Recorded as a negative result: no
  systematic error cell. The bomb-instead-of-pass follow goes to stage 4 as a probe.

### Add-on (Nate, 2026-12-07): how much does hand strength decide winning?
Asked outside the stage 3 question list; answered here, not part of the stage 3 check.
- **Method (opening strength):** each seat's Q at its first decision of a dev deal (the net's read of
  its 13 cards) from the stage 1 dev-net self-play table; equal-count deciles; per decile mean points
  and win share (first out) with a deal-bootstrap CI; explained share η² of points by decile.
- **Pieces:** `opening_strength_table` then `write_opening_strength` (`opening_strength.{csv,png}`),
  `--figure opening-strength`, in `scripts/plot_value_profiles.py`.
- **Limits:** the strength measure is the net's own judgment; self-play only; seats acting later
  have seen up to 3 plays.

## Headroom (Nate, 2026-12-07): is the net near its ceiling?
Asked before stage 4: can a general search find weaknesses, and how much better could any player
be? Three general searches already found none (dev BR +0.0135 vs the M3 net, search k=64 −0.014
[−0.047, +0.019] vs the dev net, A3 1 of 163 cells). Exact math does not reach the full 4-player
game; small endgames can be solved exactly later, as a probe. Three pieces, dev deals only:
- **H1 skill ladder:** each agent in one seat against 3 dev nets, paired points edge with CI:
  random, greedy, heuristic (new runs), net (0), search k=64 and BR (on disk).
- **H2 agency by hand strength:** same deal and seat with 3 heuristic opponents; the seat played by
  net, heuristic or random; paired gap per opening-strength decile.
- **H3 clairvoyant upper bound:** mean (best move's playout − chosen move's playout) from the stage
  3 playout tables, by situation cell. Overstates the room left (sees hidden cards, picks after
  the luck). Small everywhere → stage 4 shrinks; concentrated → stage 4 probes those cells.

## Stage 4 — concept probes (outline)
N4: hand-built positions per concept (spend the control card then go out, Q + 2, pass-lock, an
opponent on one card, which 2s are gone), sourced from the 2026-12-02 notebook, Nate's 58 reasoned
decisions (`data/human-play/hands.jsonl`) and his list. Score: net's rank of the right move, where
"right" comes from rollouts. How rollouts run (M5's `search.py` is on `belief_search`) is decided
when the stage starts. Output: the named ExIt targets.

**After this stage plan:** the joint review with `llm_play` (decision log 2026-12-07 "Review
point"); bring the named systematic errors and ExIt targets.

## Outcome
Per stage: the plots and tables in `results/specialist_analysis/`, and a notebook entry.

### Stage 1 (2026-12-06): check passed
- Tables on disk, `runs/specialist_analysis/`, 1,000 dev deals (seed 22), built at commit 98fa8d9:
  heuristic 40,645 rows; W1024 seeds 0/1/2: 42,295 / 42,428 / 42,160; W512 seeds 0/1/2:
  42,916 / 41,994 / 42,615; dev net (seed 20) 42,252.
- `scripts/check_decision_table.py`: every row of all 8 tables matches a plain `play_out` replay
  (seat, action, final points), and every net turn with a choice has chosen_q = best_q.
- Site rows, `site_2026-12-05.jsonl`: 683 hands, 0 skipped, every move legal in the Python engine,
  every hand's replayed points equal the recorded points; 9,862 rows; 29 away seat-hands and 6,085
  choices kept, both equal to the census.
- Full suite: 683 passed, 3 skipped.
- Choices made in the build: forced turns get Q too (Nate, 2026-12-05); cards left kept in absolute
  seat order; away seat-hands dropped per the census rule.


### Stage 2 (2026-12-07): check passed
- Commits ebd3d81 (N1), 5ec324f (N2), 93a6b17 (N6), 73fa1dc + 60beab7 (N5). Figures and CSVs in
  `results/specialist_analysis/`; seed-agreement table `runs/specialist_analysis/seed_agreement_dev_n1000_seed22.jsonl`.
- Seed-agreement build: 1,000 dev deals, 42,252 rows, 375 s laptop; dev self-agreement 28,013 / 28,013
  choices; every move equals the stage 1 dev-net table (42,252 / 42,252).
- `plot_style_profiles.py --compare heuristic | widths | seeds` all run with their built-in checks (pattern
  shares sum to 1, situation cells hold every row, N2 cards counted = Σ num_cards, N5 bins hold every row
  once); the rerun reproduces every committed result file byte for byte.
- Full suite: 709 passed, 3 skipped.

### Stage 3 (2026-12-08): check passed
- Commit 4c5a231 (N3 calibration, playouts, add-on); A2 and A3 rebuilt as `scripts/build_rank_value.py` and
  `scripts/build_error_cells.py` (this commit), which replace the first versions in `plot_value_profiles.py`
  (removed, with their tests and `error_cells_ranked.csv`). The rebuild reproduces the first results.
- Playout tables: self 1,000 dev deals (28,013 choices), heuristic 500 deals × 4 rotations (14,340);
  chosen playout = final points 28,013 / 28,013 and 14,340 / 14,340; self replay = stage 1 dev table
  28,013 / 28,013. Calibration and opening-strength reruns match the committed files byte for byte.
- A2: the net's rank 1 move beats every lower rank on average, in both fields; no rank's CI reaches 0
  (rank 2 −0.154 self / −0.150 heuristic; 9+ −0.512 / −0.392). Rank 2's gap shrinks with more legal
  moves (self: 2 moves −0.266, 17+ −0.072).
- A3: 0 error cells. A cell is flagged only when its alternative − chosen CI is above 0 in both fields
  with ≥ 100 decisions in each; 89 self and 54 heuristic cells qualify, none clears 0 in either field.
  Closest: vs heuristics, follow with 9–13 own cards, rival on 4–8, net passed: +0.044 [−0.025, +0.111].
  The swap alternative after a pass is the net's own top non-pass move, not the best playout (luck).
- Negative result, kept: no systematic error the playouts can see, against nets or heuristics.
- Full suite: 722 passed, 3 skipped.

### Headroom (2026-12-08)
- H1 skill ladder, 1 seat vs 3 dev nets, 1,000 dev deals (search k=16/64: 300), points per hand vs the
  dev net: random −0.71, greedy −0.56, heuristic −0.26, search k=1 −0.12, k=4 −0.17, k=16 −0.07,
  k=64 −0.014 [−0.047, +0.019], BR vs the M3 net (proxy) +0.014 [+0.002, +0.027] (commit 27b36fb).
- H2 agency (ead67e7): vs 3 heuristics the net scores about 1.00 per hand, the heuristic 0.75 (fair
  share); the net's gain over the heuristic is largest on the strongest hands (deciles 8–9, about +0.5).
- H3 hindsight headroom (d383e66): per decision 0.22 self / 0.29 heuristic; the per-hand sum (1.55 / 2.07)
  passes the 2-point maximum, so it is luck-inflated and overlapping. Recorded as a negative result.
- Reading: against bots nothing built beats the net by more than about 0.01–0.02 per hand, its ranking
  holds, and no situation shows a repeatable error. Room left, if any, is against people, or in errors
  the playout oracle cannot see. Next: the site-play analysis (people) or the stage 4 concept probes.

### After the weakness probes (2026-12-08): levers to weigh
Nate's pick, weighed together in the review after this analysis ends, before the next build. Read
once R1, R2 and the missed-sure-win test are in:
- An input like "fewest plays to go out" (planning across moves).
- An auxiliary head that predicts the rivals' hands (if "connection between hands" means reading opponents).
- Longer training: the only lever whose curve was still rising at 300M (+0.03 per 100M vs heuristic, one dev seed); also more visits to rare states.
- Match-aware play. The net maximizes points per hand (2/1/0); a match-aware net would maximize the
  chance of winning the match to 6: safe when ahead, risky when behind near the end.
  Inputs: each seat's match total and distance to 6. Reward: match win; self-play over full matches.
  Cost: model + loss change → /ml-engineer gates and a teapot run (weeks).
  Evidence: match wins are noisier than duplicate-deal points per hand; needs a new pre-registered
  measure and a decision-log entry before any confirm run.
  Scope: plan §1 has "match to 6" in the rules, but every deliverable and rule of evidence is per
  hand, so this is a scope change (reopens a frozen evidence rule), not a tweak.
  Cheap first check: in close end-of-match spots, how often the match-win move differs from the
  hand-points move. Rare → park it; common → weigh it with the other three.

### Stage 4 and close (2026-12-08): error search done, stage closed
Rare cells (R1, R2), missed sure wins and behavior tests T1–T5 ran on dev deals seed 22 in three
fields (self, heuristic, styles); a fresh-context research review followed and its fixes landed
(pooled T1–T3 verdicts by deal, per-hand bounds and 80% MDE, small-n flag, one unit per panel,
seed-disagreement and Q-margin checks). Commits daa0f3a, 6b6fb6d; full suite 754 passed, 3 skipped.
- No one-move deviation gains more than about 0.015 points per hand in any tested cell, against bot fields.
- Missed sure wins: 8–15% of sure-win spots, about 0 points (bots don't punish it). Rate only.
- Seeds 0–2 disagree with the dev net on 30–32% of choices but score no better there.
- Q ranks well; its margins run too wide against weaker fields (styles, ≥ 0.3: −0.62 playout vs −0.78 Q).
- Scope limits: one-move deviations, bot fields only.

Verdict: against bots the net is near its measurable ceiling; gains need training changes (the
four levers above), not habit fixes. Next: the joint review picks the lever (Nate leans 2 + 3, maybe 1),
cheap match-aware check first.
