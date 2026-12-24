# Stage plan — `mistake_replay`

Milestone: Phase A (arms) `specialist_arms`, the check before the ExIt arm · planned 2026-12-21 · nine pieces, three warm-up arms (added 2026-12-21), then a pilot and a main run, each its own sitting

## Goal
Decide whether an ExIt training run is worth doing. ExIt can only help if the net makes real,
repeated mistakes. Find choices where the net's top move was not best, freeze the position, re-deal
the cards the net could not see, replay the top 3 moves, and see which mistakes stick. Replaying the
same hidden cards would repeat the same luck, so the real deal is never used for scoring.

Diagnostic only: dev deals, no claims. The main net is not trained. Decision log 2026-12-21
("The check becomes a mistake replay").

**Tested net:** the site's v0.1, `runs/specialist_explore/4p1d_dmc_teapot_a24_u37500_seed23_width1024-adam-lr3e-4/checkpoint_037500.pt`.

## Design
**1. Tables.** v0.1 holds one seat, rotated. Every player plays its own top move from its own view.

| | Rivals | Use |
|---|---|---|
| Home 1 | v0.1 and its siblings, seeds 20 and 21 | find and measure |
| Home 2 | styles: heuristic, greedy, 60M net | find and measure |
| Held out 1 | the three older strong nets | measure only |
| Held out 2 | the ε 0.25 W512 field | measure only |

**2. Find positions.** At each v0.1 choice, play out its top 3 on the real deal. Keep every **flagged** choice (2nd or 3rd beat the top) and a random sample of **unflagged** ones. Unflagged choices matter because a real mistake often ties on one deal. Each sampled choice is weighted by how many it stands for.

**3. Re-deal.** Keep v0.1's hand and all past moves. Draw many deals of the unseen cards, and keep only those where every rival would have made every move it made (decision log 2026-12-21, "Only exact matches are kept"). The sampler's 0.01 slip only lets its chains move between deals. The real deal is not used for scoring.
- **Early:** few rival moves, so many deals fit.
- **Middle:** the hard part. In an older probe with 1,024 random deals, a third of positions at choices 10–19 had no deal that fit. The newer card-swap sampler does better, but had not settled above 15 unseen cards.
- **Late:** few cards left; this already worked.

A position counts as **readable** only if at least 75% of its chains give 4 or more matching deals, and the chains agree on each move's gain, start against end and one against another (split R-hat ≤ 1.1; decision log 2026-12-21, "When a re-dealt position counts as readable"). Otherwise it is "can't tell", never "luck".

**4. Separate mistakes from luck.** Split each position's re-deals in two, by whole chains, since neighbouring deals in a chain are alike. The first half picks the best of the 3 moves; the second half measures its gain over the top move. Then the halves swap roles and the two gains are averaged. Picking and measuring on the same deals would make luck look like gain.

**5. Held-out rivals.** Replay the same switches on the measuring half's deals, with held-out rivals finishing the hand. This tests whether a mistake depends on who plays next. The moves before the freeze still come from the home rivals.

**6. Main number.** Recoverable points per hand: the weighted sum of second-half gains, averaged over the two home tables, with a 95% CI over deals. Also list the largest mistakes that stick; that list is descriptive, since a few will pass by chance.

**Pilot first** (seed 43, about 200 positions across early, middle and late). It sets:
- the share of readable positions in each part of the hand, and the cost per position;
- the number of re-deals: the gain should stop rising when that number doubles;
- the number of deals, **N = (2.8 × SD / 0.015)²**, for the main run on seed 44.

**Pilot must pass:** on randomly chosen readable positions, the top move's average re-dealt score matches its real-deal score within the 95% CI. If not, the re-deals are wrong and nothing else is read. Nate sees the pilot before the main run is sized or launched.

## Warm-up arms (agreed with Nate 2026-12-21; run before the pilot)
**Why.** Too few positions can be read. Teapot probe, 12 dev deals (seed 43), 41 positions, 4 chains each. Usable here means at least 3 of 4 chains gave 4 or more matching deals; agreement between chains was not checked.

| | 200 warm-up swaps | 800 |
|---|---|---|
| Early | 22 of 26 | 23 of 26 |
| Middle | 4 of 11 | 4 of 11 |
| Late | 3 of 4 | 1 of 4 |
| All, by weight | 70% | 76% |

A plain "No gain" needs 80%. Most chains gave 8 matching deals of 8, or none: a stuck chain stays stuck, so more swaps did little. Early choices carry 68% of the weight and are 75% usable, so an arm must help there too, not only mid-hand.

**The arms.** Each changes only the warm-up, on the same 200-step budget. All end with 50 plain swaps at slip 0.01, and every saved deal is drawn that way.

| Arm | Warm-up |
|---|---|
| `plain` (control) | 200 plain swaps at slip 0.01 from a random deal |
| `tighten` | 50 swaps each at slip 0.3, 0.1, 0.03, then 0.01, each stage continuing from the last |
| `best-start` | each chain scores its own 50 random deals at slip 0.01 and starts from the best score (nearly always the fewest unexplained moves); 150 plain swaps |
| `aimed` | 150 swaps, each with a 50% chance of being aimed; then the 50 plain swaps. An aimed swap picks one unexplained move at random, asks the bot what it would have played instead, and moves one of those cards, if the rival still holds it, to another hand. If the bot would have passed or the cards are gone, any card of that rival moves. A plain swap when every move is explained or the deal is impossible |

- **Changed 2026-12-21 (Nate):** `aimed` first meant any card of a rival with an unexplained move. A plain swap already touches a given one of three rivals about 2 times in 3, so that would hardly aim. A given card is touched only about 7% of the time with 27 unseen.
- No arm sees the real deal, or it would repeat the luck this check removes.
- **Limit.** More matching deals does not prove the right mix of deals. Annealing gives no such guarantee (Neal 1998, library note), and aimed moves are only near-uniform (Wei 2004, library note). Three guards stay: the tiny-endgame frequency test, chains must agree, and the pilot's real-deal check.

**Comparison.** One teapot run after all three are built: the same 36 dev deals (seed 45, not used elsewhere) for all four, 4 chains. Only match counts are read, never gains.
- **Main number:** the weighted share of chains with 4 or more matching deals, arm minus `plain`, with a 95% bootstrap CI over deals. Also reported: usable share by weight, by part of the hand, and time.
- **An arm passes** if its CI low is above 0. The passing arm with the highest usable share becomes the pilot's warm-up. The pilot then tests the 80% with 16 chains and the full readable rule.
- **None passes:** keep `plain`; Nate decides whether to change the readable rule or accept "No gain where we could look".

**Joint arm `best-start-aimed`** (asked for and agreed by Nate 2026-12-22; runs after the pilot and before the main run).
- **Why:** `aimed` helped most early in the hand and `best-start` late, and each got some positions the other missed. Counting a position as usable when either managed it gave 70% by weight (quick look, no committed script), so expect a gain, not a sure 80%.
- **Warm-up, same 200 steps:** score 50 random deals and start from the best; 100 swaps with a 50% chance of being aimed; then the 50 plain swaps.
- **Comparison:** against `aimed`, the warm-up it would replace, on 72 new dev deals (seed 46), 4 chains, match counts only. Twice the deals of the first comparison, because the gain over `aimed` is probably small.
- **Pass:** weighted share of chains with 4 or more matching deals, joint minus `aimed`, 95% CI over deals above 0, and usable share no lower. Then the main run uses it. Otherwise the main run keeps `aimed`.
- **Order:** if the pilot fails its real-deal check, that is fixed first. The main run repeats that check, so a new warm-up is checked too.

**Build, one turn per arm.** Functions go in `scripts/mistake_replay/warm_up.py`; `redeal_position` and the runner get a `warm_up` option, default `plain`.

| Turn | Built | Test catches |
|---|---|---|
| 1 | the option and `tighten` | stages out of order, or a stage restarting from a new deal; `plain` no longer giving the same deals as before |
| 2 | `best-start` | the first, last or worst deal kept instead of the best; no deal returned when all are impossible; chains sharing one start |
| 3 | `aimed`, and the reader `compare_warm_ups.py` | wrong card or wrong rival moved; a crash or endless search when no card can move; aimed swaps left on while settling, or a wrong budget or slip; reader: wrong weights or counts (hand-worked table), runs with different positions, a failing arm picked |
| 4 | `best-start-aimed`, and a `--control` option in the reader in place of `--plain` | the best deal found and then ignored; a wrong swap count; aimed swaps left on while settling; reader: `plain` kept when the control is `aimed`, or an arm with a lower usable share picked |
| each | the tiny-endgame frequency test, run on that arm | saved deals drawn with the wrong odds |

## Reading rule (set before any run; the same table is in the decision log)
| Reading | Condition | Next |
|---|---|---|
| **Gain** | CI low > 0, CI high ≥ 0.015, and no table has CI high < 0 | Plan the ExIt arm |
| **Style-specific** | As Gain, but a table has CI high < 0 | Nate decides |
| **No gain** | CI high < 0.015, and ≥ 80% of choices (by weight) readable | No ExIt run |
| **No gain where we could look** | CI high < 0.015, under 80% readable | Nate decides |
| **Unclear** | CI low ≤ 0 and CI high ≥ 0.015 | Nate decides; no adding deals to the same reading |

"No table" means all four, held-out tables included.

## Main run in two steps (agreed with Nate 2026-12-22, before any seed-44 deal)
**Why.** In the pilot, the flagged choices carried the signal and the unflagged sample carried most of the noise, because each counts 10 times. So a real gain may show on far fewer deals if the flagged choices are read first.

**Settings.** Dev seed 44, warm-up `best-start-aimed`, 16 chains of 8 deals, 1 in 10 unflagged choices kept, both home tables.

| | Step 1 | Step 2, only if step 1 says "go on" |
|---|---|---|
| Deals | 456 | on to 1,539 in total, the first 456 not replayed |
| Choices read for the gain | flagged only | all, by weight |
| Real-deal check, before anything is read | all choices | all choices |
| Can say | **Gain** (stop, plan the ExIt arm), or go on | any reading in the table above |

- **Gain needs a 97.5% CI above 0 at both steps.** Two looks give luck two chances, so each look must be surer (Bonferroni: 2.5% + 2.5% = 5%). The 0.015 bar and the "no table loses" check keep the 95% CI.
- **Step 1 cannot say "no gain".** The flagged choices are only part of the hand.
- **If the real-deal check fails at either step,** nothing else is read.
- **Sizes.** Step 1: (3.08 × 0.104 / 0.015)² = 456, with the pilot's spread on flagged choices; about 80% power for a true gain of 0.015. Step 2 keeps the pilot's 1,539; at 97.5% that is 80% power for 0.0165. Both spreads come from `aimed`, so they are estimates. Neither size changes after the run starts.
- **Time on teapot, 36 workers:** about 5 to 6.5 hours for step 1, 15 to 22 in total. Scaled from the pilot (63 deals in 62 minutes), plus about 5% for `best-start-aimed`, minus about 19% for the early stop. This replaces an earlier estimate of 5 to 6 and 16 to 19 hours, which was too low without the early stop.
- **Early stop (`--stop-early`).** At a choice's 5th failed chain it can no longer be readable, so its other chains and its replays are skipped. Checked 2026-12-22 on 6 dev deals (seed 43): the 10 choices with enough good chains came out identical, and the 7 stopped ones were unreadable before too.

**Build.** `--first-deal` in the runner carries a run on. The reader gets `--step` and takes several run names.

| Built | Test catches |
|---|---|
| `load_runs` | a deal missing or repeated between the parts, or parts run under different settings |
| `read_step` | step 1 ruling a gain out, or a gain judged on the looser CI |
| flagged-only reading in `main` | unflagged choices counted at step 1, or left out of the checks |
| `list_jobs` | none; checked by a real run: 1 deal plus 2 carried-on deals gave the same rows as 3 deals in one go |

**Limits to state with any result**
- The re-dealing knows exactly who the rivals are and v0.1 does not, so this can overstate what ExIt could learn.
- Mistakes are tested one at a time, so adding them up is approximate.
- Dev deals and one trained net: a diagnostic, not a strength claim.

## Check A: does the gain hold when the re-dealing does not know the rivals? (agreed with Nate 2026-12-22, before any code)
**Why.** Step 1's gain leaned on knowing exactly which bot sits in each seat. v0.1 never knows that, and neither would a net trained on such re-deals.

**The change.** Every rival is modelled by the same six bots: v0.1, its two siblings, the heuristic, greedy and the 60M net.
- A re-dealt hand fits if, for every rival move, at least one of the six would have made it.
- Its weight is the share of the six that would make each move, multiplied over all rival moves.
- Different bots may explain different moves of one rival, since the player is unknown.

Unchanged: the choices, seeds, search, early stop, pick and score halves, and the four tables. The real bots still finish each hand.

**The heuristic stays, though it is the slow one.** Without it the true deal would be rejected at 23 of 70 flagged styles-table choices (60 deals), with it at none. 21 of the 102 heuristic moves checked are made by no other bot (exploratory, no committed script).

**Settings.** Dev seed 44, the first 228 of step 1's deals, flagged choices only (612: styles 344, self 268), `best-start-aimed`, 16 chains of 8 deals, `--stop-early`.

**Two parts of the search must change.**
- **The fit cutoff.** A deal that fits can now score as low as log(1/6) per rival move. So the cutoff becomes (rival moves × log(1/number of bots)) − 1, and a mismatch costs about 230 instead of 27. With one bot the cutoff is −1, as before.
- **Aimed swaps.** Only a move that none of the six explains is blamed. The cards to move are those in any of the six bots' choices that the rival still holds.

| # | Piece | Test catches |
|---|---|---|
| A1 | `rival_bots` option on `redeal_position`; `cards_to_blame` for several bots; defaults unchanged | wrong odds: tiny-endgame frequencies must match the full weighted list; the true deal rejected in a long game where one of six bots explains each move; a move some bot explains being blamed |
| A2 | runner: `--rivals six`, `--flagged-only`, and the number of different re-deals saved | other choices or other rows than the full run; checked too by a real run: with both off, a few step 1 deals must come out identical |
| A3 | `compare_rivals.py` | mispaired choices, or deals with no gain left out of the average (hand-worked table) |

**Reading rule** (home-table average in points per hand; an unreadable choice adds 0; 95% CI over deals; the same table is in the decision log):
| Result | Next |
|---|---|
| CI low > 0, CI high ≥ 0.015, and no table has CI high < 0 | Plan the ExIt arm with these re-deals |
| CI high < 0.015, and ≥ 80% of the flagged choices readable | No ExIt: the gain needed knowing the rivals |
| Anything else | Nate decides |

Also reported, never decisive: the difference from step 1 on the same deals; both gains on choices readable in both; different re-deals per choice; early, middle and late.

**Launch rule (Nate).** Check A and the bomb check together take at most 12 hours on teapot. If the probes say more, cut Check A's deals, to no fewer than 150. If 150 still does not fit, do not launch; ask Nate. Rough guess for 228 deals: 6 to 9 hours.

**Limits.** The real bots are among the six, so this is easier than facing people. Flagged choices only, so harm elsewhere is not measured, and step 1's real-deal check cannot be run. Same deals as step 1, so it is not a fresh confirmation of the gain. Dev deals, one net.

## Pieces (one function each; plan → code → checkpoint)
New code goes in `scripts/mistake_replay/`, tests in `tests/mistake_replay/`.

| # | Piece | Test catches |
|---|---|---|
| 1 | `top_moves` option on `move_playout_values` (`src/stacker/decision_table.py`); default unchanged | wrong moves tried or wrong net in a seat: must equal the full version's values at the top 3 |
| 2 | `find_positions`: take piece 1's rows, flag misses, sample the rest with weights | wrong weights: weighted counts must recover the true number of choices; wrong move compared, a tie flagged, or a skipped move (None) read as a score |
| 3a | `rebuild_position`: replay a saved game up to the choice | a different game replayed: the choice must match the saved row |
| 3b | `start_deal` option on `mcmc_guessed_deals` (`scripts/oracle_arms/weighted_guess.py`); default unchanged | a chain that ignores the deal it was given |
| 3c | `redeal_position`: many deals for one frozen position, exact matches only | wrong odds: in a tiny endgame, frequencies must match the full list of possible deals; a chain started from the real deal; a chain that restarts at each draw |
| 4 | `replay_moves` (`src/stacker/decision_table.py`, now also used by piece 1): top 3 on one deal, any rivals | wrong seat or lost history: the real deal with the original rivals must reproduce the real game's points; one move's playout changing the next one's |
| 5 | `is_readable`, `split_r_hat` (`read_mistake_replay.py`, as are 6, 8 and 9) | a stuck sampler passing as good: disagreeing, drifting or too-short chains must fail; healthy chains failing |
| 6 | `split_half_gain` | luck counted as gain: pure noise must average zero; wrong half scored or a tie counted as a switch: small hand-worked position |
| 7 | `run_mistake_replay.py`: workers, tables, saved files | none; the probe checks that 1 and 2 workers give identical rows |
| 8 | `points_per_hand`: weighted total and CI | wrong weighting: small hand-computed table |
| 9 | `read_result` | swapped or overlapping outcomes: one case per reading |

**Reuse:** `mcmc_guessed_deals`, `BotStyles`, `remember_answers` (`scripts/oracle_arms/weighted_guess.py`); `styles_play_model` (`run_weighted_guess.py`); `rank_by_q`, `noisy_specialist` (`cheating_search.py`); `mixed_table_agents`, `bootstrap_ci` (`src/stacker/evaluate.py`); `mixed_table_field` (`scripts/evaluate_checkpoints.py`); `checkpoint_agent`, `load_checkpoint_net` (`src/stacker/dmc.py`); `select_deals`, `git_state` (`scripts/evaluate_agents.py`).

`/ml-engineer` gates pass before any recorded result.

## Check that fails if the code is wrong
`PYTHONPATH=src:scripts .venv/bin/python -m pytest tests/mistake_replay`, then the full suite, then
the pilot's real-deal check: on randomly chosen readable positions, the top move's average re-dealt
score matches its real-deal score within the 95% CI. A re-dealer with the wrong odds fails it.

## Budget
**Re-dealing is the main cost.** An earlier teapot run took 76 s per position on one core for 16 deals (200 steps), and this check needs many more deals per position. To cut that, take several well-spaced deals from each sampling chain.

Pilot and main run each get: a 2-minute probe on teapot → ETA in PST and EST → Nate's yes → launch. If the main run is too expensive, bring Nate the options (fewer positions, or late game only) before launching. First confirm the rival nets are on teapot, move the six untracked tuning results aside (`mv`, never `rm`), and leave other runs alone.

## Pre-registration
None: no sealed deals and no test seeds. The reading rule above is fixed before the pilot.

## Outcome
Pilot run 2026-12-22: unclear, 51% of choices readable (lab notebook 2026-12-22). 
Main run step 1, 2026-12-22 (5.0 hours): **gain**, +0.097 [+0.072, +0.125] points per hand on the flagged choices, so step 2 is not run. About two thirds of it comes from 53 choices where every re-deal scores exactly like the real deal, because the re-dealing knows exactly how the rivals play. The other choices give +0.034 [+0.025, +0.045] at the home tables and nothing clear against the held-out rivals (lab notebook 2026-12-22). `results/mistake_replay/replay_dev_n456_seed44_c16x8_s200-50_keep0.1_best-start-aimed_stop_step1.json`
Check A, 2026-12-23 (14.5 hours, commit `58535f5`): **gain**, so the rule says to plan the ExIt arm with these re-deals. Six modelled rivals give +0.074 [+0.047, +0.105] points per hand on the flagged choices of 228 deals, with 64% of choices readable.

| Table | Gain |
|---|---|
| home-self | +0.085 [+0.048, +0.126] |
| home-styles | +0.062 [+0.024, +0.111] |
| held-out-nets | +0.035 [+0.013, +0.059] |
| held-out-noisy | +0.017 [+0.006, +0.031] |

- **Against knowing the rivals, same 612 choices:** +0.113 falls to +0.074, a loss of 0.039 [0.012, 0.070]. Unreadable choices count as 0 in both.
- **By part of the hand:** early +0.013, middle +0.014, late +0.047. The 59 late choices carry about two thirds of the gain, and half of them had 6 or fewer different re-deals.
- **Limits:** the same deals as step 1, the real bots are among the six, and the net is v0.1, not the 300M net.
- Result: `results/mistake_replay/replay_dev_n228_seed44_c16x8_s200-50_keep0.1_best-start-aimed_stop_six-rivals_flagged_vs_known.json`.
