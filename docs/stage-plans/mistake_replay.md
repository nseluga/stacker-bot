# Stage plan — `mistake_replay`

Milestone: Phase A (arms) `specialist_arms`, the check before the ExIt arm · planned 2026-12-21 · nine pieces, then a pilot and a main run, each its own sitting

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

## Reading rule (set before any run; the same table is in the decision log)
| Reading | Condition | Next |
|---|---|---|
| **Gain** | CI low > 0, CI high ≥ 0.015, and no table has CI high < 0 | Plan the ExIt arm |
| **Style-specific** | As Gain, but a table has CI high < 0 | Nate decides |
| **No gain** | CI high < 0.015, and ≥ 80% of choices (by weight) readable | No ExIt run |
| **No gain where we could look** | CI high < 0.015, under 80% readable | Nate decides |
| **Unclear** | CI low ≤ 0 and CI high ≥ 0.015 | Nate decides; no adding deals to the same reading |

"No table" means all four, held-out tables included.

**Limits to state with any result**
- The re-dealing knows exactly who the rivals are and v0.1 does not, so this can overstate what ExIt could learn.
- Mistakes are tested one at a time, so adding them up is approximate.
- Dev deals and one trained net: a diagnostic, not a strength claim.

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
Not run yet.
