# Stage plan — `bomb_timing`

Milestone: Phase A (arms) `specialist_arms`, the check before any bomb training · opened 2026-12-22 · status: open

## Goal
Measure whether the site's v0.1 net loses points by bombing too early, or on things that do not need a
bomb, before anyone trains it to bomb better (Nate's observation from playing it). Diagnostic only: dev
deals, no claims, no training. Decision log 2026-12-22 ("Check B: does v0.1 waste its bombs?").

## Steps
| Step | Status |
|---|---|
| Check B: build | done 2026-12-22 |
| Check B: run and reading | done 2026-12-23: real but small, Nate decides |
| Practice check: does a longer-trained net waste less? | done 2026-12-23: outcome 1, no bomb training; Nate overrode it the same day |

## Check B: build (agreed with Nate 2026-12-22, before any code)
**Idea.** Play the same deal twice, once normally and once with v0.1 forced to hold its bomb. If holding scores more, v0.1 bombs too early. Many different deals average out the luck, so nothing is re-dealt.

**Hands.** Only deals where v0.1's seat holds four of a kind, about 1 in 29. The seat is the shuffle's index mod 4, and a deal is kept only if that seat was dealt the four. The four tables are those of `mistake_replay`: home-self, home-styles, held-out-nets, held-out-noisy.

**1. Hold rule (the main number).** v0.1 may bomb only if the closest rival still in has C cards or fewer, or v0.1 itself would have C cards or fewer after the bomb. Otherwise it plays its best allowed move by Q.
- A move that empties its hand is always allowed. If the rule would block every move, it blocks none.
- C is 2, 4, 6 or 8, with or without the same limit on plays that break up the four: 8 rules.
- The best rule by home-table average is picked on 4,000 bomb hands (seed 47) and scored on 8,000 new ones (seed 48).

**2. Single choices (explains the main number, never decides).** On the 8,000 hands, home tables, at each choice where v0.1 still holds a four:

| v0.1 did | Compared with |
|---|---|
| Bombed | its best move that is not a bomb |
| Broke up the four | its best move that keeps the four |
| Held the four | its best bomb, if one is legal |

Splits, set now: closest rival's cards (1 to 3, 4 to 7, 8 or more); v0.1's cards outside the four (0 to 3, 4 to 6, 7 or more). Bombs are also split by what they landed on, and by whether a normal play would have beaten the table.

**3. Sanity check.** An "always bomb when you can" rule should lose points. If it does not, these bots do not punish early bombs, and "no gain" would say little about people.

**Pieces** (`scripts/bomb_timing/`, tests in `tests/bomb_timing/`, one turn).
| # | Piece | Test catches |
|---|---|---|
| B1 | `deal_bomb_hands.py`: deal bomb hands | four of a kind in the wrong seat; the two sets sharing deals |
| B2 | `hold_rule.py`: the hold rule and the always-bomb rule | a finishing bomb blocked; no legal move left; bombs allowed at the wrong card count |
| B3 | `bomb_choices.py`: single-choice gaps | sign flipped; compared with the wrong kind of move |
| B4 | `run_bomb_timing.py`, `read_bomb_timing.py`: runner and report | the best rule scored on the hands that picked it; normal and rule games on different deals |

## Check B: run and reading
**Reading rule.** Gain per bomb hand (rule minus normal, same deal), home-table average, on the 8,000 new hands, 95% CI over deals. The same table is in the decision log.

| Result | Next |
|---|---|
| CI low > 0, average ≥ 0.10, and no table has CI high < 0 | Plan bomb training |
| CI low > 0, average < 0.10, and no table has CI high < 0 | Real but small: Nate decides |
| CI includes 0, CI high < 0.10 | Not confirmed against bots: no bomb training |
| Anything else | Nate decides |

A gain of 0.10 per bomb hand is about 0.0035 per normal hand, so this fixes a visible flaw more than it adds strength. A winning rule could also go on the site with no training.

**Budget.** Rough guess 1 hour on teapot, 36 workers; a 2-minute probe sets the real number. It starts when Check A ends, even if A fails. Both together take at most 12 hours (launch rule in `mistake_replay`, Check A).

**Limits.** All rivals are bots, which may not punish an early bomb as people do, so "not confirmed" would not prove the observation wrong about people. Single choices are tested one at a time. Dev deals, one net.

**Outcome (2026-12-23).** Real but small: Nate decides. The best rule is "hold until 2, keep the four". It gains +0.069 [+0.055, +0.083] per bomb hand on the home average, under the 0.10 bar, and no table loses.
- **By table:** home-self +0.030 [+0.010, +0.050], home-styles +0.108 [+0.090, +0.127], held-out-nets +0.017 [−0.002, +0.037], held-out-noisy +0.025 [+0.007, +0.045].
- **Sanity check passes:** always bombing loses, −0.192 [−0.204, −0.179].
- **Where it comes from (descriptive):** bombs on a single below a 2 cost 0.088 [+0.061, +0.114] each (4,270 of 11,727 bombs). Bombs that opened a round did not cost points.
- 38 minutes on teapot, commit `58535f5`. Result: `results/bomb_timing/bombs_dev_tune4000-seed47_test8000-seed48.json`.
- **Next (Nate, 2026-12-23):** the practice check below, before any choice about bomb training.

## Practice check: does a longer-trained net waste less? (agreed with Nate 2026-12-23, before any code)
**Idea.** Points a net gains from Check B's winning hold rule are points it was wasting. Measure that waste for one training run saved at 120M and at 300M decisions. If the waste shrinks, more practice helps.

**Nets.** All W1024, Adam 3e-4.
| Net | Why |
|---|---|
| seed 20 at 120M and at 300M, the same run (checkpoints 37500 and 93750 of the 300M run) | the main comparison |
| seed 21 at 120M; seed 23 at 120M (v0.1) | how much waste differs between training runs |

**Hands and tables.** 8,000 new bomb hands (dev seed 49), the same for every net, at the two home tables. The rivals are Check B's and stay the same for every net, so only the tested seat changes. Each hand is played normally and with "hold until 2, keep the four". The rule is fixed, so there is no picking half.

**Main numbers.** Waste = the rule's gain per bomb hand, home average. Drop = waste at 120M minus waste at 300M (seed 20), paired by deal. Expected precision of the drop: about ±0.02.

**Reading rule** (first match wins; 95% CI over deals; the same table is in the decision log).
| Result | Next |
|---|---|
| 1. 300M's waste: CI high < 0.035 | Longer training mostly fixes it: no bomb training, use the 300M net |
| 2. Drop: CI low > 0; 300M's waste is under all three 120M nets' (averages); 300M's waste: CI low > 0 | Practice helps, more is needed: plan training with extra bomb hands |
| 3. Drop: CI low ≤ 0; 300M's waste minus half of seed 20's at 120M: CI low > 0 | Practice alone is not the fix: do not just add bomb hands, look at training against mixed styles |
| 4. Anything else | Nate decides |

0.035 is half of v0.1's 0.069. Descriptive only: how often each net bombs a single below a 2 and what that costs, the waste per table, and each net's normal score.

**Check before the run.** v0.1 replayed on some of Check B's test hands (seed 48) must give exactly Check B's scores.

**Pieces** (`scripts/bomb_timing/`, tests in `tests/bomb_timing/`, one turn).
| # | Piece | Test catches |
|---|---|---|
| C1 | `run_bomb_practice.py`: load the four nets, each file checked by its hash | wrong checkpoint loaded; rivals changing with the tested net |
| C2 | the same runner: every net on the same hands | nets getting different cards, seats or luck |
| C3 | `read_bomb_practice.py`: comparison and reading rule | flipped sign; hands paired wrongly; outcomes mixed up |

**Budget.** Rough guess 30 to 45 minutes on teapot. A 2-minute probe with all workers busy sets the real number, then Nate's yes.

**Limits.** The 300M net had 2.5 times the practice at everything, not only at bombs, so this is a clue and not proof. One training run at 300M. All rivals are bots. The hold rule was picked for v0.1, so another net's waste could be understated. In home-self, seeds 21 and 23 each meet an exact copy of themselves; the seed 20 net there comes from a separate 120M run.

**Outcome (2026-12-23).** Outcome 1, narrowly: longer training mostly fixes it, so no bomb training. The 300M net's waste is +0.020 [+0.008, +0.032], under the 0.035 bar.

| Net | Waste per bomb hand | home-self | home-styles |
|---|---|---|---|
| seed 20, 120M | +0.044 [+0.030, +0.059] | +0.020 | +0.068 |
| seed 21, 120M | +0.071 [+0.057, +0.085] | +0.044 | +0.098 |
| seed 23, 120M (v0.1) | +0.053 [+0.039, +0.067] | +0.017 | +0.089 |
| seed 20, 300M | +0.020 [+0.008, +0.032] | −0.027 | +0.067 [+0.051, +0.083] |

- **Drop, 120M to 300M:** +0.024 [+0.007, +0.040].
- **The drop is all at home-self.** Against mixed styles the waste did not move (0.068 to 0.067). This split did not decide the reading.
- **Bombs on a single below a 2 (descriptive):** 0.28 per game at 120M, 0.24 at 300M. Each still costs about 0.07.
- **Normal score per bomb hand** rose by about 0.15 at both tables.
- 56 minutes on teapot, commit `18b554c`. Result: `results/bomb_timing/practice_dev_n8000-seed49.json`.
- **Next (Nate, 2026-12-23):** bomb training is built anyway, as one of three arms. This overrides the reading above; the reasons are in the decision log ("Next step: update the specialist with three training arms").
