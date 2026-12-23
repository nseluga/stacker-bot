# Stage plan — `bomb_timing`

Milestone: Phase A (arms) `specialist_arms`, the check before any bomb training · opened 2026-12-22 · status: open

## Goal
Measure whether the site's v0.1 net loses points by bombing too early, or on things that do not need a
bomb, before anyone trains it to bomb better (Nate's observation from playing it). Diagnostic only: dev
deals, no claims, no training. Decision log 2026-12-22 ("Check B: does v0.1 waste its bombs?").

## Steps
| Step | Status |
|---|---|
| Check B: build | in progress |
| Check B: run and reading | planned 2026-12-22, runs right after `mistake_replay` Check A |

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

**Outcome.** Open.
