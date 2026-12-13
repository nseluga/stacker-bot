# Stage plan — `harness`

Milestone: M1 `baselines`, `harness`, first half · planned 2026-10-24 · fits one sitting (cut point below)

## Goal
Agents see only public information. Any agent can sit in any seat and play a stored deal. All six
configs are sealed and hash-checked. A paired seat-rotation eval returns the mean per-deal
difference and a 95% bootstrap CI.

## Decisions this plan builds on (settled 2026-10-24; decision-log entries offered)
- **Observation.** An agent sees its own hand and seat, the table play and who made it, the passed
  flags, cards left per seat, the finish order, the opening card, the deck count, and the full
  public history of (seat, action). It never sees other hands or the aside. Agents receive only
  this, never the `HandState`.
- **Sealed deals are stored as card order, not seeds.** `deal` uses `rng.shuffle`. The Python docs
  guarantee only `random()` across versions, not `shuffle` (library:
  `python-docs-random-reproducibility`). A stored card order replays on any Python.
- **Order.** `harness` comes before `baselines`, so the deals are sealed before any heuristic work.
  The M1 confirm gets its N from a dev-deal pilot σ (`baselines` plan), not from a default count
  (library: `colas-2018-how-many-random-seeds`, `burch-2017-aivat-variance-reduction`).

## Design
- **Rebuilding a hand from stored cards reuses the engine.** `deal` splits into the shuffle and
  `deal_from_order(deck_order, num_players)`, which slices the hands exactly as `deal` does now. A
  sealed deal is its deck order. It decodes through the same code path as a live deal, so the two
  can't drift apart. `HandState(...)` and `find_opening` already take fixed hands.
- **Line format.** One deal per line: the deck order as two-hex-digit indices into
  `build_deck(num_decks)`. That's 104 characters for 1 deck and 208 for 2. It's readable with a
  short decoder and has no dependency on how Python prints cards.
- **Hash.** The sha256 of the deals file goes in a file beside it. `load_sealed` recomputes the
  hash and raises on a mismatch. A changed card means a changed hash.
- **Seat rotations and the paired difference.** A format is the set of seats the test agent holds:
  `(0,)` is 1v3, `(0, 1)` 2v2 adjacent, `(0, 2)` 2v2 opposite, `(0, 1, 2)` 3v1. Rotating the set
  over every seat plays each deal once per rotation. The paired comparison is "test agent in those
  seats" vs "field agent in those same seats". The all-field table never needs to be played:
  averaged over all rotations, an all-field table gives each seat exactly 3 / num_players points,
  because every hand's points sum to 3. So the per-deal difference = (mean over rotations of the
  test agent's total points) − (seats held × 3 / num_players). That is the exact paired difference,
  at half the games.
- **Agent rng is separate from the deal.** Each (deal, rotation) gets
  `random.Random(f"{seed}:{deal_index}:{rotation}")`. String seeds go through sha512 inside
  `random`, so they don't depend on `PYTHONHASHSEED`. The same deal therefore replays under any
  agents.
- **Bootstrap.** Percentile 95% CI over per-deal differences, 10,000 resamples, using stdlib
  `rng.choices`. The CI goes on deals, never on seeds (library:
  `agarwal-2021-rl-statistical-precipice`). `# ponytail:` pure-Python resampling; switch to numpy
  if N × resamples gets slow. numpy arrives with torch at M3.
- **Sealed cap.** 50,000 deals per config, about 47 MB of tracked text across six configs
  (decision log 2026-10-24, "Sealed cap is 50,000 deals for every config"). All six are sealed at
  one time in piece 6.

## Pieces
One piece per turn. Claude writes each; Nate checkpoints it.

**Agents see only public information.**
1. `Observation` (NamedTuple) and `observe(state, history)` in `game.py`. Copies, so an agent
   can't edit the state.
2. `play_out(state, agents, rng)` → (trace, points): one agent per seat, called as
   `agent(observation, actions, rng)`. `play_hand(num_players, rng, agent)` becomes `new_hand` +
   `play_out` with that agent in every seat, so the 392 existing tests keep passing unchanged.
3. New `src/stacker/agents.py` with `random_agent`. `tests/helpers.choose_random` goes away and the
   tests import it from there.

**Sealed deals.**
4. `deal_from_order(deck_order, num_players)` split out of `deal`; `encode_deck` / `decode_deck`
   for the hex line format.
5. New `src/stacker/sealed.py`: `write_sealed(config_name, deck_orders)` and
   `load_sealed(config_name)` (sha256 check; raises on a mismatch).
6. `scripts/seal_deals.py`: seals all six configs into `data/sealed-deals/<config>/` (names like
   `4p1d`), with the seal seed recorded in the script. Run once. Its output is tracked and is never
   used for exploration.

**Paired evaluation.**
7. New `src/stacker/evaluate.py`: `rotation_scores(deck_order, num_players, test_agent,
   field_agent, test_seats, seed, deal_index)` → the test agent's points in each rotation.
8. `paired_differences(deck_orders, ...)` → one per-deal difference each (formula above).
9. `bootstrap_ci(values, rng)` → (mean, low, high).
10. `scripts/evaluate_agents.py`: dev or sealed deals, agents by name, format, seed → per-deal
    CSV + summary in `results/<slug>/`. Dev deals are regenerated from seeds ≥ 10. Sealed deals
    load only behind an explicit `--confirm` flag.

**Tests and the stage check.**
11. Tests `tests/test_harness.py` (cases below), then the mutation check.

**Cut point:** if the sitting runs long, stop after piece 6. Sealing is the time-sensitive part.
Pieces 7–11 carry to the next session.

## Check that fails if the code is wrong
`.venv/bin/pytest -q` is green, including:
- **Observation hides hands:** swap a card between two opponents' hands → the observation for the
  seat to act is unchanged. Change that seat's own hand → it changes.
- **Agents get only the observation:** an agent that inspects its first argument never gets a
  `HandState`.
- **Seal round-trip:** each sealed deal decodes to hands + aside that conserve the deck, with the
  same leader as `find_opening`.
- **Seal tamper:** flip one card in a copy of a sealed file → `load_sealed` raises.
- **Exact zero:** the same deterministic agent (first legal action) as test and field → every
  per-deal difference is exactly 0, in every format.
- **Bootstrap:** constant input → CI of zero width at that value. Random vs random 1v3 on 200 dev
  deals → the CI covers 0.
- **Replay:** the same seed and deal → identical per-deal differences twice.

Then, on a scratch copy, one break at a time. Each must turn the suite red:
1. `observe` leaks the other hands;
2. `rotation_scores` plays seat 0 only;
3. `load_sealed` skips the hash check;
4. `paired_differences` subtracts 3 / num_players once instead of once per seat held.

## Budget
Sealing: seconds. Tests: random-vs-random over 200 dev deals × 4 rotations should run in seconds.
If the suite goes past 30 s, cut the deal count and say so here. No long runs in this stage.

## Outcome
**Pass, 2026-10-24.** `.venv/bin/pytest -q` → 443 passed (~8 s, under the 30 s budget; no deal-count
cut). Mutation check (`scratch/mutation_run.py`): baseline 443 passed, all 14 breaks red (4 harness +
10 from engine_rules and engine_play, re-run on the current code). Tracker steps for `harness` ready
for Nate to tick.

Built: `game.py` (`Observation`, `observe`, `play_out`; `play_hand` now `new_hand` + `play_out`),
`agents.py` (`random_agent`), `cards.py` (`deal_from_order`), `sealed.py` (`encode_deck`,
`decode_deck`, `config_name`, `write_sealed`, `load_sealed`), `scripts/seal_deals.py` (run once:
6 configs × 50,000 deals in `data/sealed-deals/`), `evaluate.py` (`rotated_seats`,
`rotation_scores`, `paired_differences`, `bootstrap_ci`), `scripts/evaluate_agents.py`
(`select_deals`, `git_state`, `main`), `tests/test_harness.py` (51 tests).

Changes from the plan:
- `rotated_seats` split out of `rotation_scores` (Nate's call). It refuses an empty, repeated or
  out-of-range seat set and a format with no field seat.
- The output JSON records `uncommitted_changes` beside the commit, so a hash alone never claims
  code that did not run.
- Seal tests seal into a temporary folder: decoding a real 50,000-deal 2-deck set took 98 s (laptop
  under heavy load, so not a clean number). One extra test hashes each real `deals.txt` without
  decoding it. The round-trip test checks the loaded orders equal the written ones instead of
  "same leader as `find_opening`", which `deal_from_order` already calls and so could not fail.
- Smoke result (seeded, reproduced by `test_bootstrap_random_vs_random_covers_zero`): random vs
  random, 4p 1v3, 200 dev deals, seed 10 → mean +0.039, 95% CI [−0.019, +0.096].

### Mutation table (harness breaks)
| Break | Result | Caught by |
|---|---|---|
| `observe` leaks other hands | 6 failed | test_observation_hides_other_hands (every config) |
| `rotation_scores` plays rotation 0 only | 24 failed | test_same_agent_gives_exactly_zero (all 23 cases), test_bootstrap_random_vs_random_covers_zero |
| `load_sealed` skips the hash check | 1 failed | test_seal_tamper_raises |
| field share subtracted once, not per seat held | 17 failed | test_same_agent_gives_exactly_zero, the 17 multi-seat cases only (1v3 is unaffected, as expected) |

Engine breaks on the current code: all 10 still red, same tests as the engine_play table (counts
grew with the new tests; "pass does not lock" still hangs → 60 s timeout → red).
Script change: `data/` is symlinked into the scratch copy so the real-set hash test runs there.
