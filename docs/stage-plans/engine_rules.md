# Stage plan — `engine_rules`

Milestone: M0 `engine`, first half (session shorthand M0a; `engine_play` is M0b) · planned 2026-10-22 · fits one sitting

## Goal
Cards, dealing for all six configs, pattern recognition and beat comparison exist, and a pytest
rules suite covers every rule they implement.

## Rules confirmed with Nate, 2026-10-22 (these win over the Doc and plan §2)
- **6-7 on lead** works at every group size: 6 7, 66 77, 666 777, 6666 7777. Each counts as the
  matching 3-rank run or multi-run (5-6-7 at that group size). Followers need a 3-rank run at the
  same group size whose top card beats the 7.
- **Multi-runs may end K-A-2** (KK AA 22), like runs. Wrap past 2 (A-2-3) is illegal.
- **Bomb-sized groups inside a multi-run.** With 1 deck, 3333 4444 5555 is a legal multi-run, and
  each quad in it is also a bomb on its own. With 2 decks, the same holds for groups of 5+
  (55555 66666 77777 is a legal multi-run; each group alone is a bomb).
- **Opening with 2 decks:** the bad copy of the lowest card goes first (Nate, 2026-10-22; overrides the
  Doc's good-copy line). Since bad < good in card order, the leader is simply the holder of the lowest dealt card.
- **A pass locks the seat** for the rest of the round, bombs included. (Enforced in `engine_play`.)

## Design
- **Card** = named tuple `(rank, suit, deck)`. Rank index 0–12 for 3…2, suit index 0–3 for ♠ ♣ ♦ ♥,
  deck 1 = good, 0 = bad. With 1 deck every card is good. Python compares tuples left to right, so
  the full card order (rank, suit, deck) comes free. A wrap such as A-2-3 is not consecutive in
  rank index (11, 12, 0), so the run check rejects it with no special case.
- **Pattern** = named tuple `(kind, group_size, num_ranks, top_card)`.
  - `set` is one rank: single, pair, triple, or a quad with 2 decks.
  - `run` is 3+ consecutive ranks at one group size. A plain run has group size 1 and a multi-run
    has 2+, so one kind covers both.
  - `bomb` is a quad with 1 deck, or 5–8 of a kind with 2 decks.
  - `top_card` is the highest card in the play. 6-7 on lead is a `run` with `num_ranks = 3`.
- **The deck count only matters in `classify`.** It decides whether a group is a set or a bomb.
  `beats` reads only the two patterns.
- **The opening leader** is the holder of `min()` over all dealt cards. With 2 decks the bad copy
  sorts lower, so it leads, as ruled above. If that card is aside, the next lowest dealt card leads.
  `deal` returns the leader and the opening card, which `engine_play` needs: the opening play must
  include that card.
- **Randomness**: `deal` takes a `random.Random` built from a seed. `engine_play` reuses this for
  deterministic replay.

## Pieces
Grouped by tracker step (M0 rail, https://claude.ai/artifact/1ns4oafUytsgLv6i6815rH). Each step's
tracker check is its done-when. Claude writes each piece in order, one per turn: plan agreed, then
code, then a checkpoint Nate runs. Nate ticks the tracker step when its last piece passes.

**Tracker: Card and ordering.** Check: 3♠ sorts lowest; with 2 decks, good 2♥ sorts highest and good 3♠ beats bad 3♠.
1. `Card` type, rank/suit/deck constants, readable `str` (`3♠`, a bad copy as `3♠'`). File `src/stacker/cards.py`.
2. `parse_cards("3s 4s 5h'")` test helper; `'` marks a bad copy. File `tests/helpers.py`.
3. Ordering tests. File `tests/test_cards.py`.

**Tracker: Deal for all six configs.** Check: card counts 17+1 / 13 / 10+2 / 17+2 / 14+6 / 13; with 3♠ aside, 3♣'s holder leads.
4. `build_deck(num_decks)`: 52 or 104 cards.
5. `find_opening(hands)`: returns the leader seat and the opening card (lowest dealt card). Split out of
   `deal` so tests can hand it fixed hands, e.g. 3♠ aside.
6. `CONFIGS` table and `deal(num_players, rng)`: returns hands, aside, leader seat, opening card.
7. Deal tests: counts for all six configs, leader with 3♠ aside, bad 3♠ leads with 2 decks.

**Tracker: Pattern recognition.** Check: tests reject 2-rank runs other than 6-7 on lead, the A-2-3 wrap, and 3333 4444 5555 as a single bomb.
8. `classify(cards, num_decks, leading)`: returns a `Pattern` or `None`. File `src/stacker/patterns.py`.
   If it grows past one readable function, it splits into `classify_set` and `classify_run` as its own piece.
9. Pattern tests: every rule above and in the Doc, positive and negative. File `tests/test_patterns.py`.

**Tracker: Beat comparison.** Check: a 1-deck quad beats any run; only a higher quad beats it; with 2 decks a quad is a normal pattern.
10. `beats(new, previous)`: returns a bool. File `patterns.py`.
11. Beat tests, including the Doc examples (3333 beats 2♥; AAAA loses only to 2222).

**Not in this stage:** legal-move enumeration, the hand loop, deterministic replay, and the full
rules suite (`engine_play`).

## Check that fails if the code is wrong
`pytest tests/ -q` is green. Then Claude breaks one rule at a time on a scratch copy and runs the
suite each time:
1. allow the A-2-3 wrap,
2. allow a 6-7 when not leading,
3. make a 2-deck quad a bomb,
4. swap the deck order so good sorts below bad.

Each break must turn the suite red. Any break that stays green means a test is missing, and the
missing test is added before the stage closes.

## Budget
None. Nothing in this stage runs over a minute.

## Outcome
**Pass** (2026-10-23; built across the 2026-10-22/23 session). All 11 pieces written, `pytest -q`: 52 passed.
Mutation check (`scratch/mutation_run.py`, scratch copy under `scratch/mutation/`), each break turned the suite red:

| Break | Result | Caught by |
|---|---|---|
| allow A-2-3 wrap | 1 failed | test_wrap_past_two_is_rejected |
| allow 6-7 when not leading | 1 failed | test_six_seven_is_rejected_when_not_leading |
| 2-deck quad is a bomb | 2 failed | test_quad_is_a_set_with_two_decks, test_quad_is_a_normal_pattern_with_two_decks |
| good sorts below bad | 9 failed | ordering, opening, top-card, same-rank-quad tests |

No missing tests found.
