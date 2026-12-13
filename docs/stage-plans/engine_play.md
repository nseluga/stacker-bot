# Stage plan — `engine_play`

Milestone: M0 `engine`, second half (session shorthand M0b) · planned 2026-10-23 · fits one sitting
(cut point below)

## Goal
In any config, a full hand plays to 2nd place using only legal moves. Every move is listed
completely, a hand replays exactly from its seed, and the rules suite covers every rule in the Doc.

## Rules confirmed with Nate, 2026-10-23 (these win over the Doc and plan §2)
- **Bombs can lead**, including on the opening play (3333 holding 3♠ with 1 deck). The other
  players then need a higher bomb.
- **Last card ends a round:** a player plays their last card and everyone still in passes. The next
  seat around the table, starting after the player who went out, that still holds cards leads the
  next round. Passes reset as at any new round. If someone beats that last play, the round goes on.
- **The hand ends the instant the 2nd player goes out.** Points 2 / 1 / 0. There is no match loop.
  Each hand is a fresh deal, so match score matters only if an agent could see it, and no milestone
  asks for that.
- **Score vs reward:** the engine reports the real 2/1/0 and the finishing order. The training
  reward is an M3 question (plan §6). Evaluation always uses real points (frozen rule 4).

## Design
- **Moves are generated rank by rank, not by testing every subset.** Trying all subsets of a 17-card
  hand means 131k checks per decision, which is too slow for the hand loop. The fast generator:
  - group the hand by rank;
  - emit every one-rank group (sets and bombs);
  - emit every run of 3+ consecutive ranks at each group size, picking any `g` copies at each rank
    (`itertools.combinations` and `product`);
  - add 6-7 when leading.
  `classify` and `beats` from `patterns.py` then filter the list. A slow brute-force version (all
  subsets → classify) lives only in the tests as the reference, and the two must agree exactly.
- **Every distinct card set is its own move.** Suits and deck copies change the top card and what is
  left in the hand. Collapsing equivalent moves is an M3 action-representation question, not an
  engine one.
- **Passing lives in the game loop**, not in the move list. A pass is allowed only when a play is
  on the table, so the round leader cannot pass. A seat that passed is skipped for the rest of the
  round, so it can never be asked to bomb.
- **Turn order** is seat + 1 around the table. Seats that are finished, or have passed this round,
  are skipped.
- **Round end:** after an action, look for the next seat that still has cards and has not passed. If
  there is none, or the search comes back to the player who made the last play, the round is over.
  That player leads the next round if they still hold cards. Otherwise the next seat with cards
  after them leads.
- **Randomness:** `play_hand` takes the caller's `random.Random`, the same one `deal` uses. The
  agent's choice reads only that rng. The only dicts are keyed by integers and nothing iterates over
  strings, so Python's hash seed cannot change a trace.

## Pieces
Grouped by tracker step. Each step's tracker check is its done-when. One piece per turn.

**Tracker: Legal-move enumeration.** Check: on a fixed 13-card hand the enumerated set matches a
hand-counted list; every opening move contains the lowest card. New file `src/stacker/moves.py`.
1. `cards_by_rank(hand)` and `one_rank_plays(hand)`: every single, pair, triple, quad and bigger group.
2. `run_plays(hand, leading)`: every run and multi-run, including bomb-sized groups and 6-7 on lead.
3. `Play` type (cards, pattern) and `legal_plays(hand, num_decks, previous, opening_card)`: classify
   each candidate, keep the ones that contain the opening card (first play only) and beat `previous`.
4. Tests `tests/test_moves.py`, plus `brute_force_plays` in `tests/helpers.py`:
   - generator == brute force on a fixed 1-deck 13-card hand (leading, following a pair, following
     a run, following a bomb);
   - the same on a 2-deck 14-card hand with a 5-of-a-kind;
   - one small hand counted by hand;
   - every opening move contains the opening card.

**Tracker: Hand loop to 2nd place.** Check: random-vs-random completes a full hand in every config
with no illegal move. New file `src/stacker/game.py`.
5. `HandState` (hands, num_decks, turn, last play and its seat, passed flags, finish order, opening
   card) and `new_hand(num_players, rng)`. The constructor takes fixed hands, so tests can set up
   exact positions.
6. `legal_actions(state)`: `legal_plays` plus `PASS` when a play is on the table.
7. `next_seat(state, after_seat)`: the next seat with cards that has not passed, or None.
8. `apply_action(state, action)`: the pass lock, removing played cards, going out, round end, the
   new leader, and stopping at 2nd out. If it grows past one readable function, `start_new_round`
   splits out as its own piece.
9. `points(state)` and `play_hand(num_players, rng, choose_action)` → (trace, points). The trace is
   a list of (seat, action). `choose_random` goes in `tests/helpers.py`; real agents are M1.
10. Tests `tests/test_game.py`:
    - random-vs-random, seeds 10–59 × six configs. After every step check:
      - the action was in `legal_actions`;
      - cards are conserved (hands + played + aside = deck);
      - the hand ends with 2 finishers, and the points are one 2, one 1, the rest 0.
    - scripted positions:
      - the leader can't pass;
      - a passed seat is skipped even when it holds a bomb;
      - the round winner leads next;
      - after a last card that nobody beats, the next seat with cards leads;
      - the hand stops at the 2nd player out;
      - the opening play must include the opening card;
      - a bomb can lead.

**Tracker: Deterministic replay.** Check: same seed → identical trace twice; different seed →
different trace.
11. Tests `tests/test_replay.py`, one per config. No new engine code is expected. A determinism leak,
    if one shows up, gets fixed as its own piece.

**Tracker: Rules test suite.** Check: pytest green; a deliberately broken rule makes it red.
12. Coverage pass: a table maps every Doc line and every "Rules confirmed" item (both stages) to
    the tests that cover it. Missing tests are added one per turn. The table goes in Outcome.
13. Mutation check: extend `scratch/mutation_run.py` with the engine_play breaks below.

**Cut point:** if the sitting runs long, stop after piece 10 (tracker step 7). Pieces 11–13 carry
to the next session.

## Check that fails if the code is wrong
`.venv/bin/pytest -q` is green. Then, on a scratch copy, break one rule at a time; each break must
turn the suite red:
1. the leader may pass;
2. a pass does not lock the seat;
3. the opening play need not include the opening card;
4. after a last card nobody beats, the lead goes to the player who went out's previous seat;
5. the hand continues past 2nd out;
6. `run_plays` drops multi-runs whose groups are bomb-sized.

## Budget
None. Random-vs-random over 300 hands should run in seconds. If the suite passes 30 s, cut the
seed range and say so here.

## Outcome
**Pass, 2026-10-23.** `.venv/bin/pytest -q` → 392 passed (~5–8 s, under the 30 s budget; no seed
cut). Mutation check (`scratch/mutation_run.py`): baseline 392 passed, all 10 breaks red. Tracker
steps 8–9 ready for Nate to tick.

Built: `src/stacker/moves.py` (cards_by_rank, one_rank_plays, picks_across_ranks, run_plays, Play,
legal_plays), `src/stacker/game.py` (PASS, HandState, new_hand, legal_actions, next_seat,
apply_action, points, play_hand), `tests/test_moves.py`, `tests/test_game.py`,
`tests/test_replay.py`, `brute_force_plays` and `choose_random` in `tests/helpers.py`. No
`start_new_round` split was needed. No determinism leak showed up in piece 11.

Bug found while building: piece 8 first assumed `next_seat(state, table_seat)` returns the winner,
but `next_seat` checks its start seat last. Fixed with an explicit winner check before the walk.

### Mutation table
| Break | Result | Caught by |
|---|---|---|
| A-2-3 wrap (engine_rules) | 71 failed | sweep, brute-force 2-deck, test_wrap_past_two_is_rejected |
| 6-7 when not leading (engine_rules) | 46 failed | sweep, brute-force 1-deck, test_six_seven_is_rejected_when_not_leading |
| 2-deck quad is a bomb (engine_rules) | 2 failed | test_quad_is_a_normal_pattern_with_two_decks, test_quad_is_a_set_with_two_decks |
| good copy below bad (engine_rules) | 157 failed | ordering, opening, top-card, sweep |
| leader may pass | 312 failed | sweep, test_leader_cannot_pass, opening, replay |
| pass does not lock | suite hung (60 s timeout → red) | run alone, test_passed_seat_is_skipped_even_holding_a_bomb and test_unbeaten_last_card_passes_the_lead_to_the_next_seat_with_cards fail cleanly |
| opening card not required | 301 failed | sweep, test_opening_play_must_include_opening_card |
| last-card lead goes to previous seat | 1 failed | test_unbeaten_last_card_passes_the_lead_to_the_next_seat_with_cards |
| hand goes past 2nd out | 314 failed | sweep, test_hand_stops_at_second_player_out, replay |
| drop bomb-sized multi-runs | 1 failed | test_generator_lists_multi_runs_of_bomb_sized_groups (added in piece 12) |

Mutation-script fixes: each break runs on a fresh copy with `PYTHONDONTWRITEBYTECODE=1` (stale
`.pyc` files with the same size and mtime second survived between breaks and showed the wrong
failure), and a 60 s per-break timeout counts a hang as caught.

### Coverage table (Doc lines and "Rules confirmed" items → tests)
| Rule | Tests |
|---|---|
| 3♠ starts | test_leader_holds_lowest_dealt_card, opening tests |
| 3♠ aside → next lowest leads | test_lead_falls_to_next_card_when_three_of_spades_is_aside |
| 2 decks: the lowest copy leads (Rules confirmed: bad copy) | test_bad_copy_leads_over_good_copy |
| patterns; no full houses | test_single_pair_triple_are_sets, test_full_house_is_rejected (added) |
| runs of 3+ | test_three_consecutive_ranks_are_a_run, test_full_thirteen_card_run_is_legal |
| no wraps | test_wrap_past_two_is_rejected |
| K-A-2 allowed | test_run_may_end_king_ace_two, test_multi_run_may_end_king_ace_two |
| 6-7 on lead | test_six_seven_* tests, test_three_rank_run_topped_above_the_seven_beats_six_seven, test_pair_six_seven_needs_a_three_rank_pair_run, test_longer_run_does_not_beat_six_seven |
| no other 2-rank runs | test_two_ranks_other_than_six_seven_are_rejected_even_when_leading |
| multi-runs: equal groups | test_uneven_groups_are_rejected, test_pairs_of_consecutive_ranks_are_a_multi_run, test_triples_of_consecutive_ranks_are_a_multi_run (added) |
| match the group count | test_multi_run_must_match_group_size |
| same pattern, higher | test_set_must_match_size, test_run_must_match_length, test_set_and_run_of_same_card_count_do_not_beat_each_other |
| suit breaks rank ties | test_rank_outranks_suit, test_top_card_uses_suit |
| runs compare by highest card | test_run_decided_by_highest_card |
| pass; locked after passing | sweep PASS check, test_passed_seat_is_skipped_even_holding_a_bomb |
| round winner leads | test_round_winner_leads_next |
| 1st out wins; 2 / 1 / 0 | test_hand_stops_at_second_player_out, sweep end checks |
| rank order | test_cards |
| 1 deck: 3333 beats 2♥; a bomb beats any pattern | test_quad_beats_any_non_bomb_with_one_deck |
| AAAA only beaten by 2222 | test_ace_quad_loses_only_to_two_quad, test_no_non_bomb_beats_a_quad_with_one_deck |
| no bomb after a pass | test_passed_seat_is_skipped_even_holding_a_bomb |
| 2 decks: 5+ of a kind are bombs | test_five_and_eight_of_a_kind_are_bombs_with_two_decks |
| 2 decks: a quad is a normal set | test_quad_is_a_normal_pattern_with_two_decks, test_same_rank_quads_go_by_top_card_with_two_decks |
| bigger bomb wins; same size by rank | test_bigger_bomb_beats_smaller_bomb_with_two_decks, test_same_size_bombs_go_by_rank_with_two_decks |
| configs and deal sizes | test_hand_and_aside_sizes_match_config |
| good copy beats bad | test_good_copy_beats_bad_copy (cards and beats) |
| last card: next seat with cards leads | test_unbeaten_last_card_passes_the_lead_to_the_next_seat_with_cards, test_beaten_last_card_keeps_the_round_going |
| bombs can lead, incl. the opening | test_bomb_can_lead_the_opening_and_only_a_higher_bomb_answers |
| bomb-sized groups in a multi-run | test_quads_in_a_multi_run…, test_bomb_sized_groups_in_a_multi_run_with_two_decks, test_generator_lists_multi_runs_of_bomb_sized_groups (added) |
| replay from a seed | tests/test_replay.py (same seed, different seed, across processes and hash seeds) |
| play to 6 | N/A: no match loop (Rules confirmed) |
| no instant wins | N/A: nothing to build |

Gaps found by the coverage pass and filled: full house rejected, triple multi-run, generator
emitting bomb-sized multi-runs. The last was a real hole: its mutation was caught only by the
new test.

