// The "by combos" hand order (client/hand-sort.js).
import assert from "node:assert/strict";
import { test } from "node:test";

import { groupHand } from "../client/hand-sort.js";
import { card, rankOf } from "../engine/cards.js";

const R = { 3: 0, 4: 1, 5: 2, 6: 3, 7: 4, 8: 5, 9: 6, 10: 7, J: 8, Q: 9, K: 10, A: 11, 2: 12 };
const ranks = (g) => g.map(rankOf);

// catches: cards dropped or duplicated, runs not first, sets in the wrong order, singles not last, a 2-rank "run".
test("hand sort: runs, then pairs, triples, bigger sets, singles; same cards", () => {
  const hand = [card(R[3], 0), card(R[4], 1), card(R[5], 2), card(R[6], 0), card(R[9], 0), card(R[9], 1),
    card(R.K, 0), card(R.K, 1), card(R.K, 2), card(R[2], 3), card(R.J, 0), card(R.Q, 3), card(R.A, 0)];
  const groups = groupHand(hand);
  assert.deepEqual(groups.flat().sort((a, b) => a - b), [...hand].sort((a, b) => a - b), "same cards");
  // The longer run goes first; the run takes one K, so the other two Ks stay a pair.
  assert.deepEqual(groups.map(ranks), [[R.J, R.Q, R.K, R.A, R[2]], [R[3], R[4], R[5], R[6]], [R[9], R[9]], [R.K, R.K]]);
});

test("hand sort: no run when nothing is 3 in a row; pairs before triples before singles", () => {
  const hand = [card(R[3], 0), card(R[3], 1), card(R[3], 2), card(R[5], 0), card(R[5], 1), card(R[8], 0), card(R[10], 0)];
  assert.deepEqual(groupHand(hand).map(ranks), [[R[5], R[5]], [R[3], R[3], R[3]], [R[8]], [R[10]]]);
  assert.deepEqual(groupHand([]), []);
});

// catches: "sets" mode not taking sets first, a run stealing a card from a pair, cards dropped, singles not last.
test("hand sort, sets first: pairs, triples, then runs from the leftovers, then singles; same cards", () => {
  const hand = [card(R[3], 0), card(R[4], 1), card(R[5], 2), card(R[6], 0), card(R[9], 0), card(R[9], 1),
    card(R.K, 0), card(R.K, 1), card(R.K, 2), card(R[2], 3), card(R.J, 0), card(R.Q, 3), card(R.A, 0)];
  const groups = groupHand(hand, "sets");
  assert.deepEqual(groups.flat().sort((a, b) => a - b), [...hand].sort((a, b) => a - b), "same cards");
  // The Ks stay a triple, so J-Q-K-A-2 can't run; J Q A 2 are singles.
  assert.deepEqual(groups.map(ranks), [[R[9], R[9]], [R.K, R.K, R.K], [R[3], R[4], R[5], R[6]], [R.J], [R.Q], [R.A], [R[2]]]);
  assert.deepEqual(groupHand(hand, "runs"), groupHand(hand), "runs is the default");
});
