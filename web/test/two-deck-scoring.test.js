// Web house rule: two decks score 3-2-1 and the hand runs until three are out; one deck stays 2-1.
import assert from "node:assert/strict";
import test from "node:test";
import { applyAction, legalActions, newHand, placePoints, points } from "../engine/game.js";
import { validateScenario } from "../engine/scenario.js";

// Plays a whole hand, always the first legal action.
function playOut(numPlayers, numDecks, seed) {
  let x = seed;
  const random = () => ((x = (x * 16807) % 2147483647) / 2147483647);
  const state = newHand(numPlayers, random, numDecks);
  while (state.turn !== null) applyAction(state, legalActions(state)[0]);
  return state;
}

test("two decks: hand ends at three out, 3-2-1; one deck: two out, 2-1", () => {
  for (const [n, d, places] of [[6, 2, [3, 2, 1]], [8, 2, [3, 2, 1]], [5, 2, [3, 2, 1]], [4, 1, [2, 1]], [8, 1, [2, 1]]]) {
    for (let seed = 1; seed <= 5; seed++) {
      const s = playOut(n, d, seed);
      assert.equal(s.finishOrder.length, places.length, `${n}p ${d}d seed ${seed}`);
      const pts = points(s);
      assert.deepEqual(s.finishOrder.map((seat) => pts[seat]), places);
      assert.equal(pts.reduce((a, b) => a + b, 0), places.reduce((a, b) => a + b, 0));
    }
  }
});

test("placePoints override (parity with Python) and scenario check use the deck count", () => {
  assert.deepEqual(placePoints({ numDecks: 2, placePoints: [2, 1] }), [2, 1]);
  const scen = { numPlayers: 6, hands: [[], [], [5], [9], [13], [17]], turn: 2, table: null, tableSeat: null,
    passed: Array(6).fill(false), finishOrder: [0, 1], openingCard: null };
  assert.ok(!validateScenario(scen).includes("the hand is already over"), "two out of a 2-deck hand is still live");
  assert.ok(validateScenario({ ...scen, hands: [[], [], [], [9], [13], [17]], turn: 3, finishOrder: [0, 1, 2] }).includes("the hand is already over"));
});
