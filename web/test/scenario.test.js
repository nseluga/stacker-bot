import assert from "node:assert/strict";
import { test } from "node:test";

import { card } from "../engine/cards.js";
import { applyAction, legalActions } from "../engine/game.js";
import { decodeScenario, encodeScenario, scenarioState, validateScenario } from "../engine/scenario.js";

// 4 players, seat 1 played a pair of 5s, seat 2 to act.
const base = () => ({
  numPlayers: 4,
  hands: [[card(0, 0), card(1, 0)], [card(9, 0)], [card(4, 0), card(4, 1), card(8, 2)], [card(12, 3)]],
  turn: 2,
  table: [card(2, 0), card(2, 1)],
  tableSeat: 1,
  passed: [false, false, false, false],
  finishOrder: [],
  openingCard: null,
});

test("a valid scenario survives the URL and plays", () => {
  const scenario = decodeScenario(encodeScenario(base()));
  assert.deepEqual(scenario, base());
  assert.deepEqual(validateScenario(scenario), []);
  const state = scenarioState(scenario);
  const actions = legalActions(state);
  assert.deepEqual(actions.map((a) => a.cards ?? a), [[card(4, 0), card(4, 1)], "pass"]);
  applyAction(state, actions[0]);
  assert.equal(state.turn, 3);
});

test("invalid scenarios are refused", () => {
  const bad = (change, word) => {
    const scenario = base();
    change(scenario);
    const problems = validateScenario(scenario);
    assert.ok(problems.some((p) => p.includes(word)), `${word}: got ${JSON.stringify(problems)}`);
    assert.throws(() => scenarioState(scenario));
  };
  bad((s) => s.hands[0].push(card(9, 0)), "placed twice"); // same card in two hands, 1 deck
  bad((s) => s.hands[0].push(card(9, 0, 0)), "not in a 1-deck"); // a bad copy needs 2 decks
  bad((s) => (s.table = [card(2, 0), card(3, 1)]), "not a legal play");
  bad((s) => (s.turn = 1), "cannot be the seat to act");
  bad((s) => (s.hands[3] = []), "not marked as out");
  bad((s) => (s.numPlayers = 9), "3 to 8");
  bad((s) => (s.passed[2] = true), "already passed");
});
