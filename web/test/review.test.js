import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { CONFIGS } from "../engine/cards.js";
import { legalActions } from "../engine/game.js";
import { scenarioState, validateScenario } from "../engine/scenario.js";
import { positionScenario, replay } from "../client/review.js";

const wire = (a) => (a === "pass" ? a : [...a.cards].sort((x, y) => x - y));

function recordFrom(hand, numPlayers) {
  const s = hand.start;
  return {
    numPlayers,
    numDecks: CONFIGS[numPlayers].numDecks,
    hands: s.hands,
    aside: s.aside,
    start: { turn: s.turn, table: s.table, tableSeat: s.table_seat, passed: s.passed, finishOrder: s.finish_order, openingCard: s.opening_card },
    history: hand.steps.map((st) => ({ seat: st.seat, action: st.legal[st.pick] })),
  };
}

for (const file of ["hands_4p", "hands_8p"]) {
  test(`replay matches the ${file} fixture`, () => {
    const { hands, num_players } = JSON.parse(readFileSync(new URL(`../fixtures/${file}.json`, import.meta.url)));
    const hand = hands[0];
    const positions = replay(recordFrom(hand, num_players));
    assert.equal(positions.length, hand.steps.length);
    let checked = 0;
    positions.forEach((p, i) => {
      const step = hand.steps[i];
      assert.equal(p.seat, step.seat);
      assert.deepEqual(p.legal, step.legal);
      assert.deepEqual(p.action, step.legal[step.pick]);
      const scenario = positionScenario(p, num_players);
      if (validateScenario(scenario).length === 0) {
        assert.deepEqual(legalActions(scenarioState(scenario)).map(wire), step.legal, `move ${i + 1}`);
        checked++;
      }
    });
    assert.ok(checked >= positions.length / 2, `only ${checked} of ${positions.length} positions were valid scenarios`);
  });
}
