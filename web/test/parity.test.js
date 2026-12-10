// Replays every Python-exported hand through the JS engine. Fails on the first difference in a
// legal-move list (content and order), a post-move state, a greedy pick, or the final points.
// Fixtures come from scripts/export_web_fixtures.py.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { greedyAgent } from "../engine/agents.js";
import { CONFIGS, buildDeck, card, cardText, dealFromOrder, deckOf, rankOf, suitOf } from "../engine/cards.js";
import { PASS, applyAction, legalActions, makeState, observe, points } from "../engine/game.js";
import { beats, classify } from "../engine/patterns.js";

const load = (name) => JSON.parse(readFileSync(new URL(`../fixtures/${name}`, import.meta.url)));
const actionJson = (action) => (action === PASS ? PASS : action.cards);
const patternJson = (p) => p && { kind: p.kind, group_size: p.groupSize, num_ranks: p.numRanks, top_card: p.topCard };
const fromJson = (p) => ({ kind: p.kind, groupSize: p.group_size, numRanks: p.num_ranks, topCard: p.top_card });

function publicState(state) {
  return {
    turn: state.turn,
    table: state.table === null ? null : state.table.cards,
    table_seat: state.tableSeat,
    passed: state.passed,
    finish_order: state.finishOrder,
    cards_left: state.hands.map((hand) => hand.length),
    opening_card: state.openingCard,
  };
}

for (const numPlayers of Object.keys(CONFIGS).map(Number)) {
  test(`${numPlayers} players: every hand replays exactly`, () => {
    const { hands } = load(`hands_${numPlayers}p.json`);
    assert.ok(hands.length >= 50, `need 50+ hands, got ${hands.length}`);
    let decisions = 0;
    let greedyHands = 0;
    for (const hand of hands) {
      const where = `seed ${hand.seed}`;
      const dealt = dealFromOrder(hand.deck_order, numPlayers);
      const state = makeState({ ...dealt, numDecks: CONFIGS[numPlayers].numDecks });
      state.placePoints = [2, 1]; // Python scores 2-1 at every size; the web's 2-deck 3-2-1 is a house rule
      const { hands: startHands, aside, ...startPublic } = hand.start;
      assert.deepEqual(state.hands, startHands, `${where}: dealt hands`);
      assert.deepEqual(state.aside, aside, `${where}: aside`);
      assert.deepEqual(publicState(state), startPublic, `${where}: start state`);

      const history = [];
      hand.steps.forEach((step, index) => {
        const at = `${where} step ${index}`;
        assert.equal(state.turn, step.seat, `${at}: seat to act`);
        const actions = legalActions(state);
        assert.deepEqual(actions.map(actionJson), step.legal, `${at}: legal actions`);
        const greedyPick = greedyAgent.act(observe(state, history), actions);
        assert.equal(actions.indexOf(greedyPick), step.greedy, `${at}: greedy pick`);
        history.push({ seat: step.seat, action: actions[step.pick] });
        applyAction(state, actions[step.pick]);
        assert.deepEqual(publicState(state), step.after, `${at}: state after move`);
        decisions++;
      });
      assert.equal(state.turn, null, `${where}: hand is over`);
      assert.deepEqual(state.hands, hand.end_hands, `${where}: cards left in each hand`);
      assert.deepEqual(points(state), hand.points, `${where}: points`);
      if (hand.agent === "greedy") greedyHands++;
    }
    assert.ok(greedyHands >= 20, "need greedy-vs-greedy hands");
    console.log(`  ${numPlayers}p: ${hands.length} hands, ${decisions} decisions, 0 mismatches`);
  });
}

for (const numDecks of [1, 2]) {
  test(`${numDecks} deck(s): classify and beats cases`, () => {
    const cases = load(`cases_${numDecks}d.json`);
    assert.deepEqual(buildDeck(numDecks), cases.deck.map((c) => c.id), "buildDeck");
    for (const c of cases.deck) {
      assert.equal(card(c.rank, c.suit, c.deck), c.id, `card(${c.rank},${c.suit},${c.deck})`);
      assert.deepEqual([rankOf(c.id), suitOf(c.id), deckOf(c.id)], [c.rank, c.suit, c.deck], `fields of ${c.id}`);
      assert.equal(cardText(c.id), c.text, `name of ${c.id}`);
    }
    for (const c of cases.classify)
      assert.deepEqual(patternJson(classify(c.cards, numDecks, c.leading)), c.pattern, `classify ${c.cards} leading=${c.leading}`);
    for (const c of cases.beats)
      assert.equal(beats(fromJson(c.new), fromJson(c.previous)), c.beats, `beats ${JSON.stringify(c)}`);
    console.log(`  ${numDecks}d: ${cases.classify.length} classify, ${cases.beats.length} beats, 0 mismatches`);
  });
}
