import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { after, test } from "node:test";
import WebSocket from "ws";

import { RANK_NAMES, SUIT_SYMBOLS, card, deal, rankOf } from "../engine/cards.js";
import { controlPrediction, handFacts, opponentQs } from "../server/control.js";
import { startServer } from "../server/index.js";
import { percentile } from "../server/strength.js";

const json = (rel) => JSON.parse(readFileSync(new URL(rel, import.meta.url), "utf8"));
const model = json("../control/control-4p.json");
// 30 research deals (hand_control branch, control_site.json): hand, all 12 inputs, prediction, score.
const parity = json("./control-parity.json");
const parse = (t) => card(RANK_NAMES.indexOf(t.slice(0, -1)), SUIT_SYMBOLS.indexOf(t.slice(-1)));
const FACTS = ["bombs", "triples", "pairs", "twos", "aces", "longest_run", "leads_first"];

test("control model: 12 paired terms and weights; ruler ascending, 1,001 points", () => {
  assert.equal(model.terms.length, 12);
  assert.equal(model.weights.length, 12);
  assert.equal(model.ruler.length, 1001);
  for (let i = 1; i < model.ruler.length; i++) assert.ok(model.ruler[i - 1] <= model.ruler[i], `ruler not ascending at ${i}`);
});

test("control parity: card facts, prediction and score match research on 30 deals", () => {
  assert.equal(parity.length, 30);
  for (const [i, c] of parity.entries()) {
    const hand = c.hand.map(parse);
    assert.equal(new Set(hand).size, 13, `case ${i}: hand parses`);
    const facts = handFacts(hand);
    for (const f of FACTS) assert.equal(facts[f], c.inputs[f], `case ${i}: ${f}`);
    const prediction = controlPrediction(c.inputs, model);
    assert.ok(Math.abs(prediction - c.prediction) <= 1e-12, `case ${i}: prediction ${prediction} vs ${c.prediction}`);
    assert.equal(percentile(prediction, model.ruler), c.score, `case ${i}: score`);
  }
});

test("handFacts: a quad is a bomb only; runs do not wrap from 2 to 3", () => {
  const h = (...spec) => spec.map(([r, s]) => card(RANK_NAMES.indexOf(r), s));
  const f = handFacts(h(["3", 0], ["3", 1], ["3", 2], ["3", 3], ["4", 0], ["4", 1], ["4", 2], ["5", 0], ["5", 1], ["A", 0], ["2", 0], ["2", 1], ["K", 0]));
  assert.deepEqual(f, { bombs: 1, triples: 1, pairs: 2, twos: 2, aces: 1, longest_run: 3, leads_first: 1 });
});

// act: first legal move. rank: value = 10 × seat + mean card rank, so each seat's Q is recognisable.
function fakeAgent() {
  const agent = {
    calls: 0,
    ranked: [],
    act: (obs, actions) => (agent.calls++, actions[0]),
    rank: (obs, actions) => {
      agent.calls++;
      agent.ranked.push(obs.seat);
      return actions.map((action) => ({ action, value: 10 * obs.seat + obs.hand.reduce((s, c) => s + rankOf(c), 0) / obs.hand.length }));
    },
  };
  return agent;
}

test("opponentQs: the deal is turned so you are seat 0; left, across, right are the next seats in turn order", async () => {
  const { hands } = deal(4);
  for (let seat = 0; seat < 4; seat++) {
    const agent = fakeAgent();
    const q = await opponentQs(agent, hands, seat);
    assert.deepEqual(agent.ranked.sort(), [1, 2, 3], "each opponent ranked once, never you");
    const mean = (h) => h.reduce((s, c) => s + rankOf(c), 0) / h.length;
    // Every seat's first decision comes before any card of its own is played.
    assert.equal(q.left_q, 10 + mean(hands[(seat + 1) % 4]));
    assert.equal(q.across_q, 20 + mean(hands[(seat + 2) % 4]));
    assert.equal(q.right_q, 30 + mean(hands[(seat + 3) % 4]));
  }
  await assert.rejects(opponentQs(fakeAgent(), hands, 0, { deadline: 0 }), /timed out/);
});

test("server: control scores a full 4-player deal; bad deals error; no model answers null", async () => {
  const agents = { fake: fakeAgent() };
  const models = [{ agent: "fake", numPlayers: [4] }];
  const rulers = { "fake-4p": { samples: 4, values: [0, 100] } };
  const server = await startServer({ botDelayMs: 0, agents, models, rulers, controlModel: model });
  const bare = await startServer({ botDelayMs: 0, agents, models, rulers, controlModel: null });
  after(() => (server.close(), bare.close()));
  const connect = async (port) => {
    const ws = new WebSocket(`ws://localhost:${port}/ws`);
    const log = [];
    const waiters = [];
    ws.on("message", (d) => (log.push(JSON.parse(d)), waiters.splice(0).forEach((w) => w())));
    await new Promise((r) => ws.once("open", r));
    const ask = async (m) => {
      const from = log.length;
      ws.send(JSON.stringify({ type: "control", agent: "fake", ...m }));
      const hit = () => log.slice(from).find((x) => x.type === "error" || (x.type === "control" && x.id === m.id));
      while (!hit()) await new Promise((r) => waiters.push(r));
      return hit();
    };
    return { ws, ask };
  };
  const { ws, ask } = await connect(server.port);
  const { hands } = deal(4);
  const ok = await ask({ id: 1, hands, seat: 2 });
  assert.equal(ok.type, "control");
  assert.ok(Number.isInteger(ok.score) && ok.score >= 0 && ok.score <= 100);
  assert.equal(ok.score, percentile(ok.prediction, model.ruler));
  const calls = agents.fake.calls;
  const again = await ask({ id: 2, hands: hands.map((h) => [...h].reverse()), seat: 2 });
  assert.equal(again.prediction, ok.prediction);
  assert.equal(agents.fake.calls, calls, "cached: same deal asks the net nothing");

  assert.equal((await ask({ id: 3, hands: hands.slice(1), seat: 0 })).type, "error", "three hands");
  assert.equal((await ask({ id: 4, hands: [hands[0], hands[0], hands[2], hands[3]], seat: 0 })).type, "error", "duplicate cards");
  assert.equal((await ask({ id: 5, hands, seat: 4 })).type, "error", "bad seat");
  assert.equal((await ask({ id: 6, hands: deal(5).hands, seat: 0 })).type, "error", "5-player deal");
  ws.close();

  const b = await connect(bare.port);
  const none = await b.ask({ id: 7, hands, seat: 0 });
  assert.deepEqual([none.prediction, none.score], [null, null], "no model file");
  b.ws.close();
});
