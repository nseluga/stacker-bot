import assert from "node:assert/strict";
import { after, test } from "node:test";
import WebSocket from "ws";

import { RANK_NAMES, card, deal, rankOf } from "../engine/cards.js";
import { mountControl } from "../client/review.js";
import { controlPrediction, handFacts } from "../server/control.js";
import { startServer } from "../server/index.js";
import { readFileSync } from "node:fs";

const model = JSON.parse(readFileSync(new URL("../control/control-4p.json", import.meta.url), "utf8"));

function fakeAgent({ hang = false, delayMs = 0 } = {}) {
  const agent = {
    calls: 0,
    act: (obs, actions) => (agent.calls++, actions[0]),
    rank: async (obs, actions) => {
      agent.calls++;
      if (hang) await new Promise(() => {});
      if (delayMs) await new Promise((r) => setTimeout(r, delayMs));
      return actions.map((action) => ({ action, value: 10 * obs.seat + obs.hand.reduce((s, c) => s + rankOf(c), 0) / obs.hand.length }));
    },
  };
  return agent;
}
const models = [{ agent: "fake", numPlayers: [4] }];
const rulers = { "fake-4p": { samples: 4, values: [0, 100] } };

async function connect(port) {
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
  return { ws, ask, log };
}

test("handFacts: all 13 ranks is a run of 13 (no wrap); 2s and aces counted; no 3s means no leader", () => {
  const all = RANK_NAMES.map((_, r) => card(r, 1));
  const f = handFacts(all);
  assert.equal(f.longest_run, 13);
  assert.equal(f.leads_first, 0);
  assert.deepEqual([f.bombs, f.triples, f.pairs, f.twos, f.aces], [0, 0, 0, 1, 1]);
  const bomb = [0, 1, 2, 3].map((s) => card(RANK_NAMES.indexOf("2"), s));
  assert.deepEqual([handFacts(bomb).bombs, handFacts(bomb).twos], [1, 4]);
});

test("controlPrediction: intercept-only input equals the intercept weight", () => {
  const inputs = Object.fromEntries(model.terms.map((t) => [t, 0]));
  inputs.intercept = 1;
  assert.equal(controlPrediction(inputs, model), model.weights[model.terms.indexOf("intercept")]);
});

test("server control: bad shapes all error and echo no result; wrong agent errors", async () => {
  const server = await startServer({ botDelayMs: 0, agents: { fake: fakeAgent() }, models, rulers, controlModel: model });
  after(() => server.close());
  const { ws, ask } = await connect(server.port);
  const { hands } = deal(4);
  const bad = [
    ["seat 1.5", { hands, seat: 1.5 }],
    ["seat string", { hands, seat: "1" }],
    ["seat null", { hands, seat: null }],
    ["seat -1", { hands, seat: -1 }],
    ["no hands", { seat: 0 }],
    ["hands not array", { hands: "x", seat: 0 }],
    ["12-card hand", { hands: [hands[0].slice(1), ...hands.slice(1)], seat: 0 }],
    ["14-card hand", { hands: [[...hands[0], 99], ...hands.slice(1)], seat: 0 }],
    ["id 52 out of deck", { hands: [[...hands[0].slice(1), 52], ...hands.slice(1)], seat: 0 }],
    ["negative id", { hands: [[...hands[0].slice(1), -1], ...hands.slice(1)], seat: 0 }],
    ["string id", { hands: [[...hands[0].slice(1), String(hands[0][0])], ...hands.slice(1)], seat: 0 }],
    ["float id", { hands: [[...hands[0].slice(1), 1.5], ...hands.slice(1)], seat: 0 }],
    ["hand is object", { hands: [{ length: 13 }, ...hands.slice(1)], seat: 0 }],
    ["5 hands", { hands: [...hands, hands[0]], seat: 0 }],
  ];
  let id = 100;
  for (const [name, m] of bad) assert.equal((await ask({ id: id++, ...m })).type, "error", name);
  assert.equal((await ask({ id: id++, hands, seat: 0, agent: "nope" })).type, "error", "unknown agent");
  assert.equal((await ask({ id: id++, hands, seat: 0, agent: "__proto__" })).type, "error", "proto agent");
  assert.equal((await ask({ id: id++, hands, seat: 0, agent: 5 })).type, "error", "numeric agent");
  // the connection survives all of it
  const ok = await ask({ id: id++, hands, seat: 3 });
  assert.equal(ok.type, "control");
  assert.ok(Number.isInteger(ok.score));
  ws.close();
});

test("server control: all four seats of one deal answer; ids echo; no strength ruler or model mismatch answers null", async () => {
  const agent = fakeAgent();
  const server = await startServer({ botDelayMs: 0, agents: { fake: agent }, models, rulers, controlModel: model });
  const noRuler = await startServer({ botDelayMs: 0, agents: { fake: fakeAgent() }, models, rulers: {}, controlModel: model });
  const stale = await startServer({ botDelayMs: 0, agents: { fake: fakeAgent() }, models: [{ agent: "fake", numPlayers: [4], model: "b" }], rulers: { "fake-4p": { ...rulers["fake-4p"], model: "a" } }, controlModel: model });
  after(() => (server.close(), noRuler.close(), stale.close()));
  const { hands } = deal(4);
  const a = await connect(server.port);
  const out = [];
  for (let seat = 0; seat < 4; seat++) {
    const r = await a.ask({ id: 10 + seat, hands, seat });
    assert.equal(r.id, 10 + seat);
    assert.equal(r.type, "control");
    out.push(r.prediction);
  }
  assert.ok(new Set(out).size > 1, "seats get different predictions");
  const b = await connect(noRuler.port);
  const nr = await b.ask({ id: 1, hands, seat: 0 });
  assert.deepEqual([nr.prediction, nr.score], [null, null], "no strength ruler");
  const c = await connect(stale.port);
  const st = await c.ask({ id: 1, hands, seat: 0 });
  assert.deepEqual([st.prediction, st.score], [null, null], "ruler from another checkpoint");
  a.ws.close(); b.ws.close(); c.ws.close();
});

test("server control: a flood of distinct deals never errors or hangs; every id answered, excess null", { timeout: 60_000 }, async () => {
  const server = await startServer({ botDelayMs: 0, agents: { fake: fakeAgent({ delayMs: 5 }) }, models, rulers, controlModel: model });
  after(() => server.close());
  const { ws, ask } = await connect(server.port);
  const replies = await Promise.all(Array.from({ length: 20 }, (_, i) => ask({ id: i, hands: deal(4).hands, seat: 0 })));
  assert.equal(replies.length, 20);
  for (const r of replies) assert.equal(r.type, "control");
  assert.ok(replies.some((r) => r.score !== null), "some answered");
  ws.close();
});

test("server control: a net that never answers gives null after the deadline, and the next request still works", { timeout: 40_000 }, async () => {
  const hung = fakeAgent({ hang: true });
  const server = await startServer({ botDelayMs: 0, agents: { fake: hung }, models, rulers, controlModel: model });
  after(() => server.close());
  const { ws, ask } = await connect(server.port);
  const t0 = Date.now();
  const r = await ask({ id: 1, hands: deal(4).hands, seat: 1 });
  assert.deepEqual([r.prediction, r.score], [null, null]);
  assert.ok(Date.now() - t0 < 15_000, `answered in ${Date.now() - t0} ms`);
  ws.close();
});

test("mountControl: no agent/ask renders nothing; null hands shows note; failed ask clears; stale answer dropped", async () => {
  const el = { innerHTML: "x" };
  await mountControl(el, { askControl: null, agents: ["a"] })([[1]], "n");
  assert.equal(el.innerHTML, "");
  const show = mountControl(el, { askControl: async () => ({ score: 7, prediction: 1 }), agents: ["a"] });
  await show(null, "need <4> hands");
  assert.match(el.innerHTML, /need &lt;4&gt; hands/);
  await show(null);
  assert.equal(el.innerHTML, "");
  await show([[1]]);
  assert.match(el.innerHTML, /Control <b>7<\/b>\/100/);
  const failing = mountControl(el, { askControl: async () => { throw new Error("x"); }, agents: ["a"] });
  await failing([[1]]);
  assert.equal(el.innerHTML, "");
  // stale: first ask resolves after the second
  const resolvers = [];
  const slow = mountControl(el, { askControl: () => new Promise((r) => resolvers.push(r)), agents: ["a"] });
  const p1 = slow([[1]]);
  const p2 = slow([[2]]);
  resolvers[1]({ score: 22, prediction: 0 });
  await p2;
  resolvers[0]({ score: 11, prediction: 0 });
  await p1;
  assert.match(el.innerHTML, /<b>22<\/b>/);
});
