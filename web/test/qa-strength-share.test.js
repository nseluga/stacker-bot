import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { after, test } from "node:test";
import WebSocket from "ws";

import { buildDeck, deal, rankOf } from "../engine/cards.js";
import { startServer } from "../server/index.js";

const model = JSON.parse(readFileSync(new URL("../control/control-4p.json", import.meta.url), "utf8"));
const LOWEST = buildDeck(1)[0];

// rank: value depends on seat and hand, so every distinct job has a recognisable answer. throwIt makes a net failure.
function fakeAgent({ delayMs = 0, throwIt = false } = {}) {
  const agent = {
    calls: 0,
    acts: 0,
    act: (obs, actions) => (agent.acts++, actions[0]),
    rank: async (obs, actions) => {
      agent.calls++;
      if (delayMs) await new Promise((r) => setTimeout(r, delayMs));
      if (throwIt) throw new Error("net down");
      return actions.map((action) => ({ action, value: 10 * obs.seat + obs.hand.reduce((s, c) => s + rankOf(c), 0) / obs.hand.length }));
    },
  };
  return agent;
}
const models = [{ agent: "fake", numPlayers: [3, 4] }];
const rulers = { "fake-4p": { samples: 4, values: [0, 100] }, "fake-3p": { samples: 4, values: [0, 100] } };

// A seeded stream, so a test can recompute the first deal the server makes (random feeds the deals only).
const seeded = (seed) => () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32);

async function connect(port) {
  const ws = new WebSocket(`ws://localhost:${port}/ws`);
  const log = [];
  const waiters = [];
  ws.on("message", (d) => (log.push(JSON.parse(d)), waiters.splice(0).forEach((w) => w())));
  await new Promise((r) => ws.once("open", r));
  const send = (m) => ws.send(JSON.stringify(m));
  const waitFor = async (pred) => {
    while (!log.some(pred)) await new Promise((r) => waiters.push(r));
    return log.find(pred);
  };
  // Fire many requests at once; resolve to the replies in id order.
  const askAll = async (type, msgs) => {
    const from = log.length;
    for (const m of msgs) send({ type, agent: "fake", ...m });
    const ids = new Set(msgs.map((m) => m.id));
    const got = () => log.slice(from).filter((x) => x.type === type && ids.has(x.id));
    while (got().length < ids.size) await new Promise((r) => waiters.push(r));
    return got().sort((a, b) => a.id - b.id);
  };
  return { ws, send, log, waitFor, askAll };
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
// Wait until `n()` has not changed for `quiet` ms.
async function settle(n, quiet = 300) {
  let last = -1;
  for (;;) {
    const cur = n();
    if (cur === last) return cur;
    last = cur;
    await sleep(quiet);
  }
}

test("control asked 4 times at once for one seat: every reply equal, same net calls as one request", async () => {
  const { hands } = deal(4);
  const solo = fakeAgent();
  const s1 = await startServer({ botDelayMs: 0, agents: { fake: solo }, models, rulers, controlModel: model });
  after(() => s1.close());
  const c1 = await connect(s1.port);
  const [one] = await c1.askAll("control", [{ id: 1, hands, seat: 2 }]);
  assert.notEqual(one.score, null);

  const agent = fakeAgent({ delayMs: 2 });
  const s2 = await startServer({ botDelayMs: 0, agents: { fake: agent }, models, rulers, controlModel: model });
  after(() => s2.close());
  const c2 = await connect(s2.port);
  const replies = await c2.askAll("control", [1, 2, 3, 4].map((id) => ({ id, hands, seat: 2 })));
  assert.equal(replies.length, 4);
  for (const r of replies) assert.deepEqual([r.type, r.prediction, r.score], ["control", one.prediction, one.score]);
  assert.deepEqual(replies.map((r) => r.id), [1, 2, 3, 4], "ids echoed");
  assert.equal(agent.calls, solo.calls, "one control job (and one strength job) of net calls");
  // and now it is cached: no further calls
  const before = agent.calls;
  await c2.askAll("control", [{ id: 9, hands, seat: 2 }]);
  assert.equal(agent.calls, before);
  c1.ws.close();
  c2.ws.close();
});

test("failed shared job: every waiter answers null, nothing cached, a later ask retries", async () => {
  const { hands } = deal(4);
  const agent = fakeAgent({ throwIt: true });
  const server = await startServer({ botDelayMs: 0, agents: { fake: agent }, models, rulers, controlModel: model });
  after(() => server.close());
  const c = await connect(server.port);
  const first = await c.askAll("strength", [1, 2, 3].map((id) => ({ id, numPlayers: 4, hand: hands[1] })));
  assert.deepEqual(first.map((r) => [r.points, r.score]), [[null, null], [null, null], [null, null]]);
  const calls1 = agent.calls;
  assert.ok(calls1 >= 1);
  const ctl = await c.askAll("control", [{ id: 10, hands, seat: 1 }, { id: 11, hands, seat: 1 }]);
  assert.deepEqual(ctl.map((r) => [r.type, r.prediction, r.score]), [["control", null, null], ["control", null, null]]);
  await c.askAll("strength", [{ id: 20, numPlayers: 4, hand: hands[1] }]);
  assert.ok(agent.calls > calls1 + 0, "failed result was not cached: the net is asked again");
  c.ws.close();
});

test("queue cap: 12 distinct hands at once, 8 get a job, the rest null; sharing a key does not use a slot", async () => {
  const agent = fakeAgent({ delayMs: 100 }); // long enough that no job ends before all 12 asks arrive
  const server = await startServer({ botDelayMs: 0, agents: { fake: agent }, models, rulers, controlModel: model });
  after(() => server.close());
  const c = await connect(server.port);
  const hands = Array.from({ length: 12 }, () => deal(4).hands[1]);
  const replies = await c.askAll("strength", hands.map((hand, i) => ({ id: i + 1, numPlayers: 4, hand })));
  assert.equal(replies.filter((r) => r.points !== null).length, 8, "STRENGTH_QUEUE jobs served");
  assert.equal(replies.filter((r) => r.points === null).length, 4);
  // 20 asks for the same single hand at once: one slot, all answered.
  const shared = await c.askAll("strength", Array.from({ length: 20 }, (_, i) => ({ id: 100 + i, numPlayers: 4, hand: deal(4, seeded(7)).hands[1] })));
  assert.equal(new Set(shared.map((r) => r.points)).size, 1);
  assert.notEqual(shared[0].points, null);
  c.ws.close();
});

// A table of one human (seat 0, never plays) and three bots. The deal is recomputed from the seeded stream.
async function dealtTable({ numPlayers, seed, agent, controlModel }) {
  const want = deal(numPlayers, seeded(seed));
  const server = await startServer({ botDelayMs: 0, agents: { fake: agent }, models, rulers, controlModel, random: seeded(seed) });
  after(() => server.close());
  const c = await connect(server.port);
  c.send({ type: "create", name: "host", numPlayers, target: 6 });
  await c.waitFor((m) => m.type === "joined");
  for (let seat = 1; seat < numPlayers; seat++) c.send({ type: "setSeat", seat, agent: "fake" });
  await sleep(100);
  c.send({ type: "start" });
  return { server, c, hands: want.hands, opening: want.openingCard };
}

test("warm-up at the deal: strength for all 4 seats and control for all 4 seats are cached while bots play; hands as dealt", async () => {
  // Pick a seed where the human (seat 0) does not lead, so bots play and state.hands shrinks while jobs run.
  let seed = 1;
  while (deal(4, seeded(seed)).hands[0].includes(LOWEST)) seed++;
  const agent = fakeAgent({ delayMs: 3 });
  const { c, hands } = await dealtTable({ numPlayers: 4, seed, agent, controlModel: model });
  await c.waitFor((m) => m.type === "state" || m.type === "hand" || m.type === "lobby");
  const total = await settle(() => agent.calls, 600);
  assert.ok(agent.acts > 0, "bots actually played during warm-up (state.hands mutated)");
  assert.ok(total > 0, "warm-up made net calls");
  const sNow = agent.calls;
  const strengths = await c.askAll("strength", hands.map((hand, i) => ({ id: i + 1, numPlayers: 4, hand })));
  assert.ok(strengths.every((r) => r.points !== null && r.score !== null), "strength for every seat answered");
  assert.equal(agent.calls, sNow, "strength requests answered from cache: zero new net calls");
  const controls = await c.askAll("control", hands.map((_, seat) => ({ id: 10 + seat, hands, seat })));
  assert.ok(controls.every((r) => r.type === "control" && r.prediction !== null && r.score !== null), "control for every seat answered");
  assert.equal(agent.calls, sNow, "control requests answered from cache: zero new net calls (hands used as dealt)");
  c.ws.close();
});

test("warm-up with no control model: strength still cached, no control job, control asks answer null", async () => {
  let seed = 3;
  while (deal(4, seeded(seed)).hands[0].includes(LOWEST)) seed++;
  const agent = fakeAgent();
  const { c, hands } = await dealtTable({ numPlayers: 4, seed, agent, controlModel: null });
  await c.waitFor((m) => m.type === "lobby" || m.type === "state");
  const n = await settle(() => agent.calls, 600);
  await c.askAll("strength", hands.map((hand, i) => ({ id: i + 1, numPlayers: 4, hand })));
  assert.equal(agent.calls, n);
  const ctl = await c.askAll("control", [{ id: 50, hands, seat: 0 }]);
  assert.equal(ctl[0].score, null);
  c.ws.close();
});

test("warm-up at 3 players: strength cached for every seat, no control job (4-player model only)", async () => {
  let seed = 1;
  while (deal(3, seeded(seed)).hands[0].includes(LOWEST)) seed++;
  const agent = fakeAgent();
  const { c, hands } = await dealtTable({ numPlayers: 3, seed, agent, controlModel: model });
  await c.waitFor((m) => m.type === "lobby" || m.type === "state");
  const n = await settle(() => agent.calls, 600);
  assert.ok(n > 0);
  const r = await c.askAll("strength", hands.map((hand, i) => ({ id: i + 1, numPlayers: 3, hand })));
  assert.ok(r.every((x) => x.points !== null));
  assert.equal(agent.calls, n, "all three seats were warmed");
  c.ws.close();
});

test("no warm-up for the tutorial table", async () => {
  const agent = fakeAgent();
  const server = await startServer({ botDelayMs: 0, agents: { fake: agent }, models, rulers, controlModel: model });
  after(() => server.close());
  const c = await connect(server.port);
  c.send({ type: "create", name: "guest", tutorial: true });
  await c.waitFor((m) => m.type === "joined");
  await sleep(400);
  assert.equal(agent.calls, 0, "tutorial deals are scripted: no scoring");
  c.ws.close();
});
