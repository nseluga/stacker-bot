import assert from "node:assert/strict";
import { after, test } from "node:test";
import WebSocket from "ws";

import { buildDeck, deal, rankOf } from "../engine/cards.js";
import { startServer } from "../server/index.js";
import { handStrength, percentile } from "../server/strength.js";

// act: first legal move. rank: value = mean card rank of the hand, so high cards score high.
// rank fails the test if it is asked from any seat but 0 (the loop must reach our turn first).
function fakeAgent() {
  const agent = {
    calls: 0,
    act: (obs, actions) => (agent.calls++, actions[0]),
    rank: (obs, actions) => {
      agent.calls++;
      assert.equal(obs.seat, 0, "rank asked from another seat");
      const v = obs.hand.reduce((s, c) => s + rankOf(c), 0) / obs.hand.length;
      return actions.map((action) => ({ action, value: v }));
    },
  };
  return agent;
}

const LOWEST = buildDeck(1)[0];
const handWith = (has) => {
  for (;;) {
    const h = deal(4).hands[0];
    if (h.includes(LOWEST) === has) return h;
  }
};

test("non-leader: samples reach seat 0's turn; the same hand scores the same", async () => {
  const hand = handWith(false);
  const a = await handStrength(fakeAgent(), 4, hand, { samples: 8 });
  assert.equal(a.values.length, 8);
  const b = await handStrength(fakeAgent(), 4, [...hand].reverse(), { samples: 8 });
  assert.deepEqual(a, b, "seeded from the sorted hand");
});

test("leader: one sample, one net call", async () => {
  const agent = fakeAgent();
  const { values } = await handStrength(agent, 4, handWith(true), { samples: 8 });
  assert.equal(values.length, 1);
  assert.equal(agent.calls, 1);
});

test("deadline: a passed deadline stops before any sample", async () => {
  await assert.rejects(handStrength(fakeAgent(), 4, handWith(false), { deadline: 0 }), /timed out/);
});

test("percentile: edges and middle", () => {
  const ruler = [1, 2, 3, 4];
  assert.equal(percentile(0, ruler), 0);
  assert.equal(percentile(2.5, ruler), 50);
  assert.equal(percentile(9, ruler), 100);
  assert.equal(percentile(2, [1, 2, 2, 3]), 25, "ties count as not below");
});

test("server: strength scores against the ruler; bad hands error; no ruler or wrong size answers null", async () => {
  const agents = { fake: fakeAgent() };
  const models = [{ agent: "fake", numPlayers: [4] }];
  const rulers = { "fake-4p": { samples: 4, values: [0, 100] } }; // every real value lands between: 50
  const server = await startServer({ botDelayMs: 0, agents, models, rulers });
  after(() => server.close());
  // Log every message from the start, so no reply is missed; an error reply carries no id, so it is
  // matched as the first message after the send.
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  const log = [];
  const waiters = [];
  ws.on("message", (d) => (log.push(JSON.parse(d)), waiters.splice(0).forEach((w) => w())));
  await new Promise((r) => ws.once("open", r));
  const ask = async (m) => {
    const from = log.length;
    ws.send(JSON.stringify({ type: "strength", agent: "fake", ...m }));
    const hit = () => log.slice(from).find((x) => x.type === "error" || (x.type === "strength" && x.id === m.id));
    while (!hit()) await new Promise((r) => waiters.push(r));
    return hit();
  };

  const hand = deal(4).hands[0];
  const ok = await ask({ id: 1, numPlayers: 4, hand });
  assert.equal(ok.type, "strength");
  assert.equal(ok.score, 50);
  assert.equal(typeof ok.points, "number");

  assert.equal((await ask({ id: 2, numPlayers: 4, hand: hand.slice(1) })).type, "error", "short hand");
  assert.equal((await ask({ id: 3, numPlayers: 4, hand: [...hand.slice(1), hand[0] + 200] })).type, "error", "card not in deck");
  assert.equal((await ask({ id: 4, numPlayers: 4, hand: [...hand.slice(1), hand[1]] })).type, "error", "duplicate");
  const calls = agents.fake.calls;
  const again = await ask({ id: 6, numPlayers: 4, hand: [...hand].reverse() });
  assert.equal(again.points, ok.points);
  assert.equal(agents.fake.calls, calls, "cached: same hand in any order asks the net nothing");
  const five = await ask({ id: 5, numPlayers: 5, hand: deal(5).hands[0] });
  assert.deepEqual([five.points, five.score], [null, null], "agent does not seat at 5");
  ws.close();
});
