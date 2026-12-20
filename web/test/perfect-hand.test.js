// Perfect hand (handOver.perfect): a person's every real choice this hand was the grading net's top move.
import assert from "node:assert/strict";
import { after, test } from "node:test";
import WebSocket from "ws";

import { AGENTS } from "../engine/agents.js";
import { PASS, legalActions } from "../engine/game.js";
import { startServer } from "../server/index.js";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));

// A client that autoplays the first legal action (passer: the last one, so a pass whenever it can) and readies up after each hand.
async function client(server, passer = false) {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  const c = { msgs: [], choices: [], seen: new Set(), send: (m) => ws.send(JSON.stringify(m)), close: () => ws.close() };
  ws.on("message", (d) => {
    const m = JSON.parse(d);
    c.msgs.push(m);
    if (m.type === "state" && m.turn === m.seat && !m.sweep) {
      const hands = m.cardsLeft.map(() => []);
      hands[m.seat] = m.hand;
      const acts = legalActions({ hands, numDecks: m.numDecks, table: m.table, turn: m.turn, openingCard: m.openingCard });
      const first = passer ? acts.at(-1) : acts[0];
      const hand = c.choices.length; // index of the hand being played (one entry per handOver seen so far)
      const at = `${hand}:${m.history.length}`; // one count per turn, however many states it gets
      if (acts.length > 1 && !c.seen.has(at)) (c.seen.add(at), (c.now = (c.now ?? 0) + 1));
      c.send({ type: "move", action: first === PASS ? PASS : first.cards });
    }
    if (m.type === "handOver") (c.choices.push(c.now ?? 0), (c.now = 0));
    if (m.type === "handOver" && m.matchWinner === null) setTimeout(() => c.send({ type: "nextHand" }), 50);
  });
  await new Promise((r) => ws.once("open", r));
  c.waitFor = async (pred, ms = 60000) => { for (let i = 0; i < ms / 10; i++) { const h = c.msgs.find(pred); if (h) return h; await sleep(10); } throw new Error("timeout"); };
  return c;
}

// Plays a match (you + 3 greedy bots, first to 6) and returns every handOver. top: the net ranks the first legal
// action (the autoplayer's pick) best; else worst. delayMs: how long each grade takes.
async function run({ top = true, delayMs = 0, graded = true, passer = false } = {}) {
  const agents = {
    greedy: AGENTS.greedy,
    topnet: { name: "topnet", act: async (o, a) => a[0], rank: async (o, a) => (await sleep(delayMs), (top !== passer ? a : [...a].reverse()).map((action, i) => ({ action, value: 1 - i / 10 }))) },
  };
  const server = await startServer({ botDelayMs: 0, trollChance: 0, agents, models: graded ? [{ agent: "topnet", label: "x", numPlayers: [4], model: "x" }] : [] });
  servers.push(server);
  const pid = "pid-perfect-hand-" + Math.random().toString(36).slice(2, 8);
  const c = await client(server, passer);
  c.send({ type: "rename", pid, name: "Perf" + pid.slice(-4) });
  await c.waitFor((m) => m.type === "profile");
  c.send({ type: "create", name: "host", pid, numPlayers: 4, target: 6 });
  await c.waitFor((m) => m.type === "joined");
  for (const s of [1, 2, 3]) c.send({ type: "setSeat", seat: s, agent: "greedy" });
  c.send({ type: "start" });
  await c.waitFor((m) => m.type === "handOver" && m.matchWinner !== null);
  c.close();
  return c.msgs.filter((m) => m.type === "handOver").map((o, i) => ({ ...o, n: c.choices[i] }));
}

// catches: perfect missing when every pick was the top one, sent for a bot, wrong move count, a hand with zero
// real choices listed, or the last moves' (slow) grades not waited for.
test("perfect hand: every top pick with 1+ choices gets perfect for that seat only, even with slow grades", async () => {
  const overs = await run({ top: true, delayMs: 150 });
  for (const o of overs) {
    const { n } = o;
    assert.deepEqual(o.perfect, n >= 1 ? [{ seat: 0, moves: n }] : undefined, `hand with ${n} choices`);
  }
  assert.ok(overs.some((o) => o.perfect), "at least one hand had 1+ choices");
});

// catches: a minimum number of choices coming back (a short hand, 1 to 4 real choices, all top, gets no seal).
test("perfect hand: a short hand with every pick the top one still gets perfect", async () => {
  const overs = [];
  // Matches until one hand had 1 to 4 real choices (a passer gets few; most matches have one).
  for (let i = 0; i < 10 && !overs.some((o) => o.n >= 1 && o.n < 5); i++) overs.push(...(await run({ passer: true })));
  assert.ok(overs.some((o) => o.n >= 1 && o.n < 5), `a hand had 1 to 4 choices (${overs.map((o) => o.n)})`);
  for (const o of overs) assert.deepEqual(o.perfect, o.n >= 1 ? [{ seat: 0, moves: o.n }] : undefined, `hand with ${o.n} choices`);
});

// catches: perfect given when picks were not the net's top, or with no grading net served.
test("perfect hand: never when the picks were not the top move, or nothing grades them", async () => {
  for (const o of await run({ top: false })) assert.equal(o.perfect, undefined);
  for (const o of await run({ graded: false })) assert.equal(o.perfect, undefined);
});
