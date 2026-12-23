// QA edge cases for handOver.perfect with few real choices (server/index.js play / scorePick / hand-end send).
// Decks are rigged through the server's `random` so seat 0 (a person) gets a hand with exactly 0 or exactly 1 real choice
// against 3 greedy bots, the rest of the turns forced passes. The decks come from a hill-climb over the engine
// (greedy bots, seat 0 playing its first action); the tests assert the realised count so a changed engine fails loudly.
import assert from "node:assert/strict";
import { after, test } from "node:test";
import WebSocket from "ws";

import { AGENTS } from "../engine/agents.js";
import { buildDeck } from "../engine/cards.js";
import { PASS, legalActions } from "../engine/game.js";
import { startServer } from "../server/index.js";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));

// A random() that makes cards.deal's Fisher-Yates produce exactly `order`, then 0.5 forever.
function randomFor(order) {
  const w = buildDeck(1), seq = [];
  for (let i = 51; i > 0; i--) {
    const j = w.indexOf(order[i]);
    seq.push((j + 0.5) / (i + 1));
    [w[i], w[j]] = [w[j], w[i]];
  }
  let k = 0;
  return () => (k < seq.length ? seq[k++] : 0.5);
}
// seat 0 = order[0..12]. ZERO: 0 real choices, 6 forced passes. ONE: 1 real choice, 15 forced passes.
const ZERO = [21, 23, 31, 35, 15, 3, 27, 11, 7, 25, 17, 33, 13, 95, 55, 73, 77, 65, 29, 51, 67, 9, 97, 49, 103, 99, 59, 71, 53, 19, 45, 69, 91, 5, 61, 1, 47, 57, 79, 63, 83, 39, 101, 93, 81, 37, 41, 87, 43, 85, 75, 89];
const ONE = [13, 17, 19, 25, 33, 89, 91, 27, 95, 9, 29, 3, 93, 11, 31, 87, 85, 23, 21, 79, 5, 49, 1, 83, 15, 7, 101, 65, 67, 103, 77, 69, 97, 75, 73, 81, 63, 99, 71, 39, 59, 51, 61, 43, 41, 45, 57, 53, 37, 55, 47, 35];

// Plays the first hand of a rigged deal as a person (first legal action each turn). skipReal: leave the real choice to the clock.
// topIdx: which action of the list the grading net calls best (0 = the person's pick). Returns what the client counted.
async function hand(order, { topIdx = 0, skipReal = false, pid: withPid = true, graded = true } = {}) {
  let ranks = 0;
  const agents = {
    greedy: AGENTS.greedy,
    topnet: { name: "topnet", act: async (o, a) => a[0], rank: async (o, a) => (ranks++, [a[topIdx], ...a.filter((_, i) => i !== topIdx)].map((action, i) => ({ action, value: 1 - i / 10 }))) },
  };
  const server = await startServer({ botDelayMs: 0, trollChance: 0, random: randomFor(order), agents, clockMs: skipReal ? 20 : 1000, models: graded ? [{ agent: "topnet", label: "x", numPlayers: [4], model: "x" }] : [] });
  servers.push(server);
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  const msgs = [], seen = new Set();
  let real = 0, forced = 0;
  const send = (m) => ws.send(JSON.stringify(m));
  ws.on("message", (d) => {
    const m = JSON.parse(d);
    msgs.push(m);
    if (m.type === "state" && m.seat !== null && m.turn === m.seat && !m.sweep) {
      const at = String(m.history.length);
      if (seen.has(at)) return;
      seen.add(at);
      const hands = m.cardsLeft.map(() => []);
      hands[m.seat] = m.hand;
      const acts = legalActions({ hands, numDecks: m.numDecks, table: m.table, turn: m.turn, openingCard: m.openingCard });
      if (acts.length > 1) real++; else forced++;
      if (acts.length > 1 && skipReal && real === 1) return; // only the first real choice is left to the clock
      const pick = acts[0];
      send({ type: "move", action: pick === PASS ? PASS : pick.cards });
    }
  });
  await new Promise((r) => ws.once("open", r));
  const pid = "pid-qa-forced-" + Math.random().toString(36).slice(2, 8);
  send({ type: "rename", pid, name: "Forced" }); // fixed: a random name sometimes trips the profanity filter
  const wait = async (pred, ms = 30000) => { for (let i = 0; i < ms / 10; i++) { const h = msgs.find(pred); if (h) return h; await sleep(10); } throw new Error("timeout; last " + JSON.stringify(msgs.at(-1))?.slice(0, 200)); };
  await wait((m) => m.type === "profile");
  send({ type: "create", name: "host", ...(withPid ? { pid } : {}), numPlayers: 4, target: 6, moveSecs: skipReal ? 10 : 0 });
  await wait((m) => m.type === "joined");
  for (const s of [1, 2, 3]) send({ type: "setSeat", seat: s, agent: "greedy" });
  send({ type: "start" });
  const over = await wait((m) => m.type === "handOver");
  ws.close();
  return { over, real, forced, ranks };
}

// catches: a hand with zero real choices (all forced passes) vacuously perfect (0 === 0 with no n > 0 guard).
test("qa forced: a hand with 0 real choices (only forced passes) gets no perfect for that seat", async () => {
  const r = await hand(ZERO);
  assert.equal(r.real, 0, "rigged deal gave 0 real choices");
  assert.ok(r.forced >= 1, `forced turns happened (${r.forced})`);
  assert.equal(r.over.perfect, undefined);
  assert.equal(r.ranks, 0, "forced moves are never graded");
});

// catches: forced moves counted in `moves` (would be 1 + 15) or breaking the badge; a 1-choice hand (< old minimum of 5) not sealed.
test("qa forced: 1 real choice among many forced passes, top pick -> perfect, moves 1", async () => {
  const r = await hand(ONE);
  assert.equal(r.real, 1, "rigged deal gave 1 real choice");
  assert.ok(r.forced >= 10, `many forced turns (${r.forced})`);
  assert.deepEqual(r.over.perfect, [{ seat: 0, moves: 1 }]);
  assert.equal(r.ranks, 1, "only the real choice was graded");
});

// catches: the single real choice being a non-top pick still earning the seal (n > 0 && tops === n must fail at 0 !== 1).
test("qa forced: 1 real choice, not the net's top -> no perfect", async () => {
  const r = await hand(ONE, { topIdx: 1 });
  assert.equal(r.real, 1);
  assert.equal(r.over.perfect, undefined);
  assert.equal(r.ranks, 1);
});

// catches: a timed-out choice (counted as a choice, never graded) leaving the hand perfect.
test("qa forced: the first real choice timed out -> no perfect, though every later choice was the top pick", async () => {
  const r = await hand(ONE, { skipReal: true });
  assert.ok(r.real >= 1, `real choices ${r.real} (the timeout changes the later play)`);
  assert.equal(r.over.perfect, undefined);
  assert.equal(r.ranks, r.real - 1, "the timed-out choice is not graded, every other real choice is");
});

// catches: the seal going to a no-pid guest, or out with no grading net served, at the new 1-choice threshold.
test("qa forced: 1 real choice, top pick, but no pid -> no perfect; no served net -> no perfect", async () => {
  const guest = await hand(ONE, { pid: false });
  assert.equal(guest.real, 1);
  assert.equal(guest.over.perfect, undefined, "guest");
  const bare = await hand(ONE, { graded: false });
  assert.equal(bare.real, 1);
  assert.equal(bare.over.perfect, undefined, "no net");
});
