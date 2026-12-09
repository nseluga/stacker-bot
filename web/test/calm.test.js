import assert from "node:assert/strict";
import { after, test } from "node:test";
import WebSocket from "ws";

import { card } from "../engine/cards.js";
import { PASS } from "../engine/game.js";
import { classify } from "../engine/patterns.js";
import { lowestAction, startServer, strongestAction } from "../server/index.js";

// ---- lowestAction: bomb last, then lowest top card, then fewest cards, pass only when nothing else ----
const play = (decks, ...cards) => ({ cards, pattern: classify(cards, decks, true) });
const one = (...c) => play(1, ...c);

// catches: a bomb picked over a plain play, a higher top card picked, a run/pair picked over an equal-top single.
test("lowestAction: one deck: runs, pairs, bombs, ties", () => {
  const quad = one(card(0, 0), card(0, 1), card(0, 2), card(0, 3));
  assert.equal(quad.pattern.kind, "bomb");
  const single9 = one(card(6, 0)), single5 = one(card(2, 3));
  const run345 = one(card(1, 0), card(2, 0), card(3, 0)); // top card is the rank-3 card
  const pair5 = one(card(2, 0), card(2, 3));
  // the bomb holds the lowest ranks but still loses to any plain play
  assert.equal(lowestAction([quad, single9, PASS]), single9);
  assert.equal(lowestAction([PASS, single9, quad]), single9);
  // lowest top card wins even when it is a run
  assert.equal(lowestAction([single9, run345, quad]), run345);
  assert.equal(lowestAction([run345, single9]), run345);
  // equal top card: fewest cards (single 5 spade vs pair 5 hearts+spade vs a run topping at that same card)
  const run345Top = one(card(0, 0), card(1, 0), card(2, 3)); // top card = card(2,3) = single5's card
  assert.equal(run345Top.pattern.topCard, single5.pattern.topCard);
  assert.equal(lowestAction([run345Top, pair5, single5]), single5);
  assert.equal(lowestAction([pair5, run345Top]), pair5);
  // a lower top card beats fewer cards
  assert.equal(lowestAction([single9, pair5]), pair5);
  // bomb only (plus pass): the bomb is played
  assert.equal(lowestAction([PASS, quad]), quad);
  // pass only when nothing can be played
  assert.equal(lowestAction([PASS]), PASS);
  assert.equal(lowestAction([]), PASS);
});

test("lowestAction: two decks: 4 of a kind is a plain set, 5+ is a bomb", () => {
  const two = (...c) => play(2, ...c);
  const quad = two(card(0, 0), card(0, 1), card(0, 2), card(0, 3));
  const five = two(card(0, 0), card(0, 1), card(0, 2), card(0, 3), card(0, 0, 0));
  assert.equal(quad.pattern.kind, "set", "4 of a kind with 2 decks is not a bomb");
  assert.equal(five.pattern.kind, "bomb");
  const king = two(card(10, 0));
  assert.equal(lowestAction([king, five]), king, "the 5-bomb loses to a plain single even though its rank is lower");
  assert.equal(lowestAction([five, king, quad]), quad, "the quad is a plain play with the lowest top card");
  assert.equal(lowestAction([five, PASS]), five, "bomb alone: played");
  // two bombs: lowest top card (size is only the tie-break)
  const six = two(card(5, 0), card(5, 1), card(5, 2), card(5, 3), card(5, 0, 0), card(5, 1, 0));
  const fiveHigh = two(card(9, 0), card(9, 1), card(9, 2), card(9, 3), card(9, 0, 0));
  assert.equal(lowestAction([fiveHigh, six]), six);
});

test("lowestAction: does not mutate its input", () => {
  const a = [one(card(9, 0)), PASS, one(card(1, 0))];
  const copy = [...a];
  lowestAction(a);
  assert.deepEqual(a, copy);
});

// ---- the server: counting emotes and the draw ----
// Emotes are one a second per seat; the server reads Date.now(), so the tests jump it forward instead of sleeping.
const realNow = Date.now;
let skew = 0;
Date.now = () => realNow() + skew;

const servers = [];
async function boot(options = {}) {
  const server = await startServer({ botDelayMs: 0, ...options });
  servers.push(server);
  return server;
}
after(async () => {
  Date.now = realNow;
  await Promise.all(servers.map((s) => s.close()));
});

class Client {
  constructor(server) {
    this.msgs = [];
    this.waiters = [];
    this.ws = new WebSocket(`ws://localhost:${server.port}/ws`);
    this.ws.on("message", (d) => {
      const m = JSON.parse(d);
      this.msgs.push(m);
      this.waiters = this.waiters.filter((w) => !w(m));
    });
    this.opened = new Promise((r) => this.ws.once("open", r));
  }
  send(msg) {
    this.ws.send(JSON.stringify(msg));
  }
  waitFor(pred, ms = 20000) {
    const found = this.msgs.find(pred);
    if (found) return Promise.resolve(found);
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(`timeout; last: ${JSON.stringify(this.msgs.slice(-2))}`)), ms);
      this.waiters.push((m) => (pred(m) ? (clearTimeout(timer), resolve(m), true) : false));
    });
  }
  count(type) {
    return this.msgs.filter((m) => m.type === type).length;
  }
  // One emote, sent a second after the last one (by the clock), resolved when it is echoed back.
  async emote(emoji, { gap = true } = {}) {
    if (gap) skew += 1100;
    const n = this.count("emote");
    this.send({ type: "emote", emoji });
    await this.waitFor(() => this.count("emote") > n);
  }
}

// Seat 1 is a bot whose agent always takes the highest play; its lowest play is the 3 of the first suit.
const scenario = () => ({
  numPlayers: 3,
  hands: [[card(0, 0), card(12, 3)], [card(3, 0), card(9, 0), card(10, 0)], [card(4, 0), card(5, 0)]],
  turn: 0, table: null, tableSeat: null, passed: [false, false, false], finishOrder: [], openingCard: null,
});
const top = (calls) => ({ act: (obs, actions) => (obs.seat === 1 && calls.n++, actions.filter((a) => a !== PASS).sort((a, b) => b.pattern.topCard - a.pattern.topCard)[0] ?? PASS) });

async function lobby(server) {
  const host = new Client(server);
  await host.opened;
  host.send({ type: "create", name: "host", numPlayers: 3, target: 6, scenario: scenario() });
  await host.waitFor((m) => m.type === "joined");
  for (const seat of [1, 2]) host.send({ type: "setSeat", seat, agent: "top" });
  return host;
}
// Hand 1: the host leads their 3, the bot at seat 1 answers. Returns the bot's reply: [10] (agent) or [3] (lowest).
async function botReply(host) {
  host.send({ type: "start" });
  await host.waitFor((m) => m.type === "state" && m.turn === 0);
  host.send({ type: "move", action: [card(0, 0)] });
  const st = await host.waitFor((m) => m.type === "state" && m.history.length >= 2);
  return st.history[1].action;
}
const AGENT_PICK = [card(10, 0)], LOWEST = [card(3, 0)];
const low = (calls) => ({ act: (obs, actions) => (obs.seat === 1 && calls.n++, lowestAction(actions)) }); // for 🥜: the agent plays low

// Runs a lobby: `emotes` sent before the start, then one bot move under `draw`.
async function run(emotes, draw, opts = {}) {
  const calls = { n: 0 };
  const server = await boot({ agents: { top: (opts.low ? low : top)(calls) }, calmRandom: () => draw });
  const host = await lobby(server);
  for (const e of emotes) await host.emote(e, opts);
  const reply = await botReply(host);
  await new Promise((r) => setTimeout(r, 50));
  const said = host.msgs.filter((m) => m.type === "emote" && m.seat === 1).map((m) => m.emoji);
  host.ws.close();
  return { reply, calls: calls.n, said };
}
const calm = (n) => Array(n).fill("Keep it calm");

// catches: counting wrong (an off-by-one step, a step bigger than 0.01%), a draw at or above the chance playing low.
test("keep it calm: each emote is +0.01%: the draw is compared to n * 0.0001", async () => {
  assert.deepEqual((await run(calm(0), 0)).reply, AGENT_PICK, "0 calm, draw 0: agent (chance is 0, strict <)");
  assert.deepEqual((await run(calm(3), 0.00029)).reply, LOWEST, "3 calm = 0.03%, draw 0.029% plays low");
  assert.deepEqual((await run(calm(3), 0.00031)).reply, AGENT_PICK, "3 calm, draw 0.031% is not under it");
  assert.deepEqual((await run(calm(3), 0.0004)).reply, AGENT_PICK, "3 calm, draw 0.04%: agent");
});

// catches: no cap, or a cap above 1%. 100 emotes reach 1% (a float step short of it); 150 would be 1.5% without a cap.
test("keep it calm: capped at 1% total", async () => {
  assert.deepEqual((await run(calm(99), 0.0099)).reply, AGENT_PICK, "99 calm = 0.99%: a 0.99% draw is not under it");
  assert.deepEqual((await run(calm(99), 0.00989)).reply, LOWEST, "99 calm: 0.989% plays low");
  const r = await run(calm(150), 0.0099999);
  assert.deepEqual(r.reply, LOWEST, "150 calm: 1% is reached, 0.99999% plays low");
  assert.equal(r.calls, 0, "agent not asked");
  assert.deepEqual((await run(calm(150), 0.01)).reply, AGENT_PICK, "150 calm: still 1%, a 1% draw is not under it");
  assert.deepEqual((await run(calm(150), 0.0125)).reply, AGENT_PICK, "150 calm: not 1.5%");
});

// catches: a rate-limited emote still counting (the limit is checked after the count), or the limit hiding real ones.
test("keep it calm: emotes dropped by the one-a-second limit add nothing", async () => {
  const calls = { n: 0 };
  const server = await boot({ agents: { top: top(calls) }, calmRandom: () => 0.00015 });
  const host = await lobby(server);
  skew += 1100;
  for (let i = 0; i < 5; i++) host.send({ type: "emote", emoji: "Keep it calm" }); // same instant: 1 gets through
  await host.waitFor((m) => m.type === "emote");
  await new Promise((r) => setTimeout(r, 300));
  assert.equal(host.count("emote"), 1, "only one of five echoed");
  assert.deepEqual(await botReply(host), AGENT_PICK, "chance is 0.01%, not 0.05%: draw 0.015% is over it");
  // after the clock moves on, the next one counts: 0.02% now
  const calls2 = { n: 0 };
  const s2 = await boot({ agents: { top: top(calls2) }, calmRandom: () => 0.00015 });
  const h2 = await lobby(s2);
  skew += 1100;
  h2.send({ type: "emote", emoji: "Keep it calm" });
  await h2.waitFor((m) => m.type === "emote");
  h2.send({ type: "emote", emoji: "Keep it calm" }); // same instant: dropped
  await new Promise((r) => setTimeout(r, 200));
  assert.equal(h2.count("emote"), 1);
  await h2.emote("Keep it calm"); // a second later: counted
  assert.deepEqual(await botReply(h2), LOWEST, "two counted = 0.02%, draw 0.015% plays low");
  assert.equal(calls2.n, 0);
  host.ws.close();
  h2.ws.close();
});

// catches: counting by substring/case/trim, other phrases, emoji, the picture token, or typed text.
test("keep it calm: other emotes add nothing", async () => {
  const others = ["Go high", "beech", "drop-sack", "😀", "👍🏽", "keep it calm", "KEEP IT CALM", "Keep it calm!", "Keep it calm please", "calm", " Keep it calm", "Keep it calm ", "hello"];
  const r = await run(others, 0.00005); // one counted calm would be 0.01% and play low
  assert.deepEqual(r.reply, AGENT_PICK);
  assert.equal(r.calls, 1);
});

// catches: an invalid emote (error) still counting.
test("keep it calm: a refused (invalid) emote adds nothing", async () => {
  const calls = { n: 0 };
  const server = await boot({ agents: { top: top(calls) }, calmRandom: () => 0.00005 });
  const host = await lobby(server);
  host.send({ type: "emote", emoji: "Keep it calm\n" });
  await host.waitFor((m) => m.type === "error");
  assert.deepEqual(await botReply(host), AGENT_PICK);
  host.ws.close();
});

// catches: the chance being server-wide instead of per lobby, or missed when sent mid-hand.
test("keep it calm: per lobby, and counts when sent during a hand", async () => {
  const calls = { n: 0 };
  const server = await boot({ agents: { top: top(calls) }, calmRandom: () => 0.00005 });
  const quiet = await lobby(server), loud = await lobby(server);
  await loud.emote("Keep it calm");
  assert.deepEqual(await botReply(quiet), AGENT_PICK, "other lobby: unchanged");
  assert.deepEqual(await botReply(loud), LOWEST, "this lobby: low");

  // mid-hand: emote after the deal, before the bot answers
  const s2 = await boot({ agents: { top: top(calls) }, calmRandom: () => 0.00005 });
  const h = await lobby(s2);
  h.send({ type: "start" });
  await h.waitFor((m) => m.type === "state" && m.turn === 0);
  await h.emote("Keep it calm");
  h.send({ type: "move", action: [card(0, 0)] });
  const st = await h.waitFor((m) => m.type === "state" && m.history.length >= 2);
  assert.deepEqual(st.history[1].action, LOWEST);
  quiet.ws.close(); loud.ws.close(); h.ws.close();
});

// catches: the low move being played illegally, or a bot with no play stalling: lowest pass/play on a full game.
test("keep it calm at full chance: a whole match between bots still finishes", async () => {
  const server = await boot({ calmRandom: () => 0 }); // 0 < chance only once calm > 0
  const host = new Client(server);
  await host.opened;
  host.send({ type: "create", name: "host", numPlayers: 4, target: 1 });
  await host.waitFor((m) => m.type === "joined");
  for (const seat of [1, 2, 3]) host.send({ type: "setSeat", seat, agent: "greedy" });
  await host.emote("Keep it calm");
  host.send({ type: "start" });
  // host passes/plays its first legal action each turn
  const { legalActions } = await import("../engine/game.js");
  host.ws.on("message", (d) => {
    const m = JSON.parse(d);
    if (m.type === "state" && m.turn === m.seat && !m.sweep) {
      const hands = m.cardsLeft.map(() => []);
      hands[m.seat] = m.hand;
      const [first] = legalActions({ hands, numDecks: m.numDecks, table: m.table, turn: m.turn, openingCard: m.openingCard });
      host.send({ type: "move", action: first === PASS ? PASS : first.cards });
    }
  });
  const over = await host.waitFor((m) => m.type === "handOver", 60000);
  assert.ok(over, "hand finished");
  assert.equal(host.msgs.filter((m) => m.type === "error").length, 0, "no server error");
  host.ws.close();
});

// ---- 🥜 (nuts): the opposite of "Keep it calm" ----

// catches: a plain play picked over a bomb, the smaller bomb picked, a lower top card or fewer cards picked on a tie.
test("strongestAction: biggest bomb first, then highest top card, then most cards; pass only when nothing else", () => {
  const quad = one(card(0, 0), card(0, 1), card(0, 2), card(0, 3)), quad9 = one(card(6, 0), card(6, 1), card(6, 2), card(6, 3));
  const single2 = one(card(12, 3)), single5 = one(card(2, 3)), pair5 = one(card(2, 0), card(2, 3)), run345 = one(card(0, 0), card(1, 0), card(2, 3));
  assert.equal(strongestAction([single2, quad, PASS]), quad, "any bomb beats the top single");
  assert.equal(strongestAction([quad, quad9]), quad9, "the higher bomb");
  assert.equal(strongestAction([single5, single2]), single2);
  assert.equal(strongestAction([single5, pair5]), pair5, "same top card: more cards");
  assert.equal(strongestAction([pair5, run345]), run345);
  assert.equal(strongestAction([PASS]), PASS);
  const two = (...c) => play(2, ...c);
  const five = two(card(0, 0), card(0, 1), card(0, 2), card(0, 3), card(0, 0, 0)), six = two(card(0, 0), card(0, 1), card(0, 2), card(0, 3), card(0, 0, 0), card(0, 1, 0));
  const fiveK = two(card(10, 0), card(10, 1), card(10, 2), card(10, 3), card(10, 0, 0));
  assert.equal(strongestAction([fiveK, six, five]), six, "two decks: the bomb with more cards wins over a higher one");
});

const heat = (n) => Array(n).fill("🥜");
// catches: 🥜 doing nothing, counting off by a step, missing the 1% cap, or sharing calm's chance.
test("🥜 nuts: each emote is +0.01% (cap 1%) that the bot plays its strongest move", async () => {
  assert.deepEqual((await run(heat(0), 0, { low: true })).reply, LOWEST, "none: the agent's low pick");
  assert.deepEqual((await run(heat(3), 0.00029, { low: true })).reply, AGENT_PICK, "3 = 0.03%: the strongest (king)");
  assert.deepEqual((await run(heat(3), 0.00031, { low: true })).reply, LOWEST, "a draw over it: the agent");
  const r = await run(heat(150), 0.0099999, { low: true });
  assert.deepEqual(r.reply, AGENT_PICK, "capped at 1%");
  assert.equal(r.calls, 0, "agent not asked");
  assert.deepEqual(r.said, ["cyp"], "the bot says cyp");
  const plain = await run(heat(150), 0.01, { low: true });
  assert.deepEqual(plain.reply, LOWEST, "not above 1%");
  assert.deepEqual(plain.said, [], "says nothing on its own pick");
  assert.deepEqual((await run(calm(3), 0)).said, ["i got us"], "calm pick: i got us");
  // Both at a table: calm's band first, then heat's band right after it.
  assert.deepEqual((await run([...calm(2), ...heat(2)], 0.00015)).reply, LOWEST, "inside calm's 0.02%");
  assert.deepEqual((await run([...calm(2), ...heat(2)], 0.00035, { low: true })).reply, AGENT_PICK, "inside heat's next 0.02%");
});
