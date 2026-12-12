import assert from "node:assert/strict";
import { after, test } from "node:test";
import WebSocket from "ws";

import { card } from "../engine/cards.js";
import { PASS, legalActions } from "../engine/game.js";
import { classify } from "../engine/patterns.js";
import { DEFAULT_EMOJI, NUTS, isEmote } from "../client/emote.js";
import { lowestAction, startServer, strongestAction } from "../server/index.js";

// QA edge tests for the 🥜 emote, the "i got us" / "cyp" bot lines and "im chopped".
const play = (decks, ...cards) => ({ cards, pattern: classify(cards, decks, true) });

// ---- strongestAction ----
// catches: the comparator mixing "bomb first" with "more cards" for non-bombs, or mutating input.
test("strongestAction: bombs outrank everything; plain plays never compare size before top card", () => {
  const one = (...c) => play(1, ...c);
  const quad = one(card(0, 0), card(0, 1), card(0, 2), card(0, 3));
  const single2 = one(card(12, 3)), pair3 = one(card(0, 0), card(0, 1));
  // a pair of low cards must lose to a single 2 even though it has more cards
  assert.equal(strongestAction([pair3, single2]), single2);
  assert.equal(strongestAction([pair3, single2, quad, PASS]), quad);
  const input = [PASS, pair3, quad];
  const copy = [...input];
  strongestAction(input);
  assert.deepEqual(input, copy, "input untouched");
  assert.equal(strongestAction([]), PASS);
  // two decks: a 4-of-a-kind is not a bomb, so a bigger plain top card beats it, a 5-bomb beats both
  const two = (...c) => play(2, ...c);
  const q2 = two(card(12, 0), card(12, 1), card(12, 2), card(12, 3)), single = two(card(12, 3));
  const five = two(card(0, 0), card(0, 1), card(0, 2), card(0, 3), card(0, 0, 0));
  assert.equal(q2.pattern.kind, "set");
  assert.equal(strongestAction([q2, five, single]), five);
  assert.equal(strongestAction([single, q2]).cards.length >= 1, true);
  // same size bombs: higher top card
  const fiveK = two(card(10, 0), card(10, 1), card(10, 2), card(10, 3), card(10, 0, 0));
  assert.equal(strongestAction([five, fiveK]), fiveK);
  assert.equal(strongestAction([fiveK, five]), fiveK);
});

// ---- client constants ----
test("DEFAULT_EMOJI is the nuts emoji and a valid emote", () => {
  assert.deepEqual(DEFAULT_EMOJI, [NUTS]);
  assert.equal(NUTS, "🥜");
  assert.ok(isEmote(NUTS));
});

// ---- server ----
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
  send(msg) { this.ws.send(JSON.stringify(msg)); }
  waitFor(pred, ms = 20000) {
    const found = this.msgs.find(pred);
    if (found) return Promise.resolve(found);
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(`timeout; last: ${JSON.stringify(this.msgs.slice(-2))}`)), ms);
      this.waiters.push((m) => (pred(m) ? (clearTimeout(timer), resolve(m), true) : false));
    });
  }
  count(type) { return this.msgs.filter((m) => m.type === type).length; }
  async emote(emoji) {
    skew += 1100;
    const n = this.count("emote");
    this.send({ type: "emote", emoji });
    await this.waitFor((m) => m.type === "emote" && this.count("emote") > n);
  }
  said(seat) { return this.msgs.filter((m) => m.type === "emote" && m.seat === seat).map((m) => m.emoji); }
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const scen = (hands) => ({
  numPlayers: 3, hands, turn: 0, table: null, tableSeat: null, passed: [false, false, false], finishOrder: [], openingCard: null,
});
// Seat 1's agent plays its lowest; seat 1 holds 3, 9, K.
const lowAgent = { act: (obs, actions) => lowestAction(actions) };
const NORMAL = [[card(0, 0), card(12, 3)], [card(3, 0), card(9, 0), card(10, 0)], [card(4, 0), card(5, 0)]];

async function lobby(server, hands = NORMAL, lead = [card(0, 0)]) {
  const host = new Client(server);
  await host.opened;
  host.send({ type: "create", name: "host", numPlayers: 3, target: 6, scenario: scen(hands) });
  await host.waitFor((m) => m.type === "joined");
  for (const seat of [1, 2]) host.send({ type: "setSeat", seat, agent: "low" });
  host.lead = async () => {
    host.send({ type: "start" });
    await host.waitFor((m) => m.type === "state" && m.turn === 0);
    host.send({ type: "move", action: lead });
    await host.waitFor((m) => m.type === "state" && m.history.length >= 2);
    await sleep(80);
  };
  return host;
}
const reply = (host) => host.msgs.findLast((m) => m.type === "state" && m.history.length >= 2).history[1].action;
const nuts = (n) => Array(n).fill(NUTS);
const calm = (n) => Array(n).fill("Keep it calm");

async function run(emotes, draw, opts = {}) {
  const server = await boot({ agents: { low: lowAgent }, calmRandom: () => draw });
  const host = await lobby(server, opts.hands, opts.lead);
  for (const e of emotes) await host.emote(e);
  await host.lead();
  const r = { reply: reply(host), said: host.said(1), host };
  host.ws.close();
  return r;
}
const STRONG = [card(10, 0)], LOW = [card(3, 0)];

// catches: the rate limit checked after the count (flood of 🥜 in one instant counted five times).
test("🥜: five in the same instant count once (0.01%)", async () => {
  const server = await boot({ agents: { low: lowAgent }, calmRandom: () => 0.00015 });
  const host = await lobby(server);
  skew += 1100;
  for (let i = 0; i < 5; i++) host.send({ type: "emote", emoji: NUTS });
  await host.waitFor((m) => m.type === "emote");
  await sleep(300);
  assert.equal(host.count("emote"), 1, "one echoed");
  await host.lead();
  assert.deepEqual(reply(host), LOW, "chance 0.01%: draw 0.015% is over it, agent plays low");
  assert.deepEqual(host.said(1), [], "no cyp");
  host.ws.close();
});

// catches: lookalikes counting (typed text with peanuts, whitespace, other emoji, another phrase, invalid emote).
test("🥜: only the exact emoji counts; lookalikes and refused emotes add nothing", async () => {
  const server = await boot({ agents: { low: lowAgent }, calmRandom: () => 0.00005 });
  const host = await lobby(server);
  for (const e of ["🥜🥜", "🥜 ", " 🥜", "peanut 🥜", "🌰", "🐿️", "Go high"]) await host.emote(e);
  skew += 1100;
  host.send({ type: "emote", emoji: "🥜\n" });
  await host.waitFor((m) => m.type === "error");
  await host.lead();
  assert.deepEqual(reply(host), LOW, "agent's own low pick: no count");
  assert.deepEqual(host.said(1), []);
  host.ws.close();
});

// catches: heat counted per server instead of per lobby; 🥜 not counting mid-hand.
test("🥜: per lobby, and counts when sent mid-hand", async () => {
  const server = await boot({ agents: { low: lowAgent }, calmRandom: () => 0.00005 });
  const quiet = await lobby(server), loud = await lobby(server);
  await loud.emote(NUTS);
  await quiet.lead(); await loud.lead();
  assert.deepEqual(reply(quiet), LOW, "other lobby unchanged");
  assert.deepEqual(reply(loud), STRONG, "this lobby: strongest");
  const s2 = await boot({ agents: { low: lowAgent }, calmRandom: () => 0.00005 });
  const h = await lobby(s2);
  h.send({ type: "start" });
  await h.waitFor((m) => m.type === "state" && m.turn === 0);
  await h.emote(NUTS);
  h.send({ type: "move", action: [card(0, 0)] });
  await h.waitFor((m) => m.type === "state" && m.history.length >= 2);
  assert.deepEqual(reply(h), STRONG);
  quiet.ws.close(); loud.ws.close(); h.ws.close();
});

// catches: bands overlapping or sharing the cap: at both caps calm is [0,1%), 🥜 is [1%,2%), the agent above.
test("calm and 🥜 at both caps: bands are [0,1%) calm, [1%,2%) 🥜, then the agent", async () => {
  const both = [...calm(120), ...nuts(120)];
  const a = await run(both, 0.0099, {});
  assert.deepEqual(a.reply, LOW); assert.deepEqual(a.said, ["i got us"], "inside calm band");
  const b = await run(both, 0.01, {});
  assert.deepEqual(b.reply, STRONG); assert.deepEqual(b.said, ["cyp"], "exactly at 1% is 🥜's first draw");
  const c = await run(both, 0.0199, {});
  assert.deepEqual(c.reply, STRONG); assert.deepEqual(c.said, ["cyp"]);
  const d = await run(both, 0.02, {});
  assert.deepEqual(d.reply, LOW); assert.deepEqual(d.said, [], "at 2% the agent decides");
  const e = await run(both, 0.5, {});
  assert.deepEqual(e.said, []);
});

// catches: 🥜 with no calm emotes starting its band at 1% (calm cap) instead of 0.
test("🥜 alone: band starts at 0; calm alone: no cyp", async () => {
  assert.deepEqual((await run(nuts(1), 0)).said, ["cyp"], "draw 0 under heat 0.01%");
  assert.deepEqual((await run(nuts(1), 0.0001)).said, [], "draw at the edge is not under it");
  assert.deepEqual((await run(calm(1), 0.00005)).said, ["i got us"]);
  assert.deepEqual((await run([], 0)).said, [], "no emotes at all: chance 0, nothing said");
});

// catches: saying "i got us"/"cyp" on a forced pass (the pick is a pass), or on a pass the roll chose.
test("no line when the picked move is a pass", async () => {
  // host leads 2 of spades; the bots hold only low cards, so their only legal action is pass.
  const hands = [[card(12, 3), card(0, 0)], [card(3, 0), card(9, 0), card(10, 0)], [card(4, 0), card(5, 0)]];
  for (const emotes of [nuts(2), calm(2)]) {
    const server = await boot({ agents: { low: lowAgent }, calmRandom: () => 0 });
    const host = new Client(server);
    await host.opened;
    host.send({ type: "create", name: "host", numPlayers: 3, target: 6, scenario: scen(hands) });
    await host.waitFor((m) => m.type === "joined");
    for (const seat of [1, 2]) host.send({ type: "setSeat", seat, agent: "low" });
    for (const e of emotes) await host.emote(e);
    host.send({ type: "start" });
    await host.waitFor((m) => m.type === "state" && m.turn === 0);
    host.send({ type: "move", action: [card(12, 3)] });
    await host.waitFor((m) => m.type === "state" && m.history.length >= 3, 5000).catch(() => {});
    await sleep(150);
    const st = host.msgs.findLast((m) => m.type === "state");
    assert.ok(st.history.length >= 2, "bots acted");
    assert.ok(st.history.slice(1).every((h) => h.action === PASS || h.action === "pass"), `bots passed: ${JSON.stringify(st.history)}`);
    assert.deepEqual([...host.said(1), ...host.said(2)], [], "nothing said on a pass");
    host.ws.close();
  }
});

// catches: the "cyp"/"i got us" lines counting as emotes toward the chance (self-feeding), or the host being echoed wrongly.
test("bot lines come from the bot's seat and do not feed the chance", async () => {
  const server = await boot({ agents: { low: lowAgent }, calmRandom: () => 0.00015 });
  const host = await lobby(server);
  await host.emote(NUTS); // heat 0.01%: draw 0.015% is over it
  await host.lead();
  assert.deepEqual(host.said(1), []);
  assert.deepEqual(host.said(0), [NUTS], "only the host's own emote at seat 0");
  host.ws.close();
});

// ---- im chopped ----
const rank0 = { act: (obs, actions) => actions[0], rank: (obs, actions) => actions.map((action) => ({ action, value: 0 })) };
const ruler = (below, total) => ({ samples: 2, values: [...Array(below).fill(-1), ...Array(total - below).fill(1)] });

async function deal(opts = {}) {
  const { rulers = { "fake-4p": ruler(0, 100) }, agents = { fake: rank0 }, models = [{ agent: "fake", numPlayers: [4] }], humanSeats = 1, hands = 1, scenario } = opts;
  const server = await startServer({ botDelayMs: 0, agents, models, rulers });
  const host = new Client(server);
  await host.opened;
  host.send({ type: "create", name: "host", numPlayers: 4, target: 6, ...(scenario ? { scenario } : {}) });
  await host.waitFor((m) => m.type === "joined");
  for (const seat of [1, 2, 3]) host.send({ type: "setSeat", seat, agent: "fake" });
  await sleep(50);
  host.send({ type: "start" });
  await sleep(600);
  const out = { chopped: () => host.msgs.filter((m) => m.type === "emote" && m.emoji === "im chopped").map((m) => m.seat).sort(), host, server };
  return out;
}

// catches: < vs <=; rounding; boundary at 10.
test("im chopped: score 9 speaks, 10 stays silent (the < 10 boundary on the displayed score)", async () => {
  const nine = await deal({ rulers: { "fake-4p": ruler(9, 100) } });
  assert.deepEqual(nine.chopped(), [1, 2, 3], "score 9");
  nine.host.ws.close(); await nine.server.close();
  const ten = await deal({ rulers: { "fake-4p": ruler(10, 100) } });
  assert.deepEqual(ten.chopped(), [], "score 10");
  ten.host.ws.close(); await ten.server.close();
  const rounded = await deal({ rulers: { "fake-4p": ruler(19, 200) } }); // 9.5 -> rounds to 10, same as the strength message
  assert.deepEqual(rounded.chopped(), [], "9.5 rounds to 10");
  rounded.host.ws.close(); await rounded.server.close();
});

// catches: speaking when no score exists (no ruler, stale ruler model, agent without rank), or an error escaping.
test("im chopped: no ruler, ruler for another model, or no rank() means silence", async () => {
  const none = await deal({ rulers: {} });
  assert.deepEqual(none.chopped(), [], "no ruler");
  assert.equal(none.host.count("error"), 0);
  none.host.ws.close(); await none.server.close();
  const stale = await deal({ models: [{ agent: "fake", numPlayers: [4], model: "new.onnx" }], rulers: { "fake-4p": { ...ruler(0, 100), model: "old.onnx" } } });
  assert.deepEqual(stale.chopped(), [], "ruler for another checkpoint");
  stale.host.ws.close(); await stale.server.close();
  const norank = await deal({ agents: { fake: { act: rank0.act } } });
  assert.deepEqual(norank.chopped(), [], "agent has no rank");
  norank.host.ws.close(); await norank.server.close();
});

// catches: a scenario deal speaking; a bot saying it twice on one deal.
test("im chopped: never on a set-up position, exactly once per bot on a fresh deal", async () => {
  const s = { numPlayers: 4, hands: [[card(0, 0), card(12, 3)], [card(3, 0)], [card(4, 0)], [card(5, 0)]], turn: 0, table: null, tableSeat: null, passed: [false, false, false, false], finishOrder: [], openingCard: null };
  const sc = await deal({ scenario: s });
  assert.deepEqual(sc.chopped(), [], "scenario");
  sc.host.ws.close(); await sc.server.close();
  const fresh = await deal();
  const all = fresh.host.msgs.filter((m) => m.type === "emote" && m.emoji === "im chopped");
  assert.equal(all.length, 3, "one each");
  fresh.host.ws.close(); await fresh.server.close();
});

// catches: the hand ending/dealing again without the line; or the stale-deal guard dropping the second deal's line.
test("im chopped: speaks again at the next deal", async () => {
  // boot() puts the server on the after() list: a failure here used to leave it open, and the file never exited (the CI hang).
  const server = await boot({ agents: { fake: rank0 }, models: [{ agent: "fake", numPlayers: [4] }], rulers: { "fake-4p": ruler(0, 100) }, calmRandom: () => 1 });
  const host = new Client(server);
  await host.opened;
  host.send({ type: "create", name: "host", numPlayers: 4, target: 6 });
  await host.waitFor((m) => m.type === "joined");
  for (const seat of [1, 2, 3]) host.send({ type: "setSeat", seat, agent: "fake" });
  host.ws.on("message", (d) => {
    const m = JSON.parse(d);
    if (m.type === "state" && m.turn === m.seat && !m.sweep) {
      // The host passes when it may. On a lead (it holds the opening card, or everyone passed) a pass is illegal, so it plays its first legal move.
      const hands = m.cardsLeft.map(() => []); hands[m.seat] = m.hand;
      const legal = legalActions({ hands, numDecks: m.numDecks, table: m.table, turn: m.turn, openingCard: m.openingCard });
      const move = legal.includes(PASS) ? PASS : legal[0].cards;
      host.send({ type: "move", action: move });
    }
  });
  host.send({ type: "start" });
  await host.waitFor((m) => m.type === "handOver", 30000).catch(() => null);
  const over = host.msgs.some((m) => m.type === "handOver");
  if (over) {
    host.send({ type: "nextHand" });
    await sleep(800);
    const per = [1, 2, 3].map((seat) => host.said(seat).filter((e) => e === "im chopped").length);
    assert.deepEqual(per, [2, 2, 2], "two deals, two lines each");
  } else {
    assert.fail("hand did not end (host passing)");
  }
  host.ws.close(); await server.close();
});

// catches: the chopped scoring starving or changing a person's own `strength` request, or sharing a cache wrongly.
test("im chopped: a person's strength request right after the deal is still answered, same score", async () => {
  const server = await startServer({ botDelayMs: 0, agents: { fake: rank0 }, models: [{ agent: "fake", numPlayers: [4] }], rulers: { "fake-4p": ruler(50, 100) } });
  const host = new Client(server);
  await host.opened;
  host.send({ type: "create", name: "host", numPlayers: 4, target: 6 });
  await host.waitFor((m) => m.type === "joined");
  for (const seat of [1, 2, 3]) host.send({ type: "setSeat", seat, agent: "fake" });
  host.send({ type: "start" });
  const st = await host.waitFor((m) => m.type === "state");
  host.send({ type: "strength", id: 7, agent: "fake", numPlayers: 4, hand: st.hand });
  const r = await host.waitFor((m) => m.type === "strength" && m.id === 7);
  assert.equal(r.score, 50);
  assert.equal(r.points, 0);
  host.ws.close(); await server.close();
});
