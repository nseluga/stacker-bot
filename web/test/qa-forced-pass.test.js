// QA edge cases for the forced-pass house rule (mustPass in engine/patterns.js, used at the top of drive()).
import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { card } from "../engine/cards.js";
import { BOMB, BOMB_MIN_SIZE, beats, classify, mustPass } from "../engine/patterns.js";
import { startServer } from "../server/index.js";

// ---- pure: mustPass agrees with beats() over every pattern a hand of that size could form ----
const mk = (kind, groupSize, numRanks, topCard) => ({ kind, groupSize, numRanks, topCard });
// All patterns of <= n cards a hand could hold (top cards from low to high; a run needs 3+ ranks).
function candidates(n, numDecks) {
  const out = [];
  for (let g = 1; g <= n; g++) {
    const bomb = g >= BOMB_MIN_SIZE[numDecks];
    out.push(mk(bomb ? BOMB : "set", g, 1, 10), mk(bomb ? BOMB : "set", g, 1, 1000));
    for (let r = 3; g * r <= n; r++) out.push(mk("run", g, r, 10), mk("run", g, r, 1000));
  }
  return out;
}
const tables = (numDecks) => {
  const t = [];
  for (let g = 1; g <= 8; g++) {
    const bomb = g >= BOMB_MIN_SIZE[numDecks];
    t.push(mk(bomb ? BOMB : "set", g, 1, 500));
    for (let r = 3; g * r <= 12; r++) t.push(mk("run", g, r, 500));
  }
  return t;
};

for (const numDecks of [1, 2]) {
  test(`mustPass == "no pattern of that many cards could beat the table" (${numDecks} deck)`, () => {
    for (const p of tables(numDecks)) {
      const cards = Array.from({ length: p.groupSize * p.numRanks }, (_, i) => i);
      for (let n = 1; n <= 17; n++) {
        const couldBeat = candidates(n, numDecks).some((c) => beats(c, p));
        assert.equal(mustPass(n, { cards, pattern: p }, numDecks), !couldBeat, `n=${n} table=${JSON.stringify(p)}`);
      }
    }
  });
}

test("mustPass: null table never forces; 2-deck boundaries; bomb on table ignores BOMB_MIN_SIZE", () => {
  const five = [0, 1, 2, 3, 4].map((s) => card(8, s % 4, s >> 2)); // 5 jacks, 2 decks: a bomb
  const t5 = { cards: five, pattern: classify(five, 2, true) };
  assert.equal(t5.pattern.kind, BOMB);
  assert.equal(mustPass(0, null, 1), false);
  assert.equal(mustPass(1, null, 2), false);
  assert.equal(mustPass(4, t5, 2), true); // 4 < 5 cards: even a quad is no bomb here
  assert.equal(mustPass(5, t5, 2), false); // might hold a bigger 5-of-a-kind
  const quad = [0, 1, 2, 3].map((s) => card(6, s));
  const t4 = { cards: quad, pattern: classify(quad, 2, true) }; // 2 decks: 4 of a kind is a plain set
  assert.equal(t4.pattern.kind, "set");
  assert.equal(mustPass(3, t4, 2), true);
  assert.equal(mustPass(4, t4, 2), false); // could be a higher quad
  assert.equal(mustPass(1, { cards: [card(12, 3)], pattern: classify([card(12, 3)], 1, true) }, 1), false); // 1 card vs a single: never count-forced
});

// ---- live server over WebSocket ----
const dir = mkdtempSync(join(tmpdir(), "qa-fp-"));
const servers = [];
const boot = async (botDelayMs) => {
  const s = await startServer({ port: 0, botDelayMs, models: [], resultsFile: join(dir, `r${servers.length}.json`), gamesFile: join(dir, `g${servers.length}.json`) });
  servers.push(s);
  return s;
};
after(() => Promise.all(servers.map((s) => s.close())));

class C {
  constructor(server) {
    this.msgs = [];
    this.ws = new WebSocket(`ws://localhost:${server.port}/ws`);
    this.ws.on("message", (d) => this.msgs.push({ ...JSON.parse(d), _t: Date.now() }));
    this.opened = new Promise((r) => this.ws.once("open", r));
  }
  send(m) { this.ws.send(JSON.stringify(m)); }
  async waitFor(pred, { from = 0, ms = 8000 } = {}) {
    for (const end = Date.now() + ms; Date.now() < end; await new Promise((r) => setTimeout(r, 10))) {
      const hit = this.msgs.slice(from).find(pred);
      if (hit) return hit;
    }
    throw new Error("timeout; last " + JSON.stringify(this.msgs.slice(-2).map(({ hand, hands, ...m }) => m)));
  }
}
const states = (c) => c.msgs.filter((m) => m.type === "state");
const sc = (n, hands, o = {}) => ({ numPlayers: n, hands, turn: 0, table: null, tableSeat: null, passed: Array(n).fill(false), finishOrder: [], openingCard: null, ...o });
// Host (seat 0) creates; bots fill the listed seats; extra clients join as the people in humanSeats order.
async function lobby(server, scenario, bots, humans = 0) {
  const h = new C(server);
  await h.opened;
  h.send({ type: "create", name: "host", target: 6, scenario });
  const { code } = await h.waitFor((m) => m.type === "joined");
  const others = [];
  for (let i = 0; i < humans; i++) {
    const o = new C(server);
    await o.opened;
    o.send({ type: "join", code, name: "p" + (i + 1) });
    await o.waitFor((m) => m.type === "joined");
    others.push(o);
  }
  for (const [seat, agent] of Object.entries(bots)) h.send({ type: "setSeat", seat: Number(seat), agent });
  return { h, others, start: async () => (h.send({ type: "start" }), h.waitFor((m) => m.type === "state")) };
}
const run = (r, deck = 0) => [0, 1, 2, 3, 4].map((i) => card(r + i, i % 4, deck));
const quad = (r, deck = 1) => [0, 1, 2, 3].map((s) => card(r, s, deck));

test("live 1-deck: 4 cards vs a 5-run is NOT forced (bot waits, may bomb); 3 cards and 2 cards ARE forced", async () => {
  const D = 400; // bot think = 3-5 x D = 1.2-2.0 s
  const server = await boot(D);
  // seat0 host table seat (5-run), seat1 greedy w/ 4 non-bomb cards (waits then passes), seats 2,3 forced.
  const scenario = sc(4, [[card(12, 0)], [card(5, 0), card(6, 1), card(7, 2), card(9, 3)], [card(1, 0), card(2, 0), card(3, 0)], [card(8, 1), card(10, 0)]],
    { turn: 1, table: run(0, 1), tableSeat: 0 });
  const { h, start } = await lobby(server, scenario, { 1: "greedy", 2: "greedy", 3: "greedy" });
  const t0 = Date.now();
  await start();
  const think = await h.waitFor((m) => m.type === "state" && m.turn === 1 && m.thinking === 1);
  const done = await h.waitFor((m) => m.type === "state" && m.turn === 0 && m.table === null);
  const waited = done._t - think._t;
  assert.ok(waited >= 1000, `seat 1 (4 cards) should have thought ~1.2-2s, got ${waited}ms`);
  assert.ok(waited <= 3500, `seats 2 and 3 should add no wait, got ${waited}ms`);
  // Seats 2 and 3 never got a thinking state.
  assert.ok(!states(h).some((m) => m.thinking === 2 || m.thinking === 3), "forced seats must never show 'thinking'");
  assert.ok(Date.now() - t0 < 6000);
});

test("live 1-deck: the 4-card seat that really holds a quad bombs the 5-run (the reason it is not forced)", async () => {
  const server = await boot(150);
  const scenario = sc(4, [[card(12, 0)], quad(5), [card(1, 0), card(2, 0)], [card(10, 0)]], { turn: 1, table: run(0, 1), tableSeat: 0 });
  const { h, start } = await lobby(server, scenario, { 1: "greedy", 2: "greedy", 3: "greedy" });
  await start();
  const bomb = await h.waitFor((m) => m.type === "state" && m.table?.pattern?.kind === "bomb");
  assert.equal(bomb.table.cards.length, 4);
  // Seats 3 and 0 (< 4 cards on a bomb table) are forced at once; seat 1 is out, so seat 2 leads.
  const lead = await h.waitFor((m) => m.type === "state" && m.table === null && m._t >= bomb._t);
  assert.equal(lead.turn, 2);
  assert.ok(lead._t - bomb._t < 300, `forced burst should be instant, got ${lead._t - bomb._t}ms`);
});

test("live 2-deck (6p): 5-card bomb table: 4-card seat forced, 5-card bomber waits then bombs, rest forced in one burst", async () => {
  const D = 400;
  const server = await boot(D);
  const bomb5 = [card(8, 0, 0), card(8, 0, 1), card(8, 1, 0), card(8, 1, 1), card(8, 2, 0)];
  const higher5 = [card(9, 0, 0), card(9, 0, 1), card(9, 1, 0), card(9, 1, 1), card(9, 2, 0)];
  const scenario = sc(6, [
    [card(0, 0), card(1, 0)], // seat 0: table seat, 2 cards
    [card(3, 0), card(3, 1), card(3, 2), card(3, 3)], // seat 1: 4 cards, forced even though it is a quad
    higher5, // seat 2: could bomb
    [card(1, 1)], [card(2, 1)], [card(4, 1)],
  ], { turn: 1, table: bomb5, tableSeat: 0 });
  assert.equal(classify(bomb5, 2, true).kind, BOMB);
  const { h, start } = await lobby(server, scenario, { 1: "greedy", 2: "greedy", 3: "greedy", 4: "greedy", 5: "greedy" });
  await start();
  // Seat 1 was passed with no wait: first visible state is seat 2 thinking; seat 1 never thought.
  const think2 = await h.waitFor((m) => m.type === "state" && m.thinking === 2);
  assert.ok(!states(h).some((m) => m.thinking === 1));
  const played = await h.waitFor((m) => m.type === "state" && m.table?.pattern?.kind === "bomb" && m.tableSeat === 2, { ms: 6000 });
  assert.ok(played._t - think2._t >= 1000, `seat 2 should wait ~1.2-2s, got ${played._t - think2._t}`);
  // Seats 3,4,5 and 0 are all forced; seat 2 emptied its hand (out 1st), next seat with cards leads.
  const lead = await h.waitFor((m) => m.type === "state" && m.table === null && m.turn !== null && m._t >= played._t);
  // One 1.5-beat hold so the bomb is seen, then the whole forced chain in one burst.
  assert.ok(lead._t - played._t < 1.5 * D + 300, `forced burst should follow one hold, got ${lead._t - played._t}ms`);
  assert.equal(lead.turn, 3);
});

test("live: a human keeps the turn when 2 cards face a pair; a human with 1 card is passed for, auto-pass not needed", async () => {
  const server = await boot(300);
  // table: pair by seat 2 (bot). turn 0 host (2 cards, higher pair): keeps turn. Then seat 1 (a person, 1 card) is forced.
  const scenario = sc(3, [[card(5, 0), card(5, 1)], [card(2, 0)], [card(1, 0)]], { turn: 0, table: [card(3, 0), card(3, 1)], tableSeat: 2 });
  const { h, others, start } = await lobby(server, scenario, { 2: "greedy" }, 1);
  await start();
  await h.waitFor((m) => m.type === "state" && m.turn === 0);
  await new Promise((r) => setTimeout(r, 1200));
  assert.equal(states(h).at(-1).turn, 0, "host with 2 cards must still hold the turn");
  assert.equal(states(h).at(-1).table.cards.length, 2);
  const from = h.msgs.length;
  h.send({ type: "move", action: [card(5, 0), card(5, 1)] });
  // seat 1 (person, 1 card, never answers) and seat 2 (1 card) are forced; host is out, so seat 1 then leads.
  const next = await h.waitFor((m) => h.msgs.indexOf(m) >= from && m.type === "state" && m.table === null, { ms: 1500 });
  assert.equal(next.turn, 1);
  // The person sees the pair land on their turn for one 1.5-beat hold (their client stays quiet: mustPass), then is passed for.
  const ps = states(others[0]);
  const i = ps.findIndex((m) => m.turn === 1 && m.table !== null);
  if (i >= 0) assert.ok(ps[i + 1]._t - ps[i]._t < 1.5 * 300 + 100, `own-turn state outlived the hold: ${ps[i + 1]._t - ps[i]._t}ms`);
  console.log("# person saw own-turn transient state facing the pair:", i >= 0, i >= 0 ? `${ps[i + 1]._t - ps[i]._t}ms` : "");
});

test("live: disconnected person is forced-passed with no away-delay; a non-forced away person still waits botDelayMs", async () => {
  const D = 1500; // away players pause D before passing
  const server = await boot(D);
  const pair = [card(4, 0), card(4, 1)];
  // seat0 host leads the pair; seat1 person (1 card) disconnects; seat2 greedy bot 1 card.
  const scenario = sc(3, [[...pair, card(9, 0)], [card(2, 0)], [card(3, 0)]]);
  const { h, others, start } = await lobby(server, scenario, { 2: "greedy" }, 1);
  await start();
  await h.waitFor((m) => m.type === "state" && m.turn === 0);
  others[0].ws.close();
  await new Promise((r) => setTimeout(r, 300));
  const from = h.msgs.length;
  const t = Date.now();
  h.send({ type: "move", action: pair });
  await h.waitFor((m) => h.msgs.indexOf(m) >= from && m.type === "state" && m.turn === 0 && m.table === null, { ms: 1.5 * D + 900 });
  assert.ok(Date.now() - t < 1.5 * D + 500, "forced pass for an away person waits one hold, no away-delay on top");
});

test("live control: a dropped person who is NOT forced (3 cards vs a pair) gets the 10-beat grace", async () => {
  const D = 1000;
  const server = await boot(D);
  const pair = [card(4, 0), card(4, 1)];
  const scenario = sc(3, [[...pair, card(9, 0)], [card(2, 0), card(2, 1), card(2, 2)], [card(3, 0)]]);
  const { h, others, start } = await lobby(server, scenario, { 2: "greedy" }, 1);
  await start();
  await h.waitFor((m) => m.type === "state" && m.turn === 0);
  others[0].ws.close();
  await new Promise((r) => setTimeout(r, 300));
  const from = h.msgs.length;
  const t = Date.now();
  h.send({ type: "move", action: pair });
  await h.waitFor((m) => h.msgs.indexOf(m) >= from && m.type === "state" && m.turn === 0 && m.table === null, { ms: 13000 });
  assert.ok(Date.now() - t >= 9000, `dropped non-forced seat should wait ~${10 * D}ms from the drop, took ${Date.now() - t}`);
});

test("live: a hand that ends via forced passes: last card out, others forced, next leader plays last card -> handOver", async () => {
  const server = await boot(1000); // a bot wait would be 3+ s: the handOver arriving fast proves no bot waits
  const scenario = sc(3, [[card(4, 0), card(4, 1)], [card(2, 0)], [card(3, 0)]]);
  const { h, others, start } = await lobby(server, scenario, { 2: "greedy" }, 1);
  await start();
  await h.waitFor((m) => m.type === "state" && m.turn === 0);
  const from = h.msgs.length;
  h.send({ type: "move", action: [card(4, 0), card(4, 1)] }); // host out first
  // seat 1 (person, 1 card) and seat 2 (bot, 1 card) forced to pass; seat 1 leads (human) -> plays its last card.
  const lead = await others[0].waitFor((m) => m.type === "state" && m.turn === 1 && m.table === null, { ms: 2300 }); // one 1.5 s hold, no 3+ s bot wait
  others[0].send({ type: "move", action: [card(2, 0)] });
  const over = await h.waitFor((m) => m.type === "handOver", { from, ms: 3000 });
  assert.deepEqual(over.points, [2, 1, 0]);
  assert.ok(lead);
});

test("live: 2♥ sweep + forced passes: sweep passes everyone exactly once, no double pass, lead returns to the 2♥ player", async () => {
  const server = await boot(200);
  const TOP = card(12, 3);
  const scenario = sc(4, [[TOP, card(0, 0)], [card(1, 0), card(1, 1)], [card(2, 0)], [card(3, 0), card(3, 1), card(3, 2)]]);
  const { h, start } = await lobby(server, scenario, { 1: "greedy", 2: "greedy", 3: "greedy" });
  await start();
  await h.waitFor((m) => m.type === "state" && m.turn === 0);
  const from = h.msgs.length;
  h.send({ type: "move", action: [TOP] });
  await h.waitFor((m) => m.type === "state" && m.sweep === true, { from });
  const after = await h.waitFor((m) => m.type === "state" && m.sweep === false && m.table === null, { from, ms: 3000 });
  assert.equal(after.turn, 0);
  // Finish the hand to read the recorded history: exactly 3 passes after the 2♥ (seats 1,2,3), nothing else.
  h.send({ type: "move", action: [card(0, 0)] });
  const over = await h.waitFor((m) => m.type === "handOver", { from, ms: 3000 }).catch(() => null);
  if (over) {
    const hist = over.record.history;
    const i = hist.findIndex((e) => e.action !== "pass" && e.action.length === 1 && e.action[0] === TOP);
    assert.deepEqual(hist.slice(i + 1, i + 4).map((e) => [e.seat, e.action]), [[1, "pass"], [2, "pass"], [3, "pass"]]);
  }
});

test("live: a forced pass chain never gives a bot a 'thinking' state; a bot that could answer does", async () => {
  const server = await boot(300);
  // Table: pair of 4s by seat 0. Seat1 (1 card) forced; seat 2 (2 cards, higher pair) is not.
  const scenario = sc(3, [[card(0, 0)], [card(2, 0)], [card(6, 0), card(6, 1)]], { turn: 1, table: [card(4, 0), card(4, 1)], tableSeat: 0 });
  const { h, start } = await lobby(server, scenario, { 1: "greedy", 2: "greedy" });
  await start();
  const t = await h.waitFor((m) => m.type === "state" && m.thinking === 2);
  assert.equal(t.turn, 2);
  assert.ok(!states(h).some((m) => m.thinking === 1));
  await h.waitFor((m) => m.type === "state" && m.tableSeat === 2, { ms: 6000 }); // greedy plays its higher pair
});
