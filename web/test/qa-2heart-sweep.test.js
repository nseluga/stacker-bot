// QA edge cases for the 2♥ house rule (server play(): isTopSingle -> sweep hold -> auto-pass everyone else).
import assert from "node:assert/strict";
import { after, test } from "node:test";
import WebSocket from "ws";

import { card } from "../engine/cards.js";
import { PASS, legalActions } from "../engine/game.js";
import { classify, isTopSingle } from "../engine/patterns.js";
import { scenarioState } from "../engine/scenario.js";
import { startServer } from "../server/index.js";

const servers = [];
const boot = async (o = {}) => { const s = await startServer({ botDelayMs: 100, models: [], ...o }); servers.push(s); return s; };
after(() => Promise.all(servers.map((s) => s.close())));

class C {
  constructor(server) {
    this.msgs = [];
    this.ws = new WebSocket(`ws://localhost:${server.port}/ws`);
    this.waiters = [];
    this.ws.on("message", (d) => { const m = JSON.parse(d); m._t = Date.now(); this.msgs.push(m); this.waiters = this.waiters.filter((w) => !w(m)); });
    this.opened = new Promise((r) => this.ws.once("open", r));
  }
  send(m) { this.ws.send(JSON.stringify(m)); }
  waitFor(pred, { from = 0, ms = 8000 } = {}) {
    const f = this.msgs.slice(from).find(pred);
    if (f) return Promise.resolve(f);
    return new Promise((res, rej) => {
      const t = setTimeout(() => rej(new Error("timeout; last " + JSON.stringify(this.msgs.slice(-1)))), ms);
      this.waiters.push((m) => (pred(m) ? (clearTimeout(t), res(m), true) : false));
    });
  }
}
async function lobby(server, scenario, seats) {
  const h = new C(server);
  await h.opened;
  h.send({ type: "create", name: "host", numPlayers: scenario.numPlayers, target: 6, scenario });
  await h.waitFor((m) => m.type === "joined");
  seats.forEach((a, i) => h.send({ type: "setSeat", seat: i + 1, agent: a }));
  h.send({ type: "start" });
  await h.waitFor((m) => m.type === "state");
  return h;
}
const base = (n, hands, extra = {}) => ({ numPlayers: n, hands, turn: 0, table: null, tableSeat: null, passed: Array(n).fill(false), finishOrder: [], openingCard: null, ...extra });
const TOP = card(12, 3); // id 103
const quad = (r) => [0, 1, 2, 3].map((s) => card(r, s));
const states = (h) => h.msgs.filter((m) => m.type === "state");

test("pattern: only the single good-copy 2♥ is a top single (1 deck, 2 decks, pair, run)", () => {
  assert.equal(TOP, 103);
  assert.equal(isTopSingle(classify([TOP], 1, true)), true);
  assert.equal(isTopSingle(classify([TOP], 2, true)), true);
  assert.equal(isTopSingle(classify([card(12, 3, 0)], 2, true)), false, "bad copy 2♥ is not special");
  assert.equal(isTopSingle(classify([card(12, 3, 0), TOP], 2, true)), false, "pair of 2♥ is not a single");
  assert.equal(isTopSingle(classify([card(12, 2)], 1, true)), false, "2♦ is not special");
  assert.equal(isTopSingle(classify(quad(3), 1, true)), false);
});

test("2♥ as the FIRST player's last card: sweep still runs, passes recorded, play passes to next seat", async () => {
  const s = await boot({ botDelayMs: 300 });
  const h = await lobby(s, base(3, [[TOP], [card(0, 1), card(5, 1)], [card(1, 1), card(6, 1)]]), ["greedy", "greedy"]);
  h.send({ type: "move", action: [TOP] });
  const hold = await h.waitFor((m) => m.type === "state" && m.history.length === 1);
  assert.equal(hold.sweep, true);
  assert.deepEqual(hold.finishOrder, [0]);
  const after = await h.waitFor((m) => m.type === "state" && !m.sweep && m.history.length >= 3);
  assert.ok(after._t - hold._t >= 500, `hold lasts ~2x botDelayMs (got ${after._t - hold._t}ms)`);
  assert.deepEqual(after.history.slice(1, 3).map((x) => [x.seat, x.action]), [[1, "pass"], [2, "pass"]]);
  assert.equal(after.table, null);
  assert.equal(after.turn, 1, "2♥ player is out, so the next seat leads");
  assert.ok(!states(h).some((m) => m.history.length === 2 && m.sweep === false && m.table), "no intermediate state shows a pass going round the table");
  h.ws.close();
});

test("2♥ as the last card that ENDS the hand: no sweep, handOver at once", async () => {
  const s = await boot({ botDelayMs: 300 });
  const sc = base(3, [[TOP], [], [card(1, 1), card(6, 1)]], { turn: 0, finishOrder: [1] });
  const h = await lobby(s, sc, ["greedy", "greedy"]);
  h.send({ type: "move", action: [TOP] });
  const over = await h.waitFor((m) => m.type === "handOver");
  assert.deepEqual(over.points, [1, 2, 0]);
  assert.ok(!h.msgs.some((m) => m.type === "state" && m.sweep), "no sweep state when the hand is over");
  assert.ok(!over.record.history.some((x) => x.action === "pass"), "no auto-pass appended");
  h.ws.close();
});

test("2 decks: bad-copy 2♥ is a normal play; the good copy sweeps; a pair of 2♥ does not", async () => {
  const bad = card(12, 3, 0);
  const hands = [[bad, card(0, 0), card(2, 0)], [card(1, 1), card(5, 1)], [card(1, 2), card(6, 1)], [card(2, 1), card(7, 1)], [card(3, 1), card(8, 1)], [card(4, 1), card(9, 1)]];
  const s = await boot();
  const mk = (h0) => lobby(s, base(6, [h0, ...hands.slice(1)]), Array(5).fill("greedy"));
  let h = await mk(hands[0]);
  h.send({ type: "move", action: [bad] });
  await h.waitFor((m) => m.type === "state" && m.history.length >= 3);
  assert.ok(!states(h).some((m) => m.sweep), "bad copy: never a sweep");
  h.ws.close();

  h = await mk([TOP, card(0, 0), card(2, 0)]);
  h.send({ type: "move", action: [TOP] });
  assert.equal((await h.waitFor((m) => m.type === "state" && m.history.length === 1)).sweep, true);
  const aft = await h.waitFor((m) => m.type === "state" && !m.sweep && m.history.length >= 6);
  assert.deepEqual(aft.history.slice(1, 6).map((x) => x.action), Array(5).fill("pass"));
  assert.equal(aft.turn, 0);
  h.ws.close();

  h = await mk([bad, TOP, card(2, 0)]);
  h.send({ type: "move", action: [bad, TOP] });
  await h.waitFor((m) => m.type === "state" && m.history.length >= 2);
  assert.ok(!states(h).some((m) => m.sweep), "pair of 2♥ never sweeps");
  h.ws.close();
});

test("bomb answered by a bigger bomb: no sweep, play continues to the next seat", async () => {
  const s = await boot();
  const sc = base(3, [[...quad(6), card(0, 1)], [card(1, 1), card(5, 1)], [card(7, 1), card(8, 1)]], { table: quad(3), tableSeat: 2 });
  const h = await lobby(s, sc, ["greedy", "greedy"]);
  h.send({ type: "move", action: quad(6) });
  const st = await h.waitFor((m) => m.type === "state" && m.history.length === 1);
  assert.equal(st.sweep, false);
  assert.deepEqual(st.table.cards ?? st.table, quad(6));
  assert.ok(!states(h).some((m) => m.sweep));
  h.ws.close();
});

test("2♥ lead: the sweep stops at a seat holding a bomb, which may bomb the 2♥", async () => {
  const s = await boot();
  const sc = base(3, [[TOP, card(0, 1)], [...quad(10), card(5, 1)], [card(1, 1), card(6, 1)]]);
  const h = await lobby(s, sc, ["greedy", "greedy"]);
  h.send({ type: "move", action: [TOP] });
  assert.equal((await h.waitFor((m) => m.type === "state" && m.history.length === 1)).sweep, true);
  const aft = await h.waitFor((m) => m.type === "state" && !m.sweep && m.history.length >= 2);
  assert.equal(aft.history[1].seat, 1, "the bomb holder gets the turn, not a pass");
  assert.deepEqual([...aft.history[1].action].sort((a, b) => a - b), quad(10).sort((a, b) => a - b));
  h.ws.close();
});

test("2♥: a person holding a bomb gets a turn; when they pass, seats without a bomb are still auto-passed", async () => {
  const s = await boot();
  // Seat 2 (bot) answers seat 1's ace with the 2♥; seat 0 (the person) holds a bomb; seat 1 holds none.
  const sc = base(3, [[...quad(10), card(5, 1)], [card(1, 1), card(6, 1)], [TOP, card(0, 2)]], { turn: 2, table: [card(11, 0)], tableSeat: 1 });
  const h = await lobby(s, sc, ["greedy", "greedy"]);
  const mine = await h.waitFor((m) => m.type === "state" && !m.sweep && m.turn === 0 && m.table?.cards?.includes(TOP), { ms: 5000 });
  assert.ok(mine, "the person is given the turn under the 2♥");
  h.send({ type: "move", action: "pass" });
  const aft = await h.waitFor((m) => m.type === "state" && m.table === null && m.history.length >= 3);
  assert.deepEqual(aft.history.slice(-2).map((x) => [x.seat, x.action]), [[0, "pass"], [1, "pass"]]);
  assert.equal(aft.turn, 2, "the 2♥ player leads the next round");
  h.ws.close();
});

test("mid-round 2♥: seats that already passed are not passed again", async () => {
  const s = await boot();
  const sc = base(4, [[TOP, card(0, 1)], [card(1, 1), card(5, 1)], [card(2, 1), card(6, 1)], [card(3, 1), card(7, 1)]], { table: [card(4, 0)], tableSeat: 3, passed: [false, true, false, false] });
  const h = await lobby(s, sc, ["greedy", "greedy", "greedy"]);
  h.send({ type: "move", action: [TOP] });
  assert.equal((await h.waitFor((m) => m.type === "state" && m.history.length === 1)).sweep, true);
  const aft = await h.waitFor((m) => m.type === "state" && !m.sweep && m.history.length >= 3);
  assert.deepEqual(aft.history.slice(1, 3).map((x) => [x.seat, x.action]), [[2, "pass"], [3, "pass"]], "seat 1 had passed already");
  assert.equal(aft.turn, 0);
  assert.equal(aft.table, null);
  h.ws.close();
});

test("engine: a lone 2♥ cannot answer a bomb on the table (bomb only loses to a bigger bomb)", () => {
  const st = scenarioState(base(3, [[TOP, card(0, 1)], [card(1, 1), card(5, 1)], [card(2, 1), card(6, 1)]], { table: quad(3), tableSeat: 2 }));
  assert.ok(!legalActions(st).some((a) => a !== PASS && a.cards.length === 1 && a.cards[0] === TOP));
});
