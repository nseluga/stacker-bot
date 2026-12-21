// QA edge cases: a bomb may beat the lone 2♥ (sweep stops at bomb holders; seats without a bomb still auto-pass).
import assert from "node:assert/strict";
import { after, test } from "node:test";
import WebSocket from "ws";

import { card } from "../engine/cards.js";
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
// seats: agent per seat from 1; guest: seat index of a second person (joins before start)
async function lobby(server, scenario, seats, { guest = null, create = {} } = {}) {
  const h = new C(server);
  await h.opened;
  h.send({ type: "create", name: "host", numPlayers: scenario.numPlayers, target: 6, scenario, ...create });
  const { code } = await h.waitFor((m) => m.type === "joined");
  let g = null;
  if (guest !== null) {
    g = new C(server);
    await g.opened;
    g.send({ type: "join", code, name: "guest" });
    await g.waitFor((m) => m.type === "joined");
  }
  seats.forEach((a, i) => a && h.send({ type: "setSeat", seat: i + 1, agent: a }));
  h.send({ type: "start" });
  await h.waitFor((m) => m.type === "state");
  return { h, g };
}
const base = (n, hands, extra = {}) => ({ numPlayers: n, hands, turn: 0, table: null, tableSeat: null, passed: Array(n).fill(false), finishOrder: [], openingCard: null, ...extra });
const TOP = card(12, 3);
const quad = (r) => [0, 1, 2, 3].map((s) => card(r, s));
const srt = (a) => [...a].sort((x, y) => x - y);
const acts = (st, from, to) => st.history.slice(from, to).map((x) => [x.seat, x.action === "pass" ? "pass" : srt(x.action)]);

test("two bomb holders around the table: first bomb stands on the 2♥, the second may over-bomb it, non-bomb seat before them auto-passes", async () => {
  const s = await boot();
  const hands = [[TOP, card(0, 1), card(1, 1)], [card(2, 1), card(3, 1)], [...quad(8), card(5, 1)], [...quad(10), card(6, 1)]];
  const { h } = await lobby(s, base(4, hands), ["greedy", "greedy", "greedy"]);
  h.send({ type: "move", action: [TOP] });
  assert.equal((await h.waitFor((m) => m.type === "state" && m.history.length === 1)).sweep, true);
  const aft = await h.waitFor((m) => m.type === "state" && !m.sweep && m.history.length >= 3, { ms: 8000 });
  assert.deepEqual(acts(aft, 1, 3), [[1, "pass"], [2, srt(quad(8))]], "seat 1 (no bomb) passed at once; seat 2 got a turn and bombed");
  const fin = await h.waitFor((m) => m.type === "state" && m.history.length >= 4);
  assert.deepEqual(acts(fin, 3, 4), [[3, srt(quad(10))]], "second bomb holder over-bombs");
  h.ws.close();
});

test("a person's bomb: playing during the sweep hold is refused, after it the bomb is accepted and stands", async () => {
  const s = await boot({ botDelayMs: 400 });
  const hands = [[...quad(10), card(5, 1)], [card(1, 1), card(6, 1)], [TOP, card(0, 2)]];
  const { h } = await lobby(s, base(3, hands, { turn: 2, table: [card(11, 0)], tableSeat: 1 }), ["greedy", "greedy"]);
  const hold = await h.waitFor((m) => m.type === "state" && m.sweep === true, { ms: 6000 });
  const from = h.msgs.length;
  h.send({ type: "move", action: quad(10) });
  const err = await h.waitFor((m) => m.type === "error", { from });
  assert.match(err.message ?? JSON.stringify(err), /not your turn/);
  const mine = await h.waitFor((m) => m.type === "state" && !m.sweep && m.turn === 0 && m._t > hold._t && m.table?.cards?.includes(TOP));
  h.send({ type: "move", action: quad(10) });
  const st = await h.waitFor((m) => m.type === "state" && m.history.some((x) => x.seat === 0 && x.action !== "pass"));
  assert.ok(mine.table.cards.includes(TOP), "the person's turn came with the 2♥ still on the table");
  assert.deepEqual(srt(st.table.cards), srt(quad(10)));
  assert.equal(st.tableSeat, 0);
  h.ws.close();
});

test("person bomb holder passes, then a later bot bomb holder plays; the non-bomb seat in between auto-passed without a turn", async () => {
  const s = await boot();
  // seat 2 (bot) plays the 2♥; order after: 3 (no bomb), 0 (person, bomb), 1 (bot, bomb)
  const hands = [[...quad(6), card(5, 0)], [...quad(9), card(5, 1)], [TOP, card(0, 2)], [card(1, 1), card(8, 0)]];
  const { h } = await lobby(s, base(4, hands, { turn: 2, table: [card(11, 0)], tableSeat: 3 }), ["greedy", "greedy", "greedy"]);
  const mine = await h.waitFor((m) => m.type === "state" && !m.sweep && m.turn === 0 && m.table?.cards?.includes(TOP), { ms: 6000 });
  assert.deepEqual(acts(mine, -2, undefined), [[2, srt([TOP])], [3, "pass"]]);
  h.send({ type: "move", action: "pass" });
  const st = await h.waitFor((m) => m.type === "state" && m.history.length >= 3);
  assert.deepEqual(acts(st, 2, 3), [[0, "pass"]]);
  const st2 = await h.waitFor((m) => m.type === "state" && m.history.length >= 4);
  assert.deepEqual(acts(st2, 3, 4), [[1, srt(quad(9))]]);
  h.ws.close();
});

test("a person away (socket closed) holding a bomb passes on the 2♥; the rest are auto-passed; 2♥ player leads again", async () => {
  const s = await boot();
  const hands = [[TOP, card(0, 1), card(1, 1)], [...quad(10), card(5, 1)], [card(2, 1), card(3, 1)]];
  const { h, g } = await lobby(s, base(3, hands), [null, "greedy"], { guest: 1 });
  g.ws.close();
  await h.waitFor((m) => m.type === "lobby" && m.seats?.[1]?.away, { ms: 2000 }).catch(() => {});
  h.send({ type: "move", action: [TOP] });
  const aft = await h.waitFor((m) => m.type === "state" && m.table === null && m.history.length >= 3, { ms: 6000 });
  assert.deepEqual(acts(aft, 1, 3), [[1, "pass"], [2, "pass"]]);
  assert.equal(aft.turn, 0);
  h.ws.close();
});

test("turn clock: not armed during the hold, armed for the bomb holder after it, and its timeout passes", async () => {
  const s = await boot({ clockMs: 40 }); // 10 s -> 400 ms
  const hands = [[...quad(10), card(5, 1)], [TOP, card(0, 2)], [card(1, 1), card(6, 1)]];
  const { h } = await lobby(s, base(3, hands, { turn: 1, table: [card(11, 0)], tableSeat: 0 }), ["greedy", "greedy"], { create: { moveSecs: 10 } });
  const hold = await h.waitFor((m) => m.type === "state" && m.sweep === true, { ms: 6000 });
  assert.equal(hold.clockMs, null, "no clock during the hold");
  const mine = await h.waitFor((m) => m.type === "state" && !m.sweep && m.turn === 0 && m._t > hold._t && m.table?.cards?.includes(TOP));
  assert.ok(mine.clockMs > 0 && mine.clockMs <= 400, `clock armed for the bomb holder (${mine.clockMs})`);
  const aft = await h.waitFor((m) => m.type === "state" && m.table === null && m.history.length >= 3, { ms: 3000 });
  assert.deepEqual(acts(aft, 1, 3), [[2, "pass"], [0, "pass"]]);
  assert.equal(aft.turn, 1);
  h.ws.close();
});

test("2 decks, 6 seats: a 5-card bomb beats the 2♥; a 4-card set is not a bomb, so that seat is auto-passed", async () => {
  const quint = (r) => [card(r, 0, 0), card(r, 0, 1), card(r, 1, 0), card(r, 1, 1), card(r, 2, 0)];
  const hands = [[TOP, card(0, 0), card(2, 0)], [card(1, 1), card(5, 1)], [card(3, 0, 0), card(3, 0, 1), card(3, 1, 0), card(3, 1, 1), card(7, 1)], [card(4, 1), card(8, 1)], [...quint(9), card(9, 3, 0)], [card(10, 1), card(6, 1)]];
  const s = await boot();
  const { h } = await lobby(s, base(6, hands), Array(5).fill("greedy"));
  h.send({ type: "move", action: [TOP] });
  const aft = await h.waitFor((m) => m.type === "state" && !m.sweep && m.history.length >= 5, { ms: 8000 });
  assert.deepEqual(acts(aft, 1, 5).map(([a, b]) => [a, b === "pass" ? "pass" : b.length]), [[1, "pass"], [2, "pass"], [3, "pass"], [4, 5]], "quad of 3s (4 cards) is not a bomb in 2 decks");
  h.ws.close();
});

test("a bomb that is the bomb holder's last cards, played on the 2♥, finishes them and the hand carries on", async () => {
  const s = await boot();
  const hands = [[TOP, card(0, 1), card(1, 1)], [...quad(10)], [card(2, 1), card(3, 1)]];
  const { h } = await lobby(s, base(3, hands), ["greedy", "greedy"]);
  h.send({ type: "move", action: [TOP] });
  const st = await h.waitFor((m) => m.type === "state" && m.finishOrder.includes(1), { ms: 8000 });
  assert.deepEqual(acts(st, 1, 2), [[1, srt(quad(10))]]);
  assert.ok(st.turn !== 1);
  h.ws.close();
});

// catches: the clock never arming for a bomb holder sitting right after the 2♥ (no pass moves the count, so the
// hold's clock key stuck and they had unlimited time to bomb).
test("turn clock: armed for a bomb holder right after the 2♥, and its timeout passes", async () => {
  const s = await boot({ clockMs: 40 }); // 10 s -> 400 ms
  const hands = [[...quad(10), card(5, 1)], [card(1, 1), card(6, 1)], [TOP, card(0, 2)]];
  const { h } = await lobby(s, base(3, hands, { turn: 2, table: [card(11, 0)], tableSeat: 1 }), ["greedy", "greedy"], { create: { moveSecs: 10 } });
  const hold = await h.waitFor((m) => m.type === "state" && m.sweep === true, { ms: 6000 });
  const mine = await h.waitFor((m) => m.type === "state" && !m.sweep && m.turn === 0 && m._t > hold._t && m.table?.cards?.includes(TOP));
  assert.ok(mine.clockMs > 0 && mine.clockMs <= 400, `clock armed for the bomb holder (${mine.clockMs})`);
  const aft = await h.waitFor((m) => m.type === "state" && m.history.length >= 2, { ms: 3000 });
  assert.deepEqual(acts(aft, 1, 2), [[0, "pass"]], "the clock ran out and passed for them");
  h.ws.close();
});
