// QA edge cases for the new Elo rules, the void-early rule and the idle-table timers.
import assert from "node:assert/strict";
import { after, test } from "node:test";
import WebSocket from "ws";
import { legalActions, PASS } from "../engine/game.js";
import { startServer } from "../server/index.js";
import { placeResults, rateMatch, openLeaderboard } from "../server/leaderboard.js";
import { existsSync, mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

const servers = [];
const boot = async (o = {}) => (servers.push(await startServer({ botDelayMs: 0, ...o })), servers.at(-1));
after(() => Promise.all(servers.map((s) => s.close())));

class C {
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
  static async make(s) {
    const c = new C(s);
    await c.opened;
    return c;
  }
  send(m) { this.ws.send(JSON.stringify(m)); }
  waitFor(pred, { from = 0, ms = 20000 } = {}) {
    const f = this.msgs.slice(from).find(pred);
    if (f) return Promise.resolve(f);
    return new Promise((res, rej) => {
      const t = setTimeout(() => rej(new Error("timeout " + JSON.stringify(this.msgs.slice(-2)))), ms);
      this.waiters.push((m) => (pred(m) ? (clearTimeout(t), res(m), true) : false));
    });
  }
  type(t, o) { return this.waitFor((m) => m.type === t, o); }
  autoplay() {
    this.ws.on("message", (d) => {
      const m = JSON.parse(d);
      if (m.type === "state" && m.turn === m.seat) {
        const hands = m.cardsLeft.map(() => []);
        hands[m.seat] = m.hand;
        const [first] = legalActions({ hands, numDecks: m.numDecks, table: m.table, turn: m.turn, openingCard: m.openingCard });
        this.send({ type: "move", action: first === PASS ? PASS : first.cards });
      }
    });
    return this;
  }
}

// ---- Elo ----
test("elo: place values sum to n/2 and the spec numbers hold at equal ratings", () => {
  assert.deepEqual(placeResults(4), [1, 0.5625, 0.25, 0.1875]);
  assert.equal(placeResults(4).reduce((a, b) => a + b), 2);
  for (const n of [2, 3, 5, 6]) assert.ok(Math.abs(placeResults(n).reduce((a, b) => a + b) - n / 2) < 1e-12, `n=${n}`);
  const r = new Map();
  rateMatch(r, "abcd".split("").map((id) => ({ id })), [6, 4, 2, 0]);
  assert.deepEqual("abcd".split("").map((id) => r.get(id) - 1000), [8, 1, -4, -5]);
});

test("elo: 1000 beating three 1200s gains ~12; a 1200 beating three 1000s gains less than 8", () => {
  const up = new Map([["w", 1000], ["x", 1200], ["y", 1200], ["z", 1200]]);
  rateMatch(up, "wxyz".split("").map((id) => ({ id })), [6, 4, 2, 0]);
  console.log("underdog gain", up.get("w") - 1000);
  assert.equal(Math.round(up.get("w") - 1000), 12);
  const fav = new Map([["w", 1200], ["x", 1000], ["y", 1000], ["z", 1000]]);
  rateMatch(fav, "wxyz".split("").map((id) => ({ id })), [6, 4, 2, 0]);
  console.log("favourite gain", fav.get("w") - 1200);
  assert.ok(fav.get("w") - 1200 < 8 && fav.get("w") - 1200 > 0);
  // the favourite finishing last loses more than the equal-rating -5
  const bad = new Map([["w", 1200], ["x", 1000], ["y", 1000], ["z", 1000]]);
  rateMatch(bad, "wxyz".split("").map((id) => ({ id })), [0, 2, 4, 6]);
  assert.ok(bad.get("w") - 1200 < -5);
});

test("elo: zero-sum fuzz over random ratings, sizes and tied scores", () => {
  let s = 7;
  const rnd = () => ((s = (s * 1664525 + 1013904223) % 4294967296) / 4294967296);
  for (let t = 0; t < 500; t++) {
    const n = 2 + Math.floor(rnd() * 5);
    const ids = Array.from({ length: n }, (_, i) => "p" + i);
    const r = new Map(ids.map((id) => [id, 600 + Math.floor(rnd() * 1200)]));
    const before = [...r.values()].reduce((a, b) => a + b);
    rateMatch(r, ids.map((id) => ({ id })), ids.map(() => Math.floor(rnd() * 4)));
    assert.ok(Math.abs([...r.values()].reduce((a, b) => a + b) - before) < 1e-6, `n=${n}`);
  }
});

test("elo: all four tied at equal ratings changes nothing; 1st/2nd tie shares 1 and 0.5625", () => {
  const a = new Map();
  rateMatch(a, "abcd".split("").map((id) => ({ id })), [3, 3, 3, 3]);
  for (const id of "abcd") assert.ok(Math.abs(a.get(id) - 1000) < 1e-9);
  const b = new Map();
  rateMatch(b, "abcd".split("").map((id) => ({ id })), [6, 6, 2, 0]);
  const d = "abcd".split("").map((id) => b.get(id) - 1000);
  assert.ok(Math.abs(d[0] - d[1]) < 1e-9 && Math.abs(d[0] - (16 * ((1 + 0.5625) / 2 - 0.5))) < 1e-9, `${d}`);
});

test("elo: a replayed 4-player match line moves ratings the new way and the leaderboard rounds them", () => {
  const board = openLeaderboard(null);
  const players = "abcd".split("").map((id) => ({ id, name: id, bot: false }));
  board.record({ rated: true, numPlayers: 4, target: 6, players, scores: [6, 4, 2, 0] });
  assert.deepEqual(board.top(null).map((r) => [r.name, r.rating]), [["a", 1008], ["b", 1001], ["c", 996], ["d", 995]]);
  board.record({ rated: false, numPlayers: 4, target: 6, players, scores: [0, 2, 4, 6] });
  assert.equal(board.top(null)[0].rating, 1008, "unrated match changes nothing");
});

// ---- who counts: the void-early rule ----
async function table(humans, afterFirstHand, leavers) {
  const file = path.join(mkdtempSync(path.join(tmpdir(), "qa-")), "results.jsonl");
  const server = await boot({ resultsFile: file, rankedBots: { greedy: "stackerbot v0.1" } });
  const host = await C.make(server);
  host.send({ type: "create", name: "Hosty", pid: "pid-h-qa-pid", numPlayers: 4, target: 6, moveSecs: 30 });
  const { code } = await host.type("joined");
  const guests = [];
  for (let i = 1; i < humans; i++) {
    const g = await C.make(server);
    g.send({ type: "join", code, name: "Guest" + i, pid: "pid-guest-" + i });
    await g.type("joined");
    guests.push(g);
  }
  for (let seat = humans; seat < 4; seat++) host.send({ type: "setSeat", seat, agent: "greedy" });
  await host.waitFor((m) => m.type === "lobby" && m.rated && m.seats.every((s) => s.kind !== "open"));
  host.autoplay();
  guests.forEach((g) => g.autoplay());
  host.send({ type: "start" });
  await host.type("state");
  const everyone = [host, ...guests];
  // `leavers` leave before hand 1 ends (right after the deal); the rest stay on through hand 1.
  leavers.forEach((i) => everyone[i].ws.close());
  if (afterFirstHand) {
    const stay = everyone.filter((_, i) => !leavers.includes(i));
    await stay[0].waitFor((m) => m.type === "handOver", { ms: 60000 });
    stay.forEach((c) => c.ws.close());
  }
  for (let i = 0; i < 900 && !(existsSync(file) && readFileSync(file, "utf8").includes('"type":"match"')); i++)
    await new Promise((r) => setTimeout(r, 100));
  return JSON.parse(readFileSync(file, "utf8").split("\n").find((s) => s.includes('"type":"match"')));
}

test("void-early: 2 humans + 2 bots, one leaves in hand 1, the other stays through hand 1 -> rated", async () => {
  const m = await table(2, true, [1]);
  assert.equal(m.rated, true);
});

test("void-early: 2 humans + 2 bots, both gone before hand 1 ends -> not rated", async () => {
  const m = await table(2, false, [0, 1]);
  assert.equal(m.rated, false);
});

test("void-early: a human who never leaves hand 1 and then leaves -> rated; record has 4 players and 6 target", async () => {
  const m = await table(1, true, []);
  assert.equal(m.rated, true);
  assert.equal(m.numPlayers, 4);
  assert.ok(Math.max(...m.scores) >= 6);
});

// ---- idle timers (observe the delay the server asks for; invoke the callback by hand) ----
function spyTimers() {
  const realSet = globalThis.setTimeout, realClear = globalThis.clearTimeout;
  const caps = [];
  globalThis.setTimeout = (fn, ms, ...a) => {
    if (ms >= 5 * 60 * 1000) {
      const h = realSet(() => {}, 2 ** 30);
      h.unref();
      caps.push({ ms, fn, h, cleared: false });
      return h;
    }
    return realSet(fn, ms, ...a);
  };
  globalThis.clearTimeout = (h) => {
    const c = caps.find((x) => x.h === h);
    if (c) c.cleared = true;
    return realClear(h);
  };
  return { caps, restore: () => ((globalThis.setTimeout = realSet), (globalThis.clearTimeout = realClear)) };
}
const peek = async (server, code) => {
  const c = await C.make(server);
  c.send({ type: "peek", code });
  const m = await c.type("peek");
  c.ws.close();
  return m.lobby;
};

test("idle: all-human table, everyone disconnects -> 10 min timer; firing it deletes the table", async () => {
  const spy = spyTimers();
  try {
    const server = await boot();
    const a = await C.make(server), b = await C.make(server), c3 = await C.make(server);
    a.send({ type: "create", name: "A1", pid: "pa-qa-pid", numPlayers: 3, target: 6 });
    const { code } = await a.type("joined");
    b.send({ type: "join", code, name: "B1", pid: "pb-qa-pid" });
    await b.type("joined");
    c3.send({ type: "join", code, name: "C1", pid: "pc-qa-pid" });
    await c3.type("joined");
    a.send({ type: "start" });
    await a.type("state");
    a.ws.close();
    b.ws.close();
    await new Promise((r) => setTimeout(r, 200));
    assert.equal(spy.caps.length, 0, "one human still connected: no idle timer yet");
    c3.ws.close();
    for (let i = 0; i < 50 && !spy.caps.length; i++) await new Promise((r) => setTimeout(r, 50));
    assert.deepEqual(spy.caps.map((c) => c.ms), [600000]);
    assert.ok(await peek(server, code), "table alive before the timer fires");
    spy.caps[0].fn();
    assert.equal(await peek(server, code), null, "table gone after");
  } finally { spy.restore(); }
});

test("idle: reconnecting before the 10 min is up clears the timer", async () => {
  const spy = spyTimers();
  try {
    const server = await boot();
    const a = await C.make(server), b = await C.make(server), c3 = await C.make(server);
    a.send({ type: "create", name: "A2", pid: "pa2-qa-pid", numPlayers: 3, target: 6 });
    const j = await a.type("joined");
    b.send({ type: "join", code: j.code, name: "B2", pid: "pb2-qa-pid" });
    await b.type("joined");
    c3.send({ type: "join", code: j.code, name: "C2", pid: "pc2-qa-pid" });
    await c3.type("joined");
    a.send({ type: "start" });
    await a.type("state");
    a.ws.close(); b.ws.close(); c3.ws.close();
    for (let i = 0; i < 50 && !spy.caps.length; i++) await new Promise((r) => setTimeout(r, 50));
    const a2 = await C.make(server);
    a2.send({ type: "rejoin", code: j.code, token: j.token });
    await a2.type("joined");
    assert.ok(spy.caps.at(-1).cleared, "timer cleared on rejoin");
    assert.ok(await peek(server, j.code));
  } finally { spy.restore(); }
});

test("idle: table with bots, human gone -> 30 min timer", async () => {
  const spy = spyTimers();
  try {
    const server = await boot({ rankedBots: { greedy: "stackerbot v0.1" } });
    const h = await C.make(server);
    h.send({ type: "create", name: "H3", pid: "ph3-qa-pid", numPlayers: 4, target: 6, moveSecs: 30 });
    const { code } = await h.type("joined");
    for (const seat of [1, 2, 3]) h.send({ type: "setSeat", seat, agent: "greedy" });
    await h.waitFor((m) => m.type === "lobby" && m.seats[3].kind === "bot");
    h.send({ type: "start" });
    await h.type("state");
    h.ws.close();
    for (let i = 0; i < 50 && !spy.caps.length; i++) await new Promise((r) => setTimeout(r, 50));
    assert.deepEqual(spy.caps.map((c) => c.ms), [1800000]);
  } finally { spy.restore(); }
});
