import assert from "node:assert/strict";
import { request } from "node:http";
import { after, test } from "node:test";
import WebSocket from "ws";

import { AGENTS, greedyAgent } from "../engine/agents.js";
import { card } from "../engine/cards.js";
import { PASS, legalActions } from "../engine/game.js";
import { startServer } from "../server/index.js";

const servers = [];
async function boot(options = {}) {
  const server = await startServer({ botDelayMs: 0, ...options });
  servers.push(server);
  return server;
}
after(() => Promise.all(servers.map((s) => s.close())));

// A test client: logs every message; waitFor scans the log (from `from`) then waits for a new one.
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
  static async make(server) {
    const c = new Client(server);
    await c.opened;
    return c;
  }
  send(msg) {
    this.ws.send(JSON.stringify(msg));
  }
  waitFor(pred, { from = 0, ms = 20000 } = {}) {
    const found = this.msgs.slice(from).find(pred);
    if (found) return Promise.resolve(found);
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(`timeout; last: ${JSON.stringify(this.msgs.slice(-2))}`)), ms);
      this.waiters.push((m) => (pred(m) ? (clearTimeout(timer), resolve(m), true) : false));
    });
  }
  type(t, opts) {
    return this.waitFor((m) => m.type === t, opts);
  }
  // Plays its first legal action every time it is this seat's turn, computed from `state` with the engine.
  autoplay({ nextHands = false } = {}) {
    this.ws.on("message", (d) => {
      const m = JSON.parse(d);
      if (m.type === "state" && m.turn === m.seat) {
        const hands = m.cardsLeft.map(() => []);
        hands[m.seat] = m.hand;
        const [first] = legalActions({ hands, numDecks: m.numDecks, table: m.table, turn: m.turn, openingCard: m.openingCard });
        this.send({ type: "move", action: first === PASS ? PASS : first.cards });
      } else if (m.type === "handOver" && nextHands && m.matchWinner === null) this.send({ type: "nextHand" });
    });
    return this;
  }
  close() {
    this.ws.close();
  }
}

async function makeLobby(server, { numPlayers, target = 6, scenario, seats }) {
  const host = await Client.make(server);
  host.send({ type: "create", name: "host", numPlayers, target, ...(scenario && { scenario }) });
  const joined = await host.type("joined");
  seats.forEach((agent, i) => host.send({ type: "setSeat", seat: i + 1, agent }));
  return { host, code: joined.code, joined };
}

// 3 players, 2 cards each, seat 0 to lead.
const scenario3 = () => ({
  numPlayers: 3,
  hands: [[card(1, 0), card(5, 0)], [card(2, 0), card(6, 0)], [card(3, 0), card(7, 0)]],
  turn: 0,
  table: null,
  tableSeat: null,
  passed: [false, false, false],
  finishOrder: [],
  openingCard: null,
});

test("full match to target 6: one human + 3 greedy bots ends with a winner and no errors", async () => {
  const server = await boot();
  const { host } = await makeLobby(server, { numPlayers: 4, target: 6, seats: ["greedy", "greedy", "greedy"] });
  host.autoplay({ nextHands: true });
  host.send({ type: "start" });
  const over = await host.waitFor((m) => m.type === "handOver" && m.matchWinner !== null, { ms: 60000 });
  assert.ok(Math.max(...over.scores) >= 6);
  assert.equal(over.scores[over.matchWinner], Math.max(...over.scores));
  assert.deepEqual(host.msgs.filter((m) => m.type === "error"), []);
  host.close();
});

test("8-seat two-deck hand: one human + 7 greedy bots completes", async () => {
  const server = await boot();
  const { host } = await makeLobby(server, { numPlayers: 8, target: 1, seats: Array(7).fill("greedy") });
  host.autoplay();
  host.send({ type: "start" });
  const over = await host.type("handOver", { ms: 60000 });
  assert.equal(over.record.numDecks, 2);
  assert.equal(over.record.hands.length, 8);
  assert.deepEqual(host.msgs.filter((m) => m.type === "error"), []);
  host.close();
});

test("illegal and out-of-turn moves get an error and change nothing", async () => {
  const server = await boot();
  const { host, code } = await makeLobby(server, { numPlayers: 3, scenario: scenario3(), seats: [null, "greedy"] });
  const other = await Client.make(server);
  other.send({ type: "join", code, name: "other" });
  await other.type("joined");
  host.send({ type: "start" });
  const first = await host.type("state");
  await other.type("state");

  const errorAfter = async (client, msg) => {
    const from = client.msgs.length;
    client.send(msg);
    return client.type("error", { from });
  };
  // card not in hand, a non-legal pair (different ranks), a 6-7 style junk list, junk types
  for (const action of [[card(2, 0)], [card(1, 0), card(5, 0)], [999], "nope", [], [1.5]]) {
    await errorAfter(host, { type: "move", action });
  }
  // A move that IS legal for the seat to act, sent by the other seat: only the turn check stops it.
  assert.match((await errorAfter(other, { type: "move", action: [card(1, 0)] })).message, /not your turn/);
  // Host-only actions from a non-host, and a second start, are refused.
  assert.match((await errorAfter(other, { type: "nextHand" })).message, /host/);
  assert.match((await errorAfter(other, { type: "setSeat", seat: 2, agent: null })).message, /host/);
  await errorAfter(host, { type: "start" });
  assert.equal(host.msgs.filter((m) => m.type === "state").length, 1, "no state change after bad moves");
  assert.equal(other.msgs.filter((m) => m.type === "state").length, 1);

  host.send({ type: "move", action: [card(1, 0)] });
  const after1 = await host.waitFor((m) => m.type === "state" && m.history.length >= 1);
  assert.equal(after1.hand.length, first.hand.length - 1);
  assert.deepEqual(after1.history[0], { seat: 0, action: [card(1, 0)] });
  host.close();
  other.close();
});

test("no card leaks: states to a seat hold only its own cards or already-played cards", async () => {
  const server = await boot({ random: seeded(7) });
  const { host, code } = await makeLobby(server, { numPlayers: 3, target: 1, seats: [null, "greedy"] });
  const other = await Client.make(server);
  other.send({ type: "join", code, name: "other" });
  await other.type("joined");
  host.autoplay();
  other.autoplay();
  host.send({ type: "start" });
  const over = await host.type("handOver");
  await other.type("handOver");

  const NOT_CARDS = new Set(["seat", "turn", "thinking", "tableSeat", "cardsLeft", "finishOrder", "numDecks", "groupSize", "numRanks"]);
  const cardsIn = (value, key = "", out = []) => {
    if (NOT_CARDS.has(key)) return out;
    if (typeof value === "number") out.push(value);
    else if (Array.isArray(value)) value.forEach((v) => cardsIn(v, key, out));
    else if (value && typeof value === "object")
      for (const [k, v] of Object.entries(value)) cardsIn(v, key === "history" && k === "seat" ? "seat" : k, out);
    return out;
  };
  let checked = 0;
  for (const [client, seat] of [[host, 0], [other, 1]]) {
    for (const m of client.msgs) {
      if (m.type === "handOver") continue;
      if (m.type === "lobby") assert.deepEqual(Object.keys(m).sort(), ["code", "handNumber", "host", "numDecks", "numPlayers", "phase", "scores", "seats", "target", "type"]);
      if (m.type === "lobby") for (const s of m.seats) assert.deepEqual(Object.keys(s).sort(), ["connected", "kind", "name"]);
      if (m.type !== "state") continue;
      checked++;
      const allowed = new Set([...over.record.hands[seat], ...m.history.flatMap((h) => (h.action === PASS ? [] : h.action))]);
      for (const c of cardsIn({ ...m, type: undefined })) assert.ok(allowed.has(c), `seat ${seat} was sent card ${c} it may not see`);
      assert.equal(m.seat, seat);
    }
  }
  assert.equal(over.record.aside.length, 1, "3 players leave a card aside, so the aside pile is tested too");
  assert.ok(checked > 10);
  host.close();
  other.close();
});

test("rejoin: a dropped human reclaims the seat with its token and can move", async () => {
  const server = await boot();
  const { host, code, joined } = await makeLobby(server, { numPlayers: 3, scenario: scenario3(), seats: ["greedy", "greedy"] });
  host.send({ type: "start" });
  await host.type("state");
  host.ws.close();
  await new Promise((r) => host.ws.once("close", r));
  await new Promise((r) => setTimeout(r, 50));

  const back = await Client.make(server);
  back.send({ type: "rejoin", code, token: joined.token });
  const j = await back.type("joined");
  assert.equal(j.seat, 0);
  const lobby = await back.type("lobby");
  assert.equal(lobby.seats[0].connected, true);
  const state = await back.type("state");
  assert.deepEqual(state.hand, [card(1, 0), card(5, 0)]);
  back.send({ type: "move", action: [card(1, 0)] });
  const next = await back.waitFor((m) => m.type === "state" && m.history.length >= 1);
  assert.deepEqual(next.history[0].action, [card(1, 0)]);
  await back.send({ type: "rejoin", code, token: "bad" });
  await back.type("error");
  back.close();
});

test("slow agent: other lobbies keep moving, thinking is broadcast, rank works", async () => {
  const slow = {
    name: "slow",
    act: async (obs, actions) => (await new Promise((r) => setTimeout(r, 2000)), actions[0]),
    rank: async (obs, actions) => actions.map((action, i) => ({ action, value: 1 - i / 10 })),
  };
  const server = await boot({ agents: { ...AGENTS, slow } });
  // seat 0 leads a 5, seat 1 (slow) holds a 6 and finishes the hand, seat 2 is greedy.
  const mini = {
    numPlayers: 3,
    hands: [[card(2, 0)], [card(5, 0)], [card(3, 0), card(4, 0)]],
    turn: 0,
    table: null,
    tableSeat: null,
    passed: [false, false, false],
    finishOrder: [],
    openingCard: null,
  };
  const a = await makeLobby(server, { numPlayers: 3, scenario: mini, seats: ["slow", "greedy"] });
  const b = await makeLobby(server, { numPlayers: 3, scenario: scenario3(), seats: ["greedy", "greedy"] });
  a.host.send({ type: "start" });
  await a.host.type("state");
  const t0 = Date.now();
  a.host.send({ type: "move", action: [card(2, 0)] });
  const thinking = await a.host.waitFor((m) => m.type === "state" && m.thinking === 1);
  assert.equal(thinking.thinking, 1);

  b.host.send({ type: "start" });
  await b.host.type("state");
  const from = b.host.msgs.length;
  const t1 = Date.now();
  b.host.send({ type: "move", action: [card(1, 0)] });
  await b.host.waitFor((m) => m.type === "state" && m.history.length >= 1, { from });
  assert.ok(Date.now() - t1 < 500, `second lobby took ${Date.now() - t1} ms`);
  assert.ok(Date.now() - t0 < 1500, "still inside the slow agent's wait");

  const ranker = await Client.make(server);
  ranker.send({ type: "rank", id: "r1", scenario: scenario3(), agent: "slow" });
  const ranked = await ranker.type("ranked");
  assert.equal(ranked.id, "r1");
  assert.deepEqual(ranked.moves.map((m) => m.action), [[card(1, 0)], [card(5, 0)]]);
  assert.equal(ranked.moves[0].value, 1);
  ranker.send({ type: "rank", id: "r2", scenario: scenario3(), agent: "greedy" });
  assert.equal((await ranker.waitFor((m) => m.type === "ranked" && m.id === "r2")).moves, null);
  ranker.send({ type: "rank", id: "r3", scenario: { numPlayers: 3 }, agent: "slow" });
  await ranker.type("error");

  const over = await a.host.type("handOver");
  assert.ok(Date.now() - t0 >= 1900);
  assert.equal(over.record.history.at(-1).seat, 1);
  [a.host, b.host, ranker].forEach((c) => c.close());
});

test("scenario start: first state matches it; an invalid scenario is an error with no lobby", async () => {
  const server = await boot();
  const scenario = {
    numPlayers: 3,
    hands: [[card(0, 0), card(4, 0)], [card(1, 0)], [card(9, 0), card(10, 0)]],
    turn: 0,
    table: [card(2, 0)],
    tableSeat: 2,
    passed: [false, false, false],
    finishOrder: [],
    openingCard: null,
  };
  const { host } = await makeLobby(server, { numPlayers: 3, scenario, seats: ["greedy", "greedy"] });
  host.send({ type: "start" });
  const s = await host.type("state");
  assert.deepEqual(s.hand, [card(0, 0), card(4, 0)]);
  assert.deepEqual(s.table.cards, [card(2, 0)]);
  assert.equal(s.tableSeat, 2);
  assert.equal(s.turn, 0);
  assert.deepEqual(s.cardsLeft, [2, 1, 2]);
  host.close();

  const bad = await Client.make(server);
  bad.send({ type: "create", name: "x", numPlayers: 3, scenario: { ...scenario, hands: [[0], [1]] } });
  await bad.type("error");
  bad.send({ type: "create", name: "x", numPlayers: 3, scenario: 5 });
  await bad.waitFor((m) => m.type === "error" && bad.msgs.filter((x) => x.type === "error").length === 2);
  bad.send({ type: "start" });
  await bad.waitFor((m) => m.type === "error" && /not in a lobby/.test(m.message));
  assert.equal(bad.msgs.some((m) => m.type === "joined" || m.type === "lobby"), false);
  bad.close();
});

test("bad messages get an error, never a crash", async () => {
  const server = await boot();
  const c = await Client.make(server);
  for (const raw of ["not json", "[]", '{"type":5}', '{"type":"nope"}', '{"type":"create","name":"","numPlayers":4}',
    '{"type":"create","name":"ok","numPlayers":99}', '{"type":"create","name":"ok","numPlayers":4,"target":0}',
    '{"type":"join","name":"a","code":7}', '{"type":"move","action":[1]}', '{"type":"rank","id":1,"agent":"greedy"}'])
    c.ws.send(raw);
  await c.waitFor(() => c.msgs.filter((m) => m.type === "error").length === 10);
  c.send({ type: "create", name: "ok", numPlayers: 4 });
  await c.type("joined");
  c.close();
});

test("static files: JS content type, traversal refused", async () => {
  const server = await boot();
  const get = (p) =>
    new Promise((resolve) =>
      request({ port: server.port, path: p, method: "GET" }, (res) => {
        res.resume();
        res.on("end", () => resolve(res));
      }).end(),
    );
  for (const p of ["/client/../x", "/engine/cards.js", "/cards-svg.js"]) {
    const res = await get(p);
    if (p !== "/client/../x") {
      assert.equal(res.statusCode, 200, p);
      assert.match(res.headers["content-type"], /javascript/);
    }
  }
  assert.equal((await get("/models.json")).statusCode, 200);
  for (const p of ["/../package.json", "/engine/../../package.json", "/..%2fpackage.json", "/engine/..%2f..%2fpackage.json", "/%2e%2e/package.json", "/package.json"]) {
    const res = await get(p);
    assert.ok([403, 404].includes(res.statusCode), `${p} -> ${res.statusCode}`);
  }
});

function seeded(seed) {
  let s = seed;
  return () => ((s = (s * 1664525 + 1013904223) % 4294967296) / 4294967296);
}
