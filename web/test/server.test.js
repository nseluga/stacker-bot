import assert from "node:assert/strict";
import { request } from "node:http";
import { after, test } from "node:test";
import WebSocket from "ws";

import { AGENTS, greedyAgent } from "../engine/agents.js";
import { card } from "../engine/cards.js";
import { PASS, legalActions, newHand, observe } from "../engine/game.js";
import { startServer } from "../server/index.js";
import { netAgentsFromManifest, startNetBot } from "../server/netBot.js";
import { openLeaderboard, rateMatch } from "../server/leaderboard.js";
import { unsafeName } from "../server/names.js";
import { CLIENT_VERSION } from "../client/net.js";
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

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
      if (m.type === "state" && m.turn === m.seat && !m.sweep) {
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

// A player code picks its season name before its first table (create and join are refused without one).
async function pick(server, pid, name) {
  const c = await Client.make(server);
  c.send({ type: "rename", pid, name });
  await c.waitFor((m) => m.type === "profile" || m.type === "error"); // an error: it already picked
  c.close();
}

async function makeLobby(server, { numPlayers, numDecks, target = 6, scenario, seats }) {
  const host = await Client.make(server);
  host.send({ type: "create", name: "host", numPlayers, numDecks, target, ...(scenario && { scenario }) });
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

// catches: banter from a person's seat, a line the client can't show, the per-hand cap ignored (more than one
// "once" line plus one "end" line per bot per hand, drop sack aside), or banter breaking the match.
test("troll: a full match with banter on every chance: bots only, valid lines, capped per hand", async () => {
  const { isCustom, isEmote, isText } = await import("../client/emote.js");
  const server = await boot({ trollChance: 1, trollDelayMs: 0 });
  const { host } = await makeLobby(server, { numPlayers: 4, target: 6, seats: ["greedy", "greedy", "greedy"] });
  host.autoplay({ nextHands: true });
  host.send({ type: "start" });
  await host.waitFor((m) => m.type === "handOver" && m.matchWinner !== null, { ms: 60000 });
  await new Promise((r) => setTimeout(r, 50));
  const emotes = host.msgs.filter((m) => m.type === "emote");
  assert.ok(emotes.length > 0);
  let perHand = new Map();
  for (const m of host.msgs) {
    if (m.type === "handOver") perHand = new Map();
    if (m.type !== "emote") continue;
    assert.notEqual(m.seat, 0);
    assert.ok(isEmote(m.emoji) || isCustom(m.emoji) || isText(m.emoji), m.emoji);
    if (m.emoji !== "drop-sack") perHand.set(m.seat, (perHand.get(m.seat) ?? 0) + 1);
    assert.ok((perHand.get(m.seat) ?? 0) <= 2, `seat ${m.seat} over the cap`);
  }
  assert.deepEqual(host.msgs.filter((m) => m.type === "error"), []);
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

test("deck choice: 8 seats on 1 deck deal 6 each and play out; 5 on 2 deal 20; 4 players can't change it", async () => {
  const server = await boot();
  const { host } = await makeLobby(server, { numPlayers: 8, numDecks: 1, target: 1, seats: Array(7).fill("greedy") });
  assert.equal((await host.type("lobby")).numDecks, 1);
  host.autoplay();
  host.send({ type: "start" });
  const over = await host.type("handOver", { ms: 60000 });
  assert.equal(over.record.numDecks, 1);
  assert.deepEqual(over.record.hands.map((h) => h.length), Array(8).fill(6));
  assert.equal(over.record.aside.length, 4);
  assert.deepEqual(host.msgs.filter((m) => m.type === "error"), []);
  host.close();
  const five = await makeLobby(server, { numPlayers: 5, numDecks: 2, target: 1, seats: Array(4).fill("greedy") });
  five.host.send({ type: "start" });
  assert.equal((await five.host.type("state")).hand.length, 20);
  five.host.close();
  const bad = await Client.make(server);
  bad.send({ type: "create", name: "x", numPlayers: 4, numDecks: 2 });
  assert.match((await bad.type("error")).message, /numDecks/);
  bad.close();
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
  assert.match((await errorAfter(other, { type: "nextHand" })).message, /no next hand/);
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

  const NOT_CARDS = new Set(["seat", "turn", "thinking", "clockMs", "thinkMs", "tableSeat", "cardsLeft", "finishOrder", "numDecks", "groupSize", "numRanks"]);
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
      if (m.type === "lobby") assert.deepEqual(Object.keys(m).sort(), ["botWait", "bots", "code", "deck", "handNumber", "host", "hostBg", "moveSecs", "numDecks", "numPlayers", "phase", "rankedSecs", "rated", "ready", "readyNeeded", "scenario", "scores", "seats", "target", "tutorial", "type", "watchers"]);
      if (m.type === "lobby") for (const s of m.seats) assert.deepEqual(Object.keys(s).sort(), ["agent", "bomb", "connected", "frame", "kind", "lb", "look", "name"]);
      if (m.type !== "state") continue;
      // Spectate: a seat already out sees every hand (tested below), so it is exempt here.
      if (m.finishOrder.includes(seat)) { assert.equal(m.hands.length, 3); continue; }
      assert.equal(m.hands, undefined);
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

test("spectate: a watcher by code sees every hand and gets every update; it cannot move and never holds a seat", async () => {
  const server = await boot({ random: seeded(7) });
  const { host, code } = await makeLobby(server, { numPlayers: 3, target: 1, seats: ["greedy", "greedy"] });
  const watcher = await Client.make(server);
  watcher.send({ type: "spectate", code: code.toLowerCase() });
  assert.equal((await watcher.type("watching")).code, code);
  assert.equal((await host.waitFor((m) => m.type === "lobby" && m.watchers === 1)).watchers, 1);
  watcher.send({ type: "move", action: PASS });
  assert.equal((await watcher.type("error")).message, "not in a lobby");
  host.autoplay();
  host.send({ type: "start" });
  const first = await watcher.type("state");
  assert.equal(first.seat, null);
  assert.equal(first.hand, null);
  assert.equal(first.openingCard, null);
  const over = await watcher.type("handOver");
  // The first state shows every dealt hand, the same as the record revealed at handOver.
  assert.deepEqual(first.hands, over.record.hands);
  watcher.send({ type: "leave" });
  await host.waitFor((m) => m.type === "lobby" && m.watchers === 0);
  // A table already dealt can't be joined but can be watched; an unknown code is an error.
  const late = await Client.make(server);
  late.send({ type: "spectate", code: "ZZZZ" });
  assert.equal((await late.type("error")).message, "no such lobby");
  late.send({ type: "spectate", code });
  await late.type("handOver");
  host.close();
  late.close();
  watcher.close();
});

test("rejoin: a dropped human reclaims the seat with its token and can move", async () => {
  const server = await boot({ botDelayMs: 1000 }); // rejoins before the away-skip fires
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

test("a human who leaves mid-hand is skipped while others play on", async () => {
  const server = await boot();
  const { host, code } = await makeLobby(server, { numPlayers: 3, target: 1, scenario: scenario3(), seats: [null, "greedy"] });
  const guest = await Client.make(server);
  guest.send({ type: "join", code, name: "g1" });
  await guest.type("joined");
  guest.autoplay();
  host.send({ type: "start" });
  await host.type("state");
  host.ws.close(); // seat 0 is to lead; the guest is still connected, so the table plays on without the host
  const over = await guest.type("handOver");
  const mine = over.record.history.filter((e) => e.seat === 0);
  assert.deepEqual(mine[0].action, [card(1, 0)]); // led its lowest card while away
  guest.close();
});

test("forfeit: mid-match the token stops working; before the deal the seat opens", async () => {
  const server = await boot({ botDelayMs: 1000 });
  const { host, code, joined } = await makeLobby(server, { numPlayers: 3, scenario: scenario3(), seats: ["greedy", "greedy"] });
  host.send({ type: "start" });
  await host.type("state");
  const other = await Client.make(server);
  other.send({ type: "forfeit", code: code.toLowerCase(), token: joined.token });
  await other.type("forfeited");
  await host.type("rejoinFailed"); // the tab still on the seat is told it is gone
  other.send({ type: "rejoin", code, token: joined.token });
  await other.waitFor((m) => m.type === "error" && m.message === "unknown lobby or token");

  const pre = await makeLobby(server, { numPlayers: 3, seats: [] });
  const g = await Client.make(server);
  g.send({ type: "join", code: pre.code, name: "g1" });
  const gj = await g.type("joined");
  g.ws.close();
  await new Promise((r) => g.ws.once("close", r));
  pre.host.send({ type: "forfeit", code: pre.code, token: gj.token });
  const open = await pre.host.waitFor((m) => m.type === "lobby" && m.seats[gj.seat].kind === "open");
  assert.equal(open.host, 0);
  for (const c of [host, other, g, pre.host]) c.close();
});

test("abandoned match: with nobody connected it freezes, never finishes or rates, and closes; a rejoin resumes it", async () => {
  const server = await boot({ abandonMs: 400, soloAbandonMs: 400 }); // one person and bots: the solo wait applies
  const peek = async (c, code) => {
    const from = c.msgs.length;
    c.send({ type: "peek", code });
    return (await c.type("peek", { from })).lobby;
  };
  // Rejoin inside the grace window: play picks up where it stopped.
  const a = await makeLobby(server, { numPlayers: 4, target: 1, seats: ["greedy", "greedy", "greedy"] });
  a.host.send({ type: "start" });
  await a.host.type("state");
  a.host.ws.close();
  await new Promise((r) => a.host.ws.once("close", r));
  const back = await Client.make(server);
  const frozen = await peek(back, a.code);
  await new Promise((r) => setTimeout(r, 150));
  assert.equal((await peek(back, a.code)).phase, "hand", "no progress while nobody is connected");
  assert.equal(frozen.handNumber, 1);
  back.autoplay();
  back.send({ type: "rejoin", code: a.code, token: a.joined.token });
  await back.type("handOver", { ms: 30000 });
  // Everyone leaves: the match never ends on its own and the table closes, so nothing is recorded.
  const b = await makeLobby(server, { numPlayers: 4, target: 1, seats: ["greedy", "greedy", "greedy"] });
  b.host.send({ type: "start" });
  await b.host.type("state");
  b.host.send({ type: "leave" });
  await new Promise((r) => setTimeout(r, 600));
  assert.equal(await peek(b.host, b.code), null, "closed after the grace window");
  assert.ok(!b.host.msgs.some((m) => m.type === "handOver"));
  for (const c of [a.host, back, b.host]) c.close();
});

test("nextHand: anyone at the table can deal on when the host is away", async () => {
  const server = await boot();
  const { host, code } = await makeLobby(server, { numPlayers: 3, target: 50, seats: [null, "greedy"] });
  const guest = await Client.make(server);
  guest.send({ type: "join", code, name: "g" });
  await guest.type("joined");
  guest.autoplay();
  host.autoplay();
  host.send({ type: "start" });
  await guest.type("handOver");
  host.ws.close();
  await guest.waitFor((m) => m.type === "lobby" && m.seats[0].connected === false);
  const from = guest.msgs.length;
  guest.send({ type: "nextHand" });
  assert.equal((await guest.waitFor((m) => m.type === "lobby", { from })).handNumber, 2);
  assert.deepEqual(guest.msgs.filter((m) => m.type === "error"), []);
  guest.close();
});

// catches: one click dealing for everyone, a ready vote that never counts, a table stuck waiting on people who left.
test("nextHand: deals once 3/4 of the connected people are ready; leaving lowers the bar", async () => {
  const server = await boot();
  const { host, code } = await makeLobby(server, { numPlayers: 4, target: 50, seats: [] });
  const guests = [];
  for (const name of ["b", "c", "d"]) {
    const g = await Client.make(server);
    g.send({ type: "join", code, name });
    await g.type("joined");
    guests.push(g);
  }
  const all = [host, ...guests];
  all.forEach((c) => c.autoplay());
  host.send({ type: "start" });
  await Promise.all(all.map((c) => c.type("handOver")));
  const lobbyAfter = (c, from) => c.waitFor((m) => m.type === "lobby", { from });
  let from = host.msgs.length;
  host.send({ type: "nextHand" });
  let l = await lobbyAfter(host, from);
  assert.deepEqual([l.ready, l.readyNeeded, l.handNumber], [[0], 3, 1], "1 of 4: no deal");
  from = host.msgs.length;
  guests[0].send({ type: "nextHand" });
  l = await lobbyAfter(host, from);
  assert.deepEqual([l.ready.length, l.handNumber], [2, 1], "2 of 4: no deal");
  from = host.msgs.length;
  guests[1].send({ type: "nextHand" });
  assert.equal((await host.waitFor((m) => m.type === "lobby" && m.handNumber === 2, { from })).ready.length, 0, "3 of 4 deals; ready resets");

  // Hand 2: two say ready, the other two leave; 2 of 2 connected is enough.
  await Promise.all(all.map((c) => c.waitFor((m) => m.type === "handOver" && m !== c.msgs.find((x) => x.type === "handOver"))));
  host.send({ type: "nextHand" });
  guests[0].send({ type: "nextHand" });
  await host.waitFor((m) => m.type === "lobby" && m.ready.length === 2);
  from = host.msgs.length;
  guests[1].close();
  guests[2].close();
  assert.equal((await host.waitFor((m) => m.type === "lobby" && m.handNumber === 3, { from })).handNumber, 3);
  assert.deepEqual(all.flatMap((c) => c.msgs.filter((m) => m.type === "error")), []);
  [host, guests[0]].forEach((c) => c.close());
});

// catches: a lobby whose host's tab died stuck for good (Deal and the seat pickers were host-only).
test("lobby: with the host away, a guest can free a dropped seat, fill it and deal; the host's seat stays", async () => {
  const server = await boot();
  const { host, code } = await makeLobby(server, { numPlayers: 3, seats: [] });
  const guests = [];
  for (const name of ["g1", "g2"]) {
    const g = await Client.make(server);
    g.send({ type: "join", code, name });
    await g.type("joined");
    guests.push(g);
  }
  const [g1, g2] = guests;
  g1.send({ type: "start" }); // host still here: guests can't run the lobby
  assert.match((await g1.type("error")).message, /only the host/);
  g2.ws.close(); // dropped before the deal: the seat stays g2's until someone frees it
  host.ws.close();
  await g1.waitFor((m) => m.type === "lobby" && !m.seats[0].connected && !m.seats[2].connected);
  const from = g1.msgs.length;
  g1.send({ type: "setSeat", seat: 0, agent: "greedy" });
  assert.match((await g1.waitFor((m) => m.type === "error", { from })).message, /host's seat/);
  g1.send({ type: "setSeat", seat: 2, agent: "greedy" });
  await g1.waitFor((m) => m.type === "lobby" && m.seats[2].kind === "bot");
  g1.send({ type: "start" });
  assert.equal((await g1.type("state")).hand.length > 0, true);
  g1.close();
});

test("player code: another device of yours takes your seat back mid-game; peek says which seat; not after forfeit", async () => {
  const server = await boot({ botDelayMs: 1000 });
  const pid = "pid-laptop-and-phone";
  await pick(server, pid, "Me");
  const laptop = await Client.make(server);
  laptop.send({ type: "create", name: "me", pid, numPlayers: 3, scenario: scenario3() });
  const { code, token } = await laptop.type("joined");
  laptop.send({ type: "setSeat", seat: 1, agent: "greedy" });
  laptop.send({ type: "setSeat", seat: 2, agent: "greedy" });
  laptop.send({ type: "start" });
  await laptop.type("state");
  laptop.send({ type: "leave" });

  const phone = await Client.make(server);
  phone.send({ type: "peek", code, pid });
  assert.equal((await phone.type("peek")).yours, 0);
  phone.send({ type: "peek", code, pid: "someone-else" });
  assert.equal((await phone.waitFor((m) => m.type === "peek" && m.yours === -1)).yours, -1);
  phone.send({ type: "join", code, name: "me", pid });
  const j = await phone.type("joined");
  assert.deepEqual([j.seat, j.token], [0, token]);
  assert.deepEqual((await phone.type("state")).hand, [card(1, 0), card(5, 0)]);

  // Someone without your player code still can't sit down mid-game.
  const stranger = await Client.make(server);
  stranger.send({ type: "join", code, name: "x", pid: "someone-else" });
  assert.equal((await stranger.type("error")).message, "the game has already started");

  phone.send({ type: "forfeit", code, token });
  await phone.type("forfeited");
  const again = await Client.make(server);
  again.send({ type: "join", code, name: "me", pid });
  assert.equal((await again.type("error")).message, "the game has already started");
  for (const c of [laptop, phone, stranger, again]) c.close();
});

test("player code edge cases: still-connected device is replaced; frozen all-human table resumes; open lobby join; bad pids refused", async () => {
  const server = await boot({ botDelayMs: 1000 });
  const pids = ["pid-aaaaaaaa", "pid-bbbbbbbb", "pid-cccccccc"];
  for (const [i, pid] of pids.entries()) await pick(server, pid, "Player " + i);
  const hosts = await Client.make(server);
  hosts.send({ type: "create", name: "a", pid: pids[0], numPlayers: 3, scenario: scenario3() });
  const { code, token } = await hosts.type("joined");

  // Open lobby: a new pid takes an open seat; the host's own pid on a 2nd device takes seat 0 back, not a second seat.
  const b = await Client.make(server);
  b.send({ type: "join", code, name: "b", pid: pids[1] });
  assert.equal((await b.type("joined")).seat, 1);
  const hostPhone = await Client.make(server);
  hostPhone.send({ type: "join", code, name: "a", pid: pids[0] });
  const hj = await hostPhone.type("joined");
  assert.deepEqual([hj.seat, hj.token], [0, token]);
  assert.deepEqual(await hosts.type("replaced"), { type: "replaced", code }, "device still connected is told its seat moved");
  const c = await Client.make(server);
  c.send({ type: "join", code, name: "c", pid: pids[2] });
  assert.equal((await c.type("joined")).seat, 2);
  hostPhone.send({ type: "start" });
  await hostPhone.type("state");
  // The replaced device holds nothing: a move from it is refused.
  hosts.send({ type: "move", action: [card(1, 0)] });
  assert.equal((await hosts.type("error")).message, "not in a lobby");

  // Bad pids never match: missing, wrong type, empty, another's.
  for (const pid of [undefined, null, 5, "", ["pid-aaaaaaaa"], { x: 1 }, "PID-AAAAAAAA"]) {
    const x = await Client.make(server);
    x.send({ type: "join", code, name: "x", ...(pid !== undefined && { pid }) });
    // Malformed pids die at the shared pid check; absent or someone else's well-formed pid just can't sit mid-game.
    const malformed = pid !== undefined && (typeof pid !== "string" || pid.length < 8);
    assert.equal((await x.type("error")).message, malformed ? "bad pid" : "the game has already started", `pid ${JSON.stringify(pid)}`);
    x.send({ type: "peek", code, ...(pid !== undefined && { pid }) });
    assert.equal((await x.type("peek")).yours, -1);
    x.close();
  }
  // peek for a missing table answers yours -1 and lobby null; lowercase code works.
  const y = await Client.make(server);
  y.send({ type: "peek", code: "ZZZZ", pid: pids[0] });
  const none = await y.type("peek");
  assert.deepEqual([none.lobby, none.yours], [null, -1]);
  y.send({ type: "peek", code: code.toLowerCase(), pid: pids[2] });
  assert.equal((await y.waitFor((m) => m.type === "peek" && m.code === code.toLowerCase())).yours, 2);

  // Everyone gone (all-human table freezes), then one returns by player code only: the match resumes for them.
  for (const cl of [hosts, hostPhone, b, c]) cl.close();
  await new Promise((r) => setTimeout(r, 100));
  const back = await Client.make(server);
  back.send({ type: "peek", code, pid: pids[1] });
  assert.equal((await back.type("peek")).yours, 1);
  back.send({ type: "join", code, name: "b", pid: pids[1] });
  assert.equal((await back.type("joined")).seat, 1);
  const st = await back.type("state");
  assert.deepEqual([st.seat, st.turn, st.hand], [1, 0, [card(2, 0), card(6, 0)]]);
  const lead = await Client.make(server);
  lead.send({ type: "join", code, name: "a", pid: pids[0] });
  assert.equal((await lead.type("joined")).seat, 0);
  await lead.type("state");
  lead.send({ type: "move", action: [card(1, 0)] });
  const next = await back.waitFor((m) => m.type === "state" && m.turn === 1);
  assert.equal(next.turn, 1, "the returning pair play on");
  for (const cl of [back, lead, y]) cl.close();
});

// catches: an old tab that silently lost its seat to a newer tab and still looked live.
test("rejoin from a second tab tells the first one it was replaced", async () => {
  const server = await boot();
  const { host, code, joined } = await makeLobby(server, { numPlayers: 3, seats: [] });
  const tab2 = await Client.make(server);
  tab2.send({ type: "rejoin", code, token: joined.token });
  await tab2.type("joined");
  assert.deepEqual(await host.type("replaced"), { type: "replaced", code });
  const from = tab2.msgs.length;
  host.ws.close(); // the replaced tab closing must not mark the seat away
  tab2.send({ type: "setSeat", seat: 1, agent: "greedy" });
  const l = await tab2.waitFor((m) => m.type === "lobby", { from });
  assert.equal(l.seats[0].connected, true);
  tab2.close();
});

test("leave: a guest leaving the lobby frees the seat; mid-game the seat stays yours; peek", async () => {
  const server = await boot({ botDelayMs: 1000 });
  const { host, code, joined } = await makeLobby(server, { numPlayers: 3, seats: [] });
  const guest = await Client.make(server);
  guest.send({ type: "join", code, name: "g" });
  await guest.type("joined");
  const from0 = guest.msgs.length;
  guest.send({ type: "leave" });
  await host.waitFor((m) => m.type === "lobby" && m.seats[1].kind === "open");
  guest.send({ type: "peek", code: code.toLowerCase() });
  assert.equal((await guest.type("peek", { from: from0 })).lobby.code, code);
  guest.send({ type: "peek", code: "ZZZZ" });
  assert.equal((await guest.waitFor((m) => m.type === "peek" && m.code === "ZZZZ")).lobby, null);

  host.send({ type: "setSeat", seat: 1, agent: "greedy" });
  host.send({ type: "setSeat", seat: 2, agent: "greedy" });
  host.send({ type: "start" });
  await host.type("state");
  const from = host.msgs.length;
  host.send({ type: "leave" });
  host.send({ type: "move", action: PASS });
  assert.equal((await host.type("error", { from })).message, "not in a lobby");
  host.send({ type: "rejoin", code, token: joined.token });
  assert.equal((await host.type("joined", { from })).seat, 0);
  await host.type("state", { from });
  host.close();
  guest.close();
});

test("leave: the host leaving the lobby frees seat 0 and hands hosting on; last one out closes it", async () => {
  const server = await boot({ botDelayMs: 0 });
  const { host, code } = await makeLobby(server, { numPlayers: 3, seats: [] });
  const guest = await Client.make(server);
  guest.send({ type: "join", code, name: "g" });
  await guest.type("joined");
  host.send({ type: "leave" });
  const l = await guest.waitFor((m) => m.type === "lobby" && m.seats[0].kind === "open");
  assert.equal(l.host, 1);
  guest.send({ type: "setSeat", seat: 0, agent: "greedy" }); // the new host can run the table
  await guest.waitFor((m) => m.type === "lobby" && m.seats[0].kind === "bot");
  guest.send({ type: "leave" });
  guest.send({ type: "peek", code });
  assert.equal((await guest.waitFor((m) => m.type === "peek")).lobby, null);
  host.close();
  guest.close();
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

// Review asks the bot about a mid-hand position: the moves before it must reach the agent (a net reads
// which cards are gone from them), and a malformed history is refused, not handed to the sidecar.
test("rank passes the review's history to the agent and refuses a malformed one", async () => {
  let seen = null;
  const spy = { name: "spy", act: async (obs, actions) => actions[0], rank: async (obs, actions) => ((seen = obs.history), actions.map((action) => ({ action, value: 0 }))) };
  const server = await boot({ agents: { ...AGENTS, spy } });
  const ranker = await Client.make(server);
  const history = [{ seat: 2, action: [card(0, 0)] }, { seat: 0, action: "pass" }];
  ranker.send({ type: "rank", id: "h1", scenario: scenario3(), agent: "spy", history });
  await ranker.waitFor((m) => m.type === "ranked" && m.id === "h1");
  assert.deepEqual(seen, history);
  ranker.send({ type: "rank", id: "h2", scenario: scenario3(), agent: "spy" });
  await ranker.waitFor((m) => m.type === "ranked" && m.id === "h2");
  assert.deepEqual(seen, [], "no history still works (the scenario editor sends none)");
  for (const bad of [{ seat: 9, action: "pass" }, { seat: 0, action: "fold" }, { seat: 0, action: [] }, null]) {
    seen = "untouched";
    const from = ranker.msgs.length;
    ranker.send({ type: "rank", id: "bad", scenario: scenario3(), agent: "spy", history: [bad] });
    await ranker.waitFor((m) => m.type === "error", { from });
    assert.equal(seen, "untouched", `agent was asked with ${JSON.stringify(bad)}`);
  }
  ranker.close();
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
  const short = await get("/12");
  assert.equal(short.statusCode, 302, "a video's short address redirects");
  assert.equal(short.headers.location, "/?src=v12");
  for (const p of ["/12345", "/12a", "/12/"]) assert.equal((await get(p)).statusCode, 404, `${p} is not a short address`);
  for (const p of ["/../package.json", "/engine/../../package.json", "/..%2fpackage.json", "/engine/..%2f..%2fpackage.json", "/%2e%2e/package.json", "/package.json"]) {
    const res = await get(p);
    assert.ok([403, 404].includes(res.statusCode), `${p} -> ${res.statusCode}`);
  }
});

function seeded(seed) {
  let s = seed;
  return () => ((s = (s * 1664525 + 1013904223) % 4294967296) / 4294967296);
}

test("leaderboard: fixed points by place and points are zero-sum; 6-4-2-0 moves +6, +2, -2, -6 at any ratings", () => {
  const r = new Map();
  rateMatch(r, [{ id: "a" }, { id: "b" }, { id: "c" }], [2, 1, 0]);
  assert.deepEqual([r.get("a"), r.get("b"), r.get("c")].map(Math.round), [1007, 1001, 992]);
  const before = [r.get("a"), r.get("c")];
  rateMatch(r, [{ id: "a" }, { id: "c" }], [3, 3]);
  assert.deepEqual([r.get("a"), r.get("c")], before, "a draw moves nobody, whatever the ratings");
  const four = new Map();
  rateMatch(four, ["w", "x", "y", "z"].map((id) => ({ id })), [6, 4, 2, 0]);
  const d = ["w", "x", "y", "z"].map((id) => four.get(id) - 1000);
  assert.deepEqual(d.map(Math.round), [6, 2, -2, -6], "4 players at even ratings");
  const under = new Map([["w", 1000], ["x", 1200], ["y", 1200], ["z", 1200]]);
  rateMatch(under, ["w", "x", "y", "z"].map((id) => ({ id })), [6, 4, 2, 0]);
  ["w", "x", "y", "z"].forEach((id, i) => assert.ok(Math.abs(under.get(id) - [1000, 1200, 1200, 1200][i] - d[i]) < 1e-9, "an underdog's win pays the same"));
  assert.ok(Math.abs(d.reduce((a, b) => a + b)) < 1e-9, "zero-sum");
  const tie = new Map();
  rateMatch(tie, ["w", "x", "y", "z"].map((id) => ({ id })), [6, 2, 2, 0]);
  assert.ok(Math.abs(tie.get("x") - tie.get("y")) < 1e-9, "tied scores share their places");
  const twice = new Map();
  rateMatch(twice, [{ id: "p" }, { id: "bot" }, { id: "bot" }], [2, 1, 0]);
  assert.deepEqual([twice.get("p"), twice.get("bot")].map(Math.round), [1007, 993], "a bot in two seats keeps both seats' changes");
  // catches: points ignored (place only would give every losing 5 the same as a losing 0, and the winner +8).
  const close = new Map(), blowout = new Map();
  rateMatch(close, ["w", "x", "y", "z"].map((id) => ({ id })), [6, 5, 5, 5]);
  rateMatch(blowout, ["w", "x", "y", "z"].map((id) => ({ id })), [6, 0, 0, 0]);
  assert.ok(close.get("w") < blowout.get("w"), "a narrow win pays less than a blowout");
  assert.ok(close.get("x") > blowout.get("x"), "a narrow loss costs less than a blowout");
  const cd = ["w", "x", "y", "z"].map((id) => close.get(id) - 1000);
  assert.ok(Math.abs(cd.reduce((a, b) => a + b)) < 1e-9, "zero-sum with points");
});

test("leaderboard: a finished match with a ranked bot is recorded, names are unique, the file replays", async () => {
  const file = path.join(mkdtempSync(path.join(tmpdir(), "lb-")), "results.jsonl");
  const server = await boot({ resultsFile: file, rankedBots: { greedy: "stackerbot v0.1" } });
  await pick(server, "pid-ana-1", "Ana");
  await pick(server, "pid-bob-1", "Bob");
  const host = await Client.make(server);
  host.send({ type: "create", name: "Ana", pid: "pid-ana-1", numPlayers: 4, target: 6, moveSecs: 30 });
  await host.type("joined");
  host.send({ type: "setSeat", seat: 1, agent: "greedy" });
  host.send({ type: "setSeat", seat: 2, agent: "greedy" });
  host.send({ type: "setSeat", seat: 3, agent: "random" });
  assert.equal((await host.waitFor((m) => m.type === "lobby" && m.seats[3].kind === "bot")).rated, false, "random is not a ranked bot");
  host.send({ type: "setSeat", seat: 3, agent: "greedy" });
  const seated = await host.waitFor((m) => m.type === "lobby" && m.seats[3].agent === "greedy" && m.rated);
  assert.deepEqual(seated.seats.slice(1).map((s) => s.name), ["stackerbot v0.1 #2", "stackerbot v0.1 #3", "stackerbot v0.1 #4"], "one account, seats told apart");
  host.autoplay({ nextHands: true });
  host.send({ type: "start" });
  const over = await host.waitFor((m) => m.type === "handOver" && m.matchWinner !== null, { ms: 60000 });
  // The match end carries each seat's rating change (the stamp on the results); hands before it don't.
  assert.ok(host.msgs.filter((m) => m.type === "handOver" && m.matchWinner === null).every((m) => !("ratings" in m)));
  assert.equal(over.ratings.length, 4);
  assert.equal(over.ratings[0].rating, 1000 + over.ratings[0].change);

  const other = await Client.make(server);
  // Bot names stay reserved at the table; a person's leaderboard name doesn't (table names are independent).
  for (const name of ["Greedy", "StackerBot", "STACKERBOT v0.1"]) {
    other.send({ type: "create", name, pid: "pid-bob-1", numPlayers: 3 });
    await other.waitFor((m) => m.type === "error" && m.message === "that name is taken");
    other.msgs.length = 0;
  }
  other.send({ type: "create", name: "ana", pid: "pid-bob-1", numPlayers: 3 });
  await other.type("joined");
  other.send({ type: "leave" });
  other.msgs.length = 0;
  other.send({ type: "leaderboard", pid: "pid-ana-1", all: true });
  const rows = (await other.type("leaderboard")).rows;
  assert.deepEqual(rows.map((r) => [r.name, r.bot, r.matches]).sort(), [["Ana", false, 1], ["stackerbot v0.1", true, 3]]);
  assert.ok(rows.every((r) => !("id" in r)), "browser ids stay on the server");
  assert.equal(rows.find((r) => r.name === "Ana").me, true);
  assert.equal(rows.find((r) => r.name === "Ana").rating, over.ratings[0].rating, "the stamp's rating is the board's");

  const again = await boot({ resultsFile: file, rankedBots: { greedy: "stackerbot v0.1" } });
  const c = await Client.make(again);
  c.send({ type: "leaderboard", all: true });
  assert.deepEqual((await c.type("leaderboard")).rows.map((r) => ({ ...r, me: true })), rows.map((r) => ({ ...r, me: true })));
  // A renamed model keeps its row (and rating) and shows the new name, also over matches recorded under the old one.
  const renamed = await boot({ resultsFile: file, rankedBots: { greedy: "renamed bot" } });
  const d = await Client.make(renamed);
  d.send({ type: "leaderboard", all: true });
  assert.deepEqual((await d.type("leaderboard")).rows.map((r) => r.name).sort(), ["Ana", "renamed bot"]);
  [host, other, c, d].forEach((x) => x.close());
});

test("leaderboard: matches shorter than 6 don't count; /status counts matches mid-play", async () => {
  const server = await boot({ rankedBots: { greedy: "stackerbot v0.1" } });
  const { host } = await makeLobby(server, { numPlayers: 3, target: 5, seats: ["greedy", "greedy"] });
  assert.equal((await host.waitFor((m) => m.type === "lobby" && m.seats[2].kind === "bot")).rated, false);
  const status = async () => (await (await fetch(`http://localhost:${server.port}/status`)).json()).playing;
  assert.equal(await status(), 0);
  host.send({ type: "start" });
  await host.type("state");
  assert.equal(await status(), 1);
  host.close();
});

// catches: practice positions ("Play from here") counting once bots are ranked.
test("leaderboard: a practice position with ranked bots never counts", async () => {
  const server = await boot({ rankedBots: { greedy: "stackerbot v0.1" } });
  await pick(server, "pid-pia-1", "Pia");
  const host = await Client.make(server);
  host.send({ type: "create", name: "Pia", pid: "pid-pia-1", target: 6, scenario: scenario3() });
  await host.type("joined");
  for (const seat of [1, 2]) host.send({ type: "setSeat", seat, agent: "greedy" });
  const lobby = await host.waitFor((m) => m.type === "lobby" && m.seats[2].kind === "bot");
  assert.equal(lobby.rated, false);
  host.close();
});

test("profile: casual matches show in a profile without a rating", async () => {
  const server = await boot();
  await pick(server, "pid-kit-1", "Kit");
  const host = await Client.make(server);
  host.send({ type: "create", name: "Kit", pid: "pid-kit-1", numPlayers: 3, target: 2 });
  await host.type("joined");
  host.send({ type: "setSeat", seat: 1, agent: "greedy" });
  host.send({ type: "setSeat", seat: 2, agent: "random" });
  await host.waitFor((m) => m.type === "lobby" && m.seats[2].kind === "bot");
  host.autoplay({ nextHands: true });
  host.send({ type: "start" });
  const over = await host.waitFor((m) => m.type === "handOver" && m.matchWinner !== null, { ms: 60000 });

  const c = await Client.make(server);
  c.send({ type: "profile", pid: "pid-kit-1" });
  const p = await c.type("profile");
  assert.equal(p.name, "Kit");
  assert.deepEqual([p.rating, p.rank, p.played, p.rated.matches], [null, null, 1, 0]);
  assert.equal(p.won, over.matchWinner === 0 ? 1 : 0);
  assert.deepEqual(p.recent[0].opponents, ["greedy", "random"]);
  assert.equal(p.recent[0].rated, false);
  c.send({ type: "leaderboard", all: true });
  assert.deepEqual((await c.type("leaderboard")).rows, [], "casual matches stay off the leaderboard");
  [host, c].forEach((x) => x.close());
});

// A fake grader for the best-move tracker: rates the first legal action best (or worst), and logs how many
// actions each rank call saw. The person in these tests always plays the first legal action.
function judgeAgent(firstIsBest) {
  const seen = [];
  const judge = {
    name: "judge",
    act: (obs, actions) => actions[0],
    rank(obs, actions) {
      seen.push(actions.length);
      const ranked = actions.map((action, i) => ({ action, value: firstIsBest ? -i : i }));
      return firstIsBest ? ranked : ranked.reverse();
    },
  };
  return { seen, options: { agents: { ...AGENTS, judge }, models: [{ agent: "judge", label: "judge", numPlayers: [3], model: "x" }] } };
}
async function profileOf(server, pid) {
  const c = await Client.make(server);
  c.send({ type: "profile", pid });
  const p = await c.type("profile");
  c.close();
  return p;
}

// catches: the tracker counting forced moves, missing scored ones, grading the wrong way round, or losing its
// counts on a restart.
test("profile: best-move tracker scores each of a person's own choices against the grader's top move", async () => {
  const dir = mkdtempSync(path.join(tmpdir(), "picks-"));
  for (const firstIsBest of [true, false]) {
    const { seen, options } = judgeAgent(firstIsBest);
    const resultsFile = path.join(dir, `results-${firstIsBest}.jsonl`);
    const server = await boot({ ...options, resultsFile });
    const pid = `pid-judge-${firstIsBest}`;
    await pick(server, pid, `Jo${firstIsBest}`);
    const host = await Client.make(server);
    host.send({ type: "create", name: `Jo${firstIsBest}`, pid, numPlayers: 3, target: 2 });
    await host.type("joined");
    host.send({ type: "setSeat", seat: 1, agent: "greedy" });
    host.send({ type: "setSeat", seat: 2, agent: "greedy" });
    await host.waitFor((m) => m.type === "lobby" && m.seats[2].kind === "bot");
    host.autoplay({ nextHands: true });
    host.send({ type: "start" });
    await host.waitFor((m) => m.type === "handOver" && m.matchWinner !== null, { ms: 60000 });
    const { picks, value } = await profileOf(server, pid);
    // EV lost per choice: 0 when the top move was played; else the judge's top value (n-1) minus the played one (0).
    const lost = firstIsBest ? 0 : seen.reduce((s, n) => s + n - 1, 0) / seen.length;
    assert.equal(value.moves, seen.length);
    assert.equal(value.lost, Math.round(lost * 1000) / 1000);
    assert.ok(seen.length > 0, "some of the person's moves were real choices");
    assert.ok(seen.every((n) => n >= 2), "forced moves are never sent to the grader");
    assert.deepEqual(picks, { moves: seen.length, best: firstIsBest ? seen.length : 0 });
    host.close();
    const again = await boot({ ...options, resultsFile }); // a restart replays the counts from the file
    assert.deepEqual((await profileOf(again, pid)).picks, picks);
  }
});

// catches: practice positions ("Play from here") feeding the tracker; one could replay an easy spot to pad the rate.
test("profile: best-move tracker skips practice positions", async () => {
  const { seen, options } = judgeAgent(true);
  const server = await boot(options);
  await pick(server, "pid-pip-0001", "Pip");
  const host = await Client.make(server);
  host.send({ type: "create", name: "Pip", pid: "pid-pip-0001", target: 6, scenario: scenario3() });
  await host.type("joined");
  for (const seat of [1, 2]) host.send({ type: "setSeat", seat, agent: "greedy" });
  await host.waitFor((m) => m.type === "lobby" && m.seats[2].kind === "bot");
  host.autoplay();
  host.send({ type: "start" });
  await host.type("handOver", { ms: 60000 });
  assert.equal(seen.length, 0, "the grader is never asked");
  assert.deepEqual((await profileOf(server, "pid-pip-0001")).picks, { moves: 0, best: 0 });
  host.close();
});

// catches: offensive names getting through (including spaced-out and leetspeak ones), and ordinary names
// that happen to contain a bad word across a word gap being refused.
test("names: offensive names are refused at create and join; ordinary names pass", async () => {
  for (const bad of ["sh1t", "f u c k", "F_U_C_K", "fuuuuck", "s.h.i.t"]) assert.ok(unsafeName(bad), `refuses a masked ${bad.length}-char name`);
  for (const ok of ["Goon", "cj", "Anna Lee", "Pen Island", "Scunthorpe", "classic", "J R R"]) assert.ok(!unsafeName(ok), ok);
  const server = await boot();
  const c = await Client.make(server);
  c.send({ type: "create", name: "s h i t", pid: "pid-rude-0001", numPlayers: 3 });
  assert.equal((await c.type("error")).message, "that name isn't allowed");
  c.send({ type: "join", name: "sh1t", code: "ABCD" });
  assert.equal((await c.waitFor((m) => m.type === "error" && m !== c.msgs.find((x) => x.type === "error"))).message, "that name isn't allowed");
  c.close();
});

// catches: a deleted account still showing on the leaderboard, or its removal shifting other players' ratings.
test("leaderboard: a deleted: id keeps the others' ratings but gets no row", () => {
  const match = (id) => ({ rated: true, numPlayers: 3, target: 6, players: [{ id: "a", name: "A", bot: false }, { id, name: "X", bot: false }, { id: "c", name: "C", bot: false }], scores: [6, 3, 1] });
  const kept = openLeaderboard(null);
  kept.record(match("b"));
  const gone = openLeaderboard(null);
  gone.record(match("deleted:1"));
  assert.deepEqual(gone.top().map((r) => r.name), ["A", "C"]);
  const ratings = (b) => Object.fromEntries(b.top().map((r) => [r.name, r.rating]));
  assert.deepEqual(ratings(gone), { A: ratings(kept).A, C: ratings(kept).C });
});

// catches: a bot's several seats in one match counting as one match, or the chance baseline ignoring table size.
test("profile: a bot's stats count per seat, its matches once, with the even-player win rate", () => {
  const board = openLeaderboard(null);
  const bot = { id: "bot:x", name: "Bot", bot: true };
  const ana = { id: "ana", name: "Ana", bot: false };
  // 4 seats, the bot in 3; then 3 seats, the bot in 1.
  board.record({ rated: true, numPlayers: 4, target: 6, players: [ana, bot, bot, bot], scores: [2, 6, 1, 0] });
  board.record({ rated: true, numPlayers: 3, target: 6, players: [ana, bot, { id: "cy", name: "Cy", bot: false }], scores: [6, 3, 1] });
  const p = board.profile("bot:x");
  assert.deepEqual([p.played, p.won, p.matches], [4, 1, 2]);
  // three seats at 1/4 and one at 1/3, averaged over four seats
  assert.ok(Math.abs(p.chance - (3 / 4 + 1 / 3) / 4) < 1e-9);
  const a = board.profile("ana");
  assert.deepEqual([a.played, a.won, a.matches], [2, 1, 2]);
});

// catches: clicking a leaderboard name leaking that player's id (their login), showing a bot's empty page, or
// unknown names erroring instead of saying so.
test("player: a leaderboard name opens that person's (or bot's) stats, never their id", async () => {
  const file = path.join(mkdtempSync(path.join(tmpdir(), "pl-")), "results.jsonl");
  // This season's line first, so the match below is on this season's board.
  writeFileSync(file, JSON.stringify({ type: "season", n: 2, t: Date.now() }) + "\n" + JSON.stringify({ type: "match", t: 1, rated: true, numPlayers: 4, target: 6, scores: [6, 2, 1, 0],
    players: [{ id: "pid-secret-aaaa", name: "Ana", bot: false }, { id: "bot:x", name: "stackerbot v0.1", bot: true }, { id: "bot:x", name: "stackerbot v0.1", bot: true }, { id: "pid-secret-cccc", name: "Cy", bot: false }] }) + "\n");
  const server = await boot({ resultsFile: file });
  const c = await Client.make(server);
  const ask = async (name) => { c.send({ type: "player", name }); return c.waitFor((m) => m.type === "player" && m.ask === name); };
  const ana = await ask("Ana");
  assert.equal(ana.name, "Ana");
  assert.equal(ana.played, 1);
  assert.equal(ana.rank, 1);
  assert.ok(!JSON.stringify(c.msgs).includes("pid-secret"));
  // A bot in two seats: both seats count (like its leaderboard row), but the match is listed once, at its best seat.
  const bot = await ask("stackerbot v0.1");
  assert.equal(bot.bot, true);
  assert.equal(bot.played, 2);
  assert.deepEqual(bot.recent.map((r) => r.place), [2]);
  assert.equal((await ask("nobody")).missing, true);
  c.close();
});

// ---- net bot wrapper (stage plan `dashboard`, piece 5), on a fake sidecar ----
const FAKE_SIDECAR = path.join(path.dirname(new URL(import.meta.url).pathname), "..", "fixtures", "fake_sidecar.js");
// A fake that dies is started again at once, so restarts happen within one test hand.
const NO_RESTART_WAIT = 0;
// Dies after this many replies: early enough that the hand is still going.
const DIE_AFTER_REPLIES = 5;

// A net agent on the fake sidecar, wrapped to record what came back: every answer it gave (with the
// legal actions it chose among) and how many requests were rejected (each one a server fallback).
function recordedNetBot(fakeArgs, restartDelayMs = NO_RESTART_WAIT) {
  const net = startNetBot({ name: "net", command: process.execPath, args: [FAKE_SIDECAR, ...fakeArgs], restartDelayMs });
  const record = { answers: [], rejected: 0 };
  const agent = {
    name: "net",
    async act(observation, actions) {
      try {
        const answer = await net.act(observation, actions);
        record.answers.push({ answer, actions });
        return answer;
      } catch (error) {
        record.rejected += 1;
        throw error;
      }
    },
  };
  after(() => net.close());
  return { agent, record };
}

// Plays one 4-player hand: the host (seat 0) plays its first legal action, seats 1-3 are the net.
async function playNetHand(agent) {
  const server = await boot({ agents: { ...AGENTS, net: agent } });
  const { host } = await makeLobby(server, { numPlayers: 4, target: 1, seats: ["net", "net", "net"] });
  host.autoplay();
  host.send({ type: "start" });
  await host.type("handOver", { ms: 20000 });
  host.close();
}

test("net bot: three net seats play a full hand on the sidecar's own picks", async () => {
  // catches: replies matched to the wrong request, the index mapped to the wrong action, moves
  // silently falling back.
  const { agent, record } = recordedNetBot([]);
  await playNetHand(agent);

  assert.equal(record.rejected, 0);
  assert.ok(record.answers.length > 0);
  for (const { answer, actions } of record.answers) {
    if (actions.length > 1) {
      assert.equal(answer, actions[actions.length - 1]);
    }
  }
});

test("net bot: a sidecar that dies mid-hand is restarted and the hand finishes", async () => {
  // catches: no restart, requests left waiting when the sidecar dies (each would hold the table for
  // the 60 s agent timeout, past this test's 20 s wait), an EPIPE crashing the server.
  const { agent, record } = recordedNetBot(["--die-after", String(DIE_AFTER_REPLIES)]);
  await playNetHand(agent);

  // Some moves fell back when it died; more than one sidecar's worth of moves were real replies.
  assert.ok(record.rejected > 0);
  let sidecarAnswers = 0;
  for (const { actions } of record.answers) {
    if (actions.length > 1) {
      sidecarAnswers += 1;
    }
  }
  assert.ok(sidecarAnswers > DIE_AFTER_REPLIES);
});

test("net bot: an error reply rejects the move at once", async () => {
  // catches: an error reply treated as no reply (the move would wait out the 60 s timeout).
  const net = startNetBot({ name: "net", command: process.execPath, args: [FAKE_SIDECAR, "--error-on", "0"] });
  after(() => net.close());

  // An opening position with a real choice: a leader whose only play is the lone 3♣ is forced, and a
  // forced move never reaches the sidecar.
  let state = newHand(4);
  while (legalActions(state).length < 2) state = newHand(4);
  await assert.rejects(net.act(observe(state, []), legalActions(state)), /planted error/);
});

test("net bot: rank returns every legal action with its Q, best first", async () => {
  // catches: the net agent without rank (the site's "Ask the bot" said no bot was loaded).
  const net = startNetBot({ name: "net", command: process.execPath, args: [FAKE_SIDECAR] });
  after(() => net.close());
  const state = newHand(4);
  const actions = legalActions(state);
  const ranked = await net.rank(observe(state, []), actions);
  assert.equal(ranked.length, actions.length);
  assert.deepEqual(ranked[0], { action: actions.at(-1), value: actions.length - 1 });
  assert.ok(ranked.every((r, i) => i === 0 || ranked[i - 1].value >= r.value));
});

// ---- served nets: web/models.json (stage plan `dashboard`, piece 6) ----
// A manifest entry like the live one, for a 4-player-only bot.
const NET_ONLY_AT = 4;
const NET_MODEL = { agent: "specialist-v0.1", label: "Specialist v0.1 · test", numPlayers: [NET_ONLY_AT], model: "runs/web/net.onnx" };

// catches: the server's table-size check missing or inverted (the lobby filter alone can be bypassed).
test("served nets: the server seats a manifest bot only at the table sizes it lists", async () => {
  const server = await boot({ agents: { [NET_MODEL.agent]: greedyAgent }, models: [NET_MODEL] });

  const four = await makeLobby(server, { numPlayers: NET_ONLY_AT, seats: [NET_MODEL.agent] });
  assert.equal((await four.host.waitFor((m) => m.type === "lobby" && m.seats[1].kind === "bot")).seats[1].kind, "bot");

  const three = await makeLobby(server, { numPlayers: 3, seats: [NET_MODEL.agent] });
  assert.match((await three.host.type("error")).message, /only at 4-player/);
  // ...and scores only positions of those sizes (its Q on a 3-player deal would mean nothing).
  const rankingNet = { ...greedyAgent, rank: async (_obs, actions) => actions.map((action) => ({ action, value: 0 })) };
  const ranker = await boot({ agents: { [NET_MODEL.agent]: rankingNet }, models: [NET_MODEL] }).then((s) => Client.make(s));
  ranker.send({ type: "rank", id: "r3", scenario: scenario3(), agent: NET_MODEL.agent });
  assert.equal((await ranker.type("ranked")).moves, null);
  // catches: the size check reading a field the dealt state lacks (state.numPlayers), so even a
  // trained size got null and Ask the bot always said the bot wasn't loaded.
  const scenario4 = { ...scenario3(), numPlayers: 4, hands: [...scenario3().hands, [card(4, 0), card(8, 0)]], passed: [false, false, false, false] };
  ranker.send({ type: "rank", id: "r4", scenario: scenario4, agent: NET_MODEL.agent });
  const r4 = await ranker.waitFor((m) => m.type === "ranked" && m.id === "r4");
  assert.ok(r4.moves?.length > 0);
  four.host.close();
  three.host.close();
  ranker.close();
});

// catches: an entry whose .onnx is missing still becoming an agent (it would fall back on every move).
test("served nets: a manifest entry becomes an agent only when its .onnx and the venv python exist", () => {
  const repoRoot = mkdtempSync(path.join(tmpdir(), "repo-"));
  for (const file of ["web/net/.venv/bin/python", NET_MODEL.model]) {
    mkdirSync(path.dirname(path.join(repoRoot, file)), { recursive: true });
    writeFileSync(path.join(repoRoot, file), "");
  }
  const missing = { ...NET_MODEL, agent: "missing-net", model: "runs/web/absent.onnx" };

  const agents = netAgentsFromManifest([NET_MODEL, missing], repoRoot);

  assert.deepEqual(Object.keys(agents), [NET_MODEL.agent]);
  agents[NET_MODEL.agent].close();
});

// catches: past games not kept, lost on restart, or leaking browser ids.
test("past games: finished hands are kept per match, found by your history or the table code, and replay", async () => {
  const file = path.join(mkdtempSync(path.join(tmpdir(), "pg-")), "games.jsonl");
  const server = await boot({ gamesFile: file });
  await pick(server, "pid-pam-1", "Pam");
  const host = await Client.make(server);
  host.send({ type: "create", name: "Pam", pid: "pid-pam-1", numPlayers: 3, target: 2 });
  const { code } = await host.type("joined");
  host.send({ type: "setSeat", seat: 1, agent: "greedy" });
  host.send({ type: "setSeat", seat: 2, agent: "greedy" });
  await host.waitFor((m) => m.type === "lobby" && m.seats[2].kind === "bot");
  host.autoplay({ nextHands: true });
  host.send({ type: "start" });
  const over = await host.waitFor((m) => m.type === "handOver" && m.matchWinner !== null, { ms: 60000 });

  const other = await Client.make(server);
  other.send({ type: "games", pid: "pid-pam-1" });
  const list = (await other.type("games")).list;
  assert.equal(list.length, 1);
  assert.deepEqual([list[0].code, list[0].me, list[0].scores], [code, 0, over.scores]);
  assert.ok(!JSON.stringify(list).includes("pid-"), "browser ids stay on the server");
  other.send({ type: "game", code: code.toLowerCase() });
  const byCode = (await other.type("game")).match;
  assert.equal(byCode.hands.length, list[0].hands);
  assert.deepEqual(byCode.hands.at(-1).record, over.record);
  assert.equal(byCode.me, -1, "no pid, no seat");
  other.send({ type: "game", code: "ZZZZ" });
  assert.equal((await other.waitFor((m) => m.type === "game" && m.code === "ZZZZ")).match, null);

  const again = await boot({ gamesFile: file });
  const c = await Client.make(again);
  c.send({ type: "game", id: list[0].id, pid: "pid-pam-1" });
  const replayed = (await c.type("game")).match;
  assert.deepEqual([replayed.me, replayed.hands.length], [0, list[0].hands]);
  [host, other, c].forEach((x) => x.close());
});

test("move clock: a person who runs out of time passes or leads their lowest; ranked tables always get 30s", async () => {
  const server = await boot({ clockMs: 10, rankedBots: { greedy: "stackerbot v0.1" } }); // a clock second is 10ms here
  const bad = await Client.make(server);
  bad.send({ type: "create", name: "x", numPlayers: 3, moveSecs: 25 });
  assert.match((await bad.type("error")).message, /moveSecs/);
  bad.close();

  // Casual (target 1, scenario): the chosen 10s applies; the host sits idle and the clock moves for them.
  const host = await Client.make(server);
  host.send({ type: "create", name: "idle", numPlayers: 3, target: 1, moveSecs: 10, scenario: scenario3() });
  await host.type("joined");
  host.send({ type: "setSeat", seat: 1, agent: "greedy" });
  host.send({ type: "setSeat", seat: 2, agent: "greedy" });
  assert.equal((await host.waitFor((m) => m.type === "lobby" && m.seats[2].kind === "bot")).moveSecs, 10);
  host.send({ type: "start" });
  const st = await host.waitFor((m) => m.type === "state" && m.turn === 0);
  assert.ok(st.clockMs > 0 && st.clockMs <= 120, `clockMs ${st.clockMs}`); // 10 + 2 for the deal, in 10ms seconds
  const over = await host.type("handOver");
  assert.deepEqual(over.record.history.find((e) => e.seat === 0).action, [card(1, 0)], "timed out on the lead: lowest card");
  host.close();

  // Ranked is exactly 4 players, first to 6, 30s: the same table at 60s is casual.
  await pick(server, "pid-clock-1", "Ranked");
  const r = await Client.make(server);
  for (const [moveSecs, rated] of [[60, false], [30, true]]) {
    r.send({ type: "create", name: "Ranked", pid: "pid-clock-1", numPlayers: 4, target: 6, moveSecs });
    await r.type("joined");
    for (const seat of [1, 2, 3]) r.send({ type: "setSeat", seat, agent: "greedy" });
    const l = await r.waitFor((m) => m.type === "lobby" && m.seats[3].kind === "bot");
    assert.deepEqual([l.moveSecs, l.rated], [moveSecs, rated]);
    r.send({ type: "leave" });
    r.msgs.length = 0;
  }
  r.send({ type: "forfeit" });
  r.close();
});

// catches: a host getting a fresh random code each time, a custom code not used, two players sharing a code,
// the season name not reaching the profile or changed a second time, or either lost when the file replays.
test("profile: personal table codes are stable, customizable and unique; the season name sticks; both replay", async () => {
  const file = path.join(mkdtempSync(path.join(tmpdir(), "lb-")), "results.jsonl");
  const server = await boot({ resultsFile: file });
  await pick(server, "pid-ana-code", "Ana B");
  const ana = await Client.make(server);
  ana.send({ type: "create", name: "Ana", pid: "pid-ana-code", numPlayers: 4, target: 6 });
  const first = (await ana.type("joined")).code;
  ana.send({ type: "leave" });
  await new Promise((r) => setTimeout(r, 50));
  ana.ws.close();
  const again = await Client.make(server);
  again.send({ type: "create", name: "Ana", pid: "pid-ana-code", numPlayers: 4, target: 6 });
  assert.equal((await again.type("joined")).code, first, "same host, same code");
  again.send({ type: "leave" });
  await new Promise((r) => setTimeout(r, 50));

  const c = await Client.make(server);
  c.send({ type: "setCode", pid: "pid-ana-code", code: "patio7" });
  assert.equal((await c.type("profile")).code, "PATIO7", "uppercased and saved");
  c.send({ type: "setCode", pid: "pid-bo-code", code: "PATIO7" });
  assert.equal((await c.type("error")).message, "that table code is taken");
  c.send({ type: "setCode", pid: "pid-bo-code", code: "a!" });
  assert.equal((await c.waitFor((m) => m.type === "error", { from: c.msgs.length })).message, "table code must be 3 to 8 letters or digits");
  c.send({ type: "profile", pid: "pid-ana-code" });
  assert.equal((await c.waitFor((m) => m.type === "profile" && m.name === "Ana B")).code, "PATIO7");
  c.send({ type: "rename", pid: "pid-ana-code", name: "Ana C" });
  assert.equal((await c.waitFor((m) => m.type === "error", { from: c.msgs.length })).message, "your name is locked until next season");
  c.send({ type: "rename", pid: "pid-bo-code", name: "ana b" });
  assert.equal((await c.waitFor((m) => m.type === "error", { from: c.msgs.length })).message, "that name is taken");
  c.ws.close();

  const fresh = await Client.make(server);
  fresh.send({ type: "create", name: "Ana B", pid: "pid-ana-code", numPlayers: 4, target: 6 });
  assert.equal((await fresh.type("joined")).code, "PATIO7", "a custom code is where the next table opens");

  const replayed = openLeaderboard(file);
  assert.equal(replayed.profile("pid-ana-code").name, "Ana B");
  assert.equal(replayed.codeOf("pid-ana-code"), "PATIO7");
  assert.equal(replayed.setCode("pid-bo-code", "PATIO7"), false, "still unique after replay");
});

test("personal code: a new table closes your own stale one at that code, never one where someone else is connected", async () => {
  const server = await boot();
  const hostAt = async (pid, name) => {
    await pick(server, pid, name);
    const c = await Client.make(server);
    c.send({ type: "create", name, pid, numPlayers: 4, target: 6 });
    return { c, code: (await c.type("joined")).code };
  };
  // Left mid-match vs bots: the table lingers, but the next create takes its code back.
  const a = await hostAt("pid-reclaim-a", "Ana");
  ["greedy", "greedy", "greedy"].forEach((agent, i) => a.c.send({ type: "setSeat", seat: i + 1, agent }));
  a.c.send({ type: "start" });
  await a.c.type("state");
  a.c.send({ type: "leave" });
  await new Promise((r) => setTimeout(r, 50));
  const a2 = await hostAt("pid-reclaim-a", "Ana");
  assert.equal(a2.code, a.code, "left mid-match: same code again");

  // Still seated in another tab: that tab is sent home, the new table gets the code.
  const a3 = await hostAt("pid-reclaim-a", "Ana");
  assert.equal(a3.code, a.code, "own other tab: same code again");
  assert.equal((await a2.c.type("replaced")).code, a.code);

  // Someone else is still connected at your old table: it stays, you get a random code.
  const b = await hostAt("pid-reclaim-b", "Bea");
  await pick(server, "pid-reclaim-g", "Gus");
  const guest = await Client.make(server);
  guest.send({ type: "join", code: b.code, name: "Gus", pid: "pid-reclaim-g" });
  await guest.type("joined");
  b.c.send({ type: "leave" });
  await new Promise((r) => setTimeout(r, 50));
  const b2 = await hostAt("pid-reclaim-b", "Bea");
  assert.notEqual(b2.code, b.code, "guest still there: random code");
  const peek = await Client.make(server);
  peek.send({ type: "peek", code: b.code });
  assert.ok((await peek.type("peek")).lobby, "the guest's table is still open");
  [a.c, a2.c, a3.c, b.c, b2.c, guest, peek].forEach((c) => c.close());
});

test("bot thinking time: defaults to 1s, is picked per table, and unknown values are refused", async () => {
  const server = await boot();
  const c = await Client.make(server);
  c.send({ type: "create", name: "x", numPlayers: 3, botWait: "2-9" });
  assert.match((await c.type("error")).message, /botWait/);
  c.send({ type: "create", name: "x", numPlayers: 3 });
  assert.equal((await c.type("lobby")).botWait, "1");
  const d = await Client.make(server);
  d.send({ type: "create", name: "y", numPlayers: 3, botWait: "6-8" });
  assert.equal((await d.type("lobby")).botWait, "6-8");
  [c, d].forEach((x) => x.close());
});

test("table name and leaderboard name are independent: Play sets the table name, Profile the leaderboard name", async () => {
  const server = await boot({ rankedBots: { greedy: "stackerbot v0.1" } });
  const c = await Client.make(server);
  c.send({ type: "rename", pid: "pid-indep-1", name: "Board Name" });
  assert.equal((await c.type("profile")).name, "Board Name");
  c.send({ type: "create", name: "Table Name", pid: "pid-indep-1", numPlayers: 4, target: 1 });
  const joined = await c.type("joined");
  assert.ok(joined, "created");
  const lobby = await c.waitFor((m) => m.type === "lobby");
  assert.equal(lobby.seats[0].name, "Table Name", "the table shows the Play name");
  c.send({ type: "profile", pid: "pid-indep-1" });
  assert.equal((await c.waitFor((m) => m.type === "profile", { from: c.msgs.length })).name, "Board Name", "joining a table leaves the leaderboard name alone");
  // A second player can't claim the first one's leaderboard name as their own...
  const d = await Client.make(server);
  d.send({ type: "rename", pid: "pid-indep-2", name: "Board Name" });
  assert.equal((await d.waitFor((m) => m.type === "error")).message, "that name is taken");
  d.send({ type: "rename", pid: "pid-indep-2", name: "Second" });
  assert.equal((await d.type("profile")).name, "Second");
  // ...but may use it at a table.
  d.send({ type: "create", name: "board name", pid: "pid-indep-2", numPlayers: 4 });
  assert.ok(await d.type("joined"));
  [c, d].forEach((x) => x.close());
});

test("2♥ single: everyone else auto-passes after a short hold, and moves are refused during it", async () => {
  const server = await boot({ botDelayMs: 200 });
  const top = card(12, 3);
  const scenario = { ...scenario3(), hands: [[top, card(5, 0)], [card(2, 0), card(6, 0)], [card(3, 0), card(7, 0)]] };
  const { host } = await makeLobby(server, { numPlayers: 3, scenario, seats: ["greedy", "greedy"] });
  host.send({ type: "start" });
  await host.type("state");
  host.send({ type: "move", action: [top] });
  const hold = await host.waitFor((m) => m.type === "state" && m.history.length === 1);
  assert.equal(hold.sweep, true, "state during the hold carries sweep");
  const mark = host.msgs.length;
  host.send({ type: "move", action: [card(5, 0)] });
  const err = await host.waitFor((m) => m.type === "error", { from: mark });
  assert.equal(err.message, "not your turn");
  const after = await host.waitFor((m) => m.type === "state" && !m.sweep && m.history.length >= 3);
  assert.deepEqual(after.history.slice(1, 3).map((h) => h.action), ["pass", "pass"]);
  assert.equal(after.turn, 0, "the 2♥ player leads again");
  assert.equal(after.table, null);
  host.close();
});

test("server: a client older than MIN_CLIENT_VERSION is told it is outdated and gets no hello; current and unversioned clients get hello", async () => {
  const server = await boot();
  const first = (query) =>
    new Promise((resolve, reject) => {
      const ws = new WebSocket(`ws://localhost:${server.port}/ws${query}`);
      ws.once("message", (d) => { resolve(JSON.parse(d)); ws.close(); });
      ws.once("error", reject);
    });
  assert.equal((await first("?v=0")).type, "outdated");
  assert.equal((await first("?v=junk")).type, "outdated");
  assert.equal((await first(`?v=${CLIENT_VERSION}`)).type, "hello");
  assert.equal((await first("")).type, "hello");
});

// catches: setTable taking a guest's change, an out-of-range value, a change on a set-up, tutorial or started table;
// not telling every seat; the deal ignoring the new settings.
test("setTable: host changes play-to, clock, bot wait and decks in the lobby", async () => {
  const errorAfter = (client, msg) => {
    const from = client.msgs.length;
    client.send(msg);
    return client.type("error", { from });
  };
  const server = await boot();
  const host = await Client.make(server);
  host.send({ type: "create", name: "host", numPlayers: 5 });
  const code = (await host.type("joined")).code;
  const guest = await Client.make(server);
  guest.send({ type: "join", name: "guest", code });
  await guest.type("joined");
  assert.match((await errorAfter(guest, { type: "setTable", target: 3 })).message, /host/);

  // Each value is checked the way `create` checks it; a refused message changes nothing.
  assert.match((await errorAfter(host, { type: "setTable", target: 0 })).message, /target/);
  assert.match((await errorAfter(host, { type: "setTable", target: 1001 })).message, /target/);
  assert.match((await errorAfter(host, { type: "setTable", moveSecs: 7 })).message, /moveSecs/);
  assert.match((await errorAfter(host, { type: "setTable", botWait: "9" })).message, /botWait/);
  assert.match((await errorAfter(host, { type: "setTable", numDecks: 3 })).message, /numDecks/);
  assert.match((await errorAfter(host, { type: "setTable", target: 77, moveSecs: 7 })).message, /moveSecs/);
  // Wrong types are refused too, not coerced.
  for (const bad of [{ target: "6" }, { target: 6.5 }, { moveSecs: "30" }, { botWait: "toString" }, { botWait: 1 }, { numDecks: "2" }, { numDecks: [2] }])
    assert.equal((await errorAfter(host, { type: "setTable", ...bad })).type, "error");

  // One field at a time or several: every seat hears the new table, and the fields left out stay.
  let mark = guest.msgs.length;
  // A refused message changes nothing, not even its valid fields: an empty setTable only rebroadcasts the table.
  host.send({ type: "setTable" });
  assert.equal((await guest.waitFor((m) => m.type === "lobby", { from: mark })).target, 6);
  mark = guest.msgs.length;
  host.send({ type: "setTable", target: 9, moveSecs: null });
  let heard = await guest.waitFor((m) => m.type === "lobby", { from: mark });
  assert.deepEqual([heard.target, heard.moveSecs, heard.botWait, heard.numDecks], [9, 0, "1", 1]); // 77 above never landed; null keeps
  mark = guest.msgs.length;
  host.send({ type: "setTable", moveSecs: 10, botWait: "6-8", numDecks: 2 });
  heard = await guest.waitFor((m) => m.type === "lobby" && m.numDecks === 2, { from: mark });
  assert.deepEqual([heard.target, heard.moveSecs, heard.botWait], [9, 10, "6-8"]);

  // A 4-seat table has one deck: setSize still works after setTable and resets the deck count; 2 decks is refused there.
  mark = host.msgs.length;
  host.send({ type: "setSize", numPlayers: 4 });
  const four = await host.waitFor((m) => m.type === "lobby" && m.numPlayers === 4, { from: mark });
  assert.deepEqual([four.numDecks, four.target, four.moveSecs, four.botWait], [1, 9, 10, "6-8"]);
  assert.match((await errorAfter(host, { type: "setTable", numDecks: 2 })).message, /numDecks/);
  host.send({ type: "setSize", numPlayers: 5 });
  host.send({ type: "setTable", numDecks: 2 });
  for (const seat of [2, 3, 4]) host.send({ type: "setSeat", seat, agent: "greedy" });
  await host.waitFor((m) => m.type === "lobby" && m.numDecks === 2 && m.seats.every((s) => s.kind !== "open"));

  // The deal uses them: two decks over 5 seats is 20 cards each (one deck deals 10).
  const TWO_DECK_HAND = 20;
  host.send({ type: "start" });
  const st = await guest.waitFor((m) => m.type === "state");
  assert.equal(st.hand.length, TWO_DECK_HAND);
  const playing = await guest.waitFor((m) => m.type === "lobby" && m.phase !== "lobby");
  assert.deepEqual([playing.target, playing.moveSecs, playing.botWait, playing.numDecks], [9, 10, "6-8", 2]);
  assert.match((await errorAfter(host, { type: "setTable", target: 2 })).message, /lobby/);
  host.close();
  guest.close();

  // A set-up position and the tutorial table keep their settings.
  const { host: setup } = await makeLobby(server, { numPlayers: 3, scenario: scenario3(), seats: [null, "greedy"] });
  assert.match((await errorAfter(setup, { type: "setTable", target: 2 })).message, /set-up/);
  setup.close();
  const tutor = await Client.make(server);
  tutor.send({ type: "create", name: "newbie", tutorial: true });
  await tutor.type("joined");
  assert.match((await errorAfter(tutor, { type: "setTable", target: 2 })).message, /tutorial/);
  tutor.close();
});

// catches: a ranked-setup table changed after the deal (the match would be rated under other rules), or the
// rated flag not following a lobby change.
test("setTable: a ranked table is fixed once dealt; in the lobby the change makes it casual", async () => {
  const server = await boot();
  const pid = "pid-settable-ranked";
  await pick(server, pid, "Ranker");
  const host = await Client.make(server);
  host.send({ type: "create", name: "host", pid, numPlayers: 4, target: 6, moveSecs: 30 });
  await host.type("joined");
  for (const seat of [1, 2, 3]) host.send({ type: "setSeat", seat, agent: "greedy" });
  await host.waitFor((m) => m.type === "lobby" && m.seats.every((s) => s.kind !== "open"));
  let mark = host.msgs.length;
  host.send({ type: "setTable", target: 7 });
  assert.equal((await host.waitFor((m) => m.type === "lobby" && m.target === 7, { from: mark })).rated, false);
  host.send({ type: "setTable", target: 6 });
  host.send({ type: "start" });
  await host.waitFor((m) => m.type === "state");
  mark = host.msgs.length;
  host.send({ type: "setTable", target: 1 });
  assert.match((await host.type("error", { from: mark })).message, /lobby/);
  host.close();
});

// catches: setSize dropping a person, not renumbering a moved seat, leaving stale scores/decks, letting a guest
// or a mid-hand table resize, shrinking below the people seated.
test("setSize: host resizes the lobby; people keep their seats in order", async () => {
  const errorAfter = (client, msg) => {
    const from = client.msgs.length;
    client.send(msg);
    return client.type("error", { from });
  };
  const server = await boot();
  const host = await Client.make(server);
  host.send({ type: "create", name: "host", numPlayers: 6, numDecks: 2 });
  await host.type("joined");
  host.send({ type: "setSeat", seat: 1, agent: "greedy" });
  host.send({ type: "setSeat", seat: 2, agent: "greedy" });
  const guest = await Client.make(server);
  const code = host.msgs.find((m) => m.type === "joined").code;
  guest.send({ type: "join", name: "guest", code });
  assert.equal((await guest.type("joined")).seat, 3);
  // A guest cannot resize while the host is here.
  assert.match((await errorAfter(guest, { type: "setSize", numPlayers: 4 })).message, /host/);

  // Shrink 6 → 3: open and bot seats go from the end (seat 2's bot, not seat 1's); the guest moves from seat 3 to 2.
  let mark = guest.msgs.length;
  host.send({ type: "setSize", numPlayers: 3 });
  assert.equal((await guest.waitFor((m) => m.type === "joined", { from: mark })).seat, 2);
  const small = await host.waitFor((m) => m.type === "lobby" && m.numPlayers === 3);
  assert.deepEqual(small.seats.map((s) => s.kind), ["human", "bot", "human"]);
  assert.equal(small.seats[2].name, "guest");
  assert.equal(small.numDecks, 1);
  assert.deepEqual(small.scores, [0, 0, 0]);
  assert.equal(small.host, 0);
  // Two people seated: a 2-seat table is refused (and below 3 anyway); a bad size too.
  assert.match((await errorAfter(host, { type: "setSize", numPlayers: 2 })).message, /3 to 8/);

  // Grow 3 → 5: new seats are open; the guest's moves still land on its (renumbered) seat.
  mark = host.msgs.length;
  host.send({ type: "setSize", numPlayers: 5 });
  const big = await host.waitFor((m) => m.type === "lobby" && m.numPlayers === 5, { from: mark });
  assert.deepEqual(big.seats.map((s) => s.kind), ["human", "bot", "human", "open", "open"]);
  host.send({ type: "setSeat", seat: 3, agent: "greedy" });
  host.send({ type: "setSeat", seat: 4, agent: "greedy" });
  await host.waitFor((m) => m.type === "lobby" && m.seats.every((s) => s.kind !== "open"));
  host.send({ type: "start" });
  const st = await guest.waitFor((m) => m.type === "state");
  assert.equal(st.seat, 2);
  assert.equal(st.hand.length > 0, true);
  // Mid-hand the size is fixed.
  assert.match((await errorAfter(host, { type: "setSize", numPlayers: 4 })).message, /lobby/);
  host.close();
  guest.close();
});

// catches: a deploy (a new server run) not telling open browser tabs to reload, or every connect looking like a new run.
test("hello carries a build id: the same within one server run, new after a restart", async () => {
  const a = await boot(), b = await boot();
  const build = async (server) => { const c = new Client(server); const m = await c.type("hello"); c.ws.close(); return m.build; };
  const first = await build(a);
  assert.equal(typeof first, "string");
  assert.equal(await build(a), first);
  assert.notEqual(await build(b), first);
});

// catches: "Keep it calm" not counted, the low move not taken once the chance hits, the agent still asked, or the
// lowest move picked wrong (a bomb over a plain play, a pass while a play is legal, a higher top card).
test("keep it calm: a calm table makes a bot play its lowest move instead of asking its agent", async () => {
  const { lowestAction } = await import("../server/index.js");
  const { classify } = await import("../engine/patterns.js");
  const play = (...cards) => ({ cards, pattern: classify(cards, 1, false) });
  const quad = play(card(1, 0), card(1, 1), card(1, 2), card(1, 3));
  assert.deepEqual(lowestAction([play(card(9, 0)), quad, play(card(4, 0)), PASS]).cards, [card(4, 0)]);
  assert.equal(lowestAction([quad, PASS]), quad, "a bomb when it is the only play");
  assert.equal(lowestAction([PASS]), PASS);

  const run = async (calm) => {
    let calls = 0;
    const top = { act: (obs, actions) => (calls++, actions.filter((a) => a !== PASS).sort((a, b) => b.pattern.topCard - a.pattern.topCard)[0] ?? PASS) };
    const server = await boot({ agents: { top }, calmRandom: () => 0.00015 });
    const scenario = { ...scenario3(), hands: [[card(0, 0), card(12, 3)], [card(3, 0), card(9, 0), card(10, 0)], [card(4, 0), card(5, 0)]] };
    const { host } = await makeLobby(server, { numPlayers: 3, scenario, seats: ["top", "top"] });
    for (let i = 0; i < calm; i++) {
      if (i) await new Promise((r) => setTimeout(r, 1050)); // one emote a second per seat
      host.send({ type: "emote", emoji: "Keep it calm" });
      await host.waitFor((m) => m.type === "emote" && host.msgs.filter((x) => x.type === "emote").length === i + 1);
    }
    host.send({ type: "start" });
    await host.waitFor((m) => m.type === "state" && m.turn === 0);
    host.send({ type: "move", action: [card(0, 0)] });
    const st = await host.waitFor((m) => m.type === "state" && m.history.length >= 2);
    return { reply: st.history[1].action, calls };
  };
  const none = await run(0), one = await run(1), two = await run(2);
  assert.deepEqual(none.reply, [card(10, 0)], "no calm: the agent's pick");
  assert.deepEqual(one.reply, [card(10, 0)], "one calm (0.01%) is under the 0.015% draw");
  assert.deepEqual(two.reply, [card(3, 0)], "two calms (0.02%): the lowest single");
  assert.equal(two.calls, 0, "the agent is not asked");
});

// catches: a dropped connection auto-passed at once (no grace), or a deliberate Leave made to wait for the grace.
test("away: a dropped player's turn waits 10 beats before it auto-passes; a Leave passes after one beat", async () => {
  const timeToPass = async (how) => {
    const server = await boot({ botDelayMs: 60 }); // grace = 600 ms
    const { host, code } = await makeLobby(server, { numPlayers: 3, scenario: scenario3(), seats: [] });
    const guest = await Client.make(server);
    guest.send({ type: "join", code, name: "guest" });
    await guest.type("joined");
    host.send({ type: "setSeat", seat: 2, agent: "greedy" });
    await host.waitFor((m) => m.type === "lobby" && m.seats[2].kind === "bot");
    host.send({ type: "start" });
    await host.waitFor((m) => m.type === "state" && m.turn === 0);
    if (how === "drop") guest.close(); else guest.send({ type: "leave" });
    await host.waitFor((m) => m.type === "lobby" && m.seats[1].connected === false);
    const t0 = Date.now();
    host.send({ type: "move", action: [card(1, 0)] });
    await host.waitFor((m) => m.type === "state" && m.history[1]?.action === "pass");
    return Date.now() - t0;
  };
  const dropped = await timeToPass("drop"), left = await timeToPass("leave");
  assert.ok(dropped >= 500, `dropped passed after ${dropped} ms`);
  assert.ok(left < 400, `left passed after ${left} ms`);
});
