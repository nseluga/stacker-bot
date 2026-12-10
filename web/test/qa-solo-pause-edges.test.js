// QA edge cases for the solo-table pause: Leave vs dropped socket, a table that is solo because the other person
// left the lobby, a forfeit at solo and at a two-person table, rejoin just before the solo close, repeated absences.
import assert from "node:assert/strict";
import { after, test } from "node:test";
import WebSocket from "ws";

import { AGENTS } from "../engine/agents.js";
import { PASS, legalActions } from "../engine/game.js";
import { startServer } from "../server/index.js";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
function client(port) {
  const ws = new WebSocket(`ws://localhost:${port}/ws`), msgs = [];
  ws.on("message", (d) => msgs.push(JSON.parse(d)));
  const until = (pred, ms = 20000) => new Promise((res, rej) => {
    const t0 = Date.now(), tick = () => { const m = msgs.find(pred); if (m) return res(m); if (Date.now() - t0 > ms) return rej(new Error(`timeout; got ${JSON.stringify(msgs.slice(-2))}`)); setTimeout(tick, 5); };
    tick();
  });
  return { ws, msgs, until, send: (m) => ws.send(JSON.stringify(m)), open: new Promise((r) => ws.once("open", r)) };
}
const lowest = (m) => {
  const hands = m.cardsLeft.map(() => []); hands[m.seat] = m.hand;
  const [first] = legalActions({ hands, numDecks: m.numDecks, table: m.table, turn: m.turn, openingCard: m.openingCard });
  return first === PASS ? PASS : first.cards;
};
const autoplay = (c) => c.ws.on("message", (d) => {
  const m = JSON.parse(d);
  if (m.type === "state" && m.turn === m.seat && !m.sweep) c.send({ type: "move", action: lowest(m) });
  else if (m.type === "handOver" && m.matchWinner === null) c.send({ type: "nextHand" });
});
const peek = async (port, code) => {
  const c = client(port); await c.open;
  c.send({ type: "peek", code });
  const m = await c.until((x) => x.type === "peek");
  c.ws.close();
  return m.lobby;
};
const boot = async (opts) => {
  const server = await startServer({ botDelayMs: 0, agents: { greedy: AGENTS.greedy }, models: [], awayLossMs: 50, abandonMs: 100, soloAbandonMs: 800, ...opts });
  servers.push(server);
  return server;
};
const spectate = async (server, code) => {
  const w = client(server.port); await w.open;
  w.send({ type: "spectate", code });
  await w.until((m) => m.type === "lobby");
  return w;
};
// Host (+ optional human guest at seat 2), greedy bots elsewhere; `lobbyOnly` stops before start.
async function table(server, { guest = false, lobbyOnly = false, target = 2 } = {}) {
  const host = client(server.port); await host.open;
  host.send({ type: "create", name: "host", numPlayers: 3, target });
  const { code, token } = await host.until((m) => m.type === "joined");
  host.send({ type: "setSeat", seat: 1, agent: "greedy" });
  let other = null, otherToken = null;
  if (guest) {
    other = client(server.port); await other.open;
    other.send({ type: "join", code, name: "guest" });
    otherToken = (await other.until((m) => m.type === "joined")).token;
  } else host.send({ type: "setSeat", seat: 2, agent: "greedy" });
  await host.until((m) => m.type === "lobby" && m.seats.every((s) => s.kind !== "open"));
  if (!lobbyOnly) { host.send({ type: "start" }); await host.until((m) => m.type === "state"); }
  return { server, host, code, token, other, otherToken };
}
const rejoin = async (t, token = t.token) => {
  const c = client(t.server.port); await c.open;
  autoplay(c);
  c.send({ type: "rejoin", code: t.code, token });
  await c.until((m) => m.type === "joined");
  return c;
};

test("solo, explicit Leave: frozen, not disqualified, resumes on rejoin", async () => {
  const server = await boot({});
  const t = await table(server);
  const w = await spectate(server, t.code);
  t.host.send({ type: "leave" });
  await sleep(100);
  const n = w.msgs.length;
  await sleep(400); // 8x the away limit, 4x the two-person abandon limit
  assert.equal(w.msgs.length - n, 0, "no message of any kind reached the watcher while gone");
  const back = await rejoin(t);
  const over = await back.until((m) => m.type === "handOver" && m.matchWinner !== null, 60000);
  assert.equal(over.lost, undefined);
});

test("solo, rejoin just before the solo close: the timer is cancelled, play resumes, the table stays open past the old deadline", async () => {
  const server = await boot({ soloAbandonMs: 700 });
  const t = await table(server);
  t.host.ws.close();
  await sleep(600); // inside soloAbandonMs, well past abandonMs
  assert.ok(await peek(server.port, t.code));
  const back = await rejoin(t);
  const over = await back.until((m) => m.type === "handOver" && m.matchWinner !== null, 60000);
  assert.equal(over.lost, undefined);
});

test("solo, rejoin near the close then leave again: the wait restarts in full and nothing is disqualified", async () => {
  const server = await boot({ soloAbandonMs: 600, awayLossMs: 30 });
  const t = await table(server, { target: 50 }); // long match so it can't end during the test
  t.host.ws.close();
  await sleep(450);
  const back = await rejoin(t);
  back.ws.removeAllListeners("message");
  back.ws.close();
  await sleep(450); // 900 ms since the first drop, 450 since the second: must still be open
  assert.ok(await peek(server.port, t.code), "second absence does not inherit the first one's clock");
  await sleep(400);
  assert.equal(await peek(server.port, t.code), null, "closes soloAbandonMs after the second absence");
});

test("table that is solo because the guest left the lobby: bots only after the walk-away, so the solo rule applies", async () => {
  const server = await boot({});
  const t = await table(server, { guest: true, lobbyOnly: true });
  t.other.send({ type: "leave" }); // before the deal: seat opens
  await t.host.until((m) => m.type === "lobby" && m.seats[2].kind === "open");
  t.host.send({ type: "setSeat", seat: 2, agent: "greedy" });
  await t.host.until((m) => m.type === "lobby" && m.seats.every((s) => s.kind !== "open"));
  t.host.send({ type: "start" });
  await t.host.until((m) => m.type === "state");
  t.host.ws.close();
  await sleep(300); // past away limit and abandonMs
  assert.ok(await peek(server.port, t.code), "open: solo wait, not the 2-person one");
  const back = await rejoin(t);
  const over = await back.until((m) => m.type === "handOver" && m.matchWinner !== null, 60000);
  assert.equal(over.lost, undefined);
});

test("lobby (before the deal) is unaffected: host dropping from a bots-only lobby keeps the 30-minute lobby timer", async () => {
  const server = await boot({});
  const t = await table(server, { lobbyOnly: true });
  t.host.ws.close();
  await sleep(1000); // past soloAbandonMs and abandonMs
  assert.ok(await peek(server.port, t.code), "a lobby is not a match: neither match timer applies");
});

test("two people, one forfeits mid-match: the other plays on, the forfeiter is lost, the pause rule does not apply to them", async () => {
  const server = await boot({});
  const t = await table(server, { guest: true, target: 3 });
  autoplay(t.host);
  const last = t.host.msgs.filter((m) => m.type === "state").at(-1); // autoplay missed a state that already arrived
  if (last && last.turn === last.seat && !last.sweep) t.host.send({ type: "move", action: lowest(last) });
  t.other.send({ type: "forfeit", code: t.code, token: t.otherToken });
  await t.other.until((m) => m.type === "forfeited");
  const over = await t.host.until((m) => m.type === "handOver" && m.matchWinner !== null, 60000);
  assert.deepEqual(over.lost, [2]);
});

test("two people, one forfeited, the other leaves: not solo (two human seats), so it closes on abandonMs", async () => {
  const server = await boot({ soloAbandonMs: 2000 });
  const t = await table(server, { guest: true, target: 50 });
  t.other.send({ type: "forfeit", code: t.code, token: t.otherToken });
  await t.other.until((m) => m.type === "forfeited");
  t.host.ws.close();
  await sleep(500);
  assert.equal(await peek(server.port, t.code), null, "closed at abandonMs (100), not soloAbandonMs (2000)");
});

test("solo forfeit: nothing moves afterwards, the token is dead, and the table closes on the solo wait", async () => {
  const server = await boot({ soloAbandonMs: 600 });
  const t = await table(server, { target: 50 });
  const w = await spectate(server, t.code);
  t.host.send({ type: "forfeit", code: t.code, token: t.token });
  await t.host.until((m) => m.type === "forfeited");
  await sleep(100);
  const n = w.msgs.filter((m) => m.type === "state" || m.type === "handOver").length;
  await sleep(300);
  assert.equal(w.msgs.filter((m) => m.type === "state" || m.type === "handOver").length, n, "frozen after a forfeit");
  const c = client(server.port); await c.open;
  c.send({ type: "rejoin", code: t.code, token: t.token });
  await c.until((m) => m.type === "error" || m.type === "rejoinFailed");
  await sleep(500);
  assert.equal(await peek(server.port, t.code), null);
});

test("two people both gone: closes on abandonMs, not the solo wait", async () => {
  const server = await boot({ soloAbandonMs: 2000 });
  const t = await table(server, { guest: true, target: 50 });
  t.host.ws.close(); t.other.ws.close();
  await sleep(400);
  assert.equal(await peek(server.port, t.code), null);
});

test("two people: one gone past the limit while the other plays: still disqualified (no solo leak)", async () => {
  const server = await boot({});
  const t = await table(server, { guest: true, target: 2 });
  t.other.ws.close();
  await sleep(200); // gone past awayLossMs (50)
  autoplay(t.host);
  const last = t.host.msgs.filter((m) => m.type === "state").at(-1);
  if (last && last.turn === last.seat && !last.sweep) t.host.send({ type: "move", action: lowest(last) });
  const over = await t.host.until((m) => m.type === "handOver" && m.matchWinner !== null, 60000);
  assert.deepEqual(over.lost, [2]);
});
