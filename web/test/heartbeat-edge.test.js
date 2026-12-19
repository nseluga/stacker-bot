// QA edge cases for the heartbeat (client net.js triggers, non-browser globals, server app-ping vs protocol pong).
import assert from "node:assert/strict";
import test, { after } from "node:test";
import { WebSocket as WS } from "ws";
import { startServer } from "../server/index.js";
import { CLIENT_VERSION } from "../client/net.js";

const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const dial = (port, opts) => new Promise((res) => { const ws = new WS(`ws://localhost:${port}/ws?v=${CLIENT_VERSION}`, opts); ws.once("open", () => res(ws)); });
const msgs = (ws) => { const a = []; ws.on("message", (d) => a.push(JSON.parse(d))); return a; };

// Fake browser: one fake WebSocket class, document + window listeners we can fire by hand.
const sockets = [];
const listeners = { online: [], visibilitychange: [] };
globalThis.location = { protocol: "http:", origin: "http://localhost:1", host: "localhost:1" };
globalThis.WebSocket = class { static OPEN = 1; constructor() { this.readyState = 1; this.sent = []; sockets.push(this); } send(d) { this.sent.push(JSON.parse(d).type); } close() { this.readyState = 3; } };
globalThis.document = { visibilityState: "visible", addEventListener: (t, f) => listeners[t].push(f) };
globalThis.addEventListener = (t, f) => listeners[t].push(f);
const { createNet } = await import("../client/net.js");
const pings = (s) => s.sent.filter((t) => t === "ping").length;

test("client: visibilitychange->visible and online ping at once; hidden does not; pong not passed to onMessage; any message clears the watchdog", async () => {
  const got = [], status = [];
  createNet({ onMessage: (m) => got.push(m.type), onStatus: (x) => status.push(x), pingMs: 1e9, pongWaitMs: 150 });
  const s = sockets.at(-1);
  s.onopen();
  assert.equal(pings(s), 0);
  document.visibilityState = "hidden";
  listeners.visibilitychange.forEach((f) => f());
  assert.equal(pings(s), 0, "hidden: no ping");
  document.visibilityState = "visible";
  listeners.visibilitychange.forEach((f) => f());
  assert.equal(pings(s), 1, "visible: immediate ping");
  s.onmessage({ data: JSON.stringify({ type: "pong" }) });
  assert.deepEqual(got.filter((t) => t === "pong"), [], "pong filtered");
  listeners.online.forEach((f) => f());
  assert.equal(pings(s), 2, "online: immediate ping");
  s.onmessage({ data: JSON.stringify({ type: "state" }) }); // a non-pong message also proves liveness
  await sleep(300);
  assert.equal(sockets.length, 1, "no redial: any inbound message clears the watchdog");
  assert.ok(!status.includes("reconnecting"), "no reconnecting banner");
});

test("client: second ping while one is pending does not stack a second watchdog; unanswered -> exactly one redial", async () => {
  sockets.length = 0; listeners.online.length = listeners.visibilitychange.length = 0; // drop earlier tests' nets
  const status = [];
  createNet({ onMessage: () => {}, onStatus: (x) => status.push(x), pingMs: 1e9, pongWaitMs: 150 });
  const s = sockets[0];
  s.onopen();
  listeners.online.forEach((f) => f()); await sleep(100);
  listeners.online.forEach((f) => f()); // 100ms in: must not extend or duplicate
  await sleep(120); // 220ms: first watchdog (150ms) fired
  assert.equal(s.readyState, 3, "closed at the first deadline");
  assert.equal(status.filter((x) => x === "reconnecting").length, 1);
  assert.equal(s.onclose, null, "stale socket cannot trigger a second lost()");
  await sleep(700);
  assert.equal(sockets.length, 2, "exactly one new dial");
});

test("client: a ping on a not-open socket (mid-redial) is a no-op, no throw", async () => {
  sockets.length = 0; listeners.online.length = listeners.visibilitychange.length = 0; // drop earlier tests' nets
  createNet({ onMessage: () => {}, onStatus: () => {}, pingMs: 1e9, pongWaitMs: 100 });
  sockets[0].readyState = 0; // CONNECTING
  assert.doesNotThrow(() => listeners.online.forEach((f) => f()));
  assert.equal(pings(sockets[0]), 0);
});

test("client: createNet loads with no document/window listeners (non-browser / Capacitor-like globals)", async () => {
  const d = globalThis.document, a = globalThis.addEventListener;
  delete globalThis.document; delete globalThis.addEventListener;
  try { sockets.length = 0; assert.doesNotThrow(() => createNet({ onMessage: () => {}, onStatus: () => {}, pingMs: 1e9 })); }
  finally { globalThis.document = d; globalThis.addEventListener = a; }
});

test("client: a move sent while a ping is pending keeps the single (earlier) watchdog; a reply to the move clears it", async () => {
  sockets.length = 0; listeners.online.length = listeners.visibilitychange.length = 0; // drop earlier tests' nets
  const net = createNet({ onMessage: () => {}, onStatus: () => {}, pingMs: 1e9, pongWaitMs: 120 });
  const s = sockets[0]; s.onopen();
  listeners.online.forEach((f) => f());
  net.send({ type: "move", action: "pass" });
  s.onmessage({ data: JSON.stringify({ type: "state" }) });
  await sleep(300);
  assert.equal(sockets.length, 1, "reply cleared the shared watchdog");
});

test("server: app-level ping/pong does not keep a socket alive (only protocol pong does); ping works before any lobby and with junk fields", async () => {
  const s = await startServer({ botDelayMs: 0, heartbeatMs: 100 });
  servers.push(s);
  const ws = await dial(s.port, { autoPong: false });
  const m = msgs(ws);
  let closed = false; ws.on("close", () => (closed = true));
  const t = setInterval(() => ws.readyState === 1 && ws.send(JSON.stringify({ type: "ping", junk: [1, 2], id: 5 })), 30);
  await sleep(400);
  clearInterval(t);
  assert.ok(m.filter((x) => x.type === "pong").length >= 5, "pongs answered");
  assert.ok(closed, "app pings alone do not stop the protocol-level drop");
});

test("server: a seated socket that stays healthy for several rounds is never dropped; ping from a seated socket doesn't disturb the lobby", async () => {
  const s = await startServer({ botDelayMs: 0, heartbeatMs: 60 });
  servers.push(s);
  const ws = await dial(s.port);
  const m = msgs(ws);
  ws.send(JSON.stringify({ type: "create", name: "p", numPlayers: 4, target: 6 }));
  await sleep(100);
  const before = m.length;
  ws.send(JSON.stringify({ type: "ping" }));
  await sleep(500);
  assert.equal(ws.readyState, WS.OPEN);
  assert.deepEqual(m.slice(before).map((x) => x.type), ["pong"], "only a pong came back, no lobby churn");
  ws.close();
});

test("server: close() clears the heartbeat timer (no leaked interval keeps the process alive)", async () => {
  const s = await startServer({ botDelayMs: 0, heartbeatMs: 20 });
  await s.close();
  await sleep(100); // would throw / hang if the interval touched a closed wss; reaching here is the check
  assert.ok(true);
});
