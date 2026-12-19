// Heartbeat: a socket that dies silently (no close) is found on both ends. Server: protocol pings, a socket that
// stops answering is dropped. Client net.js: app-level ping, no pong in time means redial.
import assert from "node:assert/strict";
import test, { after } from "node:test";
import { WebSocket as WS } from "ws";
import { startServer } from "../server/index.js";
import { CLIENT_VERSION, createNet } from "../client/net.js";

const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const dial = (port, opts) => new Promise((res) => { const ws = new WS(`ws://localhost:${port}/ws?v=${CLIENT_VERSION}`, opts); ws.once("open", () => res(ws)); });

test("heartbeat: server answers ping with pong", async () => {
  const s = await startServer({ botDelayMs: 0 });
  servers.push(s);
  const ws = await dial(s.port);
  const got = new Promise((res) => ws.on("message", (d) => { const m = JSON.parse(d); if (m.type === "pong") res(m); }));
  ws.send(JSON.stringify({ type: "ping" }));
  assert.deepEqual(await got, { type: "pong" });
  ws.close();
});

test("heartbeat: server drops a seated socket that stops answering pings and marks the seat away; a live one stays", async () => {
  const s = await startServer({ botDelayMs: 0, heartbeatMs: 100 });
  servers.push(s);
  const live = await dial(s.port);
  const dead = await dial(s.port, { autoPong: false }); // like a phone whose network went away
  let deadClosed = false;
  dead.on("close", () => (deadClosed = true));
  const lobby = new Promise((res) => live.on("message", (d) => { const m = JSON.parse(d); if (m.type === "lobby") res(m); }));
  dead.send(JSON.stringify({ type: "create", name: "phone", numPlayers: 4, target: 6 }));
  const code = await new Promise((res) => dead.on("message", (d) => { const m = JSON.parse(d); if (m.type === "joined") res(m.code); }));
  live.send(JSON.stringify({ type: "join", code, name: "friend" }));
  await lobby;
  await sleep(450);
  assert.ok(deadClosed, "silent socket was dropped");
  assert.equal(live.readyState, WS.OPEN, "answering socket kept");
  const peek = await new Promise((res) => { live.on("message", (d) => { const m = JSON.parse(d); if (m.type === "peek") res(m.lobby); }); live.send(JSON.stringify({ type: "peek", code })); });
  assert.equal(peek.seats[0].connected, false, "the phone's seat is away");
  assert.equal(peek.seats[1].connected, true);
  live.close();
});

test("heartbeat: client pings, redials when no pong comes, and keeps the socket while pongs come", async () => {
  const sockets = [];
  globalThis.location = { protocol: "http:", origin: "http://localhost:1", host: "localhost:1" };
  globalThis.WebSocket = class { static OPEN = 1; constructor() { this.readyState = 1; this.sent = []; sockets.push(this); } send(d) { this.sent.push(JSON.parse(d).type); } close() { this.readyState = 3; } };
  const status = [];
  createNet({ onMessage: () => {}, onStatus: (x) => status.push(x), pingMs: 50, pongWaitMs: 100 });
  sockets[0].onopen();
  // answering: every ping gets a pong, so no redial
  const answer = setInterval(() => sockets[0].onmessage?.({ data: JSON.stringify({ type: "pong" }) }), 30);
  await sleep(300);
  clearInterval(answer);
  assert.ok(sockets[0].sent.filter((t) => t === "ping").length >= 3, "pings sent");
  assert.equal(sockets.length, 1, "no redial while pongs come");
  // silent: pings go unanswered, so the socket is dropped and a new one dialled
  await sleep(800);
  assert.equal(sockets[0].readyState, 3, "dead socket closed");
  assert.ok(sockets.length >= 2, "redialled");
  assert.ok(status.includes("reconnecting"));
});
