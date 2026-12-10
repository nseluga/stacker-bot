// QA edge cases for the version handshake: odd ?v= values, the socket closing after `outdated`,
// and the client not redialling once told it is outdated.
import assert from "node:assert/strict";
import test, { after } from "node:test";
import { WebSocket as WS } from "ws";
import { startServer } from "../server/index.js";
import { CLIENT_VERSION, createNet } from "../client/net.js";

const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
const boot = async () => { const s = await startServer({ botDelayMs: 0 }); servers.push(s); return s; };
const dial = (port, query) => new Promise((resolve, reject) => {
  const ws = new WS(`ws://localhost:${port}/ws${query}`);
  const msgs = [];
  ws.on("message", (d) => msgs.push(JSON.parse(d)));
  ws.once("close", () => resolve(msgs));
  ws.once("error", reject);
  setTimeout(() => ws.close(), 400);
});

test("handshake edge: empty, negative, NaN-ish and fractional-below-1 versions are outdated; 1.5, 2 and 99 are let in", async () => {
  const s = await boot();
  for (const q of ["?v=", "?v=-1", "?v=abc", "?v=0.5", "?v=NaN", "?x=1&v=0"]) {
    const msgs = await dial(s.port, q);
    assert.deepEqual(msgs.map((m) => m.type), ["outdated"], `${q} should be outdated`);
    assert.equal(msgs[0].min, 1);
  }
  for (const q of ["?v=1.5", "?v=2", "?v=99", "?foo=bar", "?v=1&v=0"]) {
    const msgs = await dial(s.port, q);
    assert.equal(msgs[0]?.type, "hello", `${q} should get hello`);
  }
});

test("handshake edge: an outdated client's socket is closed by the server right after the one message", async () => {
  const s = await boot();
  const t0 = Date.now();
  const msgs = await dial(s.port, "?v=0");
  assert.equal(msgs.length, 1);
  assert.ok(Date.now() - t0 < 350, "server closed the socket itself (not our 400ms timer)");
});

test("handshake edge: client net.js stops redialling after `outdated` and reports it once", async () => {
  const sockets = [];
  globalThis.location = { protocol: "http:", origin: "http://localhost:1", host: "localhost:1" };
  globalThis.WebSocket = class { static OPEN = 1; constructor(u) { this.url = u; this.readyState = 0; sockets.push(this); } send() {} close() { this.onclose?.(); } };
  const seen = [];
  const status = [];
  createNet({ onMessage: (m) => seen.push(m.type), onStatus: (x) => status.push(x) });
  assert.equal(sockets.length, 1);
  assert.equal(sockets[0].url, `ws://localhost:1/ws?v=${CLIENT_VERSION}`);
  sockets[0].onmessage({ data: JSON.stringify({ type: "outdated", min: 2 }) });
  sockets[0].onclose?.(); // server hangs up
  await new Promise((r) => setTimeout(r, 1200)); // first retry delay would be 500ms
  assert.deepEqual(seen, ["outdated"]);
  assert.equal(sockets.length, 1, "no redial");
  assert.ok(!status.includes("reconnecting"), "never entered reconnecting");
});
