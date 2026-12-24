// The table you left goes on without you. When its hand ends the server sends "lobby" then "handOver"; neither may
// wipe the message the page you are on just showed (the same rule "state" and an auto-pass already follow).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const app = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
const src = app.match(/\n  onMessage\(m\) \{\n[\s\S]*?\n  \},\n\}\);/)[0].replace(/,\n\}\);$/, "");

// Runs the real handler; every name it uses that is not given here, and is not a JS global, does nothing.
function receive(m, lobbyCode) {
  const S = { error: "why", st: null, over: null, selected: new Set(), handScores: new Map(), joined: { code: "ABCD", seat: 0 } };
  const scope = { S, m, route: () => ({ lobbyCode }), render() {}, out: () => {} };
  const noop = () => {};
  const env = new Proxy(scope, { has: (t, k) => k in t || !(k in globalThis), get: (t, k) => (k in t ? t[k] : typeof k === "symbol" ? undefined : noop) });
  new Function("env", `with (env) { ({ ${src} }).onMessage(m); }`)(env);
  return S.error;
}

const lobby = { type: "lobby", code: "ABCD", phase: "handOver", seats: [] };
const handOver = { type: "handOver", record: { history: [] }, matchWinner: null };

test("a hand ending at the table you left keeps the message on the page you are on", () => {
  assert.equal(receive(lobby, undefined), "why", "lobby message");
  assert.equal(receive(handOver, undefined), "why", "handOver message");
});
