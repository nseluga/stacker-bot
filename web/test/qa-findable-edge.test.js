// QA edges for findable.test.js: tag and short-address limits, and a rating prompt whose results were left.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { after, test } from "node:test";

import { startServer } from "../server/index.js";

const app = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
const slice = (from, to) => app.slice(app.indexOf(from), app.indexOf(to));

function visit(search) {
  const mem = {}, S = {}, location = { search, hash: "", pathname: "/" };
  const pref = { get: (k) => mem[k] ?? null, set: (k, v) => { mem[k] = v; } };
  const history = { replaceState: (_s, _t, url) => { location.hash = url.includes("#") ? url.slice(url.indexOf("#")) : ""; } };
  new Function("S", "pref", "location", "history", "IOS", "inApp", "APP_STORE_WEB", "PLATFORM", slice('if (location.hash.startsWith("#ref=")', "let pid = pref.get"))(S, pref, location, history, false, () => false, "", "web");
  return { gate: !!S.gate, ref: mem.ref ?? null };
}

test("tags: v + 1-4 digits or -bio redeem STACK, near misses do not, an empty tag counts as none", () => {
  for (const s of ["?src=v0", "?src=V9999", "?src=a-bio"]) assert.deepEqual(visit(s), { gate: false, ref: "STACK" }, s);
  for (const s of ["?src=v", "?src=v12345", "?src=xv12", "?src=v12x", "?src=bio", "?src=bio-x"]) assert.deepEqual(visit(s), { gate: false, ref: null }, s);
  assert.deepEqual(visit("?src="), { gate: true, ref: null });
});

// The real resultsUp and screenKind, so "left the results" means what the app means by it.
function rating() {
  let route = { lobbyCode: "ABCD" };
  const timers = [], S = { joined: { code: "ABCD", seat: 0 }, lobby: { phase: "matchOver" }, over: {} };
  let asks = 0;
  const pref = { get: () => null, set: () => {} };
  const code = `${slice("const resultsUp", "// How far in from home")}\n${slice("const RATE_AFTER", "let pushAsked = false;")}\nreturn askRating;`;
  const ask = new Function("S", "pref", "HOLD_MS", "route", "tableCode", "setTimeout", "document", "AppReview", code)(S, pref, 0, () => route, () => "ABCD", (f) => timers.push(f), { querySelector: () => null }, { requestReview: async () => { asks++; } });
  return { S, go: (r) => { route = r; }, run: (during) => { ask(4); during?.(); timers.splice(0).forEach((f) => f()); return asks; } };
}

test("rating: still on the results, it asks", () => assert.equal(rating().run(), 1));

test("rating: home by the header link during the wait, so no prompt", () => {
  const r = rating();
  assert.equal(r.run(() => r.go({ home: true })), 0);
});

let server;
after(() => server?.close());
test("short address: /1 to /9999 go to the video tag, longer numbers do not", async () => {
  server = await startServer({ botDelayMs: 0, models: [], gamesFile: null, resultsFile: null });
  const get = (p) => fetch(`http://localhost:${server.port}${p}`, { redirect: "manual" });
  for (const n of ["1", "12", "9999"]) {
    const res = await get(`/${n}`);
    assert.equal(res.status, 302, n);
    assert.equal(res.headers.get("location"), `/?src=v${n}`);
  }
  assert.equal((await get("/12345")).status, 404);
});
