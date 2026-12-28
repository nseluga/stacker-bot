// The iOS "new version" popup: asked fresh on launch, on every return and every 10 minutes while open, held until home is calm, once per version.
// app.js is browser-only, so its pieces are cut out of the source and run against stubs.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { newerVersion } from "../client/net.js";

const src = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
const cut = (from, to) => { const i = src.indexOf(from), j = src.indexOf(to, i); assert.ok(i >= 0 && j > i, `${from} not found`); return src.slice(i, j + to.length); };
const check = cut("let storeSeen = null;", "if (!document.hidden) storeCheck(); });");
const show = cut('  if (S.gate?.kind === "store"', "\n  }");
const tick = () => new Promise((r) => setTimeout(r, 0));

function boot({ platform = "ios", mine = "1.6", store = "1.7", S = {}, home = true } = {}) {
  const e = { S: { gate: null, store: null, tour: null, quick: null, joined: null, pending: false, ...S }, home, store, urls: [], gifts: 0 };
  let back = null, now = 1;
  const document = { hidden: false, querySelector: (sel) => (e.popup && sel.includes(e.popup) ? {} : null), addEventListener: (n, f) => { assert.equal(n, "visibilitychange"); back = f; } };
  const env = { S: e.S, document, setInterval: (f, ms) => { assert.equal(ms, 600000); e.poll = async (hidden = false) => { document.hidden = hidden; f(); await tick(); }; }, PLATFORM: platform, newerVersion, location: { hash: "" }, Date: { now: () => now++ }, route: () => ({ home: e.home }),
    window: { Capacitor: { Plugins: { CapacitorUpdater: { getBuiltinVersion: async () => ({ version: mine }) } } } },
    fetch: async (u) => { e.urls.push(u); if (!e.store) throw new Error("offline"); return { json: async () => ({ results: [{ version: e.store }] }) }; },
    drawGate: () => {}, showStacked: () => false, showGift: () => e.gifts++ };
  e.coach = new Function(...Object.keys(env), `const updateCoach = () => { const c = null; ${show} };\n${check}\nreturn updateCoach;`)(...Object.values(env));
  e.resume = async () => { document.hidden = true; back?.(); document.hidden = false; back?.(); await tick(); };
  return e;
}
const popup = { kind: "store", version: "1.7" };

test("launch: a newer store version shows the popup; the same version, or no answer, does not", async () => {
  for (const [o, want] of [[{}, popup], [{ mine: "1.7" }, null], [{ mine: "1.8" }, null], [{ store: null }, null]]) {
    const e = boot(o); await tick();
    assert.deepEqual(e.S.gate, want, JSON.stringify(o));
  }
});

test("a release while the app sat in memory shows on return, asked with a new URL", async () => {
  const e = boot({ store: "1.6" }); await tick();
  assert.equal(e.S.gate, null);
  e.store = "1.7"; await e.resume();
  assert.deepEqual(e.S.gate, popup);
  assert.equal(e.urls.length, 2); // not while going to the background
  assert.equal(new Set(e.urls).size, 2);
});

test("a release while the app stays open shows without leaving it; no asking in the background", async () => {
  const e = boot({ store: "1.6" }); await tick();
  e.store = "1.7"; await e.poll(true);
  assert.deepEqual([e.S.gate, e.urls.length], [null, 1]);
  await e.poll();
  assert.deepEqual(e.S.gate, popup);
  e.S.gate = null; await e.poll(); // Later: the next poll does not nag
  assert.equal(e.S.gate, null);
});

test("Later silences that version for this launch, not the next one", async () => {
  const e = boot(); await tick();
  e.S.gate = null; await e.resume();
  assert.equal(e.S.gate, null);
  e.store = "1.8"; await e.resume();
  assert.deepEqual(e.S.gate, { kind: "store", version: "1.8" });
});

test("at a table, in the tour or behind another popup it waits, then shows before a gift", async () => {
  for (const S of [{ joined: { code: "ABCD" } }, { tour: 0 }, { gate: { kind: "name" } }, { quick: true }]) {
    const e = boot({ S }), key = Object.keys(S)[0]; await tick();
    assert.deepEqual(e.S.gate, S.gate ?? null, key);
    e.S[key] = null; e.coach();
    assert.deepEqual([e.S.gate, e.gifts], [popup, 0], key);
  }
});

test("Android and browsers never ask", async () => {
  for (const platform of ["android", "web"]) { const e = boot({ platform }); await tick(); assert.deepEqual(e.urls, []); }
});

test("offline at launch, then back online: the failed lookup does not silence the version", async () => {
  const e = boot({ store: null }); await tick();
  e.store = "1.7"; await e.resume();
  assert.deepEqual(e.S.gate, popup);
});

test("versions compare by number: 1.10 is newer than 1.9, 1.6.0 is not newer than 1.6", async () => {
  for (const [mine, store, shown] of [["1.9", "1.10", true], ["1.6", "1.6.0", false], ["1.6", "1.6.1", true], ["2.0", "1.9", false]]) {
    const e = boot({ mine, store }); await tick();
    assert.equal(!!e.S.gate, shown, `${mine} -> ${store}`);
  }
});

test("a second release while the first still waits: only the newest is shown", async () => {
  const e = boot({ S: { tour: 0 } }); await tick();
  e.store = "1.8"; await e.resume();
  e.S.tour = null; e.coach();
  assert.deepEqual(e.S.gate, { kind: "store", version: "1.8" });
  e.S.gate = null; e.coach();
  assert.equal(e.S.gate, null);
});

test("waits while a gift, crate, Stacker Pass or card view is open", async () => {
  for (const view of [".crateview:not([hidden])", "#cardinspect:not([hidden])"]) {
    const e = boot({ store: "1.6" }); await tick();
    e.popup = view; e.store = "1.7"; await e.resume();
    assert.equal(e.S.gate, null, `drawn over ${view} (the gate's z-index is above it)`);
    e.popup = null; e.coach();
    assert.deepEqual(e.S.gate, popup, view);
  }
});

test("a table link or notification tapped while the popup is up: it leaves the table and waits for home", async () => {
  const e = boot(); await tick();
  assert.deepEqual(e.S.gate, popup);
  e.home = false; e.coach();
  assert.equal(e.S.gate, null, "still covering the table");
  e.home = true; e.coach();
  assert.deepEqual(e.S.gate, popup);
});

test("two versions behind: an old answer from Apple between two new ones does not bring the popup back", async () => {
  const e = boot({ store: "1.8" }); await tick();
  e.S.gate = null; // Later
  for (const v of ["1.7", "1.8"]) { e.store = v; await e.poll(); assert.equal(e.S.gate, null, v); }
});

test("a newer version found while the popup is up survives a tapped table link", async () => {
  const e = boot(); await tick();
  e.store = "1.8"; await e.poll();
  e.home = false; e.coach(); e.home = true; e.coach();
  assert.deepEqual(e.S.gate, { kind: "store", version: "1.8" });
});
