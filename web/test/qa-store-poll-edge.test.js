// Edge cases for the App Store check that repeats while the app stays open. Same cut-from-source approach as store-popup.test.js.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { newerVersion } from "../client/net.js";

const src = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
const cut = (from, to) => { const i = src.indexOf(from), j = src.indexOf(to, i); assert.ok(i >= 0 && j > i, `${from} not found`); return src.slice(i, j + to.length); };
const check = cut("let storeSeen = null;", "if (!document.hidden) storeCheck(); });");
const show = cut('  if (S.gate?.kind === "store"', "\n  }");
const tick = () => new Promise((r) => setTimeout(r, 0));

const reply = (version) => ({ json: async () => ({ results: [{ version }] }) });
function boot({ platform = "ios", mine = "1.6", answer = () => reply("1.6"), builtin, S = {} } = {}) {
  const e = { S: { gate: null, store: null, tour: null, quick: null, joined: null, pending: false, ...S }, answer, urls: [], timers: [], listeners: [] };
  const document = { hidden: false, querySelector: () => null, addEventListener: (n, f) => e.listeners.push([n, f]) };
  const env = { S: e.S, document, PLATFORM: platform, newerVersion, location: { hash: "" }, route: () => ({ home: true }),
    setInterval: (f, ms) => e.timers.push({ f, ms }),
    window: { Capacitor: { Plugins: { CapacitorUpdater: { getBuiltinVersion: builtin ?? (async () => ({ version: mine })) } } } },
    fetch: async (u) => { e.urls.push(u); return e.answer(); },
    drawGate: () => {}, showStacked: () => false, showGift: () => {} };
  new Function(...Object.keys(env), `const updateCoach = () => { const c = null; ${show} };\n${check}`)(...Object.values(env));
  e.poll = async () => { for (const t of e.timers) t.f(); await tick(); };
  e.visibility = async (hidden) => { document.hidden = hidden; for (const [, f] of e.listeners) f(); await tick(); };
  e.later = () => { e.S.gate = null; };
  return e;
}
const gate = (version) => ({ kind: "store", version });

test("one 10-minute timer and one visibility listener on iOS; none of either on Android or in a browser", async () => {
  const ios = boot(); await tick();
  assert.deepEqual([ios.timers.map((t) => t.ms), ios.listeners.map((l) => l[0]), ios.urls.length], [[600_000], ["visibilitychange"], 1]);
  for (const platform of ["android", "web"]) {
    const e = boot({ platform }); await tick();
    assert.deepEqual([e.timers.length, e.listeners.length, e.urls.length], [0, 0, 0], platform);
  }
});

test("every kind of failed lookup on the timer leaves the next one working", async () => {
  const failures = {
    offline: () => { throw new TypeError("Load failed"); },
    "not JSON": () => ({ json: async () => { throw new SyntaxError("Unexpected token <"); } }),
    "no results": () => ({ json: async () => ({ results: [] }) }),
    "no results key": () => ({ json: async () => ({ errorMessage: "x" }) }),
    "null body": () => ({ json: async () => null }),
    "no version": () => reply(undefined),
  };
  const e = boot(); await tick();
  for (const [name, f] of Object.entries(failures)) { e.answer = f; await e.poll(); assert.equal(e.S.gate, null, name); }
  e.answer = () => reply("1.7"); await e.poll();
  assert.deepEqual(e.S.gate, gate("1.7"));
});

test("the updater plugin failing once does not stop later checks", async () => {
  let calls = 0;
  const e = boot({ answer: () => reply("1.7"), builtin: async () => { if (!calls++) throw new Error("plugin not ready"); return { version: "1.6" }; } }); await tick();
  assert.equal(e.S.gate, null);
  await e.poll();
  assert.deepEqual(e.S.gate, gate("1.7"));
});

test("a lookup that never answers does not block the next one", async () => {
  const e = boot({ answer: () => new Promise(() => {}) }); await tick();
  e.answer = () => reply("1.7"); await e.poll();
  assert.deepEqual(e.S.gate, gate("1.7"));
});

test("return and timer firing together (timers catch up on resume): one popup, and Later holds", async () => {
  const e = boot(); await tick();
  e.answer = () => reply("1.7");
  await Promise.all([e.visibility(false), e.poll()]);
  assert.deepEqual([e.S.gate, e.S.store], [gate("1.7"), null]);
  e.later(); await e.poll(); await e.visibility(false);
  assert.deepEqual([e.S.gate, e.S.store], [null, null]);
});

test("an app on the store version, or ahead of it, shows nothing over many checks", async () => {
  for (const mine of ["1.7", "1.8"]) {
    const e = boot({ mine, answer: () => reply("1.7") }); await tick();
    for (let i = 0; i < 20; i++) await e.poll();
    assert.deepEqual([e.S.gate, e.S.store, e.urls.length], [null, null, 21], mine);
  }
});

test("after Later: the same version stays quiet on the timer, a still newer one pops up", async () => {
  const e = boot({ answer: () => reply("1.7") }); await tick();
  e.later();
  for (let i = 0; i < 6; i++) await e.poll();
  assert.equal(e.S.gate, null);
  e.answer = () => reply("1.8"); await e.poll();
  assert.deepEqual(e.S.gate, gate("1.8"));
});

test("a newer version found while the popup is still up shows right after Later", async () => {
  const e = boot({ answer: () => reply("1.7") }); await tick();
  e.answer = () => reply("1.8"); await e.poll();
  assert.deepEqual(e.S.gate, gate("1.7"));
  e.later(); await e.poll(); // the app redraws on Later; a poll stands in for that redraw
  assert.equal(e.S.gate, null, "the poll alone does not redraw for a version already seen");
  assert.equal(e.S.store, "1.8", "waiting for the next redraw");
});
