// Haptics (client/haptics.js): the phone app's plugin when it has one, else the browser's vibration, else nothing;
// the Vibration toggle silences all of it.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const calls = [], store = new Map();
const set = (k, value) => Object.defineProperty(globalThis, k, { value, configurable: true, writable: true });
set("localStorage", { getItem: (k) => store.get(k) ?? null });
const Haptics = new Proxy({}, { get: (_, m) => (o) => { calls.push([m, o]); return Promise.resolve(); } });
const app = (has) => ({ isPluginAvailable: (n) => has && n === "Haptics", Plugins: has ? { Haptics } : {} });
const phone = { vibrate: (ms) => calls.push(["vibrate", ms]) };
const { buzz } = await import("../client/haptics.js");
const run = (kind) => { calls.length = 0; buzz(kind); return calls.map((c) => c[0]); };

test("the app's plugin is used, and the selection tick is started once before it is asked for", () => {
  set("Capacitor", app(true)); set("navigator", phone);
  assert.deepEqual(run("tick"), ["selectionStart", "selectionChanged"]);
  assert.deepEqual(run("tick"), ["selectionChanged"]);
  assert.deepEqual(run("heavy"), ["impact"]); assert.equal(calls[0][1].style, "HEAVY");
  assert.deepEqual(run("bad"), ["notification"]);
});
test("an app from before the plugin, or a browser, vibrates; with neither nothing breaks", () => {
  set("Capacitor", app(false));
  assert.deepEqual(run("medium"), ["vibrate"]);
  set("Capacitor", undefined);
  assert.deepEqual(run("tick"), ["vibrate"]);
  set("navigator", {});
  assert.deepEqual(run("tick"), []);
});
test("the Vibration toggle silences it, in the app and the browser", () => {
  store.set("buzz", "0"); set("navigator", phone);
  for (const has of [true, false]) { set("Capacitor", app(has)); assert.deepEqual(run("heavy"), []); }
  store.clear();
  assert.equal(run("heavy").length, 1);
});
test("a throw let go at the table warns only when its cards can't go", () => {
  const src = readFileSync(new URL("../client/app.js", import.meta.url), "utf8").match(/^function endThrow\(\) \{[\s\S]*?^\}/m)[0];
  const felt = (t, act) => {
    const out = [];
    new Function("t", "act", "buzz", `let thrown = t; const throwAct = () => act, feels = () => true, dropBack = () => {}, sendThrow = () => {}, screen = { querySelector: () => null }; ${src} endThrow();`)(t, act, (k) => out.push(k));
    return out;
  };
  assert.deepEqual(felt({ ready: true }, null), ["bad"]);
  assert.deepEqual(felt({ ready: true }, "play"), []); // legal
  assert.deepEqual(felt({ ready: false }, null), []); // dropped back in the hand
  assert.deepEqual(felt({ ready: true, cancel: true }, null), []); // the system took the touch away
});
