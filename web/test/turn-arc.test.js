// The glow that shows whose turn it is (app.js slideMarker, run here on a stand-in arc): it slides the way play runs,
// does a full lap on its way to you, and leaves a turning table to spinTable.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const src = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
const a = src.indexOf("let arcView ="), b = src.indexOf("\n}\n", a);
assert.ok(a >= 0 && b > a, "app.js no longer has arcView ... slideMarker");

function table(calm = false) {
  const S = { view: null }, runs = [];
  let deg = "180deg";
  const arc = { style: { getPropertyValue: () => deg }, animate: ([{ rotate }], o) => runs.push([rotate, o.duration, o.composite]) };
  const slide = new Function("S", "screen", "calm", `${src.slice(a, b + 2)}; return slideMarker;`)(S, { querySelector: () => arc }, { matches: calm });
  return { S, runs, to: (d) => { runs.length = 0; slide(() => (deg = `${d}deg`)); return runs; } };
}

test("the turn glow slides the way play runs, with a lap on its way to you", () => {
  const t = table();
  assert.deepEqual(t.to(270), [["-90deg", 450, "add"]]); // from you to the left seat
  assert.deepEqual(t.to(450), [["-180deg", 450, "add"]]); // two of them out: straight past
  assert.deepEqual(t.to(180), [["-450deg", 750, "add"]]); // back to you: 90 and a lap
  assert.deepEqual(t.to(180), []); // a redraw in the same turn
});

test("the turn glow does not slide when the table turns, or with reduced motion", () => {
  const t = table();
  t.S.view = 1;
  assert.deepEqual(t.to(450), []);
  assert.deepEqual(t.to(540), [["-450deg", 750, "add"]]); // the next turn, now seen from there
  assert.deepEqual(table(true).to(270), []);
});
