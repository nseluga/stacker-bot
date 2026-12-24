// A page change: the browser takes its picture of the old screen a moment after render() asks for it. A message from the
// server in that moment must not redraw, or the picture is of the new screen, which then flashes up before it fades in
// (the "rattle" on every page change). app.js render(), run here with a browser that waits before it takes the picture.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const src = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
const a = src.indexOf("const DEPTH ="), b = src.indexOf("function draw() {", a);
assert.ok(a >= 0 && b > a, "app.js no longer has DEPTH ... draw");

function app({ transitions = true, calm = false } = {}) {
  const log = [], at = { kind: "home" }, classes = new Set();
  let take; // asking again while one is pending makes the browser give up the first and run its change at once
  const document = {
    hidden: false,
    documentElement: { classList: { add: (c) => classes.add(c), remove: (c) => classes.delete(c) }, dataset: {} },
    ...(transitions && { startViewTransition: (f) => { log.push("picture asked for"); take?.(); take = f; return { ready: Promise.resolve() }; } }),
  };
  const render = new Function("S", "document", "matchMedia", "screenKind", "screen", "draw", "drawGate", "arrive", `${src.slice(a, b)}; return render;`)(
    {}, document, () => ({ matches: calm }), () => at.kind, { querySelector: () => null }, () => log.push(`draw ${at.kind}`), () => {}, (_s, way) => log.push(`arrive ${way}`));
  return { log, at, classes, render, picture: () => { const f = take; take = null; f(); } };
}

test("nothing redraws until the old screen's picture is taken", () => {
  const p = app();
  p.render();
  p.at.kind = "locker"; p.render();
  p.render(); p.render(); // messages from the server
  assert.deepEqual(p.log, ["draw home", "picture asked for"]);
  p.picture();
  assert.deepEqual(p.log, ["draw home", "picture asked for", "draw locker", "arrive in"]);
  assert.equal(p.classes.has("leaving"), false);
  p.render(); // and updates draw again from then on
  assert.equal(p.log.at(-1), "draw locker");
});

test("a second change before the picture is taken lands on the last page asked for", () => {
  const p = app();
  p.render();
  p.at.kind = "locker"; p.render();
  p.at.kind = "table"; p.render();
  p.picture();
  assert.deepEqual(p.log, ["draw home", "picture asked for", "draw table", "arrive in"]);
  p.render();
  assert.equal(p.log.length, 5, "no second change to a page that is already up");
});

test("reduced motion and browsers without screen pictures change at once", () => {
  for (const o of [{ calm: true }, { transitions: false }]) {
    const p = app(o);
    p.render(); p.at.kind = "locker"; p.render();
    assert.ok(p.log.includes("draw locker"), JSON.stringify(o));
  }
});
