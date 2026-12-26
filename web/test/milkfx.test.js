// client/milkfx.js on a stand-in DOM: the overlay's life and what each spill canvas gets painted.
import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

register("./qa-ui-hooks.mjs", import.meta.url); // bombfx.js imports "/engine/..." as the browser does

const noop = () => {};
// a 2D context that accepts every call; counts how often it was cleared (one per frame painted)
const ctx = () => {
  const c = { clears: 0 };
  return new Proxy(c, { get: (t, k) => (k === "clearRect" ? () => t.clears++ : k in t ? t[k] : noop), set: (t, k, v) => ((t[k] = v), true) });
};
const canvas = (id, out = false) => { const u = ctx(); return { out, u, parentNode: { dataset: { key: `m${id}` } }, getContext: () => u }; };

let now = 0, reduced = false, onTable = true, piles = [], overlays = [], frames = [], shakes = 0;
const live = () => piles.filter((c) => !c.out);
const pile = { getBoundingClientRect: () => ({ left: 640, top: 380 }) };
const ring = { clientWidth: 400, querySelector: (s) => (s === ".pile" ? pile : null) };
Object.assign(globalThis, {
  Path2D: class { moveTo() {} quadraticCurveTo() {} closePath() {} lineTo() {} arc() {} ellipse() {} bezierCurveTo() {} rect() {} addPath() {} },
  matchMedia: () => ({ matches: reduced }),
  requestAnimationFrame: (f) => frames.push(f),
  innerWidth: 1280, innerHeight: 800, devicePixelRatio: 1,
  performance: { now: () => now },
  document: {
    getElementById: () => ({ animate: () => shakes++ }), // shake()
    querySelector: (s) => (s === ".ring" ? (onTable ? ring : null) : live().find((c) => s.includes(`"${c.parentNode.dataset.key}"`)) ?? null),
    querySelectorAll: () => live(),
    createElement: () => { const u = ctx(); return { u, setAttribute: noop, getContext: () => u, remove() { overlays.splice(overlays.indexOf(this), 1); } }; },
    body: { append: (e) => overlays.push(e) },
  },
});
const { refill, spill } = await import("../client/milkfx.js");
const frame = (at) => { now = at; const due = frames; frames = []; due.forEach((f) => f(now)); };

// catches: reduced motion getting an overlay or a moving puddle, or the still puddle repainted on every redraw.
test("milk: reduced motion paints the still puddle once and adds no overlay", () => {
  reduced = true; piles = [canvas(1)];
  spill({ id: 1, seat: 0, at: now });
  refill(); refill();
  assert.equal(overlays.length, 0);
  assert.equal(frames.length, 0);
  assert.equal(piles[0].u.clears, 1);
  reduced = false;
});

// catches: a second overlay for a second bomb, the first one's end removing the second's, or an overlay left behind.
test("milk: two bombs share one overlay, which goes 3 s after the second", () => {
  piles = [canvas(2)];
  spill({ id: 2, seat: 0, at: 0 }); now = 0;
  frame(100);
  piles.push(canvas(3));
  spill({ id: 3, seat: 1, at: 1000 });
  refill(); // the redraw right after: a canvas still in the air is not given the resting puddle
  assert.equal(piles[1].u.clears, 0);
  assert.equal(overlays.length, 1);
  frame(1100); frame(3100);
  assert.equal(overlays.length, 1, "the second is still in the air");
  frame(4000); frame(4016);
  assert.equal(overlays.length, 0);
  assert.equal(frames.length, 0, "the loop stops");
  assert.ok(piles.every((c) => c.u.clears > 0));
});

// catches: a redraw's new, blank canvas staying blank, mid-air or after.
test("milk: a swapped canvas is painted again, mid-air and at rest", () => {
  piles = [canvas(4)];
  spill({ id: 4, seat: 0, at: 5000 });
  frame(5100);
  piles = [canvas(4)];
  frame(5200);
  assert.equal(piles[0].u.clears, 1);
  frame(8100);
  assert.equal(overlays.length, 0);
  piles = [canvas(4)];
  refill();
  assert.equal(piles[0].u.clears, 1);
});

// catches: the overlay stuck over another page after leaving the table mid-effect.
test("milk: leaving the table mid-effect removes the overlay at the next frame, and coming back shows the puddle", () => {
  piles = [canvas(5)];
  spill({ id: 5, seat: 0, at: 9000 });
  frame(9100);
  onTable = false; piles = []; shakes = 0;
  frame(9116); frame(9500);
  assert.equal(shakes, 0, "no carton, no shake");
  assert.equal(overlays.length, 0);
  assert.equal(frames.length, 0);
  onTable = true; piles = [canvas(5)];
  refill();
  assert.equal(piles[0].u.clears, 1);
});

// catches: a trick clearing mid-splash freezing the drops on screen, or the fading-out canvas counted as the spill's.
test("milk: the trick clearing mid-splash still ends on time", () => {
  piles = [canvas(6)];
  spill({ id: 6, seat: 0, at: 10000 });
  frame(10500); frame(10516);
  assert.equal(shakes, 1, "one shake, as the carton lands");
  piles[0].out = true;
  frame(10600);
  assert.equal(overlays.length, 1, "what is in the air still comes down");
  frame(13100);
  assert.equal(overlays.length, 0);
});
