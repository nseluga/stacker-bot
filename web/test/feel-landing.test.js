// Where a play lands from (render.js pileHtml): a play you threw starts where you let go, every other play at its
// player's seat; a redraw mid-landing carries the clock on; a won trick's plays leave for the winner's seat.
import test from "node:test";
import assert from "node:assert/strict";
import { register } from "node:module";

register("./qa-ui-hooks.mjs", import.meta.url); // cards-svg.js imports "/engine/..." as the browser does
const { pileHtml } = await import("../client/render.js");

const css = (html, k = 0) => Object.fromEntries([...html.matchAll(/class="play[^"]*" style="([^"]*)"/g)][k][1].split(";").map((d) => d.split(/:(.*)/s).slice(0, 2)));
const px = (v) => { assert.match(v, /^-?[\d.]+px$/); return parseFloat(v); };

test("a thrown play lands from where it was let go", () => {
  const s = css(pileHtml([{ seat: 0, cards: [4], fx: "", from: { x: 80, y: 140, r: 9 } }], 0));
  // the start is the resting place (--dx, --dy) plus the way there (--fx, --fy)
  assert.ok(Math.abs(px(s["--dx"]) + px(s["--fx"]) - 80) < 0.2);
  assert.ok(Math.abs(px(s["--dy"]) + px(s["--fy"]) - 140) < 0.2);
  assert.ok(Math.abs(parseFloat(s["--rot"]) + parseFloat(s["--fr"]) - 9) < 0.2);
});

test("every other play lands from its seat", () => {
  const at = [0, 1, 2, 3].map((seat) => css(pileHtml([{ seat, cards: [4], fx: "", from: null }], 0)));
  for (const s of at) { assert.match(s["--fx"], /cqw$/); assert.equal(s["--fs"], undefined); }
  assert.equal(new Set(at.map((s) => s["--fx"] + s["--fy"])).size, 4);
});

test("a redraw mid-landing keeps the start and moves the clock on", () => {
  const pile = [{ seat: 0, cards: [4], fx: "", from: { x: 80, y: 140, r: 9 } }], a = css(pileHtml(pile, 0)), b = css(pileHtml(pile, 120));
  assert.equal(b["--el"], "120ms");
  assert.deepEqual({ ...b, "--el": 0 }, { ...a, "--el": 0 });
});

test("a won trick leaves for the winner; any other pile fades", () => {
  const pile = [{ seat: 1, cards: [4], fx: "" }, { seat: 2, cards: [9], fx: "" }];
  const won = pileHtml(pile, null, 0, 4, {}, true), seat = css(pileHtml(pile.slice(1), 0));
  assert.equal(won.match(/data-out="sweep"/g).length, 2);
  for (const k of [0, 1]) { assert.equal(css(won, k)["--wx"], seat["--fx"]); assert.equal(css(won, k)["--wy"], seat["--fy"]); }
  assert.ok(!pileHtml(pile, null).includes("sweep"));
});
