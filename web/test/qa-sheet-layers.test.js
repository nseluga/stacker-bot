// Phone check behind "the host's table settings are not covered by seats": the settings sheet's layer (.sheetwrap) must sit
// above every table-layer rule (seats, avatars, the ring, chips, auras, the UFO landing, scenes). A real browser hit-test
// (document.elementFromPoint inside the sheet, 375x667 and 390x844, 3 and 8 seats, four scenes) was run by hand for this PR.
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { test } from "node:test";

const dir = new URL("../client/", import.meta.url);
const rules = [];
for (const f of readdirSync(dir).filter((n) => n.endsWith(".css"))) {
  const text = readFileSync(new URL(f, dir), "utf8").replace(/\/\*[^]*?\*\//g, "");
  for (const m of text.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    const z = /(?:^|;|\s)z-index:\s*(-?\d+)/.exec(m[2]);
    if (z) rules.push({ f, sel: m[1].trim(), z: Number(z[1]) });
  }
}
const TABLE_LAYER = /\.(pod|av|ring|ct|num|seat\w*|chip\w*|aura\w*|pile|play|fx-\w+|tablecol|tablegrid|lobbygrid|scene\w*|bg\w*)\b/;

// catches: a seat, chip, aura or scene rule given a z-index at or above the sheet's, which would draw over its controls.
test("no table-layer rule has a z-index at or above the settings sheet's layer", () => {
  const sheet = rules.find((r) => /^\.sheetwrap$/.test(r.sel));
  assert.ok(sheet, "found the .sheetwrap rule");
  // the casino dart's z-index 50 lives inside .pile (position absolute, z-index 2), so it can't climb out over the sheet
  const CONTAINED = /^\[data-skin="casino"\] \.play\.fx-dart::after$/;
  const offenders = rules.filter((r) => r.z >= sheet.z && TABLE_LAYER.test(r.sel) && !/sheet/.test(r.sel) && !CONTAINED.test(r.sel));
  assert.deepEqual(offenders.map((r) => `${r.f}: ${r.sel} z-index ${r.z}`), []);
});

// catches: .pile losing its own layer, which would let the dart's z-index 50 draw over the sheet.
test(".pile stays a stacking context (the dart's z-index 50 stays inside it)", () => {
  const pile = rules.find((r) => r.sel === ".pile");
  assert.ok(pile && pile.z < 50);
  assert.match(readFileSync(new URL("style.css", dir), "utf8"), /\.pile \{ position: absolute;[^}]*z-index: 2;/);
});

test("the sheet is a fixed full-screen layer that scrolls inside itself on a short phone", () => {
  const css = readFileSync(new URL("mobile.css", dir), "utf8");
  assert.match(css, /\.sheetwrap \{ position: fixed; inset: 0;/);
  assert.match(css, /\.sheet \{[^}]*max-height: 86svh; overflow-y: auto;/);
});
