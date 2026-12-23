// Regressions from the quality pass: faces that vanished on iPhones, held fingers that highlighted the page, bots whose
// labels all read the same, and a join screen that waited for an answer nobody had asked for.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";

register("./qa-ui-hooks.mjs", import.meta.url);
const { tableHtml } = await import("../client/render.js");
const read = (f) => readFileSync(new URL(`../client/${f}`, import.meta.url), "utf8");
const bare = (css) => css.replace(/\/\*[\s\S]*?\*\//g, "");

test("a greyed face has one filter layer: the grey is on the svg, never on the .face round it", () => {
  const css = bare(read("camera.css"));
  assert.match(css, /\.pod\.passed:not\(\.turn\) \.face svg \{[^}]*grayscale/);
  for (const [, sel, body] of css.matchAll(/([^{}]+)\{([^{}]*)\}/g)) if (/\.passed[^,]*\.face\s*$/.test(sel.trim())) assert.doesNotMatch(body, /filter:/, sel);
  assert.doesNotMatch(css.match(/@keyframes nope \{[\s\S]*?\}\s*\}/)[0], /filter/);
});

test("nothing in the app selects or opens the long-press menu; fields still do, and so do the plain text pages", () => {
  const css = bare(read("style.css"));
  assert.match(css, /html:has\(#screen\) \{[^}]*-webkit-user-select: none[^}]*-webkit-touch-callout: none/);
  assert.match(css, /input, textarea, \[contenteditable\] \{[^}]*-webkit-user-select: text/);
  for (const f of ["privacy.html", "support.html"]) assert.doesNotMatch(read(f), /id="screen"/);
});

test("a bot's seat label keeps the number that tells it from the others", () => {
  const seats = ["You", "stackerbot v0.1 #2", "stackerbot v0.1 #3", "Ana v2"].map((name, i) => ({ name, kind: i === 1 || i === 2 ? "bot" : "human" }));
  const lobby = { code: "AB", phase: "play", host: 0, numPlayers: 4, numDecks: 1, target: 6, moveSecs: 30, scores: [0, 0, 0, 0], seats };
  const st = { seat: 0, turn: 0, hand: ["3c"], hands: null, table: null, tableSeat: null, finishOrder: [], passed: [0, 0, 0, 0].map(() => false), cardsLeft: [1, 1, 1, 1], history: [] };
  const html = tableHtml({ lobby, st, selected: new Set(), emotes: {}, fx: {}, typing: new Set() });
  const labels = [...html.matchAll(/class="nm"[^>]*>([^<]*)</g)].map((m) => m[1]);
  assert.deepEqual(labels.sort(), ["Ana v2", "You", "stackerbot #2", "stackerbot #3"]);
});

test("a seat that is gone asks the server about the table again", () => {
  assert.match(read("app.js"), /"rejoinFailed"\) \{[\s\S]{0,200}?peekAll\(\)/);
});
