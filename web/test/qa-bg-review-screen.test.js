// QA for the patio anchoring (props one screen tall, the light still) and the review-as-its-own-screen at every width.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";
import { test } from "node:test";

register("./qa-ui-hooks.mjs", import.meta.url);
const { handOverHtml } = await import("../client/render.js");
const over = { record: { hands: [["3c"], ["4d"], ["5h"]], numPlayers: 3 }, points: [2, 1, 0], scores: [2, 1, 0], matchWinner: null };
const handHtml = (extra = {}) => handOverHtml({ lobby: { code: "ABCD", target: 6, seats: [0, 1, 2].map((i) => ({ kind: "human", name: `p${i}` })), ready: [], readyNeeded: 1 }, over, seat: 0, ...extra });
const css = (f) => readFileSync(new URL(`../client/${f}`, import.meta.url), "utf8");
const style = css("style.css"), mobile = css("mobile.css"), skins = css("skins.css");

test("patio body: the pavers scroll with the floor, the porch light is one still layer behind everything that takes no taps", () => {
  const body = style.match(/\nbody \{ background: ([^}]*)\}/)[1];
  assert.match(body, /url\(\/skins\/pavers\.svg\)/);
  assert.match(body, /position: relative/, "the floor's props are placed from the body");
  assert.doesNotMatch(body, /fixed/, "pavers and props must scroll together");
  const light = style.match(/\n(\S+ body::after) \{([^}]*)\}/);
  assert.equal(light[1], "html:not([data-skin]) body::after", "Patio only: no skin wears its light");
  for (const rule of [/position: fixed/, /z-index: -1/, /pointer-events: none/]) assert.match(light[2], rule);
});

test("patio body: a phone gets the angled pavers, whose rows never run along the screen's edge", () => {
  assert.match(style, /@media \(max-width: 860px\) \{ body \{ background-image: url\(\/skins\/pavers-phone\.svg\)/);
  assert.match(css("skins/pavers-phone.svg"), /rotate\(-18\.4349\)/); // atan(1/3): the angle at which the square repeats without a seam
});

test("floor: pinned to the top and at most one screen tall, never taller than the body", () => {
  const m = style.match(/\.floor \{ ([^}]*) \}/)[1];
  assert.match(m, /position: absolute/);
  assert.match(m, /inset: 0 0 auto/);
  assert.match(m, /height: min\(100%, 100vh\)/);
  assert.match(m, /overflow: hidden/);
  assert.doesNotMatch(m, /bottom:/);
});

test("skins hide the floor outright, so the floor rules cannot leak into them", () => {
  assert.match(skins, /\[data-skin\] \.floor, \[data-skin\] \.mess \{ display: none; \}/);
});

test("review screen: site header / code chip hidden with no media query; popup rules are not fenced to narrow widths", () => {
  assert.match(mobile, /\nbody:has\(\.rvscreen:not\(\.out\)\) header\.top, #screen:has\(\.rvscreen:not\(\.out\)\) > \.topmeta \{ opacity: 0; visibility: hidden;/);
  assert.doesNotMatch(mobile, /@media \(max-width: 1099px\) \{ body:has\(\.rvscreen\)/);
  assert.match(mobile, /\nbody:has\(\.rvscreen\) \{ overflow: hidden; \}/);
});

test("hand over while reviewing: bar has Back (data-act=review) and Ready; summary is inert; not reviewing = no screen, no inert", () => {
  const on = handHtml({ reviewing: true });
  assert.match(on, /<section class="rvscreen"[^>]*>.*?<button[^>]*class="btn ghost rvback"[^>]*data-act="review"/s);
  assert.match(on, /<section class="panel" inert>/);
  assert.match(on, /<div class="rvbar">.*data-act="nextHand"/s);
  const off = handHtml({ reviewing: false });
  assert.doesNotMatch(off, /rvscreen|inert|overgrid reveal reviewing/);
});

test("hand over: no matchMedia dependency left (works where matchMedia is absent or throws)", () => {
  const saved = globalThis.matchMedia;
  try {
    globalThis.matchMedia = () => { throw new Error("must not be called"); };
    assert.match(handHtml({ reviewing: true }), /inert/);
  } finally { globalThis.matchMedia = saved; }
});

// An iPhone doesn't paint the body's own background while a screen change runs, so a floor drawn only there blinks out.
test("page change: every theme that paints a picture on the body has it on a layer of its own too", () => {
  const all = [style, css("skins.css")].join("\n").replace(/\/\*[^]*?\*\//g, "");
  const themes = [...all.matchAll(/([^{};]*\bbody)\s*\{([^}]*)\}/g)].filter((m) => /background[^;]*(gradient|url)\(/.test(m[2])).map((m) => m[1].match(/data-skin="(\w+)"/)?.[1] ?? "patio");
  assert.deepEqual([...new Set(themes)].sort(), ["notebook", "patio"]);
  assert.match(style, /:is\(html:not\(\[data-skin\]\), \[data-skin="notebook"\]\) body::before \{[^}]*position: absolute; inset: 0; z-index: -2;[^}]*background: inherit;/);
});
