// How to play also leads to the tutorial and practice, except while you hold a seat (startTutorial would refuse: one table at a time).
import assert from "node:assert/strict";
import { test } from "node:test";
import { register } from "node:module";

register("./qa-ui-hooks.mjs", import.meta.url);
const { homeHtml, howtoHtml } = await import("../client/render.js");

const links = (html) => [...html.matchAll(/<div class="learn">[\s\S]*?<\/div>/g)].flatMap((m) => [...m[0].matchAll(/href="([^"]*)"/g)].map((a) => a[1]));

test("How to play is one tap from home, and leads on to Tutorial and Practice unless you hold a seat", () => {
  assert.match(homeHtml({ err: {} }), /<a class="ptile" href="#howto">/);
  assert.deepEqual(links(howtoHtml(0)), ["#tutorial", "#scenario="]);
  assert.deepEqual(links(howtoHtml(0, "howto", true)), []);
  assert.deepEqual(links(howtoHtml(0, "ratings")), []);
});
