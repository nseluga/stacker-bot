// Review view: the repeated "seat to act" panel (.rv-actor / .rv-on) is gone for good; the seats grid keeps the mark.
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { test } from "node:test";

const client = new URL("../client/", import.meta.url);
const read = (f) => readFileSync(new URL(f, client), "utf8");

test("no client file mentions rv-actor or rv-on", () => {
  for (const f of readdirSync(client).filter((n) => /\.(js|css|html)$/.test(n))) {
    assert.doesNotMatch(read(f), /\brv-actor\b|\brv-on\b/, f);
  }
});

test("review.js still marks the acting seat in the seats grid, and .rv-net holds only the bot panel", () => {
  const js = read("review.js");
  assert.match(js, /marks\.push\(`<b class="rv-turn">to act<\/b>`\)/, "seats grid keeps its to-act mark");
  assert.equal((js.match(/class="rv-turn"/g) ?? []).length, 1, "the to-act mark is rendered in exactly one place");
  assert.match(js, /<div class="rv-net"><\/div><\/div><div class="rv-main">/, "rv-net is the last child of .rv-side");
  assert.doesNotMatch(js, /Table: \$\{/, "no second 'Table:' row");
});

test("extras.css keeps the rv-net / rv-controls ordering rules", () => {
  const css = read("extras.css");
  assert.match(css, /\.rv-controls \{ order: 0; \} \.rv-main > \* \{ order: 1; \} \.rv-net \{ order: 3; \}/);
});
