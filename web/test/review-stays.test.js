// An open hand review keeps its place while the hand-over screen redraws under it (the host leaving
// sends a fresh `lobby`, which redraws the screen). Before keepReview each redraw remounted the review at move 1.
import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

register("./qa-ui-hooks.mjs", import.meta.url);
const { keepReview } = await import("../client/render.js");

// The bit of DOM keepReview touches: each redraw makes a new #review; replaceWith puts another node in its place.
function screen() {
  const s = { review: null, draw: () => (s.review = { replaceWith: (n) => (s.review = n) }) };
  return s;
}
// What app.js does on every render of the hand-over screen with the review open.
function render(s, record, mounts) {
  const open = s.review;
  s.draw();
  keepReview(open, s.review, JSON.stringify(record), (el) => mounts.push(el));
}

test("review: redraws for the same hand keep the mounted review; a new hand mounts a fresh one", () => {
  const s = screen(), mounts = [];
  const hand1 = { history: [{ seat: 0, action: [3] }] };
  render(s, hand1, mounts);
  const mounted = s.review;
  mounted.at = 6; // the player stepped to move 6
  render(s, hand1, mounts); // the host left: a new lobby message redraws the screen
  render(s, structuredClone(hand1), mounts); // a rejoin resends the same handOver as a new object
  assert.equal(mounts.length, 1);
  assert.equal(s.review, mounted);
  assert.equal(s.review.at, 6);
  render(s, { history: [{ seat: 1, action: [4] }] }, mounts);
  assert.equal(mounts.length, 2);
  assert.notEqual(s.review, mounted);
});
