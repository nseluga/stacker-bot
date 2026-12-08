// QA edge cases for the match-over tidy (render.js handOverHtml) and the hello `build` id (server).
import assert from "node:assert/strict";
import { test } from "node:test";
import { register } from "node:module";
import { readFileSync } from "node:fs";

register("./qa-ui-hooks.mjs", import.meta.url);
const { handOverHtml } = await import("../client/render.js");

const seats = [0, 1, 2, 3].map((i) => ({ kind: "human", name: `p${i}` }));
const lobby = (o = {}) => ({ code: "ABCD", target: 6, seats, ready: [], readyNeeded: 1, ...o });
const won = { record: {}, points: [2, 1, 0, 0], scores: [7, 3, 1, 0], matchWinner: 0, ratings: null };

// catches: a spectator (no seat) or a rated-flag-less lobby growing a stamp it shouldn't.
test("casual stamp: only for a seated player on a table that says rated:false", () => {
  assert.match(handOverHtml({ lobby: lobby({ rated: false }), over: won, seat: 2 }), /elostamp casual/);
  assert.doesNotMatch(handOverHtml({ lobby: lobby({ rated: false }), over: won, seat: null }), /elostamp/, "spectator");
  assert.doesNotMatch(handOverHtml({ lobby: lobby(), over: won, seat: 2 }), /elostamp/, "rated flag absent: no guess");
  // winner or loser, the casual stamp is the same and carries no number
  assert.doesNotMatch(handOverHtml({ lobby: lobby({ rated: false }), over: won, seat: 0 }), /elostamp casual[^>]*><b>[+\-\d]/);
});

// catches: a rated table's stamp turning into "Casual", or a zero change losing its stamp.
test("rated stamp wins over casual; +0 still stamps; negative shows its sign", () => {
  const rated = (change, rating) => handOverHtml({ lobby: lobby({ rated: true }), over: { ...won, ratings: [null, { change, rating }, null, null] }, seat: 1 });
  assert.doesNotMatch(rated(12, 1012), /casual/);
  assert.match(rated(12, 1012), /elostamp up"[^>]*><b>\+12<\/b><span>rating 1012/);
  assert.match(rated(-9, 991), /elostamp down"[^>]*><b>[-−]9<\/b>/);
  assert.match(rated(0, 1000), /elostamp "[^>]*><b>[+±]?0<\/b>/);
});

// catches: the filler lines surviving on a match end, or the hand-end sentence losing its explainer / one-point case.
test("filler lines: gone at match end, present at hand end (with and without a second place)", () => {
  const m = handOverHtml({ lobby: lobby({ rated: false }), over: won, seat: 0, handScores: [60] });
  assert.doesNotMatch(m, /First to|Good game|went out first|hand ends as soon|scoring/);
  const hand = (points) => handOverHtml({ lobby: lobby(), over: { ...won, matchWinner: null, points, scores: [3, 2, 0, 0] }, seat: 3 });
  assert.match(hand([2, 1, 0, 0]), /p0 went out first \(\+2\), p1 second \(\+1\)\. Everyone else scores 0\. The hand ends as soon as two players are out\./);
  assert.match(hand([2, 0, 0, 0]), /went out first \(\+2\)\. Everyone else/);
  assert.doesNotMatch(hand([2, 0, 0, 0]), /second \(\+1\)/);
  assert.match(hand([2, 1, 0, 0]), /Nobody has reached 6 yet\./);
  // tied at the top keeps its hint on a hand end
  const tied = handOverHtml({ lobby: lobby(), over: { ...won, matchWinner: null, points: [2, 1, 0, 0], scores: [6, 6, 0, 0] }, seat: 3 });
  assert.match(tied, /Tied at the top/);
});

// catches: the stat missing/duplicated, a rounding drift, "1 hands", or an empty stat shown with no hands played.
test("average hand score stat: label, number, singular/plural, absent without hands or at hand end", () => {
  const avg = (hs, over = won) => handOverHtml({ lobby: lobby({ rated: false }), over, seat: 1, handScores: hs });
  assert.match(avg([71]), /<span class="kick">Average hand score<\/span><b>71<\/b><small>\/100 over 1 hand<\/small>/);
  assert.match(avg([50, 51]), /<b>51<\/b><small>\/100 over 2 hands<\/small>/); // 50.5 rounds up
  assert.match(avg([0, 0, 0]), /<b>0<\/b><small>\/100 over 3 hands/);
  assert.equal((avg([1, 2, 3]).match(/avgstat/g) || []).length, 1);
  assert.doesNotMatch(avg([]), /avgstat|Average hand score/);
  assert.doesNotMatch(avg([40, 60], { ...won, matchWinner: null }), /avgstat/);
  assert.doesNotMatch(avg([40, 60]), /Your average/);
});

// catches: a name with markup breaking out of the hand-end sentence.
test("hand-end scoring line escapes player names", () => {
  const evil = [{ kind: "human", name: "<img src=x onerror=1>" }, ...seats.slice(1)];
  const h = handOverHtml({ lobby: lobby({ seats: evil }), over: { ...won, matchWinner: null, points: [2, 1, 0, 0], scores: [2, 1, 0, 0] }, seat: 3 });
  assert.doesNotMatch(h, /<img src=x/);
});

// catches: the reload being able to fire inside the iOS app or on the very first hello (a loop), checked on the source
// since app.js needs a browser. The behaviour itself is driven in a real browser.
test("app.js build check: reload only after a previously seen, different build, never in the app", () => {
  const src = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
  assert.match(src, /if \(S\.build && S\.build !== m\.build && !inApp\(\)\) return void location\.reload\(\);\s*\n\s*S\.build = m\.build;/);
});
