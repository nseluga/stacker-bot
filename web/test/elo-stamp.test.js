// The match-over rating stamp (render.js handOverHtml).
import assert from "node:assert/strict";
import { test } from "node:test";
import { register } from "node:module";

register("./qa-ui-hooks.mjs", import.meta.url);
const { handOverHtml } = await import("../client/render.js");

// catches: the rating stamp missing on a rated match end, shown on an unrated one or mid-match, or showing someone else's change.
test("match over: your rating change as a stamp, only on a rated match end", async () => {
  const lobby = { code: "ABCD", target: 6, seats: [0, 1, 2].map((i) => ({ kind: "human", name: `p${i}` })), ready: [], readyNeeded: 1 };
  const base = { record: {}, points: [2, 1, 0], scores: [6, 3, 1], matchWinner: 0 };
  const html = (over, seat) => handOverHtml({ lobby, over: { ...base, ...over }, seat });
  const rated = html({ ratings: [{ change: 7, rating: 1007 }, { change: -2, rating: 998 }, { change: -5, rating: 995 }] }, 1);
  assert.match(rated, /class="elostamp down"[^>]*><b>−2<\/b><span>rating 998<\/span>/);
  assert.match(html({ ratings: [{ change: 7, rating: 1007 }, {}, {}] }, 0), /elostamp up"[^>]*><b>\+7</);
  assert.doesNotMatch(html({ ratings: null }, 0), /elostamp/);
  assert.doesNotMatch(html({ matchWinner: null, ratings: [{ change: 7, rating: 1007 }] }, 0), /elostamp/);
  assert.doesNotMatch(html({ ratings: [{ change: 7, rating: 1007 }] }, null), /elostamp/);
});

// catches: a casual match end showing nothing (players think the rating is missing), or the tidied panel still
// carrying "First to N. Good game." and the scoring explainer, or the average hand score losing its number.
test("match over: casual stamp on an unrated table, no filler lines, average hand score as a stat", async () => {
  const seats = [0, 1, 2].map((i) => ({ kind: "human", name: `p${i}` }));
  const over = { record: {}, points: [2, 1, 0], scores: [6, 3, 1], matchWinner: 0, ratings: null };
  const casual = handOverHtml({ lobby: { code: "ABCD", target: 6, seats, rated: false }, over, seat: 1, handScores: [50, 68] });
  assert.match(casual, /class="elostamp casual"[^>]*><b>Casual<\/b><span>not rated<\/span>/);
  assert.doesNotMatch(casual, /Good game|went out first/);
  assert.match(casual, /class="avgstat"><span class="kick">Average hand score<\/span><b>59<\/b><small>\/100 over 2 hands<\/small>/);
  // A rated table whose ratings didn't arrive shows no stamp rather than a wrong "casual"; a hand end has no stamp.
  assert.doesNotMatch(handOverHtml({ lobby: { code: "ABCD", target: 6, seats, rated: true }, over, seat: 1 }), /elostamp/);
  const hand = handOverHtml({ lobby: { code: "ABCD", target: 6, seats, rated: false, ready: [], readyNeeded: 1 }, over: { ...over, matchWinner: null, scores: [2, 1, 0] }, seat: 1 });
  assert.doesNotMatch(hand, /went out first/);
  assert.doesNotMatch(hand, /elostamp/);
});

// catches: a placement match end showing "±0", "null" or the rating, or the 5th one not revealing the rank.
test("match over: a placement match counts up, and the 5th reveals the rank", () => {
  const lobby = { code: "ABCD", target: 6, seats: [0, 1, 2].map((i) => ({ kind: "human", name: `p${i}` })), rated: true };
  const html = (mine) => handOverHtml({ lobby, over: { record: {}, points: [2, 1, 0], scores: [6, 3, 1], matchWinner: 0, ratings: [mine, {}, {}] }, seat: 0 });
  assert.match(html({ change: null, rating: null, placed: 2 }), /class="elostamp casual" role="status"><b>Placement<\/b><span>match 2 of 5<\/span>/);
  assert.match(html({ change: null, rating: 1082, placed: 5 }), /class="elostamp casual up" role="status"><b>Gold III<\/b><span>your rank · rating 1082<\/span>/);
});
