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
