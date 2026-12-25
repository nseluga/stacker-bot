// The full leaderboard: 25 rows a page, real place numbers, pager state, and the server's 100-row cap.
import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

import { openLeaderboard } from "../server/leaderboard.js";

register("./qa-ui-hooks.mjs", import.meta.url); // client imports "/engine/..."
const { boardHtml } = await import("../client/render.js");

const rows = (n) => Array.from({ length: n }, (_, i) => ({ name: `P${i + 1}`, rating: 2000 - i, matches: 9, wins: 3 }));
const places = (html) => [...html.matchAll(/<tr class="[^"]*"><td class="num">(\d+)<\/td>/g)].map((m) => Number(m[1]));
const range = (a, b) => Array.from({ length: b - a + 1 }, (_, i) => a + i);
const pager = (html) => ({
  label: html.match(/aria-live="polite">([^<]*)</)?.[1],
  prevOff: /aria-label="Previous 25 players" disabled/.test(html),
  nextOff: /aria-label="Next 25 players" disabled/.test(html),
});

// catches: an off-by-one at a page edge, place numbers restarting at 1, a pager on a list that fits.
test("board paging: 0, 1, 25, 26 and 100 players", () => {
  for (const [n, page, want, label] of [[0, 0, [], undefined], [1, 0, [1, 1], undefined], [25, 0, [1, 25], undefined],
    [26, 0, [1, 25], "1 of 2"], [26, 1, [26, 26], "2 of 2"], [100, 0, [1, 25], "1 of 4"], [100, 1, [26, 50], "2 of 4"], [100, 3, [76, 100], "4 of 4"]]) {
    const html = boardHtml(rows(n), false, undefined, null, page);
    assert.deepEqual(places(html), want.length ? range(...want) : [], `${n} rows, page ${page}`);
    assert.equal(pager(html).label, label, `${n} rows, page ${page}`);
  }
  assert.deepEqual(pager(boardHtml(rows(100), false, undefined, null, 0)), { label: "1 of 4", prevOff: true, nextOff: false });
  assert.deepEqual(pager(boardHtml(rows(100), false, undefined, null, 3)), { label: "4 of 4", prevOff: false, nextOff: true });
});

// catches: a page number left over after the list shrinks showing an empty table.
test("board paging: a page past the end shows the last page", () => {
  assert.deepEqual(places(boardHtml(rows(30), false, undefined, null, 3)), range(26, 30));
  assert.deepEqual(places(boardHtml(rows(10), false, undefined, null, 3)), range(1, 10));
  assert.doesNotMatch(boardHtml(rows(0), false, undefined, null, 3), /<tr|class="pager"/);
  assert.match(boardHtml(undefined, false, undefined, null, 3), /Loading/);
});

// catches: the removed "Back to ranks" link coming back.
test("board: no Back to ranks link", () => {
  assert.doesNotMatch(boardHtml(rows(30)), /Back to ranks|class="back/i);
});

// catches: the server sending more than 100 rows when asked for 100.
test("board: at most 100 rows leave the server", () => {
  const board = openLeaderboard(null);
  const p = (id) => ({ id, name: id, bot: false });
  for (let k = 0; k < 30; k++) board.record({ rated: true, numPlayers: 4, target: 6, players: [p(`a${k}`), p(`b${k}`), p(`c${k}`), p(`d${k}`)], scores: [6, 0, 1, 1] });
  assert.equal(board.top("a0", 100, 0).length, 100);
});
