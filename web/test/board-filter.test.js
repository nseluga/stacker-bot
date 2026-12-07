// Leaderboard default: only players with 5+ rated matches; `all` shows everyone. Filtered before the row cap.
import assert from "node:assert/strict";
import { test } from "node:test";

import { openLeaderboard } from "../server/leaderboard.js";

const p = (id) => ({ id, name: id.toUpperCase(), bot: false });
// catches: the filter missing, off by one at exactly 5, or applied after the cap (a 5+ player crowded out).
test("board: minMatches hides players under it, keeps exactly 5, and filters before the limit", () => {
  const board = openLeaderboard(null);
  // vet plays 5 matches and loses them all (low rating); new players each win 1 match (higher ratings).
  for (let k = 0; k < 5; k++) board.record({ rated: true, numPlayers: 4, target: 6, players: [p(`n${k}`), p("vet"), p(`m${k}`), p(`o${k}`)], scores: [6, 0, 1, 1] });
  assert.equal(board.top(null).length, 16);
  assert.deepEqual(board.top(null, 100, 5).map((r) => r.name), ["VET"]);
  assert.deepEqual(board.top(null, 1, 5).map((r) => r.name), ["VET"], "the cap must not crowd out the 5+ player");
  assert.ok(board.top(null, 1)[0].name !== "VET", "unfiltered, a newcomer outranks vet");
});
