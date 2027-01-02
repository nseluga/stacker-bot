// Season 3's rating rule at its edges (leaderboard.js, rateElo): the exact rollover instant, and lost seats, ties,
// deleted accounts and a bot in several seats across a restart.
import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { test } from "node:test";

import { seasonEndAfter } from "../client/cosmetics.js";
import { openLeaderboard } from "../server/leaderboard.js";

const human = (id) => ({ id, name: id, bot: false });
const bot = { id: "bot:x", name: "x", bot: true };
const match = (players, scores, lost) => ({ rated: true, numPlayers: 4, target: 6, players, scores, ...(lost && { lost }) });

// catches: the new rule starting a moment early or late, or not at midnight Pacific on Jan 1 2027.
test("elo rollover: the last millisecond of 2026 Pacific is fixed points, midnight is Elo from 1000", () => {
  let t = Date.UTC(2026, 11, 8);
  const lb = openLeaderboard(null, [], {}, 2, () => t);
  const end = Date.UTC(2027, 0, 1, 8);
  assert.equal(seasonEndAfter(t), end);
  const m = match(["a", "b", "c", "d"].map(human), [6, 4, 2, 0]);
  t = end - 1;
  assert.deepEqual([lb.record(m)[0].change, lb.season], [6, 2]);
  t = end;
  assert.deepEqual([lb.record(m)[0], lb.season], [{ change: null, rating: null, placed: 1 }, 3]);
});

// catches: a lost seat winning rating on its score, a replay that forgets n for a deleted: account (or counts a bot's
// seats once), and a restart that moves anyone.
test("elo: lost seats, ties, deleted: ids and a bot in two seats replay to the same ratings", () => {
  const file = path.join(mkdtempSync(path.join(tmpdir(), "elo-")), "results.jsonl");
  const t = Date.UTC(2027, 0, 5);
  const open = () => openLeaderboard(file, [], {}, 3, () => t);
  const lb = open();
  const table = [human("a"), human("deleted:1"), bot, bot];
  for (let i = 0; i < 5; i++) lb.record(match(table, [2, 2, 2, 2])); // placement
  const lostWinner = lb.record(match(table, [6, 4, 2, 2], [0]));
  assert.ok(lostWinner[0].change < 0, "a lost seat ranks last whatever its score");
  assert.equal(lostWinner[2].change, lostWinner[3].change); // both seats report the one bot's summed change
  for (let i = 0; i < 30; i++) lb.record(match(table, i % 2 ? [6, 6, 2, 2] : [2, 6, 2, 2], i % 3 ? [] : [1]));
  const again = open();
  assert.deepEqual(again.top(null), lb.top(null));
  assert.deepEqual(again.record(match(table, [6, 4, 2, 0])), lb.record(match(table, [6, 4, 2, 0])));
  assert.ok(!again.top(null).some((r) => r.name === "deleted:1"));
});
