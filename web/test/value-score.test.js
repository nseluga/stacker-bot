// Value score: a person's average Q given up per choice, ranked against other people with enough scored choices.
import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { openLeaderboard } from "../server/leaderboard.js";
register("./qa-ui-hooks.mjs", import.meta.url); // client imports "/engine/..."
const { profileHtml } = await import("../client/render.js");

const feed = (board, id, n, lost) => { for (let i = 0; i < n; i++) board.pick(id, "net", lost === 0, lost); };

// catches: the percentile running the wrong way (giving up more should score lower), counting bots or the
// player themself in the ruler, scoring before 20 choices, old lines without lost being counted, a restart losing it.
test("value score: percentile of average EV lost among other people with 20+ choices", () => {
  const file = path.join(mkdtempSync(path.join(tmpdir(), "value-")), "r.jsonl");
  const board = openLeaderboard(file);
  board.pick("old", "net", true); // a line from before lost was logged: counts for picks, not for value
  feed(board, "a", 20, 0.1);
  feed(board, "b", 20, 0.3);
  feed(board, "c", 20, 0.5);
  feed(board, "d", 20, 0.3);
  feed(board, "bot:x", 40, 9); // bots never sit on the ruler
  feed(board, "new", 19, 0);
  assert.deepEqual(board.profile("a").value, { moves: 20, lost: 0.1, score: 100, min: 20, of: 3 });
  assert.equal(board.profile("c").value.score, 0);
  assert.equal(board.profile("b").value.score, 50, "one above, one tied (half), one below of three");
  assert.equal(board.profile("new").value.score, null, "19 choices: not yet");
  assert.equal(board.profile("new").value.of, 4);
  assert.deepEqual(board.profile("old").value, { moves: 0, lost: null, score: null, min: 20, of: 4 });
  assert.deepEqual(board.profile("old").picks, { moves: 1, best: 1 });
  assert.deepEqual(openLeaderboard(file).profile("b").value, board.profile("b").value, "replayed from the file");
});

// catches: a lone player getting a score against nobody.
test("value score: null with no one else to compare against", () => {
  const board = openLeaderboard(null);
  feed(board, "solo", 30, 0.2);
  assert.equal(board.profile("solo").value.score, null);
});

// catches: the profile still showing the old top-move rate, or the help line missing.
test("value score: profile shows the score, its help, and the unlock countdown", () => {
  const base = { name: "Me", named: true, recent: [], rated: { matches: 0, wins: 0 }, picks: { moves: 5, best: 2 } };
  const shown = profileHtml({ ...base, value: { moves: 25, lost: 0.123, score: 73, min: 20, of: 4 } }, "pid-x");
  assert.match(shown, /Value score <details[^]*<\/details> <b>73<\/b>\/100/);
  assert.match(shown, /<details class="vhelp"><summary aria-label="How value score works">\?<\/summary>/);
  assert.doesNotMatch(shown, /top move/);
  assert.match(profileHtml({ ...base, value: { moves: 19, lost: 0, score: null, min: 20, of: 4 } }, "pid-x"), /Value score <details[^]*<\/details>: unlocks after 1 more scored choice\./);
  assert.match(profileHtml({ ...base, value: { moves: 20, lost: 0, score: null, min: 20, of: 0 } }, "pid-x"), /no other players to compare with yet/);
});

// QA edge cases. catches: malformed/negative/NaN lost values corrupting the average, an all-tied field giving
// something other than 50, the 20-choice boundary being off by one,
// and a replayed raw file (hand-written lines, junk, bot lines) disagreeing with live state.
import { writeFileSync } from "node:fs";
test("value score (QA): bad lost values ignored or clamped, boundary at exactly 20, ties, raw replay", () => {
  const file = path.join(mkdtempSync(path.join(tmpdir(), "value-qa-")), "r.jsonl");
  const L = (id, lost) => JSON.stringify({ type: "pick", id, agent: "net", best: lost === 0, ...(lost !== undefined && { lost }) });
  const lines = [];
  for (let i = 0; i < 20; i++) lines.push(L("p1", 0.2), L("p2", 0.2), L("p3", 0.2)); // all tied
  for (let i = 0; i < 20; i++) lines.push(L("neg", -5)); // negative clamps to 0
  for (let i = 0; i < 25; i++) lines.push(JSON.stringify({ type: "pick", id: "junk", agent: "net", best: false, lost: i % 2 ? "0.5" : null })); // strings/null: picks only
  lines.push(JSON.stringify({ type: "pick", id: "junk", agent: "net", best: false, lost: null }));
  for (let i = 0; i < 20; i++) lines.push(JSON.stringify({ type: "pick", id: "bot:net", agent: "net", best: true, lost: 0 }));
  writeFileSync(file, lines.join("\n") + "\n");
  const b = openLeaderboard(file);
  // p1 vs {p2 tie, p3 tie, neg lower}: 0.5+0.5+0 of 3 -> 33
  assert.equal(b.profile("p1").value.score, 33);
  assert.equal(b.profile("p1").value.of, 3);
  assert.equal(b.profile("neg").value.lost, 0, "negative lost clamped to 0");
  assert.equal(b.profile("neg").value.score, 100);
  assert.equal(b.profile("junk").value.moves, 0, "non-number lost never counts");
  assert.equal(b.profile("junk").picks.moves, 26, "still counts as picks");
  assert.equal(b.profile("p1").value.of, 3, "bot not on the ruler");
  // exactly 20 is enough; 19 is not
  const live = openLeaderboard(null);
  feed(live, "x", 20, 0.5); feed(live, "y", 20, 0.1);
  assert.equal(live.profile("x").value.score, 0);
  const l2 = openLeaderboard(null);
  feed(l2, "x", 19, 0.5); feed(l2, "y", 20, 0.1);
  assert.equal(l2.profile("x").value.score, null);
  assert.equal(l2.profile("y").value.score, null, "only one other would be x with 19: nobody to compare");
  assert.equal(l2.profile("y").value.of, 0);
});

// QA finding: equal true averages built from different pick counts differ by float noise (20 x 0.3 vs 25 x 0.3),
// so "ties count half" would not hold without rounding the averages in valueOf.
test("value score (QA): equal averages over different counts tie", () => {
  const b = openLeaderboard(null);
  feed(b, "a", 20, 0.3); feed(b, "b", 25, 0.3); feed(b, "c", 20, 0.9);
  assert.equal(b.profile("a").value.score, 75, "c above (1) + b tied (0.5) of 2 = 75");
});
