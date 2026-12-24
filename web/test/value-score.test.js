// Value score: 100 × (1 − Q given up ÷ the best-to-worst Q gap), summed over a person's scored choices.
import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { openLeaderboard } from "../server/leaderboard.js";
register("./qa-ui-hooks.mjs", import.meta.url); // client imports "/engine/..."
const { profileHtml } = await import("../client/render.js");

const feed = (board, id, n, lost, range) => { for (let i = 0; i < n; i++) board.pick(id, "net", lost === 0, lost, range); };

// catches: the scale running the wrong way, averaging per-choice ratios instead of summing the gaps, scoring before
// 20 choices, a restart losing it, and someone else's play moving your score (it is no longer a percentile).
test("value score: share of the best-to-worst gap kept, summed over choices", () => {
  const file = path.join(mkdtempSync(path.join(tmpdir(), "value-")), "r.jsonl");
  const board = openLeaderboard(file);
  feed(board, "best", 20, 0, 1);
  feed(board, "worst", 20, 2, 2);
  feed(board, "mixed", 10, 0, 1);
  feed(board, "mixed", 10, 3, 3); // gave up 30 of 40 possible: 25, not the per-choice average 50
  feed(board, "new", 19, 0, 1);
  assert.deepEqual(board.profile("best").value, { moves: 20, lost: 0, score: 100, min: 20 });
  assert.equal(board.profile("worst").value.score, 0);
  assert.deepEqual(board.profile("mixed").value, { moves: 20, lost: 1.5, score: 25, min: 20 });
  assert.equal(board.profile("new").value.score, null, "19 choices: not yet");
  feed(board, "half", 20, 0.5, 1);
  assert.equal(board.profile("half").value.score, 50);
  assert.equal(board.profile("mixed").value.score, 25, "others' play leaves it alone");
  assert.deepEqual(openLeaderboard(file).profile("mixed").value, board.profile("mixed").value, "replayed from the file");
});

// catches: old pick lines (no lost, or lost without range) counting toward value, backfill lines not adding in,
// bad numbers corrupting the sums, lost above its range scoring below 0, and all-equal choices dividing by zero.
test("value score: old lines, backfill lines, clamps", () => {
  const file = path.join(mkdtempSync(path.join(tmpdir(), "value-raw-")), "r.jsonl");
  const pick = (id, extra) => JSON.stringify({ type: "pick", id, agent: "net", best: false, ...extra });
  const lines = [
    pick("p", {}), pick("p", { lost: 0.4 }), // before range was logged: picks only
    JSON.stringify({ type: "value", id: "p", moves: 18, lost: 3, range: 12 }),
    pick("p", { lost: 1, range: 2 }), pick("p", { lost: -1, range: 2 }), // negative clamps to 0
    pick("p", { lost: "1", range: 2 }), pick("p", { lost: 1, range: null }), pick("p", { lost: 1, range: -1 }),
    pick("over", { lost: 5, range: 1 }),
  ];
  for (let i = 0; i < 19; i++) lines.push(pick("over", { lost: 1, range: 1 }), pick("flat", { lost: 0, range: 0 }));
  lines.push(pick("flat", { lost: 0, range: 0 }));
  writeFileSync(file, lines.join("\n") + "\n");
  const b = openLeaderboard(file);
  assert.deepEqual(b.profile("p").value, { moves: 20, lost: 0.2, score: 75, min: 20 }, "18 backfilled + 2 live: 4 given up of 16");
  assert.equal(b.profile("p").picks.moves, 7, "every pick line still counts for picks");
  assert.equal(b.profile("over").value.score, 0, "lost capped at its range");
  assert.equal(b.profile("flat").value.score, 100, "no gap anywhere: nothing given up");
});

// catches: a replaced net's grades still counting once a new net is served, value lines with no agent not reading as
// v0.1's, the new net's regrade not counting, and a rollback to v0.1 not getting its own grades back.
test("value score: only the served net's grades count", () => {
  const file = path.join(mkdtempSync(path.join(tmpdir(), "value-net-")), "r.jsonl");
  const old = "specialist-v0.1", now = "specialist-v1.0";
  writeFileSync(file, [
    { type: "value", id: "p", moves: 20, lost: 20, range: 20 }, // no agent: v0.1's
    { type: "pick", id: "p", agent: old, best: false, lost: 1, range: 1 },
    { type: "value", id: "p", agent: now, moves: 21, lost: 0, range: 21 },
  ].map((l) => JSON.stringify(l)).join("\n") + "\n");
  const open = (graders) => openLeaderboard(file, [], {}, 1, Date.now, graders);
  const b = open([now]);
  assert.deepEqual(b.profile("p").value, { moves: 21, lost: 0, score: 100, min: 20 });
  b.pick("p", now, false, 1, 1);
  assert.equal(b.profile("p").value.moves, 22, "live grades add to the regrade");
  assert.deepEqual(open([old]).profile("p").value, { moves: 21, lost: 1, score: 0, min: 20 }, "rolled back: v0.1's grades");
});

// catches: the old percentile copy or details disclosure coming back, the help popover missing, and the countdown.
test("value score: profile row, popover help, unlock countdown", () => {
  const base = { name: "Me", named: true, recent: [], rated: { matches: 0, wins: 0 }, picks: { moves: 5, best: 2 } };
  const shown = profileHtml({ ...base, value: { moves: 236, lost: 0.05, score: 42, min: 20 } }, "pid-x");
  assert.match(shown, /<div class="pstats vstats"><div><b>42<small>\/100<\/small><\/b><span>Value score <button class="vq" type="button" popovertarget="vhelp"/);
  assert.match(shown, /<div id="vhelp" class="panel vpop" popover><h3>Value score<\/h3>/);
  assert.match(shown, /<b>0\.05<\/b><span>Given up a choice<\/span>/);
  assert.match(shown, /<b>236<\/b><span>Choices<\/span>/);
  assert.doesNotMatch(shown, /<details class="vhelp"|other player|Value score shows after/);
  const locked = profileHtml({ ...base, value: { moves: 19, lost: 0.1, score: null, min: 20 } }, "pid-x");
  assert.match(locked, /<b>—<\/b><span>Value score/);
  assert.match(locked, /Value score shows after 1 more choice\./);
  assert.match(profileHtml({ ...base, value: null }, "pid-x"), /shows after 20 more choices\./);
});
