// QA edge cases for the absolute value score (leaderboard valueOf, backfill lines, profile row html).
import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";
import { mkdtempSync, writeFileSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import WebSocket from "ws";
import { startServer } from "../server/index.js";
import { openLeaderboard } from "../server/leaderboard.js";
register("./qa-ui-hooks.mjs", import.meta.url);
const { profileHtml } = await import("../client/render.js");
const tmp = () => path.join(mkdtempSync(path.join(tmpdir(), "value-qa-")), "r.jsonl");
const feed = (b, id, n, lost, range) => { for (let i = 0; i < n; i++) b.pick(id, "net", lost === 0, lost, range); };

// catches: off-by-one at the 100-choice line, and the score depending on other players.
test("value edges: exactly 100 scores, 99 does not, lone player scores, score ignores others", () => {
  const b = openLeaderboard(null);
  feed(b, "solo", 100, 0.25, 1);
  assert.equal(b.profile("solo").value.score, 45, "no other players needed");
  feed(b, "x", 99, 0, 1);
  assert.equal(b.profile("x").value.score, null);
  b.pick("x", "net", true, 0, 1);
  assert.equal(b.profile("x").value.score, 100);
  feed(b, "bot:z", 50, 9, 9);
  assert.equal(b.profile("solo").value.score, 45, "a bot's/anyone's play does not move it");
});

// catches: 100 live picks missing range (old lines) counting, and live pick() without range writing a half line.
test("value edges: pick() without lost/range writes picks-only; with lost but NaN range is picks-only on replay", () => {
  const f = tmp();
  const b = openLeaderboard(f);
  feed(b, "a", 105, undefined, undefined);
  for (let i = 0; i < 105; i++) b.pick("n", "net", false, 0.3, NaN);
  const raw = readFileSync(f, "utf8").trim().split("\n").map(JSON.parse);
  assert.ok(raw.filter((l) => l.id === "a").every((l) => !("lost" in l) && !("range" in l)));
  assert.ok(raw.some((l) => l.id === "n" && l.range === null), "NaN range serializes to null");
  const r = openLeaderboard(f);
  assert.equal(r.profile("a").value.moves, 0);
  assert.equal(r.profile("n").value.moves, 0, "live and replayed agree: null range is not a choice");
  assert.equal(b.profile("n").value.moves, 0, "live state agrees with replay");
  assert.equal(r.profile("a").picks.moves, 105);
});

// catches: rounding of the score at .5 and of lost to 3 decimals.
test("value edges: rounding", () => {
  const b = openLeaderboard(null);
  feed(b, "h", 100, 0.125, 1); // 79.2 -> 79
  assert.equal(b.profile("h").value.score, 79);
  assert.equal(b.profile("h").value.lost, 0.125);
  feed(b, "t", 100, 1 / 3, 1);
  assert.equal(b.profile("t").value.lost, 0.333);
});

// catches: a backfill line for an id with live picks double counting, a replay of backfill alone, and a flat range.
test("value edges: backfill line alone and a flat range", () => {
  const f = tmp();
  writeFileSync(f, [
    { type: "value", id: "bf", moves: 100, lost: 5, range: 50 },
    { type: "value", id: "bf", moves: 100, lost: 5, range: 50 },
    { type: "value", id: "tiny", moves: 3, lost: 1, range: 2 },
    { type: "value", id: "zero", moves: 100, lost: 0, range: 0 },
  ].map((l) => JSON.stringify(l)).join("\n") + "\n");
  const b = openLeaderboard(f);
  assert.deepEqual(b.profile("bf").value, { moves: 200, lost: 0.05, score: 86, min: 100 }, "two lines add");
  assert.equal(b.profile("tiny").value.score, null);
  assert.equal(b.profile("zero").value.score, 100);
});

// catches: popover wiring (button targets the popover id; Got it hides it), the locked row, and 0-choice profiles / bots.
test("value edges: profile html wiring", () => {
  const base = { name: "Me", named: true, played: 1, matches: 1, recent: [], rated: { matches: 0, wins: 0 }, picks: { moves: 0, best: 0 } };
  const h = profileHtml({ ...base, value: { moves: 0, lost: null, score: null, min: 100 } }, "p");
  assert.match(h, /popovertarget="vhelp"/);
  assert.match(h, /popovertarget="vhelp" popovertargetaction="hide">Got it</);
  assert.equal([...h.matchAll(/id="vhelp"/g)].length, 1);
  assert.match(h, /Value score shows after 100 more choices\./);
  assert.match(h, /<b>—<\/b><span>Given up a choice/);
  assert.match(h, /<b>0<\/b><span>Choices/);
  assert.match(profileHtml({ ...base, value: { moves: 100, lost: 0, score: 100, min: 100 } }, "p"), /<b>100<small>\/100<\/small>/);
  assert.doesNotMatch(profileHtml({ ...base, value: { moves: 100, lost: 0, score: 100, min: 100 } }, "p"), /Value score shows after/);
  assert.doesNotMatch(profileHtml({ ...base, bot: true, value: null }, "p"), /vhelp|Value score/);
  assert.match(profileHtml({ ...base, value: { moves: 99, lost: 0.1, score: null, min: 100 } }, "p"), /shows after 1 more choice\.<\/p>/);
});

// catches (found in the browser): `.pstats div { display: grid }` and `.pstats span` label styling reach a popover nested
// inside the stat row, so it never hides when closed and its text renders as uppercase micro-labels.
test("value edges: popover is not nested inside the .pstats row", () => {
  const h = profileHtml({ name: "Me", named: true, recent: [], rated: { matches: 0, wins: 0 }, picks: { moves: 0, best: 0 }, value: { moves: 130, lost: 0.1, score: 90, min: 100 } }, "p");
  const row = h.slice(h.indexOf('<div class="pstats vstats">'));
  const depthAtPopover = (() => { let d = 0; for (const m of row.slice(0, row.indexOf('<div id="vhelp"')).matchAll(/<(\/?)div\b/g)) d += m[1] ? -1 : 1; return d; })();
  assert.equal(depthAtPopover, 0, "id=vhelp must come after the .pstats row has closed (it sits inside it: .pstats div { display: grid } defeats [popover]:not(:popover-open) { display: none })");
});

// catches: the two marks drifting (greedy not 0, v0.1 not 100), a -0 or unclamped score, and rounding instead of flooring.
test("value edges: the scale's marks, both clamps and rounding between them", () => {
  const b = openLeaderboard(null);
  const scoreAtKept = (id, kept) => (feed(b, id, 100, 1 - kept, 1), b.profile(id).value.score);
  for (const [kept, score] of [[0, 0], [0.58, 0], [0.589, 0], [0.5908, 0], [0.5910, 1], [0.7695, 50], [0.9481, 99], [0.9483, 100], [0.95, 100], [1, 100]])
    assert.ok(Object.is(scoreAtKept("k" + kept, kept), score), `kept ${kept} -> ${b.profile("k" + kept).value.score}, want ${score}`);
});

// catches: the server handing the leaderboard the wrong grader list, so v0.1's grades leak into (or replace) v1.0's.
test("value edges: the server counts only specialist-v1.0 grades from results.jsonl, live picks add up the same on replay", async () => {
  const f = tmp();
  const line = (o) => JSON.stringify(o) + "\n";
  writeFileSync(f, line({ type: "value", id: "pid-mix-0001", moves: 500, lost: 0, range: 500 }) // untagged: v0.1's
    + line({ type: "pick", id: "pid-mix-0001", agent: "specialist-v0.1", best: true, lost: 0, range: 1 })
    + line({ type: "value", id: "pid-mix-0001", agent: "specialist-v1.0", moves: 99, lost: 20, range: 99 }));
  const b = openLeaderboard(f, [], {}, 1, Date.now, ["specialist-v1.0"]);
  assert.equal(b.profile("pid-mix-0001").value.score, null, "99 v1.0 choices, however many v0.1 ones");
  b.pick("pid-mix-0001", "specialist-v1.0", false, 0.7 / 3, 1.1); // the 100th, live
  const live = b.profile("pid-mix-0001").value;
  assert.equal(live.score, 58); // kept 1 - 20.2333/100.1 = 0.79787
  const server = await startServer({ resultsFile: f });
  try {
    const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
    const got = new Promise((res) => ws.on("message", (d) => { const m = JSON.parse(d); if (m.type === "profile") res(m); }));
    await new Promise((res) => ws.once("open", res));
    ws.send(JSON.stringify({ type: "profile", pid: "pid-mix-0001" }));
    assert.deepEqual((await got).value, live);
    ws.close();
  } finally {
    await server.close();
  }
});
