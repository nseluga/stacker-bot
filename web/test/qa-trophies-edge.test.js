// QA: trophy case edges (leaderboard.js medals, render.js trophiesHtml/statsHtml).
import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { test } from "node:test";
import { register } from "node:module";

import { SEASON_DAYS, openLeaderboard } from "../server/leaderboard.js";

register("./qa-ui-hooks.mjs", import.meta.url);
const { profileHtml, homeHtml } = await import("../client/render.js");

const DAY = 86400000;
const m = (ids, scores) => ({ rated: true, numPlayers: ids.length, target: 6, players: ids.map((id) => ({ id, name: id.toUpperCase(), bot: false })), scores });
const roll = (lb, setT, n) => { setT(n * SEASON_DAYS * DAY); lb.roll(); };

test("medals: exactly 4 matches never medals, exactly 5 does (boundary)", () => {
  let t = 0;
  const lb = openLeaderboard(null, [], {}, 2, () => t);
  for (let i = 0; i < 4; i++) lb.record(m(["a", "b"], [6, 0]));
  lb.record(m(["c", "d"], [6, 0]));
  for (let i = 0; i < 4; i++) lb.record(m(["c", "d"], [6, 0]));
  t = SEASON_DAYS * DAY; lb.roll();
  assert.deepEqual(lb.profile("a").medals, [], "4 matches: none");
  assert.deepEqual(lb.profile("c").medals, [{ place: 1, season: 2 }], "5 matches: gold");
  assert.deepEqual(lb.profile("d").medals, [{ place: 2, season: 2 }]);
});

test("medals: only 2 qualifying players -> 2 medals; nobody qualifying -> none; earlier medals survive an empty season", () => {
  let t = 0;
  const lb = openLeaderboard(null, [], {}, 2, () => t);
  for (let i = 0; i < 5; i++) lb.record(m(["a", "b"], [6, 0]));
  t = SEASON_DAYS * DAY; lb.roll();
  t = 2 * SEASON_DAYS * DAY; lb.roll(); // season 3 empty
  t = 3 * SEASON_DAYS * DAY; lb.roll();
  assert.equal(lb.season, 5);
  assert.deepEqual(lb.profile("a").medals, [{ place: 1, season: 2 }]);
  assert.deepEqual(lb.profile("b").medals, [{ place: 2, season: 2 }]);
});

test("medals: rounded-rating tie at 3rd/4th gives exactly 3 medals, one per place, never a 4th", () => {
  let t = 0;
  const lb = openLeaderboard(null, [], {}, 2, () => t);
  for (let i = 0; i < 5; i++) lb.record(m(["a", "b", "c", "d", "e"], [3, 3, 3, 3, 3])); // all tie every match
  t = SEASON_DAYS * DAY; lb.roll();
  const all = ["a", "b", "c", "d", "e"].flatMap((i) => lb.profile(i).medals.map((x) => x.place));
  assert.deepEqual(all.sort(), [1, 2, 3]);
});

test("medals: a player's medal does not depend on later seasons' losses; places add up across 4 seasons", () => {
  let t = 0;
  const lb = openLeaderboard(null, [], {}, 2, () => t);
  for (let s = 0; s < 4; s++) {
    for (let i = 0; i < 5; i++) lb.record(m(["a", "b", "c"], s % 2 ? [0, 6, 4] : [6, 4, 0]));
    t = (s + 1) * SEASON_DAYS * DAY; lb.roll();
  }
  assert.deepEqual(lb.profile("a").medals.map((x) => [x.place, x.season]), [[1, 2], [3, 3], [1, 4], [3, 5]]);
});

test("medals: survive a restart (replayed from the file), unchanged and not doubled", () => {
  const file = path.join(mkdtempSync(path.join(tmpdir(), "trophy-")), "r.jsonl");
  let t = 0;
  const lb = openLeaderboard(file, [], {}, 2, () => t);
  for (let i = 0; i < 5; i++) lb.record(m(["a", "b", "c", "d"], [6, 4, 2, 0]));
  t = SEASON_DAYS * DAY; lb.roll();
  const before = ["a", "b", "c", "d"].map((i) => lb.profile(i).medals);
  const lb2 = openLeaderboard(file, [], {}, 2, () => t);
  assert.deepEqual(["a", "b", "c", "d"].map((i) => lb2.profile(i).medals), before);
  assert.deepEqual(lb2.profile("d").medals, []);
  assert.equal(lb2.profile("unknown-id").medals.length, 0);
});

const base = { name: "Me", named: true, season: 2, seasonEnds: DAY * 30, rating: 1100, best: 1234, rank: 1, ranked: 3, rated: { matches: 6, wins: 3 }, played: 6, won: 3, matches: 6, chance: 0.3, recent: [], picks: { moves: 0, best: 0 }, finish: null, streak: 2 };
const cell = (html) => html.match(/<div><b>((?:(?!<div>).)*?)<\/b><span>Trophy case<\/span><\/div>/)?.[1];

test("render: 1, 2, exactly 3 medals show no +N; best place first regardless of order", () => {
  assert.equal(cell(profileHtml({ ...base, medals: [{ place: 3, season: 2 }] }, "p")).match(/<summary>(.*?)<\/summary>/)[1], "🥉");
  assert.equal(cell(profileHtml({ ...base, medals: [{ place: 3, season: 2 }, { place: 1, season: 3 }] }, "p")).match(/<summary>(.*?)<\/summary>/)[1], "🥇🥉");
  const three = cell(profileHtml({ ...base, medals: [{ place: 3, season: 2 }, { place: 2, season: 3 }, { place: 1, season: 4 }] }, "p"));
  assert.equal(three.match(/<summary>(.*?)<\/summary>/)[1], "🥇🥈🥉");
});

test("render: 13 medals -> best 3 plus +10, list has all 13, newest first, list not truncated", () => {
  const medals = Array.from({ length: 13 }, (_, i) => ({ place: (i % 3) + 1, season: i + 2 }));
  const c = cell(profileHtml({ ...base, medals }, "p"));
  assert.match(c, /<summary>🥇🥇🥇<small> \+10<\/small><\/summary>/);
  const lis = [...c.matchAll(/<li>(.*?)<\/li>/g)].map((x) => x[1]);
  assert.equal(lis.length, 13);
  assert.equal(lis[0], "🥇 1st · Season 13", "season 14 server-side -> board's 13");
  assert.equal(lis[12], "🥇 1st · Season 1");
});

test("render: no medals (empty, null, undefined/old server) -> '—', no details, no crash; Best cell gone", () => {
  for (const medals of [[], null, undefined]) {
    const h = profileHtml({ ...base, medals }, "p");
    assert.equal(cell(h), "—");
    assert.doesNotMatch(h, /class="trophies"/);
    assert.doesNotMatch(h, /<span>Best<\/span>/);
  }
});

test("render: other player's profile (you=false), a bot profile and the home profile tab all carry the cell", () => {
  const medals = [{ place: 2, season: 3 }];
  assert.match(profileHtml({ ...base, medals, name: "Zed" }, null), /Trophy case/);
  assert.match(profileHtml({ ...base, medals, name: "Zed" }, null), /<li>🥈 2nd · Season 2<\/li>/);
  assert.match(profileHtml({ ...base, medals, bot: true }, null), /class="trophies"/);
  const home = homeHtml({ tab: "profile", profile: { ...base, medals }, name: "Me", err: {} });
  assert.match(home, /class="trophies"/);
});
