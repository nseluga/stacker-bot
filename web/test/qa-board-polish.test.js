// QA: best finish / best streak edges (leaderboard.js) and the polished board, profile stats and season numbers (render.js).
import assert from "node:assert/strict";
import { test } from "node:test";
import { register } from "node:module";

import { openLeaderboard } from "../server/leaderboard.js";

const SEASON_DAYS = 32; // seasons are calendar months: a 32-day step always crosses one month end

register("./qa-ui-hooks.mjs", import.meta.url);
const { boardHtml, profileHtml, seasonNameHtml } = await import("../client/render.js");

const DAY = 86400000;
const P = (id, bot = false) => ({ id, name: id.toUpperCase(), bot });
const m = (ids, scores, bot = false) => ({ rated: true, numPlayers: ids.length, target: 6, players: ids.map((i) => P(i, bot)), scores });
const open = (clock) => openLeaderboard(null, [], {}, 2, clock);

test("finish: nobody has 5 rated matches at the season end -> every finish is null", () => {
  let t = 0;
  const lb = open(() => t);
  for (let i = 0; i < 4; i++) lb.record(m(["a", "b", "c", "d"], [6, 4, 2, 0]));
  t = SEASON_DAYS * DAY;
  lb.record(m(["a", "b", "c", "d"], [6, 4, 2, 0]));
  assert.equal(lb.season, 3);
  assert.deepEqual(["a", "b", "c", "d"].map((i) => lb.profile(i).finish), [null, null, null, null]);
});

test("finish: only 5+ match players are placed, `of` counts only them, and a 4-match player keeps null", () => {
  let t = 0;
  const lb = open(() => t);
  for (let i = 0; i < 5; i++) lb.record(m(["a", "b", "c"], [6, 4, 0]));
  lb.record(m(["x", "y", "z"], [6, 4, 0])); // x,y,z: 1 match
  t = SEASON_DAYS * DAY;
  lb.record(m(["a", "b", "c"], [6, 4, 0]));
  assert.deepEqual(lb.profile("a").finish, { place: 1, of: 3, season: 2 });
  assert.deepEqual(lb.profile("c").finish, { place: 3, of: 3, season: 2 });
  assert.equal(lb.profile("x").finish, null);
});

test("finish: exactly-equal ratings get distinct places in a stable order (tie), never a null or a shared 0", () => {
  let t = 0;
  const lb = open(() => t);
  for (let i = 0; i < 5; i++) lb.record(m(["a", "b"], [3, 3])); // everyone ties every match -> equal ratings
  t = SEASON_DAYS * DAY;
  lb.record(m(["a", "b"], [3, 3]));
  const f = ["a", "b"].map((i) => lb.profile(i).finish.place).sort();
  assert.deepEqual(f, [1, 2]);
});

test("finish: a season that rolls with no matches in the next season does not wipe or worsen the earlier finish", () => {
  let t = 0;
  const lb = open(() => t);
  for (let i = 0; i < 5; i++) lb.record(m(["a", "b"], [6, 0]));
  t = SEASON_DAYS * DAY; lb.roll(); // season 3 starts, empty
  assert.deepEqual(lb.profile("a").finish, { place: 1, of: 2, season: 2 });
  t = 2 * SEASON_DAYS * DAY; lb.roll(); // season 4: empty board -> finish untouched
  assert.deepEqual(lb.profile("a").finish, { place: 1, of: 2, season: 2 });
  assert.equal(lb.season, 4);
});

test("finish: the current, unfinished season never counts", () => {
  const lb = open(() => 0);
  for (let i = 0; i < 6; i++) lb.record(m(["a", "b"], [6, 0]));
  assert.equal(lb.profile("a").finish, null);
});

test("finish: a later worse season does not overwrite a better earlier one; a better one does", () => {
  let t = 0;
  const lb = open(() => t);
  const season = (win) => { for (let i = 0; i < 5; i++) lb.record(m(["a", "b"], win ? [6, 0] : [0, 6])); t += SEASON_DAYS * DAY; };
  season(true); season(false); // s2: a is 1st; s3: a is 2nd
  lb.record(m(["a", "b"], [6, 0]));
  assert.deepEqual(lb.profile("a").finish, { place: 1, of: 2, season: 2 });
  assert.deepEqual(lb.profile("b").finish, { place: 1, of: 2, season: 3 }); // b: 2nd in s2, then 1st in s3
});

test("finish: a bot also gets a finish row, and a restart replaying the file gives the same finish", () => {
  const file = `${process.env.TMPDIR ?? "/tmp"}/qa-polish-${process.pid}.jsonl`;
  let t = 0;
  const a = openLeaderboard(file, [], {}, 2, () => t);
  for (let i = 0; i < 5; i++) a.record(m(["bot:x", "b"], [6, 0], true));
  t = SEASON_DAYS * DAY; a.roll();
  const want = a.profile("b").finish;
  const b = openLeaderboard(file, [], {}, 2, () => t);
  assert.deepEqual(b.profile("b").finish, want);
  assert.ok(want && a.profile("bot:x").finish);
  assert.equal(b.season, 3);
  import("node:fs").then((fs) => fs.rmSync(file, { force: true }));
});

test("streak: a bot in 3 seats of one match counts that match once, as a win if its best seat tops", () => {
  const lb = open(() => 0);
  const bot = { id: "bot:x", name: "Bot", bot: true }, h = P("h");
  const mt = (scores) => ({ rated: true, numPlayers: 4, target: 6, players: [bot, bot, bot, h], scores });
  lb.record(mt([6, 1, 1, 0])); // bot wins (best seat)
  lb.record(mt([0, 1, 2, 6])); // bot loses
  lb.record(mt([1, 6, 0, 0])); // bot wins
  lb.record(mt([2, 6, 6, 0])); // wins (tie at top)
  lb.record(mt([6, 6, 6, 0])); // wins
  lb.record(mt([0, 0, 0, 6])); // loses
  assert.equal(lb.profile("bot:x").streak, 3);
  assert.equal(lb.profile("bot:x").matches, 6);
  assert.equal(lb.profile("h").streak, 1);
});

test("streak: casual (unrated) matches count, all-time survives a season roll", () => {
  let t = 0;
  const lb = open(() => t);
  lb.record({ ...m(["a", "b"], [6, 0]), rated: false });
  lb.record({ ...m(["a", "b"], [6, 0]), rated: false });
  t = SEASON_DAYS * DAY;
  lb.record(m(["a", "b"], [6, 0]));
  assert.equal(lb.profile("a").streak, 3);
});

// ---- client rendering ----
const row = (name, extra = {}) => ({ name, rating: 1000, matches: 5, wins: 1, ...extra });
const fr = (o = {}) => ({ name: "Me", friends: [], incoming: [], sent: [], ...o });

test("board: Ranked/Everyone switch has exactly one radio checked, matching `all`; wide panel; chip above the title; rank column", () => {
  const off = boardHtml([row("Ann", { rating: 1300 })], false, fr(), { season: 2, seasonEnds: DAY * 20 });
  const on = boardHtml([row("Ann")], true, fr(), { season: 2, seasonEnds: DAY * 20 });
  assert.match(off, /value="ranked" checked/);
  assert.doesNotMatch(off, /value="all" checked/);
  assert.match(on, /value="all" checked/);
  assert.doesNotMatch(on, /value="ranked" checked/);
  assert.doesNotMatch(on, /type="checkbox"/);
  assert.match(off, /class="narrow wideboard"/);
  assert.ok(off.indexOf("seasonline") < off.indexOf("<h2>Leaderboard"));
  assert.match(off, /Season 1 · ends/);
  assert.doesNotMatch(off, /Season 2/);
  assert.match(off, /<th>Rank<\/th>/);
  assert.match(off, /<td><span class="rank \w+"><i aria-hidden="true"><\/i>[^<]+<\/span><\/td><td class="num">1300<\/td>/);
  assert.match(off, /<th class="num hm">Matches/);
});

test("board: Unranked row gets the unranked class (hollow gem), not a tier", () => {
  const h = boardHtml([row("New", { matches: 2, rating: null })], true, fr(), null);
  assert.match(h, /class="rank unranked"><i aria-hidden="true"><\/i>Placement 2\/5<\/span><\/td><td class="num">—</);
});

test("board: name button only for a nameless viewer; no season chip when season unknown; Season 0 never shown as '-1'", () => {
  assert.match(boardHtml([row("Ann")], false, fr({ name: null })), /<button[^>]*data-act="pickName"[^>]*>Pick a name to add friends<\/button>/);
  assert.doesNotMatch(boardHtml([row("Ann")], false, fr()), /Pick a name/);
  assert.doesNotMatch(boardHtml([row("Ann")], false, fr(), null), /seasonline/);
  assert.match(boardHtml([row("Ann")], false, fr(), { season: 1, seasonEnds: null }), /Season 0/); // first server season = Season 0, no end date
});

const prof = (o = {}) => ({ name: "Me", named: true, season: 2, seasonEnds: DAY * 30, rating: 1100, best: 1100, rank: 1, ranked: 3, rated: { matches: 6, wins: 3 }, played: 6, won: 3, matches: 6, chance: 0.3, recent: [], picks: { moves: 0, best: 0 }, finish: null, streak: 2, ...o });

test("profile: 9 stat cells; best season shows #place and '#place S<n-1>' under 'Best season'; no finish shows a dash; missing streak shows 0", () => {
  const cells = (h) => [...h.split("pstats vstats")[0].matchAll(/<div><b[^>]*>([\s\S]*?)<\/b><span>([^<]*?)\s*(?:<button[^>]*>\?<\/button>)?<\/span><\/div>/g)];
  const a = profileHtml(prof({ finish: { place: 3, of: 8, season: 2 } }), "x");
  assert.equal(cells(a).length, 9);
  assert.ok(cells(a).some((c) => c[1] === "#3<small> S1</small>" && c[2] === "Best season"));
  assert.ok(cells(a).some((c) => c[1] === "2" && c[2] === "Best streak"));
  const b = profileHtml(prof({ finish: null, streak: undefined }), "x");
  assert.ok(cells(b).some((c) => c[1] === "—" && c[2] === "Best season"));
  assert.ok(cells(b).some((c) => c[1] === "0" && c[2] === "Best streak"));
  assert.match(a, /class="rank \w+"><i aria-hidden="true">/); // Rank stat uses the gem style
});

test("season text: name gate and profile lock text show n-1", () => {
  assert.match(seasonNameHtml({ season: 2, seasonEnds: DAY }), /Pick your name for Season 1</);
  assert.match(seasonNameHtml({ season: 3, seasonEnds: DAY }), /Season 2</);
  assert.match(seasonNameHtml({}), /for this season/);
  assert.match(profileHtml(prof({ named: true, season: 2 }), "x"), /Locked until Season 2 \(/); // server n+1 shown as n
  assert.match(profileHtml(prof({ named: false, season: 2 }), "x"), /Your name for Season 1\./);
});
