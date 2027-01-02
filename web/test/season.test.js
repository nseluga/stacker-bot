// Seasons: the reset line, fixed-points and Elo ratings, ranks, and the monthly roll (leaderboard.js, client/ranks.js).
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { register } from "node:module";
import { tmpdir } from "node:os";
import path from "node:path";
import { test } from "node:test";

import { seasonEndAfter } from "../client/cosmetics.js";
import { rankOf, rankStep } from "../client/ranks.js";
import { BOT_LEVELS, openLeaderboard, rateElo, rateMatch } from "../server/leaderboard.js";

register("./qa-ui-hooks.mjs", import.meta.url);
const { howtoHtml } = await import("../client/render.js");

const SEASON_DAYS = 32; // seasons are calendar months: a 32-day step always crosses one month end

const DAY = 86400000;
const tmp = () => path.join(mkdtempSync(path.join(tmpdir(), "season-")), "results.jsonl");
const players = ["a", "b", "c", "d"].map((id) => ({ id, name: id.toUpperCase(), bot: false }));
const match = (scores) => ({ rated: true, numPlayers: 4, target: 6, players, scores });
const lines = (file) => readFileSync(file, "utf8").trim().split("\n").map((l) => JSON.parse(l));

// catches: ratings or board rows surviving the reset, profile history wiped with them, names kept, a second
// season line (a second reset) on the next start.
test("season reset: a season-1 file opens as season 2 with an empty board, every rating 1000 and profiles kept; reopening resets nothing", () => {
  const file = tmp();
  const old = [{ type: "name", name: "Ann", id: "a" }, { type: "name", name: "Bo", id: "b" },
    ...[[6, 4, 2, 0], [6, 0, 3, 1], [2, 6, 5, 1], [6, 5, 5, 5], [0, 6, 2, 4], [6, 1, 1, 3]].map((scores, i) => ({ type: "match", t: 1000 + i, ...match(scores) }))];
  writeFileSync(file, old.map((l) => JSON.stringify(l)).join("\n") + "\n");

  const one = openLeaderboard(file);
  assert.deepEqual([one.season, one.seasonEnds], [1, null]);
  assert.equal(one.top(null).length, 4);
  assert.ok(one.top(null).every((r) => r.rating !== 1000));
  const before = one.profile("a");
  assert.deepEqual([before.name, before.rated.matches, before.recent.length], ["Ann", 6, 6]);
  assert.equal(lines(file).length, old.length); // season 1 writes no line

  const two = openLeaderboard(file, [], {}, 2, () => 5000);
  assert.deepEqual([two.season, two.seasonEnds], [2, seasonEndAfter(5000)]);
  assert.deepEqual(two.top(null), []);
  const p = two.profile("a");
  assert.deepEqual([p.rating, p.best, p.rank, p.ranked, p.rated], [null, null, null, 0, { matches: 0, wins: 0 }]);
  assert.deepEqual([p.name, p.named, two.nameOf("a")], [null, false, null]);
  assert.deepEqual([p.recent, p.played, p.won, p.matches], [before.recent, before.played, before.won, before.matches]);
  // Every rating is 1000 again: the first match of the season moves each seat from there.
  two.record(match([6, 4, 2, 0]));
  assert.deepEqual(two.top(null).map((r) => r.rating), [1006, 1002, 998, 994]);
  assert.equal(two.profile("a").recent.length, 7);

  const again = openLeaderboard(file, [], {}, 2, () => 6000);
  assert.equal(again.season, 2);
  assert.deepEqual(lines(file).filter((l) => l.type === "season"), [{ type: "season", n: 2, t: 5000 }]);
  assert.deepEqual(again.top(null).map((r) => r.rating), [1006, 1002, 998, 994]);
});

// catches: the opponents' ratings moving the result again (Elo), a change that isn't zero-sum, K changed.
test("fixed points: 6-4-2-0 moves about +6, +2, -2, -6 whatever the four ratings are, and sums to zero", () => {
  const change = (start) => {
    const r = new Map(players.map((p, i) => [p.id, start[i]]));
    rateMatch(r, players, [6, 4, 2, 0]);
    return players.map((p, i) => r.get(p.id) - start[i]);
  };
  const even = change([1000, 1000, 1000, 1000]);
  [6, 2, -2, -6].forEach((want, i) => assert.ok(Math.abs(even[i] - want) <= 0.6, `seat ${i}: ${even[i]}`));
  assert.ok(Math.abs(even.reduce((a, b) => a + b)) < 1e-9);
  for (const start of [[1500, 900, 1200, 700], [700, 1200, 900, 1500], [1000, 2000, 1000, 400]]) {
    change(start).forEach((d, i) => assert.ok(Math.abs(d - even[i]) < 1e-9, `${start}: seat ${i} ${d} vs ${even[i]}`));
  }
  // A tie shares the places; still zero-sum.
  const r = new Map();
  rateMatch(r, players, [6, 5, 5, 5]);
  const tie = players.map((p) => r.get(p.id) - 1000);
  assert.ok(tie[0] > 0 && tie[1] === tie[2] && tie[2] === tie[3] && Math.abs(tie.reduce((a, b) => a + b)) < 1e-9, String(tie));
});

// catches: a threshold off by one, divisions not thirds, Master given a division, a rank before 5 rated matches.
test("ranks: tier boundaries, divisions in thirds, Unranked under 5 rated matches", () => {
  const name = (r, m = 5) => { const k = rankOf(r, m); return k.name ?? k; };
  assert.deepEqual([949, 950, 1049, 1050, 1149, 1150, 1299, 1300, 1499, 1500].map((r) => name(r)),
    ["Bronze I", "Silver III", "Silver I", "Gold III", "Gold I", "Platinum III", "Platinum I", "Diamond III", "Diamond I", "Master"]);
  assert.equal(name(1000), "Silver II"); // where everyone starts
  assert.deepEqual([983, 984, 1016, 1017].map((r) => name(r)), ["Silver III", "Silver II", "Silver II", "Silver I"]);
  assert.deepEqual([1199, 1200, 1249, 1250].map((r) => name(r)), ["Platinum III", "Platinum II", "Platinum II", "Platinum I"]);
  assert.deepEqual([100, 849, 883, 884, 917].map((r) => name(r)), ["Bronze III", "Bronze III", "Bronze III", "Bronze II", "Bronze I"]);
  assert.deepEqual(rankOf(1700, 40), { tier: "Master", div: null, name: "Master" });
  assert.deepEqual(rankOf(1100, 5), { tier: "Gold", div: "II", name: "Gold II" });
  for (const [r, m] of [[1500, 4], [1000, 0], [1000, undefined], [null, 9], [undefined, 9]]) assert.equal(rankOf(r, m), "Unranked", `${r}, ${m}`);
  // the bar on Ranks: points to the next division, and how much of this one is behind you
  assert.deepEqual(rankStep(1050), { to: "Gold II", left: 34, part: 0 });
  assert.deepEqual(rankStep(1149), { to: "Platinum III", left: 1, part: 32 / 33 });
  assert.deepEqual(rankStep(700), { to: "Bronze II", left: 184, part: 0 }); // under the lowest band
  assert.equal(rankStep(1500), null);
});

// catches: a season that never ends, one that ends early, a roll that keeps ratings or names, bot names freed,
// a match finished after the deadline rated in the old season, a second name inside one season.
test("season roll: at the month end after the season line the next season starts (at open, on roll(), before a match is recorded); names free up, one a season", () => {
  const file = tmp();
  let t = 1_000_000;
  const now = () => t;
  const lb = openLeaderboard(file, ["stackerbot"], {}, 2, now);
  const start = t;
  assert.deepEqual([lb.season, lb.seasonEnds], [2, seasonEndAfter(t)]);
  assert.equal(lb.claim("Ann", "a"), true);
  assert.equal(lb.claim("Annie", "a"), false); // one name a season
  assert.equal(lb.claim("ann", "b"), false); // taken
  lb.record(match([6, 4, 2, 0]));
  t = seasonEndAfter(start) - 1;
  lb.roll();
  assert.equal(lb.season, 2);
  assert.deepEqual([lb.nameOf("a"), lb.top(null).length], ["Ann", 4]);

  t += 1; // the deadline: the match that ends now is the first of season 3
  lb.record(match([0, 2, 4, 6]));
  const third = t;
  assert.deepEqual([lb.season, lb.seasonEnds], [3, seasonEndAfter(t)]);
  assert.deepEqual(lb.top(null).map((r) => r.rating), [null, null, null, null]); // season 2's ratings are gone, and these are placement matches
  assert.deepEqual(lb.top(null).map((r) => r.matches), [1, 1, 1, 1]);
  assert.equal(lb.nameOf("a"), null);
  assert.equal(lb.claim("Ann", "b"), true); // first come, first served
  assert.equal(lb.claim("Ann", "a"), false);
  assert.equal(lb.claim("Annie", "a"), true);
  assert.ok(lb.isBotName("stackerbot") && !lb.claim("Stackerbot", "c")); // reserved names stay reserved
  assert.deepEqual(lines(file).map((l) => l.type), ["season", "name", "match", "season", "match", "name", "name"]);

  t = seasonEndAfter(third); // and at open
  const next = openLeaderboard(file, ["stackerbot"], {}, 2, now);
  assert.deepEqual([next.season, next.top(null), next.nameOf("b")], [4, [], null]);
  assert.deepEqual(lines(file).filter((l) => l.type === "season").map((l) => [l.n, l.t]), [[2, 1_000_000], [3, third], [4, t]]);

  // A board with no season line (season 1, as in tests) never rolls.
  const plain = openLeaderboard(null, [], {}, 1, () => 1e15);
  plain.record(match([6, 4, 2, 0]));
  assert.deepEqual([plain.season, plain.seasonEnds, plain.top(null).length], [1, null, 4]);
});

// catches: best finish taken from an unfinished season, a worse later finish overwriting a better one, players
// under 5 rated matches placed, a win streak not reset by a loss.
test("profile: best finish comes from a finished season's 5+ match board and keeps the best; best streak is the longest run of wins", () => {
  let t = 0;
  const lb = openLeaderboard(null, [], {}, 2, () => t);
  for (const s of [[6, 4, 2, 0], [6, 4, 2, 0], [0, 6, 2, 4], [6, 4, 2, 0], [6, 4, 2, 0], [6, 4, 2, 0]]) lb.record(match(s));
  assert.deepEqual([lb.profile("a").finish, lb.profile("a").streak, lb.profile("b").streak], [null, 3, 1]);
  t = SEASON_DAYS * DAY; // season 3 starts at the next record
  lb.record(match([0, 0, 0, 6]));
  assert.deepEqual(lb.profile("a").finish, { place: 1, of: 4, season: 2 });
  assert.deepEqual(lb.profile("d").finish, { place: 4, of: 4, season: 2 });
  for (let i = 0; i < 5; i++) lb.record(match([0, 0, 0, 6]));
  t = 2 * SEASON_DAYS * DAY;
  lb.record(match([0, 0, 0, 6]));
  assert.deepEqual([lb.profile("a").finish.season, lb.profile("d").finish], [2, { place: 1, of: 4, season: 3 }]);
  assert.equal(lb.profile("d").streak, 7);
  assert.deepEqual([openLeaderboard(null).profile("zz").finish, openLeaderboard(null).profile("zz").streak], [null, 0]);
});

const bot = (n) => ({ id: "bot:" + n, name: n, bot: true });
const [V0, V1] = ["specialist-v0.1", "specialist-v1.0"].map(bot);
// One player's change against three opponents, by their rating, the final scores and everyone else's ratings.
const eloChange = (rating, scores, opponents = [V0, V0, V0], { me = players[0], played = 100, others = {} } = {}) => {
  const r = new Map([...Object.entries(others), [me.id, rating]]);
  rateElo(r, [me, ...opponents], scores, [], new Map([[me.id, played]]));
  return r.get(me.id) - rating;
};
const FINISHES = [[6, 4, 2, 0], [4, 6, 2, 0], [2, 6, 4, 0], [0, 6, 4, 2]];

// catches: the margin still counting, or the old seasons' replay losing it.
test("elo: only the place counts, not the score; before season 3 the points still count", () => {
  const change = (rate, scores) => { const r = new Map(); rate(r, players, scores); return players.map((p) => r.get(p.id) - 1000); };
  assert.deepEqual(change(rateElo, [6, 5, 4, 3]), change(rateElo, [9, 3, 1, 0]));
  assert.notDeepEqual(change(rateMatch, [6, 5, 4, 3]), change(rateMatch, [9, 3, 1, 0]));
});

// catches: a bot counted at its own climbing rating, v1.0 worth no more than v0.1, the help's numbers going stale.
test("elo: a bot counts at its fixed level, v1.0 above v0.1, and the help's table is what the server does", () => {
  for (const at of [1000, 3000])
    assert.equal(eloChange(1200, [6, 4, 2, 0], [V0, V0, V1], { others: { [V0.id]: at, [V1.id]: at } }), eloChange(1200, [6, 4, 2, 0], [V0, V0, V1]));
  assert.ok(eloChange(1200, [6, 4, 2, 0], [V1, V1, V1]) > eloChange(1200, [6, 4, 2, 0]));
  const even = FINISHES.reduce((a, s) => a + eloChange(1500, s), 0);
  assert.ok(Math.abs(even) < 1e-9, `as good as v0.1 at 1500: ${even}`);
  const signed = (n) => (n < 0 ? "−" : "+") + Math.abs(Math.round(n));
  const step = [0, 1, 2, 3, 4, 5].map((i) => howtoHtml(i, "ratings", false, 3)).find((h) => h.includes("What a match is worth"));
  const cells = [...step.matchAll(/class="num"><b>([^<]*)</g)].map((m) => m[1]).slice(2);
  assert.deepEqual(cells, FINISHES.flatMap((s) => [1000, 1300].map((r) => signed(eloChange(r, s)))));
  for (const b of [V0, V1]) assert.ok(step.includes(`<b>${BOT_LEVELS[b.id]}</b>`), b.id);
  const old = howtoHtml(2, "ratings", false, 2);
  assert.ok(old.includes("the same whoever you play") && !old.includes("1500"), "season 1 still explains fixed points");
  assert.ok(howtoHtml(1, "ratings", false, 2).includes("your share of the points") && !howtoHtml(1, "ratings", false, 3).includes("share of the points"));
});

// catches: a bot rated by its own rule (slower steps, people or bots counted differently), a bot's second seat not counted.
test("elo: a bot climbs by the same rule as a person", () => {
  for (const scores of FINISHES)
    for (const opponents of [[V0, V0, V1], [players[1], V0, V1]])
      for (const played of [0, 100])
        assert.equal(eloChange(1100, scores, opponents, { me: bot("new"), played }), eloChange(1100, scores, opponents, { played }));
  const r = new Map([["a", 1000], [V0.id, 1500]]);
  rateElo(r, [players[0], players[1], V0, V0], [0, 2, 6, 4], [], new Map([[V0.id, 100]]));
  const e = (x) => 1 / (1 + 10 ** ((x - 1500) / 1450));
  assert.ok(Math.abs(r.get(V0.id) - 1500 - 24 * (1.5625 - 2 * ((e(1000) * 2 + 0.5) / 3))) < 1e-9);
});

// catches: a placement rating leaking (board, profile, recent matches, the match-end message), a reveal that is late, early
// or missing, the big placement steps going on after it or not coming back next season, a peak from before the reveal.
test("placement: 5 hidden matches at k 80, the 5th reveals the rating, then k 24, and again each season", () => {
  let t = Date.UTC(2027, 0, 5);
  const lb = openLeaderboard(null, [], {}, 3, () => t);
  const win = () => lb.record(match([6, 4, 2, 0]))[0];
  for (let n = 1; n <= 4; n++) {
    assert.deepEqual(win(), { change: null, rating: null, placed: n });
    const p = lb.profile("a");
    assert.deepEqual([p.rating, p.best, p.rank, p.ranked, p.rated.matches, p.recent[0].change], [null, null, null, 0, n, null]);
    assert.ok(lb.top("a").every((r) => r.rating === null));
    assert.ok(!/"?(10|11|12)\d\d"?/.test(JSON.stringify([lb.top("a"), { ...p, recent: p.recent.map((m) => ({ ...m, t: 0 })) }])), "a rating is in there somewhere");
  }
  const reveal = win();
  assert.deepEqual([reveal.change, reveal.placed], [null, 5]);
  const r = new Map(), played = new Map(); // the same five by the bare rule
  for (let i = 0; i < 5; i++) rateElo(r, players, [6, 4, 2, 0], [], played);
  assert.equal(reveal.rating, Math.round(r.get("a")));
  assert.deepEqual([lb.profile("a").rating, lb.profile("a").rank, lb.profile("a").ranked, lb.profile("d").best], [reveal.rating, 1, 4, lb.profile("d").rating]);
  const sixth = win();
  assert.ok(sixth.change > 0 && sixth.change <= 12 && !("placed" in sixth), JSON.stringify(sixth));
  assert.equal(lb.profile("a").recent[0].change, sixth.change);
  const e = { id: "e", name: "E", bot: false }; // a newcomer sits under everyone placed, whatever they have won
  lb.record({ ...match([6, 4, 2, 0]), players: [e, ...players.slice(1)] });
  assert.deepEqual([lb.top(null).at(-1).name, lb.top(null).at(-1).rating, lb.top(null, 100, 5).length], ["E", null, 4]);
  t = seasonEndAfter(t);
  assert.deepEqual([win(), lb.season], [{ change: null, rating: null, placed: 1 }, 4]);
  assert.equal(lb.finals.standing.get("e").rating, null);
});

// catches: the new rule re-rating Season 1 when the file is replayed, or a restart changing season 3's ratings.
test("elo starts with server season 3: season 2 keeps fixed points and its final places, and a restart changes nothing", () => {
  const file = tmp();
  let t = Date.UTC(2026, 11, 10);
  const lb = openLeaderboard(file, [], {}, 2, () => t);
  for (let i = 0; i < 5; i++) assert.equal(lb.record(match([6, 4, 2, 0]))[0].change, 6);
  t = seasonEndAfter(t);
  assert.ok(lb.record(match([0, 2, 4, 6]))[3].placed === 1);
  const again = openLeaderboard(file, [], {}, 2, () => t);
  assert.deepEqual([again.season, again.top(null)], [3, lb.top(null)]);
  assert.deepEqual([...again.finals.standing], [...lb.finals.standing]);
  assert.equal(again.finals.standing.get("a").rating, 1031); // 5 × 6.27, untouched by Elo
});
