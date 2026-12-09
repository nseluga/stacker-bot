import assert from "node:assert/strict";
import { test } from "node:test";
import { register } from "node:module";

import { SEASON_DAYS, openLeaderboard } from "../server/leaderboard.js";

register("./qa-ui-hooks.mjs", import.meta.url);
const { profileHtml } = await import("../client/render.js");

const DAY = 86400000;
const m = (ids, scores) => ({ rated: true, numPlayers: ids.length, target: 6, players: ids.map((id) => ({ id, name: id.toUpperCase(), bot: false })), scores });

// catches: medals for 4th place or for under-5-match players, a season's medal lost when the next season ends, wrong place.
test("medals: each finished season's top 3 (5+ matches) get one, kept across seasons", () => {
  let t = 0;
  const lb = openLeaderboard(null, [], {}, 2, () => t);
  for (let i = 0; i < 5; i++) lb.record(m(["a", "b", "c", "d"], [6, 4, 2, 0]));
  lb.record(m(["x", "y", "z"], [6, 4, 0])); // 1 match: never placed
  t = SEASON_DAYS * DAY;
  for (let i = 0; i < 5; i++) lb.record(m(["a", "b", "c", "d"], [0, 6, 4, 2]));
  t = 2 * SEASON_DAYS * DAY;
  lb.record(m(["a", "b", "c", "d"], [6, 4, 2, 0]));
  assert.deepEqual(lb.profile("a").medals, [{ place: 1, season: 2 }]);
  assert.deepEqual(lb.profile("b").medals, [{ place: 2, season: 2 }, { place: 1, season: 3 }]);
  assert.deepEqual(lb.profile("d").medals, [{ place: 3, season: 3 }], "4th in season 2: no medal");
  assert.deepEqual(lb.profile("x").medals, []);
});

// catches: the case missing, closed by default lost, a 4th medal not counted, the list missing a season.
test("trophy case: replaces Best, best 3 medals shown, the full list opens on tap", () => {
  const base = { name: "Me", named: true, season: 2, seasonEnds: DAY * 30, rating: 1100, best: 1100, rank: 1, ranked: 3, rated: { matches: 6, wins: 3 }, played: 6, won: 3, matches: 6, chance: 0.3, recent: [], picks: { moves: 0, best: 0 }, finish: null, streak: 2 };
  const none = profileHtml({ ...base, medals: [] }, "p");
  assert.match(none, /<b>—<\/b><span>Trophy case<\/span>/);
  assert.doesNotMatch(none, /<span>Best<\/span>/);
  const medals = [{ place: 3, season: 2 }, { place: 1, season: 3 }, { place: 2, season: 4 }, { place: 3, season: 5 }];
  const html = profileHtml({ ...base, medals }, "p");
  assert.match(html, /<details class="trophies"><summary>🥇🥈🥉<small> \+1<\/small><\/summary>/);
  assert.equal((html.match(/<li>/g) ?? []).length - (none.match(/<li>/g) ?? []).length, 4);
  assert.match(html, /<li>🥉 3rd · Season 4<\/li>/, "newest first, seasons shown the way the board numbers them");
});
