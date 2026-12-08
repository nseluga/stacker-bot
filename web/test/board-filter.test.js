// Leaderboard default: only players with 5+ rated matches; `all` shows everyone. Filtered before the row cap.
import assert from "node:assert/strict";
import { register } from "node:module";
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

// catches: no Add friend on leaderboard rows, or one offered to a bot, to you, or without a name of your own.
test("board: rows offer Add friend to other people, with the friend state", async () => {
  register("./qa-ui-hooks.mjs", import.meta.url); // client imports "/engine/..."
  const { boardHtml } = await import("../client/render.js");
  const rows = [{ name: "Ann", rating: 1, matches: 5, wins: 1 }, { name: "Bob", rating: 1, matches: 5, wins: 1 }, { name: "Cy", rating: 1, matches: 5, wins: 1 },
    { name: "Dee", rating: 1, matches: 5, wins: 1 }, { name: "Bot", bot: true, rating: 1, matches: 5, wins: 1 }, { name: "Me", me: true, rating: 1, matches: 5, wins: 1 }];
  const fr = { name: "Me", friends: [{ name: "Bob", status: "online" }], incoming: ["Cy"], sent: ["Dee"] };
  const html = boardHtml(rows, false, fr);
  assert.match(html, /data-act="addFriend" data-name="Ann"[^>]*>Add friend</);
  assert.match(html, /data-act="addFriend" data-name="Cy"[^>]*>Accept</);
  assert.match(html, />Bob<\/a>[^<]*<span class="aside">Friends</);
  assert.match(html, />Dee<\/a>[^<]*<span class="aside">Requested</);
  assert.doesNotMatch(html, /data-name="(Bot|Me)"/);
  assert.doesNotMatch(boardHtml(rows, false, { ...fr, name: null }), /data-act="addFriend"/);
  assert.match(boardHtml(rows, false, { ...fr, name: null }), /Pick a name to add friends/);
});
