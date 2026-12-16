// Render checks for the Friends tab rows.
import { test } from "node:test";
import assert from "node:assert/strict";
import { register } from "node:module";

register("./qa-ui-hooks.mjs", import.meta.url); // client imports "/engine/..."

test("friends tab: a friend sitting at your own table reads 'at your table' and offers no Join", async () => {
  const { homeHtml } = await import("../client/render.js");
  const friends = { name: "Me", friends: [{ name: "Ann", status: "table", phase: "lobby", code: "ABCD", open: 2 }], incoming: [], sent: [] };
  const other = homeHtml({ tab: "friends", friends, err: {} });
  assert.match(other, /at table ABCD/);
  assert.match(other, /href="#lobby=ABCD">Join/);
  const mine = homeHtml({ tab: "friends", friends, err: {}, myTable: "ABCD" });
  assert.match(mine, /at your table/);
  assert.doesNotMatch(mine, /href="#lobby=ABCD">Join/);
});

test("profile: your avatar shows as a badge linking to the Locker, on the page and the home tab; not on someone else's page", async () => {
  const { homeHtml, profileHtml } = await import("../client/render.js");
  const p = { name: "Me", rating: 1000, matches: 0, wins: 0, recent: [] };
  const look = { base: "frog", hat: "crown", glasses: "none" };
  const mine = profileHtml(p, "pid123", "", null, look);
  assert.match(mine, /<h2 class="phead"><a class="pbadge" href="#locker"[^>]*><svg/);
  assert.match(mine, /Profile<a class="btn plocker" href="#locker">Locker<\/a><\/h2>/); // Locker top right, not in the bottom nav
  assert.doesNotMatch(mine.split("</h2>")[1], /href="#locker"/);
  assert.match(mine, /#62b95c/); // the frog's skin: the look you wear, not the default
  assert.doesNotMatch(profileHtml(p, null), /pbadge/);
  assert.match(homeHtml({ tab: "profile", profile: p, look, err: {} }), /class="pname"><a class="pbadge small" href="#locker"/);
});

test("watching: a seat's avatar is the button that opens its hand, with no row of seat buttons; the top seat is marked", async () => {
  const { tableHtml } = await import("../client/render.js");
  const lobby = { code: "ABCD", phase: "hand", numPlayers: 4, numDecks: 1, target: 6, host: 0, seats: ["A", "B", "C", "D"].map((name) => ({ kind: "human", name, connected: true, look: null })), scores: [0, 0, 0, 0], handNumber: 1, ready: [], readyNeeded: 0 };
  const st = { seat: 0, turn: 1, numDecks: 1, hands: [[], [0], [8], [16]], hand: [], cardsLeft: [0, 1, 1, 1], passed: [false, false, false, false], finishOrder: [0], history: [], table: null };
  const html = (watch) => tableHtml({ lobby, st, selected: new Set(), canPlay: false, canPass: false, watch });
  const watching = html({ view: 1, you: 0 });
  assert.deepEqual([...watching.matchAll(/data-act="view" data-seat="(\d)"/g)].map((m) => m[1]), ["0", "1", "2", "3"]);
  assert.doesNotMatch(watching, /watchbar/);
  assert.match(watching, /class="pod[^"]* far up" data-seat="3"/); // two seats round from the one being watched
  assert.doesNotMatch(html(null), /data-act="view"/); // playing: avatars are not buttons
});
