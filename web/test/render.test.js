// Render checks for the Friends tab rows.
import { test } from "node:test";
import assert from "node:assert/strict";
import { register } from "node:module";

register("./qa-ui-hooks.mjs", import.meta.url); // client imports "/engine/..."

test("friends tab: a friend sitting at your own table reads 'at your table' and offers no Join", async () => {
  const { homeHtml } = await import("../client/render.js");
  const friends = { name: "Me", friends: [{ name: "Ann", status: "table", phase: "lobby", code: "ABCD", open: 2 }], incoming: [], sent: [] };
  const other = homeHtml({ tab: "friends", friends, err: {} });
  assert.match(other, />2 seats open</);
  assert.match(other, /href="#lobby=ABCD">Join/);
  const mine = homeHtml({ tab: "friends", friends, err: {}, myTable: "ABCD" });
  assert.match(mine, /at your table/);
  assert.doesNotMatch(mine, /href="#lobby=ABCD">Join/);
});

test("friends rows: short words, so a name, its status and a button fit one line on a small phone", async () => {
  const { homeHtml } = await import("../client/render.js");
  const friends = { name: "Me", friends: [{ name: "Ann", status: "table", phase: "hand", code: "ABCD" }, { name: "Bob", status: "offline", push: true }], incoming: [], sent: [] };
  const tab = homeHtml({ tab: "friends", friends, err: {} });
  assert.match(tab, />playing</);
  assert.match(tab, /href="#lobby=ABCD">Watch/);
  assert.match(tab, />offline</); // nothing to send them from here
  assert.doesNotMatch(tab, /gets notified/);
  // A request to you: its heading says what it is, so the row keeps its width for the name and two buttons.
  const asks = homeHtml({ tab: "friends", friends: { ...friends, incoming: ["Cat"], sent: ["Dee"] }, err: {} });
  assert.match(asks, /Wants to be friends/);
  assert.match(asks, /<b>Cat<\/b><\/span><span class="fprim">/);
  assert.match(asks, />request sent</);
});

test("profile: your avatar shows as a badge linking to the Locker, on the page and the home tab; not on someone else's page", async () => {
  const { homeHtml, profileHtml } = await import("../client/render.js");
  const p = { name: "Me", rating: 1000, matches: 0, wins: 0, recent: [] };
  const look = { base: "frog", hat: "crown", glasses: "none" };
  const mine = profileHtml(p, "pid123", "", null, look);
  assert.match(mine, /<div class="phead"><a class="pbadge" href="#locker"[^>]*><svg/);
  assert.match(mine, /#62b95c/); // the frog's skin: the look you wear, not the default
  assert.doesNotMatch(profileHtml(p, null), /pbadge/);
  assert.match(homeHtml({ tab: "profile", profile: p, look, err: {} }), /<div class="phead"><a class="pbadge" href="#locker"/);
});

test("watching: a seat's avatar is the button that opens its hand, with no row of seat buttons; the top seat is marked", async () => {
  const { tableHtml } = await import("../client/render.js");
  const lobby = { code: "ABCD", phase: "hand", numPlayers: 4, numDecks: 1, target: 6, host: 0, seats: ["A", "B", "C", "D"].map((name) => ({ kind: "human", name, connected: true, look: null })), scores: [0, 0, 0, 0], handNumber: 1, ready: [], readyNeeded: 0 };
  const st = { seat: 0, turn: 1, numDecks: 1, hands: [[], [0], [8], [16]], hand: [], cardsLeft: [0, 1, 1, 1], passed: [false, false, false, false], finishOrder: [0], history: [], table: null };
  const html = (watch) => tableHtml({ lobby, st, selected: new Set(), canPlay: false, canPass: false, watch });
  const watching = html({ view: 1, you: 0 });
  assert.deepEqual([...watching.matchAll(/data-act="view" data-seat="(\d)"/g)].map((m) => m[1]), ["0", "1", "2", "3"]);
  assert.doesNotMatch(watching, /watchbar/);
  // playing (not out): avatars are not buttons; out, they open hands like a watcher's
  assert.doesNotMatch(tableHtml({ lobby, st: { ...st, finishOrder: [], hand: [1], cardsLeft: [1, 1, 1, 1] }, selected: new Set(), canPlay: false, canPass: false, watch: null }), /data-act="view"/);
  assert.match(html(null), /data-act="view"/);
});

// catches: trade offers left out of the Locker's badge, or one word for one offer and for several.
test("nav: the Locker's badge counts crates to open and trade offers together, and says which", async () => {
  const { navHtml } = await import("../client/render.js");
  const badge = (w) => navHtml("play", w).match(/id="tab-locker"[\s\S]*?<\/button>/)[0].match(/<i class="badge hot" aria-label="([^"]*)">(\d+)</)?.slice(1);
  assert.deepEqual(badge({ crates: 12, trades: 1 }), ["12 to open, 1 trade offer", "13"]);
  assert.deepEqual(badge({ trades: 2 }), ["2 trade offers", "2"]);
  assert.equal(badge({}), undefined);
});
