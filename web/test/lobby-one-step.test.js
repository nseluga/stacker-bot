// The lobby always shows one gold button, the next thing to do; a guest is told who deals; a player's page goes back to
// where its link was.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";
import { test } from "node:test";

register("./qa-ui-hooks.mjs", import.meta.url);
const { lobbyHtml, TAB_LABEL } = await import("../client/render.js");

const human = (name) => ({ kind: "human", name, connected: true, agent: null });
const open = { kind: "open", name: "", connected: false, agent: null }, bot = { kind: "bot", name: "stackerbot #2", connected: true, agent: "greedy" };
const html = (seats, over = {}) => lobbyHtml({ seat: 0, agents: ["greedy"], models: [], link: "x", pending: false, friends: { name: "Me", friends: [], incoming: [], sent: [] }, ...over,
  lobby: { code: "ABCD", phase: "lobby", host: 0, numPlayers: 4, numDecks: 1, target: 6, moveSecs: 30, botWait: "3-5", rated: false, scores: [0, 0, 0, 0], seats } });
// (the closed Friends sheet has its own buttons: cut it off)
const gold = (h) => [...h.replace(/<div class="fsheet"[^]*?<div class="scrim"/, "").matchAll(/<button[^>]*class="btn ?"[^>]*>/g)].map((m) => m[0]).filter((b) => !/ disabled/.test(b)).map((b) => b.match(/data-act="(\w+)"/)[1]);

// catches: two gold buttons competing, or none, as a table fills
test("lobby: one gold button at a time, invite then fill then deal", () => {
  const alone = [human("Me"), open, open, open], two = [human("Me"), human("Ann"), open, open], full = [human("Me"), human("Ann"), bot, bot];
  assert.deepEqual(gold(html(alone, { texts: true })), ["share"], "a phone texts the link");
  assert.deepEqual(gold(html(alone)), ["copy"], "a laptop copies it");
  assert.deepEqual(gold(html(two)), ["fillSeats"]);
  assert.deepEqual(gold(html(full)), ["start"]);
  assert.deepEqual(gold(html(two, { agents: [] })), ["copy"], "no bots to add: inviting is still the next step");
});

// catches: a guest left looking at a lobby with no word on what happens next
test("lobby: a guest reads who deals", () => {
  assert.match(html([human("Ann"), human("Me"), open, open], { seat: 1 }), /class="aside waits">Waiting for Ann to deal\./);
  assert.doesNotMatch(html([human("Me"), human("Ann"), open, open]), /Waiting for/);
});

// catches: Back on a player's page always saying Leaderboard
test("player page: Back names the page you came from", () => {
  const app = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
  const cameFrom = new Function("TAB_HASH", "TAB_LABEL", `${app.match(/const cameFrom = .*;/)[0]} return cameFrom;`)({ "#ranks": "ranks", "#friends": "friends" }, TAB_LABEL);
  assert.deepEqual(cameFrom("#lobby=ABCD", "play"), ["#lobby=ABCD", "Table"]);
  assert.deepEqual(cameFrom("#friends", "friends"), ["#friends", TAB_LABEL.friends]);
  assert.deepEqual(cameFrom("", "ranks"), ["#ranks", TAB_LABEL.ranks]);
  assert.deepEqual(cameFrom("#leaderboard", "ranks"), ["#leaderboard", "Leaderboard"]);
  assert.equal(cameFrom("#player=Ann", "ranks"), null, "from another player: keep the way back you had");
});
