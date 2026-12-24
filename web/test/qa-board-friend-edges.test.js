// QA: leaderboard row Add friend (friendBtn) edges, and the table-seat control that now delegates to it.
import assert from "node:assert/strict";
import { test } from "node:test";
import { register } from "node:module";

register("./qa-ui-hooks.mjs", import.meta.url);
const { boardHtml, lobbyHtml } = await import("../client/render.js");

const row = (name, extra = {}) => ({ name, rating: 1000, matches: 5, wins: 0, ...extra });
const fr = (o = {}) => ({ name: "Me", friends: [], incoming: [], sent: [], ...o });
const addBtns = (h) => [...h.matchAll(/data-act="addFriend" data-name="([^"]*)"[^>]*>([^<]*)</g)].map((m) => [m[1], m[2]]);

test("board: friends still loading (undefined) -> no buttons and no name nag, no throw", () => {
  const h = boardHtml([row("Ann")], false, undefined);
  assert.deepEqual(addBtns(h), []);
  assert.doesNotMatch(h, /Pick a name to add friends/);
});

test("board: loading / empty rows with friends given do not throw", () => {
  assert.match(boardHtml(undefined, false, fr()), /Loading/);
  assert.match(boardHtml([], true, fr()), /No ranked matches/);
});

test("board: a bot that is also me/incoming gets no button; a bot never gets one even if sent/incoming lists it", () => {
  const h = boardHtml([row("Bot", { bot: true })], false, fr({ incoming: ["Bot"], sent: ["Bot"] }));
  assert.deepEqual(addBtns(h), []);
  assert.doesNotMatch(h, /Requested|Accept/);
});

test("board: my own name matching a row without the me flag still gets no button (lb === fr.name)", () => {
  assert.deepEqual(addBtns(boardHtml([row("Me")], false, fr())), []);
});

test("board: names with quotes/html are escaped in data-name and the row", () => {
  const h = boardHtml([row('A"><img src=x>')], false, fr());
  assert.doesNotMatch(h, /<img/);
  assert.match(h, /data-name="A&quot;&gt;&lt;img src=x&gt;"/);
});

test("board: friend beats incoming/sent (Friends label wins); incoming+sent shows Requested", () => {
  const h = boardHtml([row("Bob"), row("Cy")], false, fr({ friends: [{ name: "Bob" }], incoming: ["Bob", "Cy"], sent: ["Cy"] }));
  assert.match(h, />Bob<\/a>[^<]*<span class="aside">Friends</);
  assert.match(h, />Cy<\/a>[^<]*<span class="aside">Requested</);
  assert.deepEqual(addBtns(h), []);
});

test("board: no name nag when you have a name; nag links to #profile when you don't", () => {
  assert.doesNotMatch(boardHtml([row("Ann")], false, fr()), /Pick a name to add friends/);
  assert.match(boardHtml([row("Ann")], false, fr({ name: null })), /<button[^>]*data-act="pickName"[^>]*>Pick a name to add friends<\/button>/);
  assert.match(boardHtml([row("Ann")], false, fr({ name: "" })), /Pick a name to add friends/);
});

// Seat control (lobby) after the refactor: same rules as before.
const human = (name, lb, i) => ({ kind: "human", name, lb, connected: true, agent: null, i });
const lobby = (seats) => ({ code: "ABCD", phase: "lobby", host: 0, numPlayers: 4, numDecks: 1, target: 6, moveSecs: 30, botWait: "3-5", rated: false, scores: [0, 0, 0, 0], seats });
const seats = [human("Host", "Me"), human("P1", "Ann"), human("P2", "Bob"), human("P3", "Cy")];
const lob = (friends, ss = seats, seat = 0) => lobbyHtml({ lobby: lobby(ss), seat, agents: [], models: [], link: "x", pending: false, friends });

test("lobby seat: Add friend / Accept / Requested / Friends per seat lb; none for self seat", () => {
  const h = lob(fr({ friends: [{ name: "Bob" }], incoming: ["Cy"], sent: [] }));
  assert.deepEqual(addBtns(h), [["Ann", "Add friend"], ["Cy", "Accept"]]);
  assert.match(h, /Friends</);
  assert.match(lob(fr({ sent: ["Ann"] })), /Requested/);
});

test("lobby seat: no control for self seat even with another lb, bot, no lb, no name of your own, or friends undefined", () => {
  assert.deepEqual(addBtns(lob(fr(), seats, 1)).map((x) => x[0]), ["Bob", "Cy"], "seat 1 (Ann) gets none for itself; seat 0 lb is my own name");
  const ss = [human("Host", "Me"), { kind: "bot", name: "Bot", connected: true, agent: "greedy" }, human("P2", null), human("P3", "Me")];
  assert.deepEqual(addBtns(lob(fr(), ss)), [], "bot, null lb, and a seat whose lb is my own name");
  assert.deepEqual(addBtns(lob(fr({ name: null }))), []);
  assert.deepEqual(addBtns(lob(undefined)), []);
});
