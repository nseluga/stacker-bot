// Lobby popups: the host's table settings in the settings sheet (Bot thinking time only where bots exist) and the Friends
// sheet's own error line.
import assert from "node:assert/strict";
import { test } from "node:test";
import { readFileSync } from "node:fs";
import { register } from "node:module";

register("./qa-ui-hooks.mjs", import.meta.url);

const { lobbyHtml } = await import("../client/render.js");
const models = JSON.parse(readFileSync(new URL("../models.json", import.meta.url), "utf8")); // the specialist seats 4 only
const seat = (kind, name) => ({ kind, name, connected: true, agent: kind === "bot" ? "greedy" : null });
const lobby = (n) => ({ code: "ABCD", phase: "lobby", host: 0, numPlayers: n, numDecks: 1, target: 6, moveSecs: 30, botWait: "3-5", rated: false, scores: Array(n).fill(0), seats: [seat("human", "Me"), ...Array.from({ length: n - 1 }, () => ({ kind: "open", name: "", connected: false, agent: null }))] });
const friends = { name: "Me", friends: [], incoming: [], sent: [] };
const render = (n, over = {}) => lobbyHtml({ lobby: lobby(n), seat: 0, agents: ["specialist-v1.0"], models, link: "x", pending: false, friends, ...over });

test("settings sheet: Bot thinking time shows at a 4-player table, is absent at 5 and up", () => {
  assert.match(render(4, { sheet: "settings" }), /id="stbot"/);
  for (const n of [5, 6, 7, 8]) assert.doesNotMatch(render(n, { sheet: "settings" }), /id="stbot"/, `${n} players`);
});

test("settings sheet: table settings for the host only, and the Play to box carries the table's value with the 1-1000 bounds", () => {
  const html = render(4, { sheet: "settings" });
  assert.doesNotMatch(render(4), /id="sttarget"/, "closed sheet: no settings on the page");
  assert.match(html, /<input id="sttarget" type="number" min="1" max="1000" value="6">/);
  assert.doesNotMatch(lobbyHtml({ lobby: { ...lobby(4), host: 1, seats: [seat("human", "Me"), seat("human", "Host"), ...lobby(4).seats.slice(2)] }, seat: 0, agents: ["specialist-v1.0"], models, link: "x", pending: false, friends, sheet: "settings" }), /id="sttarget"/);
});

test("friends sheet: a friend error renders inside .fsheet, none when there is no error", () => {
  const sheet = (html) => html.slice(html.indexOf('class="fsheet'));
  const bad = render(4, { fsheet: true, err: { at: "friend", msg: "Nobody has that leaderboard name." } });
  assert.match(sheet(bad), /<span class="ferr" role="alert">Nobody has that leaderboard name\.<\/span>/);
  assert.match(sheet(bad), /class="fsheet open"/);
  assert.match(sheet(render(4, { fsheet: true })), /<span class="ferr" role="alert"><\/span>/);
});
