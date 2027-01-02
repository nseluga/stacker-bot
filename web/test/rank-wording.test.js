// The words around ranked play: the lobby's chip and the profile's "unranked" tag.
import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

register("./qa-ui-hooks.mjs", import.meta.url);
const { lobbyHtml, profileHtml } = await import("../client/render.js");

// catches: a table that will rank called casual while a chair is still open, or v0.1 said not to rank.
test("lobby: no verdict until every chair is filled, then ranked or why not", () => {
  const html = (kinds, rated) => lobbyHtml({ seat: 0, agents: [], models: [], link: "x", pending: false,
    lobby: { code: "ABCD", phase: "lobby", numPlayers: 4, numDecks: 1, target: 6, moveSecs: 20, rankedSecs: 20, rated, host: 0, ready: [], seats: kinds.map((kind, i) => ({ kind, name: `p${i}`, connected: true, agent: kind === "bot" ? "specialist-v0.1" : undefined })) } });
  assert.doesNotMatch(html(["human", "bot", "bot", "open"], false), /rankchip/);
  assert.match(html(["human", "bot", "bot", "bot"], true), /rankchip ranked">Ranked match</);
  const casual = html(["human", "bot", "bot", "bot"], false);
  assert.match(casual, /Casual · only stackerbots and players with a name rank/);
  assert.doesNotMatch(casual, /hardest/);
});

// catches: "unranked" beside "Placement 3/5", or the tag missing for someone who has not started.
test("profile: the unranked tag goes once placement starts", () => {
  const p = (matches) => profileHtml({ name: "Ann", named: true, rating: null, rank: null, ranked: 0, best: null, rated: { matches, wins: 0 }, played: matches, won: 0, matches, chance: 0.25, recent: [], picks: { moves: 0, best: 0 }, value: null, finish: null, medals: [], streak: 0, bio: "" }, "pid-00000001");
  assert.match(p(0), /class="tag">unranked</);
  assert.doesNotMatch(p(3), /class="tag">unranked</);
  assert.match(p(3), /Placement 3\/5/);
});
