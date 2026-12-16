// QA edge cases for auras: odd looks never throw or fake an aura.
import { test } from "node:test";
import assert from "node:assert/strict";
import { auraOf } from "../client/cosmetics.js";

test("auraOf: odd looks give no aura and never throw", () => {
  for (const l of [undefined, "", {}, [], 0, { hat: "frostcrown" }, { base: "custom", hat: "frostcrownX" }, { base: "custom", glasses: "frostcrown" },
    "constructor", "__proto__", { base: "__proto__", hat: "toString" }, { hat: null }]) {
    const r = auraOf(l);
    // { hat: "frostcrown" } with no base still wears the hat; everything else is none
    assert.equal(r, l && l.hat === "frostcrown" && !l.base ? "frost" : null, JSON.stringify(l));
  }
});


test("lobby: the ice is turned to the wearer's seat from each viewer's chair (self at the bottom = 180), and a watcher with no seat does not throw", async () => {
  const { register } = await import("node:module");
  register("./qa-ui-hooks.mjs", import.meta.url);
  const { lobbyHtml } = await import("../client/render.js");
  const seat = (name, look) => ({ kind: "human", name, lb: null, look, bomb: "normal", frame: null, connected: true });
  const lobby = { code: "ABCD", phase: "lobby", numPlayers: 4, numDecks: 1, scenario: false, tutorial: false, target: 50, host: 0, deck: null,
    seats: [seat("A", null), seat("W", { base: "custom", hat: "frostcrown" }), seat("C", null), seat("D", null)],
    scores: [0, 0, 0, 0], handNumber: 0, watchers: 0, ready: [], readyNeeded: 0 };
  const rot = (s) => lobbyHtml({ seat: s, agents: [], link: "x", friends: null, lobby }).match(/class="icerim" style="rotate:(-?[\d.]+)deg"/);
  for (const [viewer, want] of [[1, 180], [0, 270], [2, 90], [3, 0]]) assert.equal(Number(rot(viewer)?.[1]) % 360, want, `viewer seat ${viewer}`);
  assert.ok(rot(null)); // a watcher still sees the ice
});
