// Auras: the Frost crown ices its wearer's quarter of the table, their spot and their shoulders; every Stacker Pass's last tier item carries one.
import { test } from "node:test";
import assert from "node:assert/strict";
import { AURAS, ITEMS, PASSES, auraOf } from "../client/cosmetics.js";

test("every Stacker Pass's last tier item has an aura", () => {
  for (const [season, { tiers }] of Object.entries(PASSES)) {
    const last = tiers.findLast((t) => t.item);
    assert.ok(last && AURAS[last.item], `${season}: top pass item ${last?.item} has no aura`);
  }
});

test("auras are on real items only", () => {
  for (const id of Object.keys(AURAS)) assert.ok(ITEMS.has(id), id);
});

test("auraOf reads the worn look", () => {
  assert.equal(auraOf({ base: "custom", hat: "frostcrown" }), "frost");
  assert.equal(auraOf({ base: "frog", hat: "frostcrown" }), "frost");
  assert.equal(auraOf({ base: "custom", hat: "crown" }), null);
  assert.equal(auraOf("robot"), null);
  assert.equal(auraOf(null), null);
});

test("lobby: a Frost crown wearer ices their quarter of the table, stands on ice and gets snow; nobody wearing it, none of that", async () => {
  const { register } = await import("node:module");
  register("./qa-ui-hooks.mjs", import.meta.url); // client imports "/engine/..."
  const { lobbyHtml } = await import("../client/render.js");
  const seat = (name, look) => ({ kind: "human", name, lb: null, look, bomb: "normal", frame: null, connected: true });
  const lobby = (look) => ({ code: "ABCD", phase: "lobby", numPlayers: 3, numDecks: 1, scenario: false, tutorial: false, target: 50, host: 0, deck: null,
    seats: [seat("Me", null), seat("Ann", look), { kind: "open", name: null, look: null, bomb: "normal", frame: null, connected: false }],
    scores: [0, 0, 0], handNumber: 0, watchers: 0, ready: [], readyNeeded: 0 });
  const args = { seat: 0, agents: [], link: "x", friends: null };
  const frosty = lobbyHtml({ ...args, lobby: lobby({ base: "custom", hat: "frostcrown" }) });
  assert.equal(frosty.match(/class="icerim"/g).length, 1); // only Ann's quarter of the table
  assert.match(frosty, /class="icerim" style="rotate:/);
  assert.equal(frosty.match(/class="icebits"/g).length, 1); // ice under Ann only
  assert.equal(frosty.match(/class="snow"/g).length, 1); // snow on Ann only
  assert.match(frosty, /class="pod [^"]*aura-frost[^"]*" data-seat="1"/);
  const plain = lobbyHtml({ ...args, lobby: lobby({ base: "custom", hat: "crown" }) });
  assert.doesNotMatch(plain, /aura-frost|icerim|icebits|class="snow"/);
});
