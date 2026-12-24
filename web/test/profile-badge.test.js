// QA edge cases for the Profile avatar badge.
import { test } from "node:test";
import assert from "node:assert/strict";
import { register } from "node:module";

register("./qa-ui-hooks.mjs", import.meta.url);

const p = { name: "Me", rating: 1000, matches: 0, wins: 0, recent: [] };
const frog = { base: "frog", hat: "crown", glasses: "none" };

test("someone else's page: no badge even if a look is passed", async () => {
  const { profileHtml } = await import("../client/render.js");
  assert.doesNotMatch(profileHtml(p, null, "", null, frog), /pbadge/);
  assert.doesNotMatch(profileHtml({ missing: true }, null), /pbadge/);
});

test("your page: exactly one badge, even while the profile is loading or missing", async () => {
  const { profileHtml } = await import("../client/render.js");
  for (const body of [undefined, p]) assert.equal((profileHtml(body, "pid", "", null, frog).match(/class="pbadge/g) ?? []).length, 1);
});

test("badge shows the look it is given: two looks render different art", async () => {
  const { profileHtml } = await import("../client/render.js");
  const a = profileHtml(p, "pid", "", null, frog), b = profileHtml(p, "pid", "", null, { base: "frog", hat: "none", glasses: "none" });
  assert.notEqual(a, b);
});

test("a missing look falls back without throwing, badge still links to the Locker", async () => {
  const { homeHtml, profileHtml } = await import("../client/render.js");
  assert.match(profileHtml(p, "pid"), /<a class="pbadge" href="#locker"/);
  assert.match(homeHtml({ tab: "profile", profile: p, err: {} }), /<a class="pbadge" href="#locker"/);
});

test("home: badge only on the Profile tab, none while the profile loads", async () => {
  const { homeHtml } = await import("../client/render.js");
  const html = homeHtml({ tab: "play", profile: p, look: frog, err: {} });
  // panes render every tab (hidden); the badge belongs to the profile pane only
  const pane = html.split(/<[^>]*role="tabpanel"/).filter((s) => /class="pname"/.test(s));
  assert.equal(pane.length, 1);
  assert.doesNotMatch(homeHtml({ tab: "profile", profile: undefined, look: frog, err: {} }), /pbadge/);
});

test("a name with markup is escaped next to the badge", async () => {
  const { homeHtml } = await import("../client/render.js");
  const html = homeHtml({ tab: "profile", profile: { ...p, name: "<b>x</b>" }, look: frog, err: {} });
  assert.match(html, /&lt;b&gt;x&lt;\/b&gt;/);
});

// catches: the Profile tab growing back a maze of buttons: the Locker and past games are two tiles side by side under
// the name, and nothing else on the tab is a button to them.
test("home Profile tab: the Locker and past games are two tiles under the name, the only ways in", async () => {
  const { homeHtml } = await import("../client/render.js");
  const html = homeHtml({ tab: "profile", profile: p, look: frog, err: {} });
  assert.doesNotMatch(html.split(/<p class="pname"[^>]*>/)[1].split("</p>")[0], /href=/, "no link in the name row");
  const doors = html.split('<div class="pdoors">')[1].split("</div>")[0];
  assert.match(doors, /^<a class="pdoor" href="#locker">.*<b>Locker<\/b>.*<a class="pdoor" href="#games">.*<b>Past games<\/b>/);
  assert.doesNotMatch(html, /class="btn[^"]*" href="#(locker|games)"/);
  assert.equal(html.split('<div class="pdoors">').length, 2, "one row of tiles");
});

test("home Profile tab: the Locker tile counts the crates to open, else what you have unlocked", async () => {
  const { homeHtml } = await import("../client/render.js");
  const tile = (locker) => homeHtml({ tab: "profile", profile: p, look: frog, err: {}, locker }).split('<a class="pdoor" href="#locker">')[1].split("</a>")[0];
  assert.match(tile({ have: 10, all: 110, crates: 2 }), /<small>2 crates to open<\/small>.*<i class="badge" aria-label="2 to open">2<\/i>/);
  assert.match(tile({ have: 10, all: 110, crates: 1 }), /<small>1 crate to open<\/small>/);
  assert.match(tile({ have: 10, all: 110, crates: 0 }), /<small>10 of 110 unlocked<\/small><\/span>$/, "no badge");
  assert.match(tile(null), /<small>Your look, decks and crates<\/small><\/span>$/, "Locker still loading");
});
