// Menu pages carry no tab bar; the leaderboard has a back link to Ranks; #ranks opens home at that tab.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";

register("./qa-ui-hooks.mjs", import.meta.url);
const read = (f) => readFileSync(new URL(`../client/${f}`, import.meta.url), "utf8");
const noBar = (html) => { assert.doesNotMatch(html, /class="[^"]*\btabs\b/); assert.doesNotMatch(html, /<nav\b/); assert.doesNotMatch(html, /appnav/); };

test("leaderboard: back link to #ranks first, no tab bar, in ranked, all and empty states", async () => {
  const { boardHtml } = await import("../client/render.js");
  const rows = [{ name: "Ann", rating: 1100, matches: 6, wins: 4 }, { name: "Me", rating: 1000, matches: 5, wins: 2, me: true }];
  for (const html of [boardHtml(rows), boardHtml(rows, true), boardHtml([]), boardHtml(rows, false, { name: "Me", friends: [], incoming: [], sent: [] }, null)]) {
    noBar(html);
    assert.match(html, /<div class="narrow wideboard"><a class="backlink" href="#ranks"><span aria-hidden="true">‹<\/span>Ranks<\/a>/);
    assert.equal((html.match(/class="backlink"/g) ?? []).length, 1);
  }
});

test("howto, ratings, past games, player page: no tab bar; their own back links survive", async () => {
  const r = await import("../client/render.js");
  const how = r.howtoHtml(0, "howto"), rat = r.howtoHtml(0, "ratings");
  noBar(how); noBar(rat);
  assert.match(how, /href="#">Home</);
  assert.match(rat, /href="#leaderboard">Leaderboard</);
  assert.match(r.howtoHtml(1, "howto"), /data-act="howBack"/);
  const games = r.gamesHtml({ list: [], match: null, hand: 0, err: "", code: "" });
  noBar(games); assert.match(games, /class="backlink" href="#profile"/);
  for (const p of [undefined, { missing: true }, { name: "Zed", rating: 1000, matches: 0, wins: 0, recent: [] }]) {
    const html = r.profileHtml(p, null);
    noBar(html); assert.match(html, /class="backlink" href="#leaderboard"/);
  }
});

test("home still has its one tab bar, with all tabs and the open one selected", async () => {
  const { homeHtml, TABS } = await import("../client/render.js");
  for (const tab of TABS) {
    const html = homeHtml({ tab, err: {} });
    assert.equal((html.match(/role="tablist"/g) ?? []).length, 1);
    assert.match(html, new RegExp(`id="tab-${tab}"[^>]*aria-selected="true"|aria-selected="true"[^>]*id="tab-${tab}"`));
  }
});

test("render.js no longer exports the page nav; css has no .appnav", async () => {
  const r = await import("../client/render.js");
  assert.equal(r.appNavHtml, undefined); assert.equal(r.NAV_TAB, undefined);
  for (const f of ["style.css", "mobile.css", "extras.css", "locker.css", "app.js", "render.js"]) assert.doesNotMatch(read(f), /appnav|NAV_TAB|appNavHtml/, f);
});

test("app.js: #play/#ranks/#friends/#profile open home at that tab; every menu route still resolves", () => {
  const a = read("app.js");
  assert.match(a, /TAB_HASH = \{ "#play": "play", "#friends": "friends", "#ranks": "ranks", "#profile": "profile" \}/);
  assert.match(a, /if \(TAB_HASH\[location\.hash\]\) S\.tab = TAB_HASH\[location\.hash\]/); // hashchange, back from the leaderboard
  assert.doesNotMatch(a, /S\.tabFrom = t; location\.hash = ""/); // the old "tab bar on a sub page" bounce is gone
  for (const h of ["#howto", "#ratings", "#leaderboard", "#games", "#locker", "#locker=", "#player="]) assert.ok(a.includes(`"${h}"`) || a.includes(`(${JSON.stringify(h)})`), h);
});

test("css: phone toast offsets apply to home only, so a menu page's toasts sit at the screen bottom", () => {
  const m = read("mobile.css"), s = read("style.css");
  assert.match(m, /body:has\(\.home\) #notice \{[^}]*bottom: calc\(var\(--bar\) \+ 24px/);
  assert.match(m, /body:has\(\.home\) \.cratenote \{[^}]*bottom: calc\(var\(--bar\) \+ 24px/);
  assert.match(s, /body:has\(\.home\) #error \{[^}]*bottom: calc\(var\(--bar\) \+ 24px/);
  assert.doesNotMatch(s + m, /#screen:has\(> \.appnav\)/);
});
