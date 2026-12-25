// app.js adds the tab bar to the menu's pages, so their own markup has none; the leaderboard needs no back link, its tab is lit.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";

register("./qa-ui-hooks.mjs", import.meta.url);
const read = (f) => readFileSync(new URL(`../client/${f}`, import.meta.url), "utf8");
const noBar = (html) => { assert.doesNotMatch(html, /class="[^"]*\btabs\b/); assert.doesNotMatch(html, /<nav\b/); assert.doesNotMatch(html, /appnav/); };

test("leaderboard: no back link and no bar of its own, in ranked, all and empty states", async () => {
  const { boardHtml } = await import("../client/render.js");
  const rows = [{ name: "Ann", rating: 1100, matches: 6, wins: 4 }, { name: "Me", rating: 1000, matches: 5, wins: 2, me: true }];
  for (const html of [boardHtml(rows), boardHtml(rows, true), boardHtml([]), boardHtml(rows, false, { name: "Me", friends: [], incoming: [], sent: [] }, null)]) {
    noBar(html);
    assert.doesNotMatch(html, /class="backlink"/);
  }
});

test("howto, ratings, past games, player page: no tab bar of their own; their back links survive", async () => {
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

test("css: on a phone the toasts sit above the bar, on every page that has one", () => {
  const m = read("mobile.css"), s = read("style.css");
  assert.match(m, /body:has\(\.tabs\.nav\) #notice \{[^}]*bottom: calc\(var\(--bar\) \+ 24px/);
  assert.match(m, /body:has\(\.tabs\.nav\) \.cratenote \{[^}]*bottom: calc\(var\(--bar\) \+ 24px/);
  assert.match(s, /body:has\(\.tabs\.nav\) #error \{[^}]*bottom: calc\(var\(--bar\) \+ 24px/);
  assert.doesNotMatch(s + m, /#screen:has\(> \.appnav\)/);
});

test("leaderboard: 25 players a page, with their real places, and buttons that stop at the ends", async () => {
  const { boardHtml } = await import("../client/render.js");
  const rows = (n) => Array.from({ length: n }, (_, i) => ({ name: `P${i + 1}`, rating: 2000 - i, matches: 6, wins: 1 }));
  const at = (n, page) => { const h = boardHtml(rows(n), true, undefined, null, page); return { places: [...h.matchAll(/<tr class="[^"]*"><td class="num">(\d+)</g)].map((m) => +m[1]), says: /aria-live="polite">([^<]*)</.exec(h)?.[1], off: [...h.matchAll(/data-page="(-?\d+)" aria-label="(\w+)[^"]*" disabled/g)].map((m) => m[2]) }; };
  const span = (a, b) => Array.from({ length: b - a + 1 }, (_, i) => a + i);
  assert.deepEqual(at(60, 0), { places: span(1, 25), says: "1 of 3", off: ["Previous"] });
  assert.deepEqual(at(60, 1), { places: span(26, 50), says: "2 of 3", off: [] });
  assert.deepEqual(at(60, 2), { places: span(51, 60), says: "3 of 3", off: ["Next"] });
  assert.deepEqual(at(50, 2), at(50, 1), "a page that has gone is the last one");
  assert.deepEqual(at(25, 0), { places: span(1, 25), says: undefined, off: [] }, "one page needs no buttons");
});

test("the ratings guide lights Ranks, whichever home tab was last open", () => {
  const line = read("app.js").match(/^const litTab = .*$/m)[0];
  const lit = (r) => new Function("S", "route", `${line} return litTab();`)({ tab: "profile" }, () => r);
  assert.equal(lit({ howto: "ratings" }), "ranks");
  assert.equal(lit({ board: true }), "ranks");
  assert.equal(lit({ howto: "howto" }), "profile");
});

test("the menu's pages all get the bar, except a player's page opened from a table", () => {
  const app = read("app.js"), part = app.slice(app.indexOf("const menuBar ="), app.indexOf("function drawScreen()"));
  const bar = (r, back) => new Function("S", "navHtml", "litTab", "waiting", `${part}; return menuBar;`)({ back }, () => "BAR", () => "", () => ({}))(r);
  for (const r of [{ board: true }, { locker: true }, { games: true }, { howto: "howto" }, { howto: "ratings" }, { player: "Ann" }, { peek: "Ann" }]) assert.equal(bar(r, ["#leaderboard", "Leaderboard"]), "BAR", JSON.stringify(r));
  assert.equal(bar({ player: "Ann" }, ["#lobby=ABCD", "Table"]), "");
  assert.equal(bar({ board: true }, ["#lobby=ABCD", "Table"]), "BAR");
  // The guides' own Home button is on their first step only, so without the bar the last step is a dead end.
  assert.match(app, /show\(menuBar\(r\) \+ howtoHtml\(/);
});
