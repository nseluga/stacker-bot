// Being found and what a new visitor meets: the ?src= skip of the invite screen, the rating prompt, and the pages search engines read.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { after, test } from "node:test";

import { startServer } from "../server/index.js";

const app = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
const visitCode = app.slice(app.indexOf('if (location.hash.startsWith("#ref=")'), app.indexOf("let pid = pref.get"));
function visit(search, hash = "", stored = {}) {
  const mem = { ...stored }, S = {}, location = { search, hash, pathname: "/" };
  const pref = { get: (k) => mem[k] ?? null, set: (k, v) => { mem[k] = v; } };
  const history = { replaceState: (_s, _t, url) => { location.hash = url.includes("#") ? url.slice(url.indexOf("#")) : ""; } };
  new Function("S", "pref", "location", "history", "IOS", "inApp", "APP_STORE_WEB", "PLATFORM", visitCode)(S, pref, location, history, false, () => false, "", "web");
  return { gate: !!S.gate, hash: location.hash, ref: mem.ref || null, src: mem.src, invAsked: mem.invAsked };
}

test("a first visit: tagged links go straight to the tutorial, video and bio ones with STACK; others see the invite screen", () => {
  assert.deepEqual(visit("?src=v12"), { gate: false, hash: "#tutorial", ref: "STACK", src: "v12", invAsked: "1" });
  assert.deepEqual(visit("?src=IG-Bio"), { gate: false, hash: "#tutorial", ref: "STACK", src: "ig-bio", invAsked: "1" });
  assert.deepEqual(visit("?src=rules"), { gate: false, hash: "#tutorial", ref: null, src: "rules", invAsked: "1" });
  assert.deepEqual(visit(""), { gate: true, hash: "#tutorial", ref: null, src: "direct", invAsked: "1" });
  assert.equal(visit("?src=v12", "#ref=ann").ref, "ann", "a friend's link wins over STACK");
  assert.deepEqual(visit("?src=v12", "", { pid: "p" }), { gate: false, hash: "", ref: null, src: undefined, invAsked: undefined }, "a returning player: nothing");
});

const rateCode = app.slice(app.indexOf("const RATE_AFTER"), app.indexOf("let pushAsked = false;"));
function rater({ up = true, crate = false, ...stored } = {}) {
  const mem = { ...stored }, S = {};
  let asks = 0;
  const pref = { get: (k) => mem[k] ?? null, set: (k, v) => { mem[k] = v; } };
  const ask = new Function("S", "pref", "HOLD_MS", "screenKind", "setTimeout", "document", "AppReview", `${rateCode}\nreturn askRating;`)(S, pref, 0, () => (up ? "results" : "home"), (f) => f(), { querySelector: () => (crate ? {} : null) }, { requestReview: async () => { asks++; } });
  return (played) => { const was = asks; ask(played); return asks > was; };
}

test("rating: the first win past 3 matches and the first past 20, once each; only with the results still up", () => {
  const win = rater();
  assert.deepEqual([1, 3, 4, 5, 20, 21, 22, 90].map(win), [false, false, true, false, false, true, false, false]);
  const late = rater();
  assert.deepEqual([50, 51].map(late), [true, false], "already past 20: once in total");
  assert.equal(rater({ up: false })(4), false);
  assert.equal(rater({ crate: true })(4), false, "a crate is open over the results");
});

test("rating: only a match you won, at a real table, in an app that has the prompt, looks at your count", () => {
  const line = app.match(/\n\s*(if \(AppReview && .*)/)[1];
  const won = ({ plugin = {}, winner = 0, seat = 0, lobby = {} }) => {
    const S = { joined: { seat }, lobby }; let sent = false;
    new Function("S", "AppReview", "m", "net", "pid", line)(S, plugin, { matchWinner: winner }, { send: () => (sent = true) }, "p");
    return sent;
  };
  assert.equal(won({}), true);
  assert.equal(won({ winner: 1 }), false, "lost");
  assert.equal(won({ winner: null }), false, "a hand, not the match");
  assert.equal(won({ lobby: { tutorial: true } }), false);
  assert.equal(won({ lobby: { scenario: {} } }), false);
  assert.equal(won({ plugin: false }), false, "no plugin");
});

let server;
after(() => server?.close());
test("search pages: every sitemap address, robots.txt and the preview image are served with their type", async () => {
  server = await startServer({ botDelayMs: 0, models: [], gamesFile: null, resultsFile: null });
  const get = (p) => fetch(`http://localhost:${server.port}${p}`);
  const map = await get("/sitemap.xml");
  assert.match(map.headers.get("content-type"), /^application\/xml/);
  const paths = [...(await map.text()).matchAll(/<loc>https:\/\/stackerbot\.org(\/[^<]*)<\/loc>/g)].map((m) => m[1]);
  assert.equal(paths.length, 3);
  for (const p of paths) {
    const res = await get(p), html = await res.text();
    assert.equal(res.status, 200, p);
    assert.match(res.headers.get("content-type"), /^text\/html/);
    assert.ok(html.includes(`<link rel="canonical" href="https://stackerbot.org${p}">`), `${p} canonical`);
    assert.match(html, /<meta name="description" content="[^"]{50,160}">/);
  }
  assert.match(await (await get("/robots.txt")).text(), /Sitemap: https:\/\/stackerbot\.org\/sitemap\.xml/);
  assert.equal((await get("/preview.jpg")).headers.get("content-type"), "image/jpeg");
});
