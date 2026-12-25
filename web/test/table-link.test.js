// Table links: stackerbot.org/t/CODE opens the iPhone app at that table, or the site's join page without it.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";
import { after, test } from "node:test";
import { startServer } from "../server/index.js";

const read = (p) => readFileSync(new URL(p, import.meta.url), "utf8");
const server = await startServer({ port: 0, agents: {}, models: [] });
after(() => server.close());
const get = (p) => fetch(`http://localhost:${server.port}${p}`, { redirect: "manual" });

test("/t/CODE redirects to the join page; anything that is not a table code does not", async () => {
  for (const p of ["/t/ABCD", "/t/abcd", "/t/abcd/"]) {
    const r = await get(p);
    assert.equal(r.status, 302, p);
    assert.equal(r.headers.get("location"), "/#lobby=ABCD", p);
  }
  for (const p of ["/t/", "/t/AB", "/t/ABCDEFGHI", "/t/AB%0D%0AX", "/t/AB/CD"]) assert.equal((await get(p)).status, 404, p);
});

test("Apple's association file names the app that claims this domain", async () => {
  const r = await get("/.well-known/apple-app-site-association");
  assert.equal(r.status, 200);
  assert.equal(r.headers.get("content-type"), "application/json");
  const [d] = (await r.json()).applinks.details;
  const bundle = /PRODUCT_BUNDLE_IDENTIFIER = ([\w.]+);/.exec(read("../app/ios/App/App.xcodeproj/project.pbxproj"))[1];
  const team = /<key>teamID<\/key><string>(\w+)</.exec(read("../app/ExportOptions.plist"))[1];
  assert.deepEqual(d.appIDs, [`${team}.${bundle}`]);
  assert.deepEqual(d.components, [{ "/": "/t/*" }]);
  assert.match(read("../app/ios/App/App/App.entitlements"), /applinks:stackerbot\.org</);
});

test("the app opens only our own table links", () => {
  const re = new Function(`return ${/const code = (\/\^https.*?\/)\.exec\(url\)/.exec(read("../client/app.js"))[1]}`)();
  assert.equal(re.exec("https://stackerbot.org/t/GGHH")[1], "GGHH");
  assert.equal(re.exec("https://www.stackerbot.org/t/gghh?x=1")[1], "gghh");
  for (const u of ["https://evil.org/t/GGHH", "https://stackerbot.org.evil.org/t/GGHH", "https://stackerbot.org/", "https://stackerbot.org/t/GG<b>"]) assert.equal(re.exec(u), null, u);
});

test("join page: an iPhone browser is offered the app, unless it already has a seat or there is no table", async () => {
  register("./qa-ui-hooks.mjs", import.meta.url);
  const { APP_STORE_WEB, joinHtml } = await import("../client/render.js");
  const peek = { phase: "lobby", numPlayers: 4, target: 6, seats: [{ kind: "human", name: "Al" }, { kind: "open" }] };
  const has = (o) => joinHtml({ code: "GGHH", name: "", peek, getApp: true, ...o }).includes(APP_STORE_WEB);
  assert.ok(has({}));
  assert.ok(!has({ getApp: false }) && !has({ mine: true }) && !has({ peek: null }) && !has({ peek: undefined }));
  const html = (p) => joinHtml({ code: "GGHH", name: "", peek: p, getApp: true });
  assert.match(html(peek), /join in this browser/);
  for (const p of [{ ...peek, phase: "playing" }, { ...peek, seats: [peek.seats[0]] }]) assert.doesNotMatch(html(p), /join in this browser/); // only Watch is offered
});
