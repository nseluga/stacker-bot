// Tracked links (/go/TAG) and post codes (STACK51): where a tap goes, what it logs, and what the code records.
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, existsSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { goTarget, startServer } from "../server/index.js";

const IPHONE_IG = "Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Mobile/15E148 Instagram 360.0.0.0 (iPhone15,2; iOS 18_1; en_US)";
const ANDROID_TT = "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Mobile Safari/537.36 musical_ly_2023800030 BytedanceWebview/d8a21c6";
const META_BOT = "facebookexternalhit/1.1 (+http://www.facebook.com/externalhit_uatext.php)";

const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
const boot = async (opts = {}) => {
  const dir = mkdtempSync(path.join(tmpdir(), "go-"));
  const s = await startServer({ botDelayMs: 0, models: [], gamesFile: null, resultsFile: path.join(dir, "results.jsonl"), clicksFile: path.join(dir, "clicks.jsonl"), ...opts });
  servers.push(s);
  return { s, dir, clicks: () => (existsSync(path.join(dir, "clicks.jsonl")) ? readFileSync(path.join(dir, "clicks.jsonl"), "utf8").trim().split("\n").map((x) => JSON.parse(x)) : []) };
};
const tap = (s, p, ua, method = "GET") => fetch(`http://localhost:${s.port}${p}`, { method, redirect: "manual", headers: { "user-agent": ua } });

test("goTarget: iPhone to the App Store campaign, others to the web game, robots to the web game", () => {
  assert.deepEqual(goTarget("ig51", IPHONE_IG, "123456"), { location: "https://apps.apple.com/app/apple-store/id6843182837?pt=123456&ct=ig51&mt=8", to: "app-store", app: "instagram", bot: false });
  assert.equal(goTarget("ig51", IPHONE_IG, "").location, "https://apps.apple.com/app/id6843182837", "no provider token: plain App Store page");
  assert.deepEqual(goTarget("tt51", ANDROID_TT, "123456"), { location: "/?src=go-tt51", to: "web", app: "tiktok", bot: false });
  assert.deepEqual(goTarget("ig51", META_BOT, "123456"), { location: "/?src=go-ig51", to: "web", app: null, bot: true });
  assert.equal(goTarget("ig", "", "123456").bot, true, "no user agent counts as a robot");
});

test("/go/TAG redirects, logs GET taps only, keeps no address or agent", async () => {
  const { s, clicks } = await boot({ appStorePt: "123456" });
  let r = await tap(s, "/go/IG51", IPHONE_IG);
  assert.equal(r.status, 302);
  assert.equal(r.headers.get("location"), "https://apps.apple.com/app/apple-store/id6843182837?pt=123456&ct=ig51&mt=8");
  assert.equal(r.headers.get("cache-control"), "no-store");
  r = await tap(s, "/go/tt51/", ANDROID_TT);
  assert.equal(r.headers.get("location"), "/?src=go-tt51");
  r = await tap(s, "/go/ig51", META_BOT, "HEAD");
  assert.equal(r.status, 302);
  const log = clicks();
  assert.equal(log.length, 2, "HEAD is not logged");
  assert.deepEqual(log.map(({ at, ...x }) => x), [{ tag: "ig51", to: "app-store", app: "instagram", bot: false }, { tag: "tt51", to: "web", app: "tiktok", bot: false }]);
  for (const bad of ["/go/", "/go/has space", "/go/a/b", "/go/" + "x".repeat(25)]) assert.notEqual((await tap(s, bad, IPHONE_IG)).status, 302, bad);
  assert.equal(clicks().length, 2);
});

async function ask(s, m) {
  const ws = new WebSocket(`ws://localhost:${s.port}/ws`);
  await new Promise((r) => ws.once("open", r));
  const got = new Promise((r) => ws.on("message", (d) => { const x = JSON.parse(d); if (["locker", "error", "profile"].includes(x.type)) r(x); }));
  ws.send(JSON.stringify(m));
  const x = await got;
  ws.close();
  return x;
}

test("post codes: STACK51 gives the STACK crate and records the post; not a claimable name", async () => {
  const { s, dir } = await boot();
  const r = await ask(s, { type: "refer", pid: "post-code-001", name: " Stack51 " });
  assert.equal(r.type, "locker");
  assert.equal(r.crates.legendary, 1);
  assert.equal(r.gift.message, "Code STACK51 worked. Here's a Legendary crate.");
  const refs = readFileSync(path.join(dir, "lockers.jsonl"), "utf8").trim().split("\n").map((x) => JSON.parse(x)).filter((x) => x.type === "ref");
  assert.deepEqual(refs.map((x) => [x.id, x.by]), [["post-code-001", "code:stack51"]]);
  for (const bad of ["stack12345", "stack-5", "stack 5", "stack5a"]) assert.equal((await ask(s, { type: "refer", pid: "post-code-002", name: bad })).message, "no player goes by that name", bad);
  assert.equal((await ask(s, { type: "rename", pid: "post-code-003", name: "STACK7" })).message, "that name is taken");
  assert.equal((await ask(s, { type: "rename", pid: "post-code-003", name: "stack" })).message, "that name is taken");
});

// The real first-visit code from client/app.js: a tracked link's visitor skips the invite screen and is sent the post's code.
const app = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
function visit(search) {
  const mem = {}, S = {}, location = { search, hash: "", pathname: "/" };
  const pref = { get: (k) => mem[k] ?? null, set: (k, v) => { mem[k] = v; } };
  const history = { replaceState: (_s, _t, url) => { location.hash = url.includes("#") ? url.slice(url.indexOf("#")) : ""; } };
  const code = app.slice(app.indexOf('if (location.hash.startsWith("#ref=")'), app.indexOf("let pid = pref.get"));
  new Function("S", "pref", "location", "history", "IOS", "inApp", "APP_STORE_WEB", "PLATFORM", code)(S, pref, location, history, false, () => false, "", "web");
  return { gate: !!S.gate, ref: mem.ref ?? null, src: mem.src ?? null };
}

test("first visit from /go/: post tags send the post's code, bio tags send STACK", () => {
  assert.deepEqual(visit("?src=go-ig51"), { gate: false, ref: "STACK51", src: "go-ig51" });
  assert.deepEqual(visit("?src=go-tt7"), { gate: false, ref: "STACK7", src: "go-tt7" });
  assert.deepEqual(visit("?src=go-ig"), { gate: false, ref: "STACK", src: "go-ig" });
  assert.deepEqual(visit("?src=v51"), { gate: false, ref: "STACK", src: "v51" }, "video short links unchanged");
});
