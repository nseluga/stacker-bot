// Edge cases for the first-visit "Were you invited by a friend?" screen: the refer lookup (leaderboard.ownerOf), the
// server's refer replies, the gate markup, and the iOS-Safari #ref redirect test.
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { register } from "node:module";
import { openLeaderboard } from "../server/leaderboard.js";
import { startServer } from "../server/index.js";

const A = "qa-owner-a-0001", B = "qa-owner-b-0002", C = "qa-owner-c-0003";
const fresh = (season = 1, reserved = []) => { const f = path.join(mkdtempSync(path.join(tmpdir(), "inv-")), "results.jsonl"); return { f, open: (s = season) => openLeaderboard(f, reserved, {}, s) }; };

test("ownerOf: any case, surrounding spaces, unknown is null, bots come back as bot:<name>", () => {
  const { open } = fresh(1, ["Greedy"]);
  const lb = open();
  lb.claim("Alice", A);
  assert.equal(lb.ownerOf("alice"), A);
  assert.equal(lb.ownerOf("ALICE"), A);
  assert.equal(lb.ownerOf("  aLiCe  "), A);
  assert.equal(lb.ownerOf("Alic"), null);
  assert.equal(lb.ownerOf(""), null);
  assert.equal(lb.ownerOf("greedy"), "bot:Greedy");
});

test("ownerOf: last season's name finds someone only until they pick again, or until a newcomer takes the name", () => {
  const { f, open } = fresh();
  const one = open(1);
  one.claim("Alice", A); one.claim("Bob", B);
  one.follow(A, "Bob", true); // gives was-names a row source? no: names alone are enough
  const two = open(2);
  assert.equal(two.nameOf(B), null);
  assert.equal(two.ownerOf("bOB"), B, "last-season name, any case");
  assert.ok(two.claim("Bobby", B));
  assert.equal(two.ownerOf("Bob"), null, "picked a new name: the old one finds nobody");
  assert.equal(two.ownerOf("bobby"), B);
  // A newcomer takes Alice's old name this season: the new holder is the one found.
  assert.ok(two.claim("Alice", C));
  assert.equal(two.ownerOf("alice"), C);
  assert.equal(openLeaderboard(f, [], {}, 2).ownerOf("alice"), C, "same after a reload");
});

test("ownerOf matches addFriend's lookup (follow) for the same typed name", () => {
  const { open } = fresh();
  open(1).claim("Dana", A);
  const lb = open(2);
  lb.claim("Eve", B);
  assert.equal(lb.follow(B, "dANA", true), null);
  assert.equal(lb.ownerOf("dANA"), A);
});

const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
async function ask(server, m) {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  const got = [];
  ws.on("message", (d) => got.push(JSON.parse(d)));
  await new Promise((r) => ws.once("open", r));
  ws.send(JSON.stringify(m));
  for (let i = 0; i < 400; i++) { const x = got.find((g) => ["locker", "error", "profile"].includes(g.type)); if (x) { ws.close(); return x; } await new Promise((r) => setTimeout(r, 5)); }
  ws.close(); throw new Error("no reply");
}

test("refer: bad names are errors, a self-invite in another case is refused, only the success reply says referred", async () => {
  const dir = mkdtempSync(path.join(tmpdir(), "ref-edge-"));
  const s = await startServer({ botDelayMs: 0, models: [], gamesFile: null, resultsFile: path.join(dir, "results.jsonl"), crateRandom: () => 0 });
  servers.push(s);
  const INV = "qa-inviter-aaaa";
  await ask(s, { type: "rename", pid: INV, name: "Inviter" });
  const err = async (m) => (await ask(s, { type: "refer", pid: "qa-newbie-0001", ...m })).message;
  assert.equal(await err({ name: "" }), "no player goes by that name");
  assert.equal(await err({ name: "   " }), "no player goes by that name");
  assert.equal(await err({ name: 42 }), "no player goes by that name");
  assert.equal(await err({}), "no player goes by that name");
  assert.equal(await err({ name: "Inviter2" }), "no player goes by that name");
  assert.equal(await err({ name: "greedy" }), "no player goes by that name", "a bot's name, any case");
  assert.equal((await ask(s, { type: "refer", pid: INV, name: "iNvItEr" })).message, "you can't invite yourself");
  const ok = await ask(s, { type: "refer", pid: "qa-newbie-0001", name: "  INVITER " });
  assert.equal(ok.type, "locker");
  assert.equal(ok.referred, true);
  assert.equal(ok.crates.legendary, 1);
  assert.match(ok.gift.message, /^Inviter invited you/, "the gift names the inviter as they spell it");
  assert.equal((await ask(s, { type: "refer", pid: "qa-newbie-0001", name: "Inviter" })).message, "invites are for new players");
  assert.equal((await ask(s, { type: "locker", pid: "qa-newbie-0001" })).referred, undefined, "a plain locker reply is not referred");
});

test("inviteAskHtml: the gate has the field, both buttons, escapes name and error, flags a bad field", async () => {
  register("./qa-ui-hooks.mjs", import.meta.url); // client imports "/engine/..."
  const { inviteAskHtml } = await import("../client/render.js");
  const html = inviteAskHtml({ name: '"><img src=x onerror=1>', err: "<b>No</b>", pending: false });
  assert.ok(html.includes('id="rname"') && html.includes('data-act="inviteSend"') && html.includes('data-act="inviteSkip"'));
  assert.ok(!html.includes("<img") && !html.includes("<b>No"), "escaped");
  assert.ok(html.includes('aria-invalid="true"'));
  assert.ok(!inviteAskHtml({}).includes("aria-invalid"));
  assert.ok(inviteAskHtml({}).includes("Invited by a friend, or got a code?"));
});

// app.js can't be imported (it needs the DOM), so run its IOS line with a stub navigator.
const IOS_LINE = readFileSync(new URL("../client/app.js", import.meta.url), "utf8").match(/const IOS = (.*);/)[1];
const isIOS = (userAgent, maxTouchPoints = 0) => new Function("navigator", `return ${IOS_LINE}`)({ userAgent, maxTouchPoints });
test("IOS detection: iPhone, iPad, iPad in desktop mode; not Mac, Android, Windows", async () => {
  const { APP_STORE_WEB } = await import("../client/render.js");
  assert.equal(APP_STORE_WEB, "https://apps.apple.com/app/id6843182837");
  assert.ok(isIOS("Mozilla/5.0 (iPhone; CPU iPhone OS 17_5 like Mac OS X) AppleWebKit/605.1.15 Version/17.5 Mobile/15E148 Safari/604.1"));
  assert.ok(isIOS("Mozilla/5.0 (iPad; CPU OS 17_5 like Mac OS X) AppleWebKit/605.1.15 Version/17.5 Mobile/15E148 Safari/604.1"));
  assert.ok(isIOS("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 Version/17.5 Safari/605.1.15", 5));
  assert.ok(!isIOS("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 Version/17.5 Safari/605.1.15", 0));
  assert.ok(!isIOS("Mozilla/5.0 (Linux; Android 14; Pixel 8) Chrome/126.0 Mobile Safari/537.36", 5));
  assert.ok(!isIOS("Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/126.0 Safari/537.36", 10));
});
