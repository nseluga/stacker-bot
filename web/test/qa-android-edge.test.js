// Android edges the first tests leave out: token length limits, mixed platforms under the device cap, a dead Android
// token, broken FCM keys, and Android back while seated but looking at another page.
import assert from "node:assert/strict";
import crypto from "node:crypto";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { startServer } from "../server/index.js";
import { openLeaderboard } from "../server/leaderboard.js";
import { makePusher } from "../server/push.js";

const dir = mkdtempSync(join(tmpdir(), "qa-android-"));
const closing = [];
after(() => Promise.all(closing.map((s) => s.close())));
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const droid = (i) => `Dev${i}:APA91b${"aB-_".repeat(30)}`;

test("device cap and token moves with both platforms mixed, platform kept across a reload", () => {
  const file = join(dir, "board.jsonl");
  const apple = "ab".repeat(32), board = openLeaderboard(file);
  board.setPushToken("player-one", apple, true, "ios");
  for (let i = 1; i <= 5; i++) board.setPushToken("player-one", droid(i), true, "android");
  assert.deepEqual(board.pushTokensOf("player-one").map((d) => d.token), [1, 2, 3, 4, 5].map(droid)); // the Apple one was oldest
  board.setPushToken("player-two", droid(3), true, "android"); // the device changes hands
  board.setPushToken("player-two", droid(3), true, "android"); // registering again writes nothing
  board.setPushToken("player-one", droid(5), false);
  board.setPushToken("player-one", droid(5), true, "android"); // removed then re-added
  for (const b of [board, openLeaderboard(file)]) {
    assert.deepEqual(b.pushTokensOf("player-one"), [1, 2, 4, 5].map((i) => ({ token: droid(i), platform: "android" })));
    assert.deepEqual(b.pushTokensOf("player-two"), [{ token: droid(3), platform: "android" }]);
  }
});

const connect = async (s) => {
  const ws = new WebSocket(`ws://localhost:${s.port}/ws`);
  await new Promise((r) => ws.once("open", r));
  ws.ask = (m, type = "friends") => new Promise((resolve) => {
    const on = (d) => { const x = JSON.parse(d); if (x.type === type || x.type === "error") ws.off("message", on), resolve(x); };
    ws.on("message", on);
    ws.send(JSON.stringify(m));
  });
  return ws;
};

test("token limits per platform; a dead Android token is forgotten, a failed send keeps it", async () => {
  const file = join(dir, "results.jsonl");
  let reply = "fail";
  const sent = [];
  const s = await startServer({ botDelayMs: 0, resultsFile: file, gamesFile: null, models: [], rulers: {}, awayMs: 60_000, push: async (...a) => (sent.push(a), reply) });
  closing.push(s);
  const A = "aaaaaaaa-edge-a", B = "bbbbbbbb-edge-b";
  const a = await connect(s), b = await connect(s);
  await a.ask({ type: "rename", pid: A, name: "Edgea" }, "profile");
  await b.ask({ type: "rename", pid: B, name: "Edgeb" }, "profile");
  await a.ask({ type: "addFriend", pid: A, name: "Edgeb" });
  await b.ask({ type: "addFriend", pid: B, name: "Edgea" });
  const send = async (token, platform) => (await b.ask({ type: "pushToken", pid: B, token, platform })).type;
  for (const [token, platform] of [["x".repeat(31), "android"], ["x".repeat(1025), "android"], [`${"x".repeat(40)}\n`, "android"], [`${"é".repeat(40)}`, "android"],
    [["x".repeat(40)], "android"], ["a".repeat(31), "ios"], ["a".repeat(201), "ios"], [droid(1), "ANDROID"], [droid(1), "web"]])
    assert.equal(await send(token, platform), "error", `${platform} ${String(token).slice(0, 20)} ${token.length}`);
  for (const [token, platform] of [["x".repeat(32), "android"], ["y".repeat(1024), "android"]]) assert.equal(await send(token, platform), "friends");
  b.close();
  await wait(1200);
  await a.ask({ type: "create", name: "Edgea", pid: A, numPlayers: 3 }, "lobby");
  const invite = async () => (sent.length = 0, (await a.ask({ type: "invite", pid: A, name: "Edgeb" }, "inviteSent")).type);
  assert.equal(await invite(), "inviteSent");
  assert.equal(sent.length, 2);
  reply = "gone";
  assert.equal(await invite(), "inviteSent"); // both were kept after "fail"
  assert.equal(sent.length, 2);
  await wait(50);
  assert.equal(await invite(), "error"); // nothing left to reach
  assert.equal(readFileSync(file, "utf8").split("\n").filter((l) => l.includes('"on":false')).length, 2);
  a.close();
});

test("a broken FCM key does not take the server or Apple push down", () => {
  const p8 = join(dir, "apns.p8");
  writeFileSync(p8, crypto.generateKeyPairSync("ec", { namedCurve: "P-256" }).privateKey.export({ type: "pkcs8", format: "pem" }));
  const apns = { APNS_KEY_FILE: p8, APNS_KEY_ID: "a", APNS_TEAM_ID: "b" };
  const file = (name, text) => (writeFileSync(join(dir, name), text), join(dir, name));
  for (const FCM_KEY_FILE of [join(dir, "missing.json"), file("empty.json", ""), file("text.json", "not json"), file("nokey.json", '{"project_id":"x"}'), file("junk.json", '{"private_key":"MARKER123"}'), dir]) {
    const warned = [], warn = console.warn;
    console.warn = (...x) => warned.push(x.join(" "));
    let push;
    assert.doesNotThrow(() => (push = makePusher({ ...apns, FCM_KEY_FILE })), FCM_KEY_FILE);
    console.warn = warn;
    assert.equal(push.sends.ios, true, FCM_KEY_FILE);
    assert.equal(push.sends.android, false, FCM_KEY_FILE);
    assert.ok(warned.length === 1 && !warned[0].includes("MARKER123"), warned.join());
  }
});

test("back on another page while seated returns to the table or home, never leaves it", () => {
  const app = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
  const from = app.indexOf("let backAt ="), src = app.slice(from, app.indexOf('window.addEventListener("hashchange"', from));
  for (const phase of ["lobby", "hand"]) {
    const did = [];
    let press = null;
    const App = { addListener: (_, f) => (press = f), minimizeApp: () => did.push("minimize") };
    const env = {
      S: { gate: null, menu: null, joined: { seat: 0, code: "ABCD" }, lobby: { phase }, tab: "play" },
      document: { querySelector: () => null, querySelectorAll: () => [] }, location: { hash: "#player=Greedo" },
      window: { Capacitor: { Plugins: { App } } }, emotePop: { hidden: true }, performance: { now: () => 10_000 }, route: () => ({ player: "Greedo" }),
      leaveTable: () => did.push("leave"), notice: () => did.push("leave warning"), render() {}, inviteDone() {}, emotePicker() {}, closeMenu() {}, setPop() {}, setTab() {},
    };
    new Function(...Object.keys(env), src)(...Object.values(env));
    press();
    assert.deepEqual(did, [], phase);
  }
});
