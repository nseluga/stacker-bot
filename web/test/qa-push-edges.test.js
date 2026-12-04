// QA edge cases for iOS push: the APNs sender against a local HTTP/2 server, the no-APNS fallback, persistence,
// token ownership, no pid leaks, online/table/away rules.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import crypto from "node:crypto";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import http2 from "node:http2";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { makePusher } from "../server/push.js";
import { startServer } from "../server/index.js";

process.env.NODE_TLS_REJECT_UNAUTHORIZED = "0";
const dir = mkdtempSync(join(tmpdir(), "qa-push-"));
const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));

// ---- makePusher against a local APNs stand-in ----
test("makePusher: null without env; request shape, JWT verifies, 200 ok / 410 gone / 400 BadDeviceToken / 500 fail / dead host fail", async () => {
  assert.equal(makePusher({}), null);
  assert.equal(makePusher({ APNS_KEY_FILE: "x", APNS_KEY_ID: "k" }), null); // missing team id
  const keyFile = join(dir, "k.p8"), pub = crypto.generateKeyPairSync("ec", { namedCurve: "prime256v1" });
  writeFileSync(keyFile, pub.privateKey.export({ type: "pkcs8", format: "pem" }));
  execFileSync("openssl", ["req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", join(dir, "s.key"), "-out", join(dir, "s.crt"), "-subj", "/CN=localhost", "-days", "1"], { stdio: "ignore" });
  const seen = [];
  let status = 200, body = "";
  const srv = http2.createSecureServer({ key: readFileSync(join(dir, "s.key")), cert: readFileSync(join(dir, "s.crt")) }, (req, res) => {
    let b = ""; req.on("data", (d) => (b += d));
    req.on("end", () => { seen.push({ method: req.method, url: req.url, h: req.headers, b }); res.writeHead(status); res.end(body); });
  });
  const sessions = [];
  srv.on("session", (x) => sessions.push(x));
  await new Promise((r) => srv.listen(0, r));
  const env = { APNS_KEY_FILE: keyFile, APNS_KEY_ID: "KEYID12345", APNS_TEAM_ID: "TEAMID1234", APNS_HOST: `localhost:${srv.address().port}` };
  const push = makePusher(env);
  const tok = "ab".repeat(32);
  assert.equal(await push(tok, { title: "T", body: "B", data: { open: "#lobby=XYZ" } }), "ok");
  const r = seen[0];
  assert.equal(r.method, "POST");
  assert.equal(r.url, `/3/device/${tok}`);
  assert.equal(r.h["apns-topic"], "org.stackerbot.app");
  assert.equal(r.h["apns-push-type"], "alert");
  assert.deepEqual(JSON.parse(r.b), { aps: { alert: { title: "T", body: "B" }, sound: "default" }, open: "#lobby=XYZ" });
  const [h, c, sig] = r.h.authorization.replace(/^bearer /, "").split(".");
  assert.deepEqual(JSON.parse(Buffer.from(h, "base64url")), { alg: "ES256", kid: "KEYID12345" });
  const claims = JSON.parse(Buffer.from(c, "base64url"));
  assert.equal(claims.iss, "TEAMID1234");
  assert.ok(Math.abs(claims.iat - Date.now() / 1000) < 5);
  assert.ok(crypto.verify("sha256", Buffer.from(`${h}.${c}`), { key: pub.publicKey, dsaEncoding: "ieee-p1363" }, Buffer.from(sig, "base64url")));
  assert.equal(Buffer.from(sig, "base64url").length, 64); // raw r||s, not DER
  // second push reuses the same JWT (not re-signed per push)
  await push(tok, { title: "T", body: "B" });
  assert.equal(seen[1].h.authorization, r.h.authorization);
  assert.equal(JSON.parse(seen[1].b).open, undefined);
  // custom topic
  assert.equal(await makePusher({ ...env, APNS_TOPIC: "x.y.z" })(tok, { title: "t", body: "b" }), "ok");
  assert.equal(seen.at(-1).h["apns-topic"], "x.y.z");
  status = 410; body = JSON.stringify({ reason: "Unregistered" });
  assert.equal(await push(tok, { title: "T", body: "B" }), "gone");
  status = 400; body = JSON.stringify({ reason: "BadDeviceToken" });
  assert.equal(await push(tok, { title: "T", body: "B" }), "gone");
  status = 500; body = JSON.stringify({ reason: "InternalServerError" });
  const warn = console.warn; console.warn = () => {};
  assert.equal(await push(tok, { title: "T", body: "B" }), "fail");
  status = 403; body = JSON.stringify({ reason: "InvalidProviderToken" });
  assert.equal(await push(tok, { title: "T", body: "B" }), "fail"); // auth trouble must not drop the token
  console.warn = warn;
  srv.close(); sessions.forEach((x) => x.destroy());
  // dead host: never rejects, never hangs
  const dead = makePusher({ ...env, APNS_HOST: "localhost:9" });
  assert.equal(await dead(tok, { title: "T", body: "B" }), "fail");
  assert.equal(await dead(tok, { title: "T", body: "B" }), "fail"); // reconnects
});

test("makePusher: unreadable key file throws at startup (not silently at first push)", () => {
  assert.throws(() => makePusher({ APNS_KEY_FILE: join(dir, "nope.p8"), APNS_KEY_ID: "a", APNS_TEAM_ID: "b" }));
});

// ---- server ----
const sent = [];
const connect = async (s) => {
  const ws = new WebSocket(`ws://localhost:${s.port}/ws`);
  ws.msgs = [];
  ws.on("message", (d) => ws.msgs.push(JSON.parse(d)));
  await new Promise((r) => ws.once("open", r));
  ws.ask = (m, type = "friends") => new Promise((resolve) => {
    const on = (d) => { const x = JSON.parse(d); if (x.type === type || x.type === "error") ws.off("message", on), resolve(x); };
    ws.on("message", on);
    ws.send(JSON.stringify(m));
  });
  return ws;
};
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const P = { a: "aaaaaaaa-qa-alice", b: "bbbbbbbb-qa-bob", c: "cccccccc-qa-carol" };
const T = (n) => String(n).repeat(64).slice(0, 64);
const boot = async (opts = {}) => {
  const s = await startServer({ botDelayMs: 0, resultsFile: null, gamesFile: null, models: [], rulers: {}, ...opts });
  servers.push(s);
  return s;
};
async function trio(s, { tokenFor = [] } = {}) {
  const w = { a: await connect(s), b: await connect(s), c: await connect(s) };
  for (const [k, n] of [["a", "Alice"], ["b", "Bob"], ["c", "Carol"]]) await w[k].ask({ type: "rename", pid: P[k], name: n }, "profile");
  for (const [x, y, nx, ny] of [["a", "b", "Alice", "Bob"], ["a", "c", "Alice", "Carol"]]) {
    await w[x].ask({ type: "addFriend", pid: P[x], name: ny });
    await w[y].ask({ type: "addFriend", pid: P[y], name: nx });
  }
  return w;
}

test("no APNS: pushToken accepted but no push flag, offline invite refused, nothing sent", async () => {
  const s = await boot({ push: null });
  const w = await trio(s);
  await w.b.ask({ type: "pushToken", pid: P.b, token: T("a") });
  w.b.close(); await wait(1200);
  const fr = (await w.a.ask({ type: "friends", pid: P.a })).friends;
  assert.deepEqual(fr.find((f) => f.name === "Bob"), { name: "Bob", status: "offline" });
  assert.equal(JSON.stringify(fr).includes("push"), false);
  await w.a.ask({ type: "create", name: "Alice", pid: P.a, numPlayers: 3 }, "lobby");
  assert.equal((await w.a.ask({ type: "invite", pid: P.a, name: "Bob" }, "inviteSent")).message, "they're not online");
  w.a.close(); await wait(50);
  const a2 = await connect(s); await a2.ask({ type: "friends", pid: P.a }); // would be an "is on" push
  a2.close(); w.c.close();
});

test("push: bad tokens refused, on:false removes, token owned by one pid, uppercase normalized, max 5 devices, pid never in friends payload", async () => {
  const push = async (t, m) => (sent.push([t, m]), "ok");
  const s = await boot({ push });
  const w = await trio(s);
  for (const bad of [undefined, 5, "", "xyz", "g".repeat(64), "ab".repeat(10), "a".repeat(201), null, {}])
    assert.equal((await w.b.ask({ type: "pushToken", pid: P.b, token: bad })).message, "bad push token", String(bad));
  assert.equal((await w.b.ask({ type: "pushToken", pid: "short", token: T("a") })).message, "bad pid");
  for (let i = 1; i <= 6; i++) await w.b.ask({ type: "pushToken", pid: P.b, token: T(i) });
  // oldest (1) dropped, 2..6 stay
  w.a.msgs.length = 0;
  await w.a.ask({ type: "create", name: "Alice", pid: P.a, numPlayers: 3 }, "lobby");
  w.b.close(); await wait(1200);
  sent.length = 0;
  await w.a.ask({ type: "invite", pid: P.a, name: "Bob" }, "inviteSent");
  assert.deepEqual(sent.map(([t]) => t).sort(), [2, 3, 4, 5, 6].map(T).sort());
  // on:false removes one
  const b2 = await connect(s);
  await b2.ask({ type: "pushToken", pid: P.b, token: T(2).toUpperCase(), on: false });
  b2.close(); await wait(100);
  sent.length = 0;
  await w.a.ask({ type: "invite", pid: P.a, name: "Bob" }, "inviteSent");
  assert.equal(sent.some(([t]) => t === T(2)), false);
  assert.equal(sent.length, 4);
  // removing a token you don't own does nothing (Carol can't unregister Bob's)
  const c2 = await connect(s);
  await c2.ask({ type: "pushToken", pid: P.c, token: T(3), on: false });
  // ...but registering it moves it
  await c2.ask({ type: "pushToken", pid: P.c, token: T(3) });
  c2.close(); w.c.close(); await wait(1200);
  sent.length = 0;
  await w.a.ask({ type: "invite", pid: P.a, name: "Bob" }, "inviteSent");
  assert.equal(sent.some(([t]) => t === T(3)), false);
  sent.length = 0;
  await w.a.ask({ type: "invite", pid: P.a, name: "Carol" }, "inviteSent");
  assert.deepEqual(sent.map(([t]) => t), [T(3)]);
  // no pid anywhere in what a friend receives
  const all = JSON.stringify(w.a.msgs);
  for (const p of Object.values(P)) if (p !== P.a) assert.equal(all.includes(p), false, `leaked ${p}`);
  assert.equal(all.includes("ab".repeat(8)), false);
  for (const [, m] of sent) assert.equal(JSON.stringify(m).includes("-qa-"), false);
  w.a.close();
});

test("push: friend online / at a table gets the normal invite and no push; away < window no push; no token no push; invite needs a table", async () => {
  const push = async (t, m) => (sent.push([t, m]), "ok");
  const s = await boot({ push, awayMs: 400 });
  const w = await trio(s);
  await w.b.ask({ type: "pushToken", pid: P.b, token: T(7) });
  await w.a.ask({ type: "create", name: "Alice", pid: P.a, numPlayers: 3 }, "lobby");
  sent.length = 0;
  // Bob online with a token: ordinary `invited`, no push
  const got = new Promise((r) => w.b.once("message", function f(d) { const m = JSON.parse(d); m.type === "invited" ? r(m) : w.b.once("message", f); }));
  await w.a.ask({ type: "invite", pid: P.a, name: "Bob" }, "inviteSent");
  const inv = await got;
  assert.equal(inv.from, "Alice");
  assert.equal(JSON.stringify(inv).includes(P.a), false);
  assert.equal(sent.length, 0);
  // Bob quickly leaves and returns (< awayMs): Carol (no token) and Alice (online) get nothing; sent stays empty
  w.b.close(); await wait(100);
  const b2 = await connect(s); await b2.ask({ type: "friends", pid: P.b });
  assert.equal(sent.length, 0);
  // Alice (online, no token) goes away > awayMs and comes back: Bob is online -> no push even though he has a token
  w.a.close(); await wait(500);
  const a2 = await connect(s); await a2.ask({ type: "friends", pid: P.a });
  assert.equal(sent.length, 0, "Bob is online");
  // Bob goes away > awayMs, Alice stays: when Bob returns Alice is online -> no push to her; Carol has no token
  b2.close(); await wait(600);
  const b3 = await connect(s); await b3.ask({ type: "friends", pid: P.b });
  assert.equal(sent.length, 0);
  // invite without a table
  const cx = await connect(s);
  assert.ok((await a2.ask({ type: "invite", pid: P.a, name: "Zed" }, "inviteSent")).message);
  // non-friend token holder can't be invited
  [a2, b3, cx, w.c].forEach((x) => x.close());
});

test("push: away friend with token gets 'is on' once per hour even across several returns; two tokens both pushed; body/title/open", async () => {
  const push = async (t, m) => (sent.push([t, m]), "ok");
  const s = await boot({ push, awayMs: 150 });
  const w = await trio(s);
  await w.b.ask({ type: "pushToken", pid: P.b, token: T(8) });
  await w.b.ask({ type: "pushToken", pid: P.b, token: T(9) });
  await w.c.ask({ type: "pushToken", pid: P.c, token: T("c") });
  w.b.close(); w.c.close(); w.a.close(); await wait(300);
  sent.length = 0;
  const a2 = await connect(s); await a2.ask({ type: "friends", pid: P.a });
  assert.deepEqual(sent.map(([t, m]) => [t, m.title, m.data.open]).sort(), [[T(8), "Alice is on Stacker", "#friends"], [T(9), "Alice is on Stacker", "#friends"], [T("c"), "Alice is on Stacker", "#friends"]].sort());
  a2.close(); await wait(300);
  const a3 = await connect(s); await a3.ask({ type: "friends", pid: P.a });
  assert.equal(sent.length, 3, "second return within the hour is quiet");
  // a name-less player never pushes
  a3.close();
});

test("push: tokens persist across a restart; a dead token is dropped for good; a token moved to a new pid survives replay", async () => {
  const file = join(dir, "results.jsonl");
  let reply = "ok";
  const push = async (t, m) => (sent.push([t, m]), reply);
  let s = await boot({ push, resultsFile: file });
  let w = await trio(s);
  await w.b.ask({ type: "pushToken", pid: P.b, token: T(4) });
  await w.b.ask({ type: "pushToken", pid: P.b, token: T(5) });
  await w.c.ask({ type: "pushToken", pid: P.c, token: T(5) }); // moves 5 to Carol
  [w.a, w.b, w.c].forEach((x) => x.close());
  await s.close();
  s = await boot({ push, resultsFile: file });
  const a = await connect(s);
  const fr = (await a.ask({ type: "friends", pid: P.a })).friends;
  assert.deepEqual(fr.find((f) => f.name === "Bob"), { name: "Bob", status: "offline", push: true });
  assert.deepEqual(fr.find((f) => f.name === "Carol"), { name: "Carol", status: "offline", push: true });
  await a.ask({ type: "create", name: "Alice", pid: P.a, numPlayers: 3 }, "lobby");
  sent.length = 0;
  await a.ask({ type: "invite", pid: P.a, name: "Bob" }, "inviteSent");
  assert.deepEqual(sent.map(([t]) => t), [T(4)]);
  reply = "gone";
  sent.length = 0;
  await a.ask({ type: "invite", pid: P.a, name: "Bob" }, "inviteSent");
  await wait(50);
  reply = "ok";
  await s.close();
  s = await boot({ push, resultsFile: file });
  const a2 = await connect(s);
  const fr2 = (await a2.ask({ type: "friends", pid: P.a })).friends;
  assert.deepEqual(fr2.find((f) => f.name === "Bob"), { name: "Bob", status: "offline" }, "dead token stays dropped after restart");
  a2.close();
});
