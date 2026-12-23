// Android push: the FCM sender against a local stand-in for Google, token rules per platform, and tokens stored before
// platforms existed still going to Apple.
import assert from "node:assert/strict";
import crypto from "node:crypto";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import http from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { startServer } from "../server/index.js";
import { makePusher } from "../server/push.js";

const dir = mkdtempSync(join(tmpdir(), "fcm-"));
const closing = [];
after(() => Promise.all(closing.map((s) => s.close())));
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const ANDROID = `fXy_Zq-9AbC:APA91b${"QwErTy-_".repeat(17)}`, IPHONE = "ab".repeat(32);

const pair = crypto.generateKeyPairSync("rsa", { modulusLength: 2048 });
const google = { auths: [], sends: [], authStatus: 200, status: 200, body: "{}" };
const fake = http.createServer((req, res) => {
  let b = "";
  req.on("data", (d) => (b += d));
  req.on("end", () => {
    if (req.url === "/token") {
      google.auths.push(new URLSearchParams(b));
      return res.writeHead(google.authStatus).end(JSON.stringify({ access_token: `access${google.auths.length}`, expires_in: 3599 }));
    }
    google.sends.push({ url: req.url, auth: req.headers.authorization, body: JSON.parse(b) });
    res.writeHead(google.status).end(google.body);
  });
});
await new Promise((r) => fake.listen(0, r));
closing.push(fake);
const host = `http://localhost:${fake.address().port}`, keyFile = join(dir, "key.json");
writeFileSync(keyFile, JSON.stringify({ project_id: "stacker-test", client_email: "push@stacker-test.iam", token_uri: `${host}/token`, private_key: pair.privateKey.export({ type: "pkcs8", format: "pem" }) }));
const env = { FCM_KEY_FILE: keyFile, FCM_HOST: host };
const msg = { title: "T", body: "B", data: { open: "#lobby=XYZ", n: 7 } };
const answer = (status, body = "{}") => Object.assign(google, { status, body });

test("FCM sender: signed key exchanged once for an access token, message shape, and what each answer means", async () => {
  const push = makePusher(env);
  assert.deepEqual(push.sends, { ios: false, android: true });
  assert.deepEqual(await Promise.all([push(ANDROID, msg, "android"), push(ANDROID, msg, "android")]), ["ok", "ok"]);
  assert.equal(google.auths.length, 1); // two at once share one exchange
  const jwt = google.auths[0].get("assertion"), [h, c, sig] = jwt.split(".");
  assert.equal(google.auths[0].get("grant_type"), "urn:ietf:params:oauth:grant-type:jwt-bearer");
  assert.ok(crypto.verify("sha256", Buffer.from(`${h}.${c}`), pair.publicKey, Buffer.from(sig, "base64url")));
  const claims = JSON.parse(Buffer.from(c, "base64url"));
  assert.deepEqual([claims.iss, claims.scope, claims.aud, claims.exp - claims.iat], ["push@stacker-test.iam", "https://www.googleapis.com/auth/firebase.messaging", `${host}/token`, 3600]);
  assert.equal(google.sends[0].url, "/v1/projects/stacker-test/messages:send");
  assert.equal(google.sends[0].auth, "Bearer access1");
  assert.deepEqual(google.sends[0].body, { message: { token: ANDROID, notification: { title: "T", body: "B" }, android: { priority: "high" }, data: { open: "#lobby=XYZ", n: "7" } } });

  answer(404, JSON.stringify({ error: { status: "NOT_FOUND", details: [{ errorCode: "UNREGISTERED" }] } }));
  assert.equal(await push(ANDROID, msg, "android"), "gone");
  answer(404, JSON.stringify({ error: { status: "NOT_FOUND" } })); // a wrong project: keep the token
  assert.equal(await push(ANDROID, msg, "android"), "fail");
  answer(500);
  assert.equal(await push(ANDROID, msg, "android"), "fail");
  answer(401); // the access token was refused: the next push asks for a new one
  assert.equal(await push(ANDROID, msg, "android"), "fail");
  answer(200);
  assert.equal(await push(ANDROID, msg, "android"), "ok");
  assert.equal(google.sends.at(-1).auth, "Bearer access2");
});

test("FCM sender: a refused key exchange or a dead host is a fail, not a crash, and is retried", async () => {
  const push = makePusher(env);
  google.authStatus = 400;
  assert.equal(await push(ANDROID, msg, "android"), "fail");
  google.authStatus = 200;
  assert.equal(await push(ANDROID, msg, "android"), "ok");
  assert.equal(await makePusher({ ...env, FCM_HOST: "http://localhost:1" })(ANDROID, msg, "android"), "fail");
});

test("routing: with only Google set up, an Apple token (or one with no platform) is never sent to Google", async () => {
  const n = google.sends.length, push = makePusher(env);
  assert.equal(await push(IPHONE, msg, "ios"), "fail");
  assert.equal(await push(IPHONE, msg), "fail");
  assert.equal(google.sends.length, n);
  assert.equal(makePusher({}), null);
});

// ---- the server ----
const A = "aaaaaaaa-fcm-alice", B = "bbbbbbbb-fcm-bob";
async function connect(s) {
  const ws = new WebSocket(`ws://localhost:${s.port}/ws`);
  await new Promise((r) => ws.once("open", r));
  ws.ask = (m, type = "friends") => new Promise((resolve) => {
    const on = (d) => { const x = JSON.parse(d); if (x.type === type || x.type === "error") ws.off("message", on), resolve(x); };
    ws.on("message", on);
    ws.send(JSON.stringify(m));
  });
  return ws;
}
async function boot(resultsFile, sends) {
  const sent = [];
  const push = Object.assign(async (...a) => (sent.push(a), "ok"), sends && { sends });
  const s = await startServer({ botDelayMs: 0, resultsFile, gamesFile: null, models: [], rulers: {}, awayMs: 60_000, push });
  closing.push(s);
  return { s, sent, a: await connect(s) };
}
const pushLines = (f) => readFileSync(f, "utf8").trim().split("\n").map((l) => JSON.parse(l)).filter((l) => l.type === "push");

test("pushToken: each platform's token rules, Android's case kept, platform stored and used to send", async () => {
  const file = join(dir, "results.jsonl");
  const { s, sent, a } = await boot(file);
  const b = await connect(s);
  await a.ask({ type: "rename", pid: A, name: "Alice" }, "profile");
  await b.ask({ type: "rename", pid: B, name: "Bob" }, "profile");
  await a.ask({ type: "addFriend", pid: A, name: "Bob" });
  await b.ask({ type: "addFriend", pid: B, name: "Alice" });
  const token = async (t, platform) => (await b.ask({ type: "pushToken", pid: B, token: t, platform })).message ?? "ok";
  assert.equal(await token(ANDROID), "bad push token"); // no platform: Apple's rules
  assert.equal(await token(ANDROID, "ios"), "bad push token");
  for (const bad of ["short", `${ANDROID} x`, `${ANDROID}/../x`, "a".repeat(1025), 5, null]) assert.equal(await token(bad, "android"), "bad push token", String(bad));
  assert.equal(await token(ANDROID, "android"), "ok");
  assert.equal(await token(IPHONE.toUpperCase()), "ok");
  assert.equal(await token("CD".repeat(32), "ios"), "ok");
  assert.deepEqual(pushLines(file), [
    { type: "push", id: B, token: ANDROID, on: true, platform: "android" },
    { type: "push", id: B, token: IPHONE, on: true },
    { type: "push", id: B, token: "cd".repeat(32), on: true },
  ].map((l, i) => ({ ...pushLines(file)[i], ...l })));
  assert.ok(!("platform" in pushLines(file)[1]));

  b.close();
  await wait(1200);
  await a.ask({ type: "create", name: "Alice", pid: A, numPlayers: 3 }, "lobby");
  await a.ask({ type: "invite", pid: A, name: "Bob" }, "inviteSent");
  assert.deepEqual(sent.map(([t, , p]) => [t, p]), [[ANDROID, "android"], [IPHONE, "ios"], ["cd".repeat(32), "ios"]]);
  a.close();
});

test("a results file from before platforms: its tokens load as Apple tokens; a platform with no sender is not invitable", async () => {
  const lines = readFileSync(join(dir, "results.jsonl"), "utf8").trim().split("\n").map((l) => JSON.parse(l));
  const run = async (keep, sends) => {
    const file = join(dir, `${Math.random()}.jsonl`);
    writeFileSync(file, `${lines.filter((l) => l.type !== "push" || keep(l)).map((l) => JSON.stringify(l)).join("\n")}\n`);
    const { sent, a } = await boot(file, sends);
    await a.ask({ type: "create", name: "Alice", pid: A, numPlayers: 3 }, "lobby");
    const r = await a.ask({ type: "invite", pid: A, name: "Bob" }, "inviteSent");
    a.close();
    return [r.type, sent.map(([, , p]) => p)];
  };
  assert.deepEqual(await run((l) => !l.platform), ["inviteSent", ["ios", "ios"]]);
  assert.deepEqual(await run((l) => l.platform), ["inviteSent", ["android"]]); // the platform survives a restart
  assert.deepEqual(await run((l) => l.platform, { ios: true, android: false }), ["error", []]);
});
