// QA edge cases for quieter notifications and crate notices: invite de-duplication under bursts and slow or partly
// failing sends, the 5-9 pm Pacific window across DST, the 7-day edge, the hourly timer, gifts, referrals, old files.
import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { startServer } from "../server/index.js";

const servers = [], sockets = [];
after(async () => { sockets.forEach((w) => w.terminate()); await Promise.all([...servers].map((s) => s.close())); });
const boot = async (opts = {}) => {
  const s = await startServer({ botDelayMs: 0, resultsFile: null, gamesFile: null, models: [], rulers: {}, sourcesFile: null, ...opts });
  servers.push(s);
  const close = s.close.bind(s);
  s.close = () => (servers.splice(servers.indexOf(s), 1), close());
  return s;
};
const connect = async (s) => {
  const ws = new WebSocket(`ws://localhost:${s.port}/ws`);
  sockets.push(ws);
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
const A = "aaaaaaaa-ne-alice", B = "bbbbbbbb-ne-bob", C = "cccccccc-ne-carol", D = "dddddddd-ne-dan";
const tok = (c) => c.repeat(64);

const jsonl = (file, lines) => writeFileSync(file, lines.map((l) => JSON.stringify(l) + "\n").join(""));
const dirFiles = () => {
  const dir = mkdtempSync(join(tmpdir(), "qa-notify-"));
  return { resultsFile: join(dir, "results.jsonl"), lockerFile: join(dir, "lockers.jsonl") };
};
// A phone (old-style push line, no platform) whose last daily crate was on `daily`.
const phone = (id, c) => ({ type: "push", id, token: tok(c), on: true });
const dailyCrate = (id, daily) => ({ type: "crate", id, tier: "common", daily, t: 0 });

// Alice and Carol are friends with Bob and Dan; Alice has a table, Carol sits at it.
async function table(push) {
  const s = await boot({ push });
  const [a, b, c, d] = [await connect(s), await connect(s), await connect(s), await connect(s)];
  for (const [ws, pid, name] of [[a, A, "Alice"], [b, B, "Bob"], [c, C, "Carol"], [d, D, "Dan"]]) await ws.ask({ type: "rename", pid, name }, "profile");
  for (const [x, px, nx] of [[a, A, "Alice"], [c, C, "Carol"]])
    for (const [y, py, ny] of [[b, B, "Bob"], [d, D, "Dan"]]) {
      await x.ask({ type: "addFriend", pid: px, name: ny });
      await y.ask({ type: "addFriend", pid: py, name: nx });
    }
  const { code } = await a.ask({ type: "create", name: "Alice", pid: A, numPlayers: 4 }, "lobby");
  await c.ask({ type: "join", code, name: "Carol", pid: C }, "joined");
  return { s, a, b, c, d, code };
}
const invite = (ws, pid, name) => ws.ask({ type: "invite", pid, name }, "inviteSent");

test("invite: a burst from two friends, any letter case, is one push; each person has their own invite", async () => {
  const sent = [];
  const { a, b, c, d } = await table(async (t, m) => (sent.push([t, m]), "ok"));
  await b.ask({ type: "pushToken", pid: B, token: tok("b") });
  await d.ask({ type: "pushToken", pid: D, token: tok("d") });
  b.close(); d.close(); await wait(150);
  const before = [a, c].map((w) => w.msgs.filter((m) => m.type === "inviteSent").length);
  for (const name of ["Bob", "bob", " BOB ", "Bob", "Bob"]) {
    a.send(JSON.stringify({ type: "invite", pid: A, name }));
    c.send(JSON.stringify({ type: "invite", pid: C, name }));
  }
  await wait(300);
  assert.equal(sent.length, 1);
  assert.deepEqual([a, c].map((w, i) => w.msgs.filter((m) => m.type === "inviteSent").length - before[i]), [5, 5], "every tap still answers inviteSent");
  await invite(c, C, "Dan");
  assert.deepEqual(sent.map(([t]) => t), [tok("b"), tok("d")]);
});

test("invite: a friend with the game open in two tabs gets one banner per tab, once", async () => {
  const sent = [];
  const { s, a, b, c } = await table(async (t, m) => (sent.push([t, m]), "ok"));
  const b2 = await connect(s);
  await b2.ask({ type: "friends", pid: B });
  for (let i = 0; i < 3; i++) await invite(a, A, "Bob"), await invite(c, C, "Bob");
  await wait(50);
  assert.deepEqual([b, b2].map((w) => w.msgs.filter((m) => m.type === "invited").length), [1, 1]);
  assert.equal(sent.length, 0);
});

test("invite: taps while the send is still in flight stay quiet; a send that fails on every device frees the invite", async () => {
  const sent = [], pending = [];
  const { a, b, c } = await table((t) => (sent.push(t), new Promise((r) => pending.push(r))));
  await b.ask({ type: "pushToken", pid: B, token: tok("1") });
  await b.ask({ type: "pushToken", pid: B, token: tok("2") });
  b.close(); await wait(150);
  await invite(a, A, "Bob");
  await invite(c, C, "Bob"); // in flight
  assert.equal(sent.length, 2, "one push per device, once");
  pending.splice(0).forEach((r) => r("fail"));
  await wait(50);
  await invite(c, C, "Bob");
  assert.equal(sent.length, 4, "both devices failed: the next tap tries again");
  // One device of two gets it: that is an invite delivered.
  const [first, second] = pending.splice(0);
  first("fail"); second("ok");
  await wait(50);
  await invite(a, A, "Bob");
  assert.equal(sent.length, 4);
});

const PT = (y, mo, d, h, min = 0, sec = 0, offset = 8) => Date.UTC(y, mo - 1, d, h + offset, min, sec);

test("crate notice: the window is 17:00:00 to 20:59:59 Pacific, in standard time, daylight time and on both switch days", async () => {
  for (const [y, mo, d, offset, last] of [[2026, 1, 15, 8, "2026-01-14"], [2026, 7, 15, 7, "2026-07-14"], [2026, 3, 8, 7, "2026-03-07"], [2026, 11, 1, 8, "2026-10-31"]]) {
    for (const [h, min, sec, due] of [[16, 59, 59, false], [17, 0, 0, true], [20, 59, 59, true], [21, 0, 0, false], [0, 0, 0, false]]) {
      const files = dirFiles(), sent = [];
      jsonl(files.resultsFile, [phone(B, "b")]);
      jsonl(files.lockerFile, [dailyCrate(B, last)]);
      const s = await boot({ ...files, now: () => PT(y, mo, d, h, min, sec, offset), push: async (t, m) => (sent.push(m), "ok") });
      s.remindCrates();
      assert.equal(sent.length, due ? 1 : 0, `${y}-${mo}-${d} ${h}:${min}:${sec}`);
      await s.close();
    }
  }
});

test("crate notice: last daily crate 7 days ago is told, 8 days ago is not, never is not; once per person with two phones", async () => {
  const files = dirFiles(), sent = [];
  jsonl(files.resultsFile, [phone(A, "a"), { ...phone(A, "e"), platform: "android" }, phone(B, "b"), phone(C, "c"), phone(D, "d"), { type: "push", id: D, token: tok("d"), on: false }]);
  jsonl(files.lockerFile, [dailyCrate(A, "2026-07-08"), dailyCrate(B, "2026-07-07"), { type: "crate", id: C, tier: "win", t: 0 }, dailyCrate(D, "2026-07-14")]);
  let t = PT(2026, 7, 15, 17, 0, 0, 7);
  const s = await boot({ ...files, now: () => t, push: async (token, m, platform) => (sent.push([token, platform]), "ok") });
  s.remindCrates();
  assert.deepEqual(sent.splice(0), [[tok("a"), "ios"], [tok("e"), "android"]]);
  t += 3 * 3600_000; // 8 pm, a different UTC day from the Pacific one
  s.remindCrates();
  assert.deepEqual(sent, []);
});

test("crate notice: two open tabs, closing one still counts as open; a dead token is dropped; no push set up is silent", async () => {
  const files = dirFiles(), sent = [];
  jsonl(files.resultsFile, [phone(B, "b")]);
  jsonl(files.lockerFile, [dailyCrate(B, "2026-07-14")]);
  let t = PT(2026, 7, 15, 17, 0, 0, 7), reply = "gone";
  const s = await boot({ ...files, now: () => t, push: async (token) => (sent.push(token), reply) });
  const x = await connect(s), y = await connect(s);
  await x.ask({ type: "friends", pid: B });
  await y.ask({ type: "friends", pid: B });
  x.close(); await wait(100);
  s.remindCrates();
  assert.equal(sent.length, 0);
  y.close(); await wait(100);
  s.remindCrates();
  assert.equal(sent.length, 1);
  await wait(50);
  t += 24 * 3600_000;
  s.remindCrates();
  assert.equal(sent.length, 1, "the dead token is gone");
  await s.close();
  const s2 = await boot({ ...files, now: () => t, push: null });
  assert.doesNotThrow(() => s2.remindCrates());
});

test("crate notice: the hourly timer runs the check, on files from before this change", async (ctx) => {
  const files = dirFiles(), sent = [];
  jsonl(files.resultsFile, [{ type: "name", id: B, name: "Bob" }, phone(B, "b")]);
  jsonl(files.lockerFile, [dailyCrate(B, "2026-07-14"), { type: "crate", id: B, tier: "pack", t: 0 }]);
  ctx.mock.timers.enable({ apis: ["setInterval"] });
  const s = await boot({ ...files, now: () => PT(2026, 7, 15, 18, 0, 0, 7), push: async (t, m) => (sent.push(m), "ok") });
  ctx.mock.timers.tick(3600_000 - 1);
  assert.equal(sent.length, 0);
  ctx.mock.timers.tick(1);
  assert.deepEqual(sent, [{ title: "Your daily crate is ready", body: "Tap to open it.", data: { open: "#locker" } }]);
  await s.close();
});

test("gift: told once across days and restarts, even to someone long away, never if already collected; a new gift is told again", async () => {
  const files = dirFiles(), sent = [];
  jsonl(files.resultsFile, [phone(A, "a"), phone(B, "b"), phone(C, "c")]);
  jsonl(files.lockerFile, [dailyCrate(A, "2026-07-14"), dailyCrate(B, "2026-01-01"), dailyCrate(C, "2026-07-14"), { type: "crate", id: C, tier: "epic", gift: "g1", t: 0 }]);
  let t = PT(2026, 7, 15, 17, 0, 0, 7);
  const opts = (key) => ({ ...files, now: () => t, gift: { key, crates: ["epic"], title: "A gift", message: "hi" }, push: async (token, m) => (sent.push([token[0], m.title]), "ok") });
  let s = await boot(opts("g1"));
  s.remindCrates(); s.remindCrates();
  assert.deepEqual(sent.splice(0), [["a", "You have gift crates"], ["b", "You have gift crates"], ["c", "Your daily crate is ready"]]);
  await new Promise((r) => setTimeout(r, 20)); // the send lands before the server stops
  await s.close();
  s = await boot(opts("g1"));
  t += 24 * 3600_000;
  s.remindCrates();
  assert.deepEqual(sent.splice(0), [["a", "Your daily crate is ready"], ["c", "Your daily crate is ready"]], "B is long gone and already heard of the gift");
  await s.close();
  s = await boot(opts("g2"));
  t += 24 * 3600_000;
  s.remindCrates();
  assert.deepEqual(sent.map(([, title]) => title), Array(3).fill("You have gift crates"));
});

test("refer: a push at any hour when the inviter's game is closed; none for the code, a repeat, or past the cap", async () => {
  const files = dirFiles(), sent = [];
  jsonl(files.resultsFile, [{ type: "name", id: B, name: "Bob" }, phone(B, "b"), { ...phone(B, "e"), platform: "android" }]);
  const s = await boot({ ...files, now: () => PT(2026, 7, 15, 3, 0, 0, 7), push: async (token, m) => (sent.push([token[0], m.title, m.data.open]), "ok") });
  const ws = await connect(s);
  await ws.ask({ type: "refer", pid: "newcomer-code-1", name: "STACK" }, "locker");
  assert.equal(sent.length, 0);
  assert.equal((await ws.ask({ type: "refer", pid: "newcomer-0000", name: "bob" }, "locker")).referred, true);
  await wait(30);
  assert.deepEqual(sent.splice(0), [["b", "You have a gift crate", "#locker"], ["e", "You have a gift crate", "#locker"]]);
  assert.ok((await ws.ask({ type: "refer", pid: "newcomer-0000", name: "bob" }, "locker")).message);
  for (let i = 1; i < 12; i++) await ws.ask({ type: "refer", pid: `newcomer-${1000 + i}`, name: "Bob" }, "locker");
  await wait(30);
  assert.equal(sent.length, 9 * 2, "10 paid invites in all, one push per device each");
});

test("nothing is pushed for friends coming and going, adding each other or sitting down", async () => {
  const sent = [];
  const { s, a, b, c, d } = await table(async (t, m) => (sent.push([t, m]), "ok"));
  await a.ask({ type: "pushToken", pid: A, token: tok("a") });
  await b.ask({ type: "pushToken", pid: B, token: tok("b") });
  for (let i = 0; i < 2; i++) {
    [a, b, c, d].forEach((w) => w.close());
    await wait(100);
    for (const pid of [A, B, C, D]) {
      const ws = await connect(s);
      await ws.ask({ type: "friends", pid });
      await ws.ask({ type: "create", name: "X", pid, numPlayers: 3 }, "lobby");
      ws.close();
    }
  }
  assert.deepEqual(sent, []);
});
