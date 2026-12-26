// Phone push: invites reach a friend whose app is closed, once per lobby; nothing for friends coming online; crate
// notices once a day; dead tokens drop.
import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { startServer } from "../server/index.js";

const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
const sent = []; // [token, msg]
let reply = "ok";
const boot = async (opts = {}) => {
  const s = await startServer({ botDelayMs: 0, resultsFile: null, gamesFile: null, models: [], rulers: {}, ...opts,
    push: async (token, msg) => (sent.push([token, msg]), reply) });
  servers.push(s);
  return s;
};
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
const A = "aaaaaaaa-push-alice", B = "bbbbbbbb-push-bob", C = "cccccccc-push-carol";
const TOK = "ab".repeat(32), TOK2 = "cd".repeat(32);

// catches: invite to a closed app refused or not pushed, a second notice for the same lobby, any push for a friend coming on,
// a dead token kept forever, one phone getting two players' pushes.
test("push: invites to a closed app once per lobby, friends coming on are silent, dead tokens dropped", async () => {
  const s = await boot();
  const [a, b, c] = await Promise.all([connect(s), connect(s), connect(s)]);
  for (const [ws, pid, name] of [[a, A, "Alice"], [b, B, "Bob"], [c, C, "Carol"]]) await ws.ask({ type: "rename", pid, name }, "profile");
  await a.ask({ type: "addFriend", pid: A, name: "Bob" });
  await b.ask({ type: "addFriend", pid: B, name: "Alice" });
  await c.ask({ type: "addFriend", pid: C, name: "Alice" });
  await a.ask({ type: "addFriend", pid: A, name: "Carol" });

  assert.equal((await b.ask({ type: "pushToken", pid: B, token: "nope" })).message, "bad push token");
  await b.ask({ type: "pushToken", pid: B, token: TOK.toUpperCase() });
  b.close(); // Bob's app goes to the background
  c.close(); // Carol is offline with no app
  await wait(1200);
  const bob = (await a.ask({ type: "friends", pid: A })).friends.find((f) => f.name === "Bob");
  assert.deepEqual(bob, { name: "Bob", status: "offline", push: true });

  // Invite: Bob gets a push that opens the table; Carol (no token) is refused.
  a.send(JSON.stringify({ type: "create", name: "Alice", pid: A, numPlayers: 3 }));
  await wait(300);
  const code = a.msgs.findLast((m) => m.type === "lobby").code;
  sent.length = 0;
  assert.equal((await a.ask({ type: "invite", pid: A, name: "Bob" }, "inviteSent")).name, "Bob");
  assert.deepEqual(sent, [[TOK, { title: "Let's stack", body: `Alice invited you to table ${code}.`, data: { open: `#lobby=${code}`, code } }]]);
  assert.equal((await a.ask({ type: "invite", pid: A, name: "Carol" }, "inviteSent")).message, "they're not online");

  // Same lobby again: Alice is told it went, Bob's phone stays quiet.
  assert.equal((await a.ask({ type: "invite", pid: A, name: "Bob" }, "inviteSent")).name, "Bob");
  assert.equal(sent.length, 1);

  // Alice leaves and comes back: Bob hears nothing.
  sent.length = 0;
  a.close();
  await wait(100);
  const a3 = await connect(s);
  await a3.ask({ type: "friends", pid: A });
  assert.equal(sent.length, 0);

  // Apple says the token is dead: it's dropped, and Bob is no longer invitable while away.
  reply = "gone";
  await a3.ask({ type: "create", name: "Alice", pid: A, numPlayers: 3 }, "lobby");
  await a3.ask({ type: "invite", pid: A, name: "Bob" }, "inviteSent");
  await wait(50);
  assert.equal((await a3.ask({ type: "invite", pid: A, name: "Bob" }, "inviteSent")).message, "they're not online");
  reply = "ok";

  // One phone, one player: the same token registered by Carol leaves Bob.
  const b2 = await connect(s);
  await b2.ask({ type: "pushToken", pid: B, token: TOK2 });
  const c2 = await connect(s);
  await c2.ask({ type: "pushToken", pid: C, token: TOK2 });
  b2.close();
  await wait(1200);
  const fr = (await a3.ask({ type: "friends", pid: A })).friends;
  assert.deepEqual(fr.find((f) => f.name === "Bob"), { name: "Bob", status: "offline" });
  [a3, c2].forEach((w) => w.close());
});

// catches: three friends at one table each setting off a notice, on the phone or on screen; a failed send using up the
// lobby's one invite; a new lobby staying quiet because of an old one.
test("push: one invite per person per lobby, whoever sends it", async () => {
  const s = await boot();
  const [a, b, c] = await Promise.all([connect(s), connect(s), connect(s)]);
  for (const [ws, pid, name] of [[a, A, "Alice"], [b, B, "Bob"], [c, C, "Carol"]]) await ws.ask({ type: "rename", pid, name }, "profile");
  for (const [ws, pid] of [[a, A], [c, C]]) await ws.ask({ type: "addFriend", pid, name: "Bob" });
  for (const name of ["Alice", "Carol"]) await b.ask({ type: "addFriend", pid: B, name });
  await b.ask({ type: "pushToken", pid: B, token: TOK });
  const { code } = await a.ask({ type: "create", name: "Alice", pid: A, numPlayers: 4 }, "lobby");
  await c.ask({ type: "join", code, name: "Carol", pid: C }, "joined");
  const invite = (ws, pid) => ws.ask({ type: "invite", pid, name: "Bob" }, "inviteSent");

  // Bob has the game open: one banner.
  for (const [ws, pid] of [[a, A], [c, C], [a, A]]) assert.equal((await invite(ws, pid)).name, "Bob");
  await wait(50);
  assert.equal(b.msgs.filter((m) => m.type === "invited").length, 1);
  // He closes it: still the same lobby, so his phone stays quiet too.
  b.close();
  await wait(100);
  sent.length = 0;
  await invite(c, C);
  assert.equal(sent.length, 0);

  // A new lobby may invite him again. The first send fails, so the next one gets through, and only that one.
  c.ask({ type: "leave" });
  await c.ask({ type: "create", name: "Carol", pid: C, numPlayers: 3 }, "joined");
  reply = "fail";
  await invite(c, C);
  reply = "ok";
  await wait(50);
  await invite(c, C);
  await wait(50);
  await invite(c, C);
  assert.deepEqual(sent.map(([, m]) => m.body.slice(0, 27)), ["Carol invited you to table ", "Carol invited you to table "]);
  [a, c].forEach((w) => w.close());
});

// catches: a notice at night, twice in a day, to someone who has today's crate, to someone playing, or to someone long
// gone; a gift nagging daily or adding a second notice; the once-a-day memory lost on a restart.
test("push: crate notices", async () => {
  const dir = mkdtempSync(join(tmpdir(), "push-crates-"));
  const files = { resultsFile: join(dir, "results.jsonl"), lockerFile: join(dir, "lockers.jsonl") };
  const day = (d, h) => Date.UTC(2026, 6, d, h + 7); // July: Pacific is UTC-7
  let t = day(1, 12);
  const now = () => t;
  let s = await boot({ now, ...files });
  const b = await connect(s);
  await b.ask({ type: "pushToken", pid: B, token: TOK });
  await b.ask({ type: "locker", pid: B }, "locker"); // today's crate
  sent.length = 0;
  const at = async (d, h) => { t = day(d, h); s.remindCrates(); await wait(20); return sent.splice(0).map(([, m]) => [m.title, m.data.open]); };
  const daily = [["Your daily crate is ready", "#locker"]];
  assert.deepEqual(await at(2, 18), [], "the game is open");
  b.close();
  await wait(100);
  assert.deepEqual(await at(1, 18), [], "already has today's");
  assert.deepEqual(await at(2, 16), [], "too early");
  assert.deepEqual(await at(2, 21), [], "too late");
  assert.deepEqual(await at(2, 17), daily);
  assert.deepEqual(await at(2, 18), [], "once a day");
  await s.close();
  s = await boot({ now, ...files });
  assert.deepEqual(await at(2, 19), [], "once a day, across a restart");
  assert.deepEqual(await at(8, 17), daily);
  assert.deepEqual(await at(9, 17), [], "over a week away");
  await s.close();
  s = await boot({ now, ...files, gift: { key: "g1", crates: ["epic"], title: "A gift", message: "hi" } });
  reply = "fail";
  assert.equal((await at(10, 17)).length, 1);
  reply = "ok";
  assert.deepEqual(await at(10, 18), [], "a failed gift notice waits for the next day");
  assert.deepEqual(await at(11, 16), []);
  assert.deepEqual(await at(11, 17), [["You have gift crates", "#locker"]]);
  assert.deepEqual(await at(12, 17), [], "the gift is told once");
  // Back in the game: gift and crate collected, so the next day is an ordinary daily, with no second notice that evening.
  const b2 = await connect(s);
  assert.deepEqual((await b2.ask({ type: "locker", pid: B }, "locker")).gift?.crates, ["epic"]);
  b2.close();
  await wait(100);
  assert.deepEqual([await at(12, 18), await at(13, 17), await at(13, 18)], [[], daily, []]);

  // An invite that worked: the inviter's crate is announced at once when the game is closed.
  const c = await connect(s), b3 = await connect(s);
  await b3.ask({ type: "rename", pid: B, name: "Bob" }, "profile");
  b3.close();
  await wait(100);
  await c.ask({ type: "refer", pid: C, name: "Bob" }, "locker");
  assert.deepEqual(sent.splice(0).map(([, m]) => [m.title, m.data.open]), [["You have a gift crate", "#locker"]]);
  c.close();
});

// catches: an invite sent to a phone that just went to sleep (its socket not dropped yet) using up the lobby's one invite.
test("push: a socket dropped by the heartbeat frees its invite", async () => {
  const s = await boot({ heartbeatMs: 150 });
  const [a, b] = await Promise.all([connect(s), connect(s)]);
  for (const [ws, pid, name] of [[a, A, "Alice"], [b, B, "Bob"]]) await ws.ask({ type: "rename", pid, name }, "profile");
  await a.ask({ type: "addFriend", pid: A, name: "Bob" });
  await b.ask({ type: "addFriend", pid: B, name: "Alice" });
  await b.ask({ type: "pushToken", pid: B, token: TOK });
  await a.ask({ type: "create", name: "Alice", pid: A, numPlayers: 3 }, "lobby");
  sent.length = 0;
  b._socket.pause(); // asleep: no pongs, and no close either
  await a.ask({ type: "invite", pid: A, name: "Bob" }, "inviteSent");
  assert.equal(sent.length, 0);
  await wait(500);
  await a.ask({ type: "invite", pid: A, name: "Bob" }, "inviteSent");
  assert.equal(sent.length, 1);
  [a, b].forEach((w) => w.terminate());
});
