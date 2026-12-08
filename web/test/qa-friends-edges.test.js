// QA edge cases for friends: pid leaks over every message type, presence transitions, invite gates, bad input.
import assert from "node:assert/strict";
import { after, test } from "node:test";
import WebSocket from "ws";

import { startServer } from "../server/index.js";

const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
const boot = async () => {
  const s = await startServer({ botDelayMs: 0, resultsFile: null, gamesFile: null, models: [], rulers: {} });
  servers.push(s);
  return s;
};
class Client {
  static async make(server) {
    const c = new Client();
    c.msgs = [];
    c.raw = [];
    c.waiters = [];
    c.ws = new WebSocket(`ws://localhost:${server.port}/ws`);
    c.ws.on("message", (d) => {
      c.raw.push(String(d));
      const m = JSON.parse(d);
      c.msgs.push(m);
      c.waiters = c.waiters.filter((w) => !w(m));
    });
    await new Promise((r) => c.ws.once("open", r));
    return c;
  }
  send(m) { this.ws.send(JSON.stringify(m)); }
  next(pred, ms = 5000) {
    return new Promise((resolve, reject) => {
      const t = setTimeout(() => reject(new Error(`timeout; last: ${JSON.stringify(this.msgs.slice(-2))}`)), ms);
      this.waiters.push((m) => (pred(m) ? (clearTimeout(t), resolve(m), true) : false));
    });
  }
  async ask(msg, type = "friends") {
    const r = this.next((m) => m.type === type || m.type === "error");
    this.send(msg);
    return r;
  }
  count(type) { return this.msgs.filter((m) => m.type === type).length; }
  // Waits for a friends list where `name` passes pred (checks the latest one first).
  friendWhere(name, pred, ms) {
    const ok = (m) => m.type === "friends" && m.friends.some((f) => f.name === name && pred(f));
    const seen = this.msgs.findLast((m) => m.type === "friends");
    return seen && ok(seen) ? Promise.resolve(seen) : this.next(ok, ms);
  }
}
const P = { A: "aaaaaaaa-pid-alice", B: "bbbbbbbb-pid-bobby", C: "cccccccc-pid-carol", D: "dddddddd-pid-dana" };
const NAME = { A: "Alice", B: "Bobby", C: "Carol", D: "Dana" };
async function world(keys = "ABCD") {
  const s = await boot();
  const cl = {};
  for (const k of keys) {
    cl[k] = await Client.make(s);
    await cl[k].ask({ type: "rename", pid: P[k], name: NAME[k] }, "profile");
  }
  return { s, cl };
}
const befriend = async (x, xp, xn, y, yp, yn) => {
  await x.ask({ type: "addFriend", pid: xp, name: yn });
  await y.ask({ type: "addFriend", pid: yp, name: xn });
};

// catches: a pid leaking via lobby/state/spectate/peek/leaderboard/profile/player/friends/invite to a different client.
test("friends QA: no player's pid reaches any other client across table, watch, peek, board and invite traffic", async () => {
  const { s, cl } = await world();
  const { A, B, C, D } = cl;
  await befriend(A, P.A, "Alice", B, P.B, "Bobby");
  await befriend(A, P.A, "Alice", D, P.D, "Dana");
  A.send({ type: "create", name: "Alice", pid: P.A, numPlayers: 3 });
  const lob = await A.next((m) => m.type === "lobby");
  const code = lob.lobby?.code ?? lob.code;
  await A.ask({ type: "invite", pid: P.A, name: "Bobby" }, "inviteSent");
  B.send({ type: "join", code, name: "Bobby", pid: P.B });
  await B.next((m) => m.type === "joined");
  C.send({ type: "join", code, name: "Carol", pid: P.C });
  await C.next((m) => m.type === "joined");
  D.send({ type: "spectate", code });
  await D.next((m) => m.type === "watching");
  D.send({ type: "peek", code, pid: P.D });
  await D.next((m) => m.type === "peek");
  A.send({ type: "start" });
  await A.next((m) => m.type === "state");
  D.send({ type: "leaderboard", all: true });
  D.send({ type: "player", name: "Alice" });
  await D.ask({ type: "friends", pid: P.D });
  await new Promise((r) => setTimeout(r, 1500));
  for (const [k, c] of Object.entries(cl)) for (const [ok, pid] of Object.entries(P)) if (ok !== k) assert.ok(!c.raw.join("").includes(pid), `${ok}'s pid leaked to ${k}`);
  Object.values(cl).forEach((c) => c.ws.close());
});

// catches: invites outside a lobby, to offline friends, from unseated sockets, with a spoofed pid, to unfriended names.
test("friends QA: invite gates", async () => {
  const { cl } = await world();
  const { A, B, C } = cl;
  let { D } = cl;
  await befriend(A, P.A, "Alice", B, P.B, "Bobby");
  await befriend(A, P.A, "Alice", D, P.D, "Dana");
  D.ws.close(); // addFriend identifies the socket, so close it: Dana is offline
  await new Promise((r) => setTimeout(r, 200));
  B.send({ type: "friends", pid: P.B });
  assert.equal((await A.ask({ type: "invite", pid: P.A, name: "Bobby" }, "inviteSent")).message, "not in a lobby"); // not seated
  A.send({ type: "create", name: "Alice", pid: P.A, numPlayers: 3 });
  const lob = await A.next((m) => m.type === "lobby");
  const code = lob.lobby?.code ?? lob.code;
  // Dana is a friend but has no identified socket -> offline.
  assert.equal((await A.ask({ type: "invite", pid: P.A, name: "Dana" }, "inviteSent")).message, "they're not online");
  // Spoof: A's socket claims B's pid.
  assert.equal((await A.ask({ type: "invite", pid: P.B, name: "Alice" }, "inviteSent")).message, "not in a lobby");
  // Case-insensitive name works.
  assert.equal((await A.ask({ type: "invite", pid: P.A, name: "bObBy" }, "inviteSent")).name, "Bobby");
  // Self / unknown / empty / too long.
  assert.match((await A.ask({ type: "invite", pid: P.A, name: "Alice" }, "inviteSent")).message, /only invite friends/);
  assert.match((await A.ask({ type: "invite", pid: P.A, name: "   " }, "inviteSent")).message, /1 to 24/);
  assert.match((await A.ask({ type: "invite", pid: P.A, name: "x".repeat(25) }, "inviteSent")).message, /1 to 24/);
  assert.equal((await A.ask({ type: "invite", pid: "short", name: "Bobby" }, "inviteSent")).message, "bad pid");
  // Once the match is dealt, invites are refused.
  B.send({ type: "join", code, name: "Bobby", pid: P.B });
  await B.next((m) => m.type === "joined");
  C.send({ type: "join", code, name: "Carol", pid: P.C });
  await C.next((m) => m.type === "joined");
  A.send({ type: "start" });
  await A.next((m) => m.type === "state");
  D = await Client.make({ port: new URL(A.ws.url).port });
  D.send({ type: "friends", pid: P.D });
  await A.friendWhere("Dana", (f) => f.status === "online", 4000);
  assert.equal((await A.ask({ type: "invite", pid: P.A, name: "Dana" }, "inviteSent")).message, "the game has already started");
  // Dana (friend of A) now sees Alice "playing", with no open seats.
  const f = (await D.friendWhere("Alice", (x) => x.status === "table" && x.phase !== "lobby", 4000)).friends.find((x) => x.name === "Alice");
  assert.deepEqual([f.code, f.open], [code, 0]);
  Object.values(cl).forEach((c) => c.ws.close());
  D.ws.close();
});

// catches: presence stuck after leaving a table / closing one of two tabs / switching identity; spectating counted as seated.
test("friends QA: presence transitions", async () => {
  const { s, cl } = await world("ABD");
  const { A, B, D } = cl;
  await befriend(A, P.A, "Alice", D, P.D, "Dana");
  const D2 = await Client.make(s);
  D.send({ type: "friends", pid: P.D });
  D2.send({ type: "friends", pid: P.D });
  await A.friendWhere("Dana", (f) => f.status === "online", 4000);
  D2.ws.close(); // one tab left: still online
  await new Promise((r) => setTimeout(r, 1400));
  assert.equal(A.msgs.findLast((m) => m.type === "friends").friends[0].status, "online");
  // Table, then leaving it returns to online.
  D.send({ type: "create", name: "Dana", pid: P.D, numPlayers: 4 });
  const lob = await D.next((m) => m.type === "lobby");
  const code = lob.lobby?.code ?? lob.code;
  A.send({ type: "friends", pid: P.A });
  await A.friendWhere("Dana", (f) => f.status === "table" && f.open === 3, 4000);
  // A spectating the table is not "at" it: B (A's other friend? no) -> check A's own presence from D's side.
  A.send({ type: "spectate", code });
  await A.next((m) => m.type === "watching");
  await new Promise((r) => setTimeout(r, 1400));
  assert.equal(D.msgs.findLast((m) => m.type === "friends").friends[0].status, "online", "a watcher is not seated");
  D.send({ type: "leave" });
  await A.friendWhere("Dana", (f) => f.status === "online", 4000);
  // Identity switch on one socket: old pid goes offline.
  D.send({ type: "friends", pid: P.B });
  await A.friendWhere("Dana", (f) => f.status === "offline", 4000);
  Object.values(cl).forEach((c) => c.ws.close());
});

// catches: bad input crashing or being accepted; ex-friend resurrecting; a second name in a season accepted; push storms.
test("friends QA: input edges, rename, restart-free idempotence, quiet when nothing changes", async () => {
  const { cl } = await world("ABC");
  const { A, B, C } = cl;
  assert.equal((await A.ask({ type: "friends", pid: "short" })).message, "bad pid");
  assert.equal((await A.ask({ type: "addFriend", pid: P.A, name: 5 })).message, "name must be 1 to 24 characters");
  assert.equal((await A.ask({ type: "addFriend", pid: P.A, name: "x".repeat(25) })).message, "name must be 1 to 24 characters");
  assert.equal((await A.ask({ type: "addFriend", pid: 12345678, name: "Bobby" })).message, "bad pid");
  assert.equal((await A.ask({ type: "addFriend", pid: P.A, name: "stackerbot" })).message, "no player has that name");
  assert.equal((await A.ask({ type: "addFriend", pid: P.A, name: "ALICE" })).message, "that's you");
  // Double add and add with padding/case: one entry.
  await A.ask({ type: "addFriend", pid: P.A, name: "  BOBBY " });
  let f = await A.ask({ type: "addFriend", pid: P.A, name: "bobby" });
  assert.deepEqual(f.sent, ["Bobby"]);
  // Dropping a stranger or unknown name is harmless.
  assert.deepEqual((await A.ask({ type: "dropFriend", pid: P.A, name: "Carol" })).sent, ["Bobby"]);
  assert.equal((await A.ask({ type: "dropFriend", pid: P.A, name: "nobody" })).type, "friends");
  // Accept, then B tries a second name: one name a season, so it is refused and A still sees Bobby.
  await B.ask({ type: "addFriend", pid: P.B, name: "Alice" });
  assert.equal((await B.ask({ type: "rename", pid: P.B, name: "Robert" }, "profile")).message, "your name is locked until next season");
  f = await A.next((m) => m.type === "friends" && m.friends.some((x) => x.name === "Bobby"), 4000);
  assert.equal(f.friends.length, 1);
  // Remove then the other side adds again: it's a fresh request, not auto-friends.
  await A.ask({ type: "dropFriend", pid: P.A, name: "Bobby" });
  f = await B.ask({ type: "addFriend", pid: P.B, name: "Alice" });
  assert.deepEqual([f.friends, f.sent], [[], ["Alice"]]);
  // Quiet: with nothing changing, an identified idle socket gets no pushes.
  C.send({ type: "friends", pid: P.C });
  await new Promise((r) => setTimeout(r, 1300));
  const before = C.count("friends");
  await new Promise((r) => setTimeout(r, 2500));
  assert.equal(C.count("friends"), before, "idle socket got friends pushes");
  Object.values(cl).forEach((c) => c.ws.close());
});
