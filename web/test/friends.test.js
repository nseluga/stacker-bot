// Friends: mutual adds by leaderboard name, presence (online / at a table / offline), invites. pid never leaks.
import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { openLeaderboard } from "../server/leaderboard.js";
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
    c.waiters = [];
    c.ws = new WebSocket(`ws://localhost:${server.port}/ws`);
    c.ws.on("message", (d) => {
      const m = JSON.parse(d);
      c.msgs.push(m);
      c.waiters = c.waiters.filter((w) => !w(m));
    });
    await new Promise((r) => c.ws.once("open", r));
    return c;
  }
  send(m) {
    this.ws.send(JSON.stringify(m));
  }
  // The next message after now that matches.
  next(pred, ms = 5000) {
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(`timeout; last: ${JSON.stringify(this.msgs.slice(-2))}`)), ms);
      this.waiters.push((m) => (pred(m) ? (clearTimeout(timer), resolve(m), true) : false));
    });
  }
  // Waits for a friends list where friend `name` passes `pred`.
  friendWhere(name, pred) {
    const ok = (m) => m.type === "friends" && m.friends.some((f) => f.name === name && pred(f));
    const seen = this.msgs.findLast((m) => m.type === "friends");
    return seen && ok(seen) ? Promise.resolve(seen) : this.next(ok);
  }
  async ask(msg, type = "friends") {
    const r = this.next((m) => m.type === type || m.type === "error");
    this.send(msg);
    return r;
  }
}

const A = "aaaaaaaa-pid-alice", B = "bbbbbbbb-pid-bob", C = "cccccccc-pid-carol";

// catches: one-way adds counted as friends, presence wrong across online/table/offline, invites to non-friends,
// a pid in any message, friendship lost on restart.
test("friends: add, accept, presence, join info, invites", async () => {
  const s = await boot();
  const [a, b, c] = await Promise.all([Client.make(s), Client.make(s), Client.make(s)]);
  // No name yet: can't add.
  assert.equal((await a.ask({ type: "addFriend", pid: A, name: "Bob" })).message, "set your name first");
  for (const [cl, pid, name] of [[a, A, "Alice"], [b, B, "Bob"], [c, C, "Carol"]]) await cl.ask({ type: "rename", pid, name }, "profile");
  assert.equal((await a.ask({ type: "addFriend", pid: A, name: "nobody" })).message, "no player has that name");
  assert.equal((await a.ask({ type: "addFriend", pid: A, name: "alice" })).message, "that's you");

  // One way: a request, not a friend.
  b.send({ type: "friends", pid: B });
  let fa = await a.ask({ type: "addFriend", pid: A, name: "bob" });
  assert.deepEqual([fa.friends, fa.sent], [[], ["Bob"]]);
  const fb = await b.next((m) => m.type === "friends" && m.incoming.includes("Alice"));
  assert.deepEqual(fb.friends, []);
  // Invite before friendship: refused (a is not seated either, so seat first).
  a.send({ type: "create", name: "Alice", pid: A, numPlayers: 3 });
  await a.next((m) => m.type === "lobby");
  assert.equal((await a.ask({ type: "invite", pid: A, name: "Bob" }, "inviteSent")).message, "you can only invite friends");

  // Accept = add back. Both see each other; a is at a table with 2 open seats.
  const fb2 = await b.ask({ type: "addFriend", pid: B, name: "Alice" });
  assert.deepEqual(fb2.incoming, []);
  const alice = (await b.friendWhere("Alice", (f) => f.status === "table")).friends[0];
  assert.equal(alice.phase, "lobby");
  assert.equal(alice.open, 2);
  const code = alice.code;
  fa = await a.friendWhere("Bob", (f) => f.status === "online");

  // Invite reaches every socket of b; c (not a friend) can't be invited.
  const got = b.next((m) => m.type === "invited");
  assert.equal((await a.ask({ type: "invite", pid: A, name: "Bob" }, "inviteSent")).name, "Bob");
  assert.deepEqual(await got, { type: "invited", from: "Alice", code });
  assert.equal((await a.ask({ type: "invite", pid: A, name: "Carol" }, "inviteSent")).message, "you can only invite friends");
  // Someone else's pid can't send invites from a's seat.
  assert.equal((await b.ask({ type: "invite", pid: B, name: "Alice" }, "inviteSent")).message, "not in a lobby");

  // b joins: a's open count drops, b shows at the same table.
  b.send({ type: "join", code, name: "Bob", pid: B });
  await b.friendWhere("Alice", (f) => f.open === 1);
  await a.friendWhere("Bob", (f) => f.status === "table" && f.code === code);

  // b disconnects: a sees Bob go offline.
  b.ws.close();
  await a.friendWhere("Bob", (f) => f.status === "offline");

  // Remove: drops both directions, so Bob doesn't come back as a request either.
  fa = await a.ask({ type: "dropFriend", pid: A, name: "Bob" });
  assert.deepEqual([fa.friends, fa.sent, fa.incoming], [[], [], []]);
  // Ignore: Carol's request to Alice is dropped from Alice's side.
  await c.ask({ type: "addFriend", pid: C, name: "Alice" });
  assert.deepEqual((await a.ask({ type: "friends", pid: A })).incoming, ["Carol"]);
  assert.deepEqual((await a.ask({ type: "dropFriend", pid: A, name: "Carol" })).incoming, []);
  assert.deepEqual((await c.ask({ type: "friends", pid: C })).sent, []);

  // No pid ever reaches a client.
  for (const cl of [a, b, c]) for (const pid of [A, B, C]) assert.ok(!JSON.stringify(cl.msgs).includes(pid), "pid leaked");
  [a, c].forEach((cl) => cl.ws.close());
});

test("friends: edges survive a reload from the results file", () => {
  const file = path.join(mkdtempSync(path.join(tmpdir(), "friends-")), "results.jsonl");
  const one = openLeaderboard(file);
  one.claim("Alice", A);
  one.claim("Bob", B);
  one.follow(A, "Bob", true);
  one.follow(B, "Alice", true);
  assert.equal(one.claim("Bobby", B), false); // one name a season
  const two = openLeaderboard(file);
  assert.deepEqual(two.friendsOf(A), { friends: [{ id: B, name: "Bob" }], incoming: [], sent: [] });
  assert.ok(two.isFriend(B, A));
  // A new season frees every name; friends stay, shown by their last name until they pick a new one.
  const three = openLeaderboard(file, [], {}, 2);
  assert.equal(three.nameOf(B), null);
  assert.deepEqual(three.friendsOf(A), { friends: [{ id: B, name: "Bob" }], incoming: [], sent: [] });
  assert.ok(three.claim("Bobby", B));
  assert.deepEqual(three.friendsOf(A), { friends: [{ id: B, name: "Bobby" }], incoming: [], sent: [] });
  assert.ok(three.isFriend(B, A));
});

// Seats carry the human's leaderboard name (`lb`), so Add friend at a table adds the right person even when the
// table name differs. Unnamed players and bots get null; no pid appears.
test("lobby seats expose lb: the leaderboard name, null for unnamed or bots", async () => {
  const s = await boot();
  const [a, b] = await Promise.all([Client.make(s), Client.make(s)]);
  await a.ask({ type: "rename", pid: A, name: "Alice" }, "profile");
  a.send({ type: "create", name: "Table Alice", pid: A, numPlayers: 3 });
  const code = (await a.next((m) => m.type === "lobby")).code;
  b.send({ type: "join", code, name: "Guest" }); // no player code: a guest needs no season name
  const lobby = await a.next((m) => m.type === "lobby" && m.seats[1].kind === "human");
  assert.deepEqual(lobby.seats.map((x) => x.lb), ["Alice", null, null]);
  assert.ok(!JSON.stringify(lobby).includes(A) && !JSON.stringify(lobby).includes(B));
  // Add by that name works.
  assert.deepEqual((await b.ask({ type: "rename", pid: B, name: "Bob" }, "profile")).name, "Bob");
  assert.deepEqual((await b.ask({ type: "addFriend", pid: B, name: lobby.seats[0].lb })).sent, ["Alice"]);
});
