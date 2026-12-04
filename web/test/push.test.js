// iOS push: invites reach a friend whose app is closed, "X is on" reaches away friends once, dead tokens drop.
import assert from "node:assert/strict";
import { after, test } from "node:test";
import WebSocket from "ws";

import { startServer } from "../server/index.js";

const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
const sent = []; // [token, msg]
let reply = "ok";
const boot = async (awayMs) => {
  const s = await startServer({ botDelayMs: 0, resultsFile: null, gamesFile: null, models: [], rulers: {}, awayMs,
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

// catches: invite to a closed app refused or not pushed, online pushes on every reconnect or to people already on,
// a dead token kept forever, one phone getting two players' pushes.
test("push: invites to a closed app, friend-online once per gap, dead tokens dropped", async () => {
  const s = await boot(0);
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
  assert.deepEqual(sent, [[TOK, { title: "Alice invited you to a game", body: `Tap to join table ${code}.`, data: { open: `#lobby=${code}`, code } }]]);
  assert.equal((await a.ask({ type: "invite", pid: A, name: "Carol" }, "inviteSent")).message, "they're not online");

  // Alice leaves and comes back: Bob (away, has the app) hears once; a quick second return within the gap is quiet.
  sent.length = 0;
  a.close();
  await wait(100);
  const a2 = await connect(s);
  await a2.ask({ type: "friends", pid: A });
  assert.deepEqual(sent.map(([t, m]) => [t, m.title, m.data.open]), [[TOK, "Alice is on Stacker", "#friends"]]);
  a2.close();
  await wait(100);
  const a3 = await connect(s);
  await a3.ask({ type: "friends", pid: A });
  assert.equal(sent.length, 1);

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

test("push: nothing right after a restart, nothing to friends already online", async () => {
  const s = await boot(60_000); // the real away window: everyone counts as just seen at start
  const [a, b] = await Promise.all([connect(s), connect(s)]);
  for (const [ws, pid, name] of [[a, A, "Alice"], [b, B, "Bob"]]) await ws.ask({ type: "rename", pid, name }, "profile");
  await a.ask({ type: "addFriend", pid: A, name: "Bob" });
  await b.ask({ type: "addFriend", pid: B, name: "Alice" });
  await b.ask({ type: "pushToken", pid: B, token: TOK });
  b.close();
  sent.length = 0;
  a.close();
  await wait(100);
  const a2 = await connect(s);
  await a2.ask({ type: "friends", pid: A });
  assert.equal(sent.length, 0);
  a2.close();
});
