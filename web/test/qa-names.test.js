// QA: table name (Play) and leaderboard name (Profile) are independent.
import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { PASS, legalActions } from "../engine/game.js";
import { startServer } from "../server/index.js";

const servers = [];
const tmp = () => mkdtempSync(path.join(tmpdir(), "qa-names-"));
const boot = async (o = {}) => {
  const s = await startServer({ botDelayMs: 0, models: [], resultsFile: path.join(tmp(), "r.jsonl"), gamesFile: path.join(tmp(), "g.jsonl"), rankedBots: { greedy: "stackerbot v0.1" }, ...o });
  servers.push(s);
  return s;
};
after(() => Promise.all(servers.map((s) => s.close())));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function client(server) {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  const msgs = [];
  ws.on("message", (d) => msgs.push(JSON.parse(d)));
  await new Promise((r) => ws.once("open", r));
  const c = { ws, msgs, send: (m) => ws.send(JSON.stringify(m)), close: () => ws.close() };
  c.ask = async (m, ...t) => {
    const from = msgs.length;
    c.send(m);
    for (let i = 0; i < 400; i++) {
      const hit = msgs.slice(from).find((x) => x.type === "error" || t.includes(x.type));
      if (hit) return hit;
      await sleep(10);
    }
    throw new Error("no reply " + JSON.stringify(m));
  };
  c.autoplay = () => ws.on("message", (d) => {
    const m = JSON.parse(d);
    if (m.type === "state" && m.turn === m.seat && !m.sweep) {
      const hands = m.cardsLeft.map(() => []);
      hands[m.seat] = m.hand;
      const [first] = legalActions({ hands, numDecks: m.numDecks, table: m.table, turn: m.turn, openingCard: m.openingCard });
      c.send({ type: "move", action: first === PASS ? PASS : first.cards });
    }
  });
  c.wait = async (pred) => { for (let i = 0; i < 3000; i++) { const h = msgs.find(pred); if (h) return h; await sleep(10); } throw new Error("timeout"); };
  return c;
}
const PID = (n) => `qa-names-${n}-xxxxxxxx`;
const profile = async (c, n) => (await c.ask({ type: "profile", pid: PID(n) }, "profile"));
const board = async (c, n) => (await c.ask({ type: "leaderboard", pid: PID(n), all: true }, "leaderboard")).rows;

// One finished target-1 match, humans (list of clients, host first) + greedy in open seats.
async function playMatch(humans, numPlayers = 3) {
  const [host] = humans;
  for (const h of humans) h.autoplay();
  for (let i = humans.length; i < numPlayers; i++) host.send({ type: "setSeat", seat: i, agent: "greedy" });
  host.send({ type: "start" });
  for (let i = 0; i < 6000 && !host.msgs.some((m) => m.type === "handOver" && m.matchWinner !== null); i++) {
    if (host.msgs.at(-1)?.type === "handOver" && host.msgs.at(-1).matchWinner === null) host.send({ type: "nextHand" });
    await sleep(10);
  }
  assert.ok(host.msgs.some((m) => m.type === "handOver" && m.matchWinner !== null), "match finished");
  await sleep(100);
}

test("table: bot names refused any case at create and join; same table name twice (two tables, one table); table name = other's leaderboard name", async () => {
  const s = await boot();
  const a = await client(s), b = await client(s), c = await client(s);
  assert.equal((await a.ask({ type: "rename", pid: PID(1), name: "BoardOne" }, "profile")).name, "BoardOne");
  for (const n of ["greedy", "GREEDY", " Greedy ", "stackerbot v0.1", "STACKERBOT V0.1", "stackerbot"]) {
    assert.equal((await b.ask({ type: "create", name: n, pid: PID(2), numPlayers: 3 }, "lobby")).message, "that name is taken", `create ${n}`);
  }
  // table name == someone else's leaderboard name, any case
  const l1 = await b.ask({ type: "create", name: "boardone", pid: PID(2), numPlayers: 3, target: 1 }, "lobby");
  assert.equal(l1.seats[0].name, "boardone");
  // second table, same table name as the first table's host
  const l2 = await c.ask({ type: "create", name: "boardone", pid: PID(3), numPlayers: 3 }, "lobby");
  assert.equal(l2.seats[0].name, "boardone");
  // join the first table with the very same name, and with bot names
  const d = await client(s);
  for (const n of ["Greedy", "stackerbot V0.1"]) assert.equal((await d.ask({ type: "join", code: l1.code, name: n, pid: PID(4) }, "lobby")).message, "that name is taken", `join ${n}`);
  const j = await d.ask({ type: "join", code: l1.code, name: "boardone", pid: PID(4) }, "lobby");
  assert.deepEqual(j.seats.slice(0, 2).map((x) => x.name), ["boardone", "boardone"]);
  // leaderboard names untouched by any of it
  assert.equal((await profile(a, 1)).name, "BoardOne");
  assert.equal((await profile(b, 2)).name ?? null, null);
  assert.equal((await profile(d, 4)).name ?? null, null);
  // Profile rename still refuses another player's name (any case) and bot names
  for (const n of ["BOARDONE", "boardone", "greedy", "Stackerbot v0.1", "stackerbot"]) assert.equal((await b.ask({ type: "rename", pid: PID(2), name: n }, "profile")).message, "that name is taken", `rename ${n}`);
  assert.equal((await a.ask({ type: "rename", pid: PID(1), name: "boardONE" }, "profile")).name, "boardONE", "own name, case change");
  [a, b, c, d].forEach((x) => x.close());
});

test("first finished match: no leaderboard name -> table name claimed if free; later different table name changes nothing; set name never overwritten", async () => {
  const s = await boot();
  const h = await client(s);
  assert.equal((await profile(h, 10)).name ?? null, null);
  h.send({ type: "create", name: "FirstTable", pid: PID(10), numPlayers: 4, target: 6, moveSecs: 30, botWait: "1" });
  await h.wait((m) => m.type === "joined");
  await playMatch([h], 4);
  assert.equal((await profile(h, 10)).name, "FirstTable", "claimed after first match");
  assert.ok((await board(h, 10)).some((r) => r.name === "FirstTable" && r.me));
  // second match under a different table name
  const h2 = await client(s);
  h2.send({ type: "create", name: "OtherTable", pid: PID(10), numPlayers: 4, target: 6, moveSecs: 30, botWait: "1" });
  await h2.wait((m) => m.type === "joined");
  await playMatch([h2], 4);
  assert.equal((await profile(h2, 10)).name, "FirstTable", "table name does not change it afterwards");
  const rows = await board(h2, 10);
  assert.ok(rows.some((r) => r.name === "FirstTable" && r.me) && !rows.some((r) => r.name === "OtherTable"), JSON.stringify(rows.map((r) => r.name)));
  // a player who set a name keeps it though playing under another table name
  const k = await client(s);
  await k.ask({ type: "rename", pid: PID(11), name: "Kept" }, "profile");
  k.send({ type: "create", name: "Throwaway", pid: PID(11), numPlayers: 4, target: 6, moveSecs: 30, botWait: "1" });
  await k.wait((m) => m.type === "joined");
  await playMatch([k], 4);
  assert.equal((await profile(k, 11)).name, "Kept");
  const rows2 = await board(k, 11);
  assert.ok(rows2.some((r) => r.name === "Kept" && r.me) && !rows2.some((r) => r.name === "Throwaway"), JSON.stringify(rows2.map((r) => r.name)));
  [h, h2, k].forEach((x) => x.close());
});

test("first finished match: table name already held by someone else's leaderboard name is not claimed; same table name for two new players -> one claims", async () => {
  const s = await boot();
  const owner = await client(s);
  await owner.ask({ type: "rename", pid: PID(20), name: "Taken Name" }, "profile");
  const h = await client(s);
  h.send({ type: "create", name: "taken name", pid: PID(21), numPlayers: 3, target: 1, botWait: "1" });
  const lobby = await h.wait((m) => m.type === "joined").then(() => h.wait((m) => m.type === "lobby"));
  const g = await client(s);
  g.send({ type: "join", code: lobby.code, name: "SameName", pid: PID(22) });
  await g.wait((m) => m.type === "joined");
  await playMatch([h, g]);
  assert.equal((await profile(owner, 20)).name, "Taken Name", "owner untouched");
  assert.equal((await profile(h, 21)).name ?? null, null, "not free -> no claim");
  assert.equal((await profile(g, 22)).name, "SameName");
  const rows = await board(h, 21);
  console.log("leaderboard rows after unclaimed play:", JSON.stringify(rows.map((r) => [r.name, r.me, r.matches])));
  // the unclaimed player can still set a free name in Profile, and cannot take the owner's
  assert.equal((await h.ask({ type: "rename", pid: PID(21), name: "Taken NAME" }, "profile")).message, "that name is taken");
  assert.equal((await h.ask({ type: "rename", pid: PID(21), name: "Freed" }, "profile")).name, "Freed");
  [owner, h, g].forEach((x) => x.close());
});

test("two new players with the same table name finish one match together: exactly one claims it", async () => {
  const s = await boot();
  const h = await client(s);
  h.send({ type: "create", name: "Dup", pid: PID(30), numPlayers: 3, target: 1, botWait: "1" });
  const lobby = await h.wait((m) => m.type === "lobby");
  const g = await client(s);
  g.send({ type: "join", code: lobby.code, name: "dup", pid: PID(31) });
  await g.wait((m) => m.type === "joined");
  await playMatch([h, g]);
  const names = [(await profile(h, 30)).name ?? null, (await profile(g, 31)).name ?? null];
  console.log("dup claim result:", names, "rows:", JSON.stringify((await board(h, 30)).map((r) => [r.name, r.matches])));
  assert.equal(names.filter(Boolean).length, 1, JSON.stringify(names));
  [h, g].forEach((x) => x.close());
});

test("claimed table name survives a restart (file replay)", async () => {
  const dir = tmp();
  const opts = { resultsFile: path.join(dir, "r.jsonl"), gamesFile: path.join(dir, "g.jsonl") };
  const s = await boot(opts);
  const h = await client(s);
  h.send({ type: "create", name: "Persist", pid: PID(40), numPlayers: 3, target: 1, botWait: "1" });
  await h.wait((m) => m.type === "joined");
  await playMatch([h]);
  h.close();
  const s2 = await boot(opts);
  const c = await client(s2);
  assert.equal((await profile(c, 40)).name, "Persist");
  c.close();
});

test("rated match, table name held by another leaderboard name (any case): unclaimed player is not shown under that name", async () => {
  const s = await boot();
  const owner = await client(s);
  await owner.ask({ type: "rename", pid: PID(50), name: "Held" }, "profile");
  const h = await client(s);
  h.send({ type: "create", name: "HELD", pid: PID(51), numPlayers: 4, target: 6, moveSecs: 30, botWait: "1" });
  await h.wait((m) => m.type === "joined");
  await playMatch([h], 4);
  assert.equal((await profile(h, 51)).name ?? null, null);
  const rows = await board(h, 51);
  assert.equal(rows.filter((r) => r.name.toLowerCase() === "held").length, 0);
  assert.equal(rows.find((r) => r.me).name, "Player");
  assert.equal((await profile(owner, 50)).name, "Held");
  [owner, h].forEach((x) => x.close());
});
