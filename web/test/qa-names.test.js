// QA: table name (Play) and leaderboard name (Profile) are independent. A player code picks its leaderboard name
// once a season, before its first table; a match never claims one.
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { seasonEndAfter } from "../client/cosmetics.js";
import { PASS, legalActions } from "../engine/game.js";
import { startServer } from "../server/index.js";

const servers = [];
const tmp = () => mkdtempSync(path.join(tmpdir(), "qa-names-"));
const boot = async (o = {}) => {
  const s = await startServer({ botDelayMs: 0, models: [], resultsFile: path.join(tmp(), "r.jsonl"), gamesFile: path.join(tmp(), "g.jsonl"), rankedBots: { greedy: "stackerbot v1.0", "specialist-v0.1": "stackerbot v0.1" }, ...o });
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
  const a = await client(s), b = await client(s), c = await client(s), d = await client(s);
  for (const [cl, n, name] of [[a, 1, "BoardOne"], [b, 2, "Bee"], [c, 3, "Cee"], [d, 4, "Dee"]]) assert.equal((await cl.ask({ type: "rename", pid: PID(n), name }, "profile")).name, name);
  for (const n of ["greedy", "GREEDY", " Greedy ", "stackerbot v1.0", "stackerbot v0.1", "STACKERBOT V0.1", "stackerbot"]) {
    assert.equal((await b.ask({ type: "create", name: n, pid: PID(2), numPlayers: 3 }, "lobby")).message, "that name is taken", `create ${n}`);
  }
  // table name == someone else's leaderboard name, any case
  const l1 = await b.ask({ type: "create", name: "boardone", pid: PID(2), numPlayers: 3, target: 1 }, "lobby");
  assert.equal(l1.seats[0].name, "boardone");
  // second table, same table name as the first table's host
  const l2 = await c.ask({ type: "create", name: "boardone", pid: PID(3), numPlayers: 3 }, "lobby");
  assert.equal(l2.seats[0].name, "boardone");
  // join the first table with the very same name, and with bot names
  for (const n of ["Greedy", "stackerbot V0.1"]) assert.equal((await d.ask({ type: "join", code: l1.code, name: n, pid: PID(4) }, "lobby")).message, "that name is taken", `join ${n}`);
  const j = await d.ask({ type: "join", code: l1.code, name: "boardone", pid: PID(4) }, "lobby");
  assert.deepEqual(j.seats.slice(0, 2).map((x) => x.name), ["boardone", "boardone"]);
  assert.deepEqual(j.seats.slice(0, 2).map((x) => x.lb), ["Bee", "Dee"]);
  // leaderboard names untouched by any of it
  for (const [cl, n, name] of [[a, 1, "BoardOne"], [b, 2, "Bee"], [d, 4, "Dee"]]) assert.equal((await profile(cl, n)).name, name);
  // A new player's pick still refuses another player's name (any case) and every ranked bot's names
  const e = await client(s);
  for (const n of ["BOARDONE", "boardone", "greedy", "Stackerbot v1.0", "Stackerbot v0.1", "specialist-v0.1", "stackerbot"]) assert.equal((await e.ask({ type: "rename", pid: PID(5), name: n }, "profile")).message, "that name is taken", `rename ${n}`);
  // and a picked name is locked, even for a change of case
  assert.equal((await a.ask({ type: "rename", pid: PID(1), name: "boardONE" }, "profile")).message, "your name is locked until next season");
  assert.equal((await profile(a, 1)).name, "BoardOne");
  [a, b, c, d, e].forEach((x) => x.close());
});

// catches: a finished match claiming or changing a leaderboard name (the old auto-claim), a row shown under the table name.
test("a rated match never claims a name: the board shows the season name, whatever the table name (even another player's)", async () => {
  const s = await boot();
  const owner = await client(s), k = await client(s);
  await owner.ask({ type: "rename", pid: PID(50), name: "Held" }, "profile");
  await k.ask({ type: "rename", pid: PID(11), name: "Kept" }, "profile");
  k.send({ type: "create", name: "HELD", pid: PID(11), numPlayers: 4, target: 6, moveSecs: 30, botWait: "1" });
  await k.wait((m) => m.type === "joined");
  await playMatch([k], 4);
  assert.equal((await profile(k, 11)).name, "Kept");
  const rows = await board(k, 11);
  assert.equal(rows.find((r) => r.me).name, "Kept");
  assert.equal(rows.filter((r) => r.name.toLowerCase() === "held").length, 0, JSON.stringify(rows.map((r) => r.name)));
  assert.equal((await profile(owner, 50)).name, "Held");
  [owner, k].forEach((x) => x.close());
});

// catches: a player code sitting down with no season name, a guest (no code) locked out, a second name in one
// season, the lock or the name lost on restart, a season that never rolls, names not freed by the new season.
test("season name lock: no create or join before the pick; one name a season; at the month end, a new season frees every name", async () => {
  const dir = tmp();
  let t = Date.UTC(2026, 11, 7);
  const opts = { resultsFile: path.join(dir, "r.jsonl"), gamesFile: path.join(dir, "g.jsonl"), now: () => t };
  const s = await boot(opts);
  const guest = await client(s), a = await client(s), b = await client(s);
  const NO_NAME = "pick your season name first";
  const start = t, season = { season: 2, seasonEnds: seasonEndAfter(t) };
  // A guest with no player code is not on the leaderboard, so it needs no name.
  const l = await guest.ask({ type: "create", name: "Guest", numPlayers: 4 }, "lobby");
  assert.equal(l.seats[0].name, "Guest");
  // A player code with no season name: no table of its own, no seat at someone else's.
  assert.equal((await a.ask({ type: "create", name: "Ann", pid: PID(60), numPlayers: 3 }, "lobby")).message, NO_NAME);
  assert.equal((await a.ask({ type: "join", code: l.code, name: "Ann", pid: PID(60) }, "lobby")).message, NO_NAME);
  let p = await profile(a, 60);
  assert.deepEqual([p.name, p.named, p.season, p.seasonEnds], [null, false, season.season, season.seasonEnds]);
  // The pick: same checks as before, then it is locked.
  assert.equal((await a.ask({ type: "rename", pid: PID(60), name: "x".repeat(25) }, "profile")).message, "name must be 1 to 24 characters");
  p = await a.ask({ type: "rename", pid: PID(60), name: "Ann" }, "profile");
  assert.deepEqual([p.name, p.named, p.season, p.seasonEnds], ["Ann", true, season.season, season.seasonEnds]);
  assert.equal((await a.ask({ type: "rename", pid: PID(60), name: "Annie" }, "profile")).message, "your name is locked until next season");
  assert.equal((await b.ask({ type: "rename", pid: PID(61), name: "ann" }, "profile")).message, "that name is taken");
  assert.equal((await a.ask({ type: "join", code: l.code, name: "Table Ann", pid: PID(60) }, "lobby")).seats[1].lb, "Ann");
  const lb = await a.ask({ type: "leaderboard", pid: PID(60) }, "leaderboard");
  assert.deepEqual([lb.rows, lb.season, lb.seasonEnds], [[], season.season, season.seasonEnds]);
  [guest, a, b].forEach((x) => x.close());

  // One second short of the month end, after a restart: same season, name and lock kept.
  t = seasonEndAfter(start) - 1000;
  const s2 = await boot(opts);
  const a2 = await client(s2);
  p = await profile(a2, 60);
  assert.deepEqual([p.name, p.named, p.season], ["Ann", true, 2]);
  assert.equal((await a2.ask({ type: "rename", pid: PID(60), name: "Annie" }, "profile")).message, "your name is locked until next season");
  a2.close();

  // The month end: the next start rolls the season. Every name is free again, first come, first served.
  t += 1000;
  const s3 = await boot(opts);
  const a3 = await client(s3), b3 = await client(s3);
  p = await profile(a3, 60);
  assert.deepEqual([p.name, p.named, p.season, p.seasonEnds], [null, false, 3, seasonEndAfter(t)]);
  assert.equal((await a3.ask({ type: "create", name: "Ann", pid: PID(60), numPlayers: 3 }, "lobby")).message, NO_NAME);
  assert.equal((await b3.ask({ type: "rename", pid: PID(61), name: "Ann" }, "profile")).name, "Ann");
  assert.equal((await a3.ask({ type: "rename", pid: PID(60), name: "Ann" }, "profile")).message, "that name is taken");
  assert.equal((await a3.ask({ type: "rename", pid: PID(60), name: "Annie" }, "profile")).name, "Annie");
  assert.equal((await a3.ask({ type: "create", name: "Ann", pid: PID(60), numPlayers: 3 }, "lobby")).seats[0].lb, "Annie");
  const seasons = readFileSync(opts.resultsFile, "utf8").trim().split("\n").map((x) => JSON.parse(x)).filter((x) => x.type === "season");
  assert.deepEqual(seasons, [{ type: "season", n: 2, t: start }, { type: "season", n: 3, t }]);
  [a3, b3].forEach((x) => x.close());
});
