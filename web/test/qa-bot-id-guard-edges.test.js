// QA edges for the bot:/deleted: id guard: every message type, hostile pid shapes, by-name paths, and a ranked match
// with bots to show real players and bots are unaffected.
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, existsSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { greedyAgent } from "../engine/agents.js";
import { PASS, legalActions } from "../engine/game.js";
import { startServer } from "../server/index.js";

const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));

async function boot() {
  const dir = mkdtempSync(path.join(tmpdir(), "qa-guard-"));
  const files = Object.fromEntries(["resultsFile", "gamesFile", "lockerFile", "sourcesFile", "reportsFile"].map((k) => [k, path.join(dir, k + ".jsonl")]));
  writeFileSync(files.resultsFile, JSON.stringify({ type: "season", n: 3, t: Date.now() }) + "\n"); // placement and v1.0 are on
  const agents = { "specialist-v1.0": greedyAgent, "specialist-v0.1": greedyAgent };
  const s = await startServer({ ...files, agents, models: [], rulers: {}, botDelayMs: 0, trollChance: 0, push: null, controlModel: null });
  servers.push(s);
  return { s, files };
}

async function client(s) {
  const ws = new WebSocket(`ws://localhost:${s.port}/ws`), c = { ws, msgs: [] };
  ws.on("message", (d) => c.msgs.push(JSON.parse(d)));
  await new Promise((r) => ws.once("open", r));
  c.raw = (text) => ws.send(text);
  c.until = async (pred, ms = 20000) => {
    for (let t = 0; t < ms; t += 5) {
      const hit = c.msgs.find(pred);
      if (hit) return hit;
      await new Promise((r) => setTimeout(r, 5));
    }
    throw new Error("timeout: " + JSON.stringify(c.msgs.slice(-3)));
  };
  // Replies to one message, fenced by a ping.
  c.ask = async (msg) => {
    const from = c.msgs.length;
    ws.send(typeof msg === "string" ? msg : JSON.stringify(msg));
    ws.send('{"type":"ping"}');
    await c.until((m) => m.type === "pong" && c.msgs.indexOf(m) >= from);
    return c.msgs.slice(from).filter((m) => !["pong", "hello"].includes(m.type));
  };
  return c;
}

const read = (f) => (existsSync(f) ? readFileSync(f, "utf8") : "");
// Any id field in a state file that is a bot's or a deleted account's. Match lines list bots as seats, so skip those.
const reservedLines = (files) => Object.values(files).flatMap((f) => read(f).split("\n"))
  .filter((l) => l && !l.includes('"type":"match"') && /"(pid|id|other|by|from|to)":\s*"(bot|deleted):/.test(l));

const TYPES = ["create", "join", "rejoin", "setSeat", "setSize", "setTable", "start", "emote", "typing", "report", "move", "nextHand", "rank",
  "strength", "control", "leave", "peek", "spectate", "friends", "addFriend", "dropFriend", "invite", "pushToken", "leaderboard", "profile",
  "stacked", "claimStacked", "player", "rename", "setBio", "setCode", "locker", "refer", "source", "openCrate", "craft", "claimTier", "setLook",
  "trades", "tradeInv", "offerTrade", "answerTrade", "cancelTrade", "forfeit", "games", "game", "bogus", "__proto__", "constructor"];
const extra = (code) => ({ name: "Sneaky", code, numPlayers: 4, target: 6, moveSecs: 20, token: "0".repeat(36), bio: "hi", src: "ig", tier: "common",
  item: "x", to: "Ann", tid: "t", accept: true, platform: "ios", give: [], get: [], giveFrags: 0, getFrags: 0, seat: 1, agent: "specialist-v1.0" });
const RESERVED = ["bot:specialist-v1.0", "bot:specialist-v0.1", "bot:", "deleted:1", "deleted:abcdefgh", "bot:" + "x".repeat(80), "bot:specialist-v1.0\n"];

test("every message type refuses a reserved pid: fresh, seated and watching sockets; nothing is written", async () => {
  const { s, files } = await boot();
  const host = await client(s);
  await host.ask({ type: "rename", pid: "real-host-0001", name: "Ann" });
  const code = (await host.ask({ type: "create", pid: "real-host-0001", name: "Ann", numPlayers: 4, target: 6, moveSecs: 20 })).find((m) => m.type === "joined").code;
  const watcher = await client(s);
  await watcher.ask({ type: "spectate", code });
  const before = [read(files.resultsFile), read(files.lockerFile), read(files.sourcesFile)];
  for (const [who, c] of [["fresh", await client(s)], ["seated", host], ["watching", watcher]])
    for (const pid of RESERVED)
      for (const type of TYPES) {
        const got = await c.ask({ ...extra(code), type, pid });
        assert.deepEqual(got.filter((m) => m.type === "error").map((m) => m.message), ["bad pid"], `${who}: ${type} as ${JSON.stringify(pid)}`);
        assert.equal(got.length, 1, `${who}: ${type} got ${JSON.stringify(got)}`);
      }
  // JSON tricks: unicode escapes, a duplicated key (last wins), a __proto__ pid.
  const c = await client(s);
  assert.equal((await c.ask('{"type":"locker","pid":"\\u0062ot:specialist-v1.0"}'))[0].message, "bad pid");
  assert.equal((await c.ask('{"type":"locker","pid":"real-pid-0009","pid":"bot:specialist-v1.0"}'))[0].message, "bad pid");
  assert.deepEqual(await c.ask('{"type":"profile","__proto__":{"pid":"bot:specialist-v1.0"}}'), [{ type: "error", message: "bad pid" }]);
  assert.deepEqual([read(files.resultsFile), read(files.lockerFile), read(files.sourcesFile)], before);
});

test("a non-string pid (array, object, number) never acts as a bot or deleted account", async () => {
  const { s, files } = await boot();
  const host = await client(s);
  await host.ask({ type: "rename", pid: "real-host-0001", name: "Ann" });
  const code = (await host.ask({ type: "create", pid: "real-host-0001", name: "Ann", numPlayers: 4, target: 6, moveSecs: 20 })).find((m) => m.type === "joined").code;
  const before = [read(files.resultsFile), read(files.lockerFile), read(files.sourcesFile)];
  const c = await client(s);
  for (const pid of [["bot:specialist-v1.0"], ["deleted:1"], { toString: "bot:specialist-v1.0" }, { length: 20 }, ["bot:", "a", "a", "a", "a", "a", "a", "a"], 123456789, true, null])
    for (const type of TYPES) {
      if (["spectate", "leave", "rejoin", "join"].includes(type)) continue; // covered below: they may succeed with the pid ignored
      const got = await c.ask({ ...extra(code), type, pid });
      for (const m of got) {
        assert.ok(!["joined", "locker", "friends", "trades", "games"].includes(m.type), `${type} as ${JSON.stringify(pid)}: ${JSON.stringify(m)}`);
        assert.ok(m.type !== "profile", `${type} as ${JSON.stringify(pid)} returned a profile`);
      }
    }
  assert.deepEqual((await c.ask({ type: "join", code, name: "Sneaky", pid: ["bot:specialist-v1.0"] }))[0], { type: "error", message: "bad pid" });
  assert.deepEqual([read(files.resultsFile), read(files.lockerFile), read(files.sourcesFile)], before);
});

test("by-name paths never reach a bot's id", async () => {
  const { s, files } = await boot();
  const a = await client(s);
  await a.ask({ type: "rename", pid: "real-pid-0001", name: "Ann" });
  const names = ["stackerbot v1.0", "STACKERBOT V0.1", " stackerbot v1.0 ", "specialist-v1.0", "bot:specialist-v1.0"];
  for (const [i, name] of names.entries()) {
    const pid = `new-pid-000${i}`;
    for (const msg of [{ type: "refer", pid, name }, { type: "addFriend", pid: "real-pid-0001", name }, { type: "tradeInv", pid: "real-pid-0001", name },
      { type: "offerTrade", pid: "real-pid-0001", to: name, give: [], get: [], giveFrags: 1 }]) {
      const got = await a.ask(msg);
      // "bot:specialist-v1.0" is 19 characters and passes the name checks; it is nobody's leaderboard name.
      assert.equal(got[0]?.type, "error", `${msg.type} ${name}: ${JSON.stringify(got)}`);
    }
    await a.ask({ type: "dropFriend", pid: "real-pid-0001", name });
  }
  for (const name of ["stackerbot v1.0", "STACKERBOT V0.1", " stackerbot v1.0 ", "specialist-v1.0"]) {
    assert.equal((await a.ask({ type: "rename", pid: "new-pid-9999", name }))[0].message, "that name is taken", name);
    assert.equal((await a.ask({ type: "create", pid: "real-pid-0001", name, numPlayers: 4 }))[0].message, "that name is taken", name);
  }
  const code = (await a.ask({ type: "create", pid: "real-pid-0001", name: "Ann", numPlayers: 4, target: 6, moveSecs: 20 })).find((m) => m.type === "joined").code;
  assert.equal((await a.ask({ type: "setSeat", seat: 1, agent: "bot:specialist-v1.0" }))[0].message, "unknown agent");
  const b = await client(s);
  assert.equal((await b.ask({ type: "join", code, name: "stackerbot v1.0" }))[0].message, "that name is taken");
  assert.deepEqual(reservedLines(files), []);
});

// Plays the lowest legal move whenever it is this seat's turn.
function autoplay(c) {
  c.ws.on("message", (d) => {
    const m = JSON.parse(d);
    if (m.type === "state" && m.turn === m.seat && !m.sweep) {
      const hands = m.cardsLeft.map(() => []);
      hands[m.seat] = m.hand;
      const [first] = legalActions({ hands, numDecks: m.numDecks, table: m.table, turn: m.turn, openingCard: m.openingCard });
      c.ws.send(JSON.stringify({ type: "move", action: first === PASS ? PASS : first.cards }));
    } else if (m.type === "handOver" && m.matchWinner === null) c.ws.send('{"type":"nextHand"}');
  });
}

test("real players and bots: ranked match is rated for both; rejoin, watch, guests and bot profiles work", async () => {
  const { s, files } = await boot();
  // An id that only looks like a reserved one is an ordinary person's.
  for (const [i, pid] of ["BOT:specialist-v1.0", " bot:specialist-v1.0", "Deleted:12345678", "bot：specialist-v1.0", "botanist-000001"].entries()) {
    const c = await client(s);
    assert.equal((await c.ask({ type: "rename", pid, name: `Look${i}` }))[0].type, "profile", pid);
  }
  const pid = "BOT:specialist-v1.0"; // play the match as the nearest look-alike: the real bot's row must not absorb it
  let me = await client(s);
  const joined = (await me.ask({ type: "create", pid, name: "Look0", numPlayers: 4, target: 6, moveSecs: 20 })).find((m) => m.type === "joined");
  for (const [seat, agent] of [[1, "specialist-v1.0"], [2, "specialist-v0.1"], [3, "specialist-v1.0"]]) await me.ask({ type: "setSeat", seat, agent });
  const lobby = me.msgs.findLast((m) => m.type === "lobby");
  assert.equal(lobby.rated, true);
  const watcher = await client(s);
  assert.equal((await watcher.ask({ type: "spectate", code: joined.code }))[0].type, "watching");
  await me.ask({ type: "start" });
  await me.until((m) => m.type === "state");
  me.ws.close(); // drop, then come back with the token
  me = await client(s);
  autoplay(me);
  assert.equal((await me.ask({ type: "rejoin", code: joined.code, token: joined.token }))[0].type, "joined");
  const over = await me.until((m) => m.type === "handOver" && m.matchWinner !== null, 60000);
  await watcher.until((m) => m.type === "handOver" && m.matchWinner !== null, 60000);
  assert.equal(over.ratings.length, 4);
  assert.equal(over.ratings[0].placed, 1); // the person; a bot in two seats counts two
  assert.ok(over.ratings.every((r) => r.placed >= 1));
  const line = read(files.resultsFile).split("\n").filter((l) => l.includes('"type":"match"')).map((l) => JSON.parse(l))[0];
  assert.equal(line.rated, true);
  assert.equal(line.players[0].id, pid);
  const rows = (await me.ask({ type: "leaderboard", all: true, pid }))[0].rows;
  assert.deepEqual(rows.filter((r) => r.bot).map((r) => r.name).sort(), ["stackerbot v0.1", "stackerbot v1.0"]);
  assert.equal(rows.filter((r) => r.me).length, 1);
  for (const name of ["stackerbot v1.0", "stackerbot v0.1"]) {
    const p = (await me.ask({ type: "player", name }))[0];
    assert.equal(p.bot, true, name);
    assert.ok(p.rated.matches >= 1, name);
  }
  // A guest with no pid still sits down at a casual table and deals.
  const g = await client(s), g2 = await client(s);
  const t = (await g.ask({ type: "create", name: "Guesty", numPlayers: 4, target: 6, moveSecs: 0 })).find((m) => m.type === "joined");
  assert.equal((await g2.ask({ type: "join", code: t.code, name: "Guest Two" })).find((m) => m.type === "joined").seat, 1);
  for (const seat of [2, 3]) await g.ask({ type: "setSeat", seat, agent: "specialist-v0.1" });
  assert.ok((await g.ask({ type: "start" })).some((m) => m.type === "state"));
  assert.deepEqual(reservedLines(files), []);
});
