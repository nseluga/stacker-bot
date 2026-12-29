// Play again with other people: `nextHand` at `matchOver` starts a new match at the same table once everyone still there says so.
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { XP } from "../client/cosmetics.js";
import { PASS, legalActions } from "../engine/game.js";
import { startServer } from "../server/index.js";

const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
async function client(server) {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`), msgs = [];
  const c = { ws, msgs, send: (m) => ws.send(JSON.stringify(m)) };
  ws.on("message", (d) => { // plays its first legal move, and is ready for every next hand of a match, never for another match
    const m = JSON.parse(d);
    msgs.push(m);
    if (m.type === "state" && m.turn === m.seat && !m.sweep) {
      const hands = m.cardsLeft.map(() => []);
      hands[m.seat] = m.hand;
      const [first] = legalActions({ hands, numDecks: m.numDecks, table: m.table, turn: m.turn, openingCard: m.openingCard });
      c.send({ type: "move", action: first === PASS ? PASS : first.cards });
    } else if (m.type === "handOver" && m.matchWinner === null) c.send({ type: "nextHand" });
  });
  await new Promise((r) => ws.once("open", r));
  c.until = async (pred, ms = 10000) => {
    for (const t0 = Date.now(); Date.now() - t0 < ms; await new Promise((r) => setTimeout(r, 5))) {
      const m = msgs.find(pred) ?? msgs.find((x) => x.type === "error"); // an error nobody asked for ends the wait
      if (m && pred(m)) return m;
      if (m) break;
    }
    throw new Error("timeout " + JSON.stringify(msgs.slice(-2)).slice(0, 600));
  };
  c.fresh = () => (msgs.length = 0);
  return c;
}
const ended = (m) => m.type === "handOver" && m.matchWinner !== null;
const lobby = (f) => (m) => m.type === "lobby" && f(m);

// A finished match: `people` humans from seat 0, bots in the rest.
async function finished({ people = 2, numPlayers = 3, target = 1, ...opts } = {}) {
  const dir = mkdtempSync(path.join(tmpdir(), "again-")), gamesFile = path.join(dir, "g.jsonl");
  const server = await startServer({ botDelayMs: 0, models: [], gamesFile, resultsFile: path.join(dir, "r.jsonl"), rankedBots: { greedy: "stackerbot" }, ...opts });
  servers.push(server);
  const c = [];
  for (let i = 0; i < people; i++) {
    c.push(await client(server));
    c[i].send({ type: "rename", pid: `again-pid-000${i}`, name: "P" + i });
    await c[i].until((m) => m.type === "profile");
  }
  c[0].send({ type: "create", name: "P0", pid: "again-pid-0000", numPlayers, target });
  const { code, token } = await c[0].until((m) => m.type === "joined");
  const tokens = [token];
  for (let s = people; s < numPlayers; s++) c[0].send({ type: "setSeat", seat: s, agent: "greedy" });
  for (let i = 1; i < people; i++) { c[i].send({ type: "join", code, name: "P" + i, pid: `again-pid-000${i}` }); tokens.push((await c[i].until((m) => m.type === "joined")).token); }
  await c[0].until(lobby((m) => m.seats.every((s) => s.kind !== "open")));
  c[0].send({ type: "start" });
  const over = await c[0].until(ended);
  await Promise.all(c.map((x) => x.until(lobby((m) => m.phase === "matchOver"))));
  c.forEach((x) => x.fresh());
  return { server, c, code, tokens, over, games: () => readFileSync(gamesFile, "utf8").trim().split("\n").map((l) => JSON.parse(l)) };
}

// catches: one person starting a match for both; a second match that keeps the old scores, XP total or match id.
test("two people: the match waits for both, then starts at 0 with the same people", async () => {
  const t = await finished();
  t.c[0].send({ type: "nextHand" });
  const waiting = await t.c[1].until(lobby((m) => m.ready.length === 1));
  assert.equal(waiting.phase, "matchOver");
  assert.deepEqual([waiting.ready, waiting.readyNeeded], [[0], 2]);
  t.c[1].send({ type: "nextHand" });
  const on = await t.c[1].until(lobby((m) => m.phase === "hand"));
  assert.deepEqual([on.scores, on.handNumber, on.code, on.host], [[0, 0, 0], 1, t.code, 0]);
  assert.deepEqual(on.seats.map((s) => [s.kind, s.name]), [["human", "P0"], ["human", "P1"], ["bot", on.seats[2].name]]);
  const over = await t.c[0].until(ended), hands = t.c[0].msgs.filter((m) => m.type === "handOver").length;
  for (const x of over.xp) assert.equal(x.matchXp, hands * XP.hand + (x.xp - XP.hand), "this match's XP only");
  assert.ok(new Set(t.games().map((g) => g.id ?? g.match ?? g.game)).size >= 2, "a second match id in the game log");
});

// catches: 3/4 being enough at a match end, which would enter the fourth person in a match they never asked for.
test("four people: three saying yes is not enough", async () => {
  const t = await finished({ people: 4, numPlayers: 4 });
  for (const i of [0, 1, 2]) t.c[i].send({ type: "nextHand" });
  const m = await t.c[3].until(lobby((x) => x.ready.length === 3));
  assert.deepEqual([m.phase, m.readyNeeded], ["matchOver", 4]);
  t.c[3].send({ type: "nextHand" });
  await t.c[3].until(lobby((x) => x.phase === "hand"));
});

// catches: a leaver tipping the count, which would start a match against a bot that nobody agreed to; after that, the
// others stuck behind someone who went home; a match with an empty chair; no host left to run the table.
test("the host leaves: the waiting one's play again is cancelled; asking again plays on, a bot takes the chair, the host role moves and the old seat is gone", async () => {
  const t = await finished();
  t.c[1].send({ type: "nextHand" });
  await t.c[1].until(lobby((m) => m.ready.length === 1));
  t.c[1].fresh();
  t.c[0].send({ type: "leave" });
  const off = await t.c[1].until(lobby((m) => !m.seats[0].connected));
  assert.deepEqual([off.phase, off.ready], ["matchOver", []]);
  t.c[1].send({ type: "nextHand" });
  const on = await t.c[1].until(lobby((m) => m.phase === "hand"));
  assert.deepEqual([on.seats[0].kind, on.seats[0].name, on.host, on.seats[1].name], ["bot", "stackerbot #1", 1, "P1"]);
  t.c[0].fresh();
  t.c[0].send({ type: "rejoin", code: t.code, token: t.tokens[0] });
  assert.equal((await t.c[0].until((m) => m.type === "error")).message, "unknown lobby or token");
  await t.c[1].until(ended);
});

// catches: a drop (not a Leave) of the one who had not answered starting the match; one who said yes and then left
// keeping the others' yes standing.
test("cancelled too when the undecided one drops, and when one of two who said yes leaves", async () => {
  const t = await finished();
  t.c[0].send({ type: "nextHand" });
  await t.c[0].until(lobby((m) => m.ready.length === 1));
  t.c[1].ws.terminate();
  const off = await t.c[0].until(lobby((m) => !m.seats[1].connected));
  assert.deepEqual([off.phase, off.ready], ["matchOver", []]);

  const u = await finished({ people: 3 });
  for (const i of [0, 1]) u.c[i].send({ type: "nextHand" });
  await u.c[0].until(lobby((m) => m.ready.length === 2));
  u.c[1].send({ type: "leave" });
  const gone = await u.c[0].until(lobby((m) => !m.seats[1].connected));
  assert.deepEqual([gone.phase, gone.ready, gone.readyNeeded], ["matchOver", [], 2]);
});

// catches: a lost connection after saying yes costing the seat; saying yes and then leaving still holding it.
test("ready, then the connection drops: the seat is kept; ready, then Home: it is not", async () => {
  const t = await finished();
  t.c[1].send({ type: "nextHand" });
  await t.c[0].until(lobby((m) => m.ready.length === 1));
  t.c[1].ws.terminate();
  await t.c[0].until(lobby((m) => !m.seats[1].connected));
  t.c[0].send({ type: "nextHand" });
  const on = await t.c[0].until(lobby((m) => m.phase === "hand"));
  assert.deepEqual([on.seats[1].kind, on.seats[1].name], ["human", "P1"]);
  const back = await client(t.server);
  back.send({ type: "rejoin", code: t.code, token: t.tokens[1] });
  assert.equal((await back.until((m) => m.type === "joined")).seat, 1);
  await t.c[0].until(ended);

  const u = await finished();
  u.c[1].send({ type: "nextHand" });
  await u.c[0].until(lobby((m) => m.ready.length === 1));
  u.c[1].send({ type: "leave" });
  await u.c[0].until(lobby((m) => !m.seats[1].connected));
  u.c[0].send({ type: "nextHand" });
  assert.equal((await u.c[0].until(lobby((m) => m.phase === "hand"))).seats[1].kind, "bot");
});

// catches: closing the app after "play again" and coming back to a home screen that has forgotten the chair still kept for you;
// or one that offers a chair a bot has taken.
test("reopening the app asks whether its seat is still held", async () => {
  const t = await finished();
  const held = async (i) => { const c = await client(t.server); c.send({ type: "peek", code: t.code, token: t.tokens[i] }); const { held } = await c.until((m) => m.type === "peek"); c.ws.close(); return held; };
  t.c[1].send({ type: "nextHand" });
  await t.c[0].until(lobby((m) => m.ready.length === 1));
  t.c[1].ws.terminate();
  await t.c[0].until(lobby((m) => !m.seats[1].connected));
  assert.deepEqual([await held(1), await held(0)], [true, false], "kept for the one who said ready, not for the one who has not");
  const c = await client(t.server);
  c.send({ type: "peek", code: t.code });
  assert.ok(!("held" in await c.until((m) => m.type === "peek")), "no token, no answer about a seat");

  const u = await finished();
  u.c[1].ws.terminate(); // gone without saying ready
  await u.c[0].until(lobby((m) => !m.seats[1].connected));
  u.c[0].send({ type: "nextHand" });
  await u.c[0].until(lobby((m) => m.phase === "hand" && m.seats[1].kind === "bot"));
  const v = await client(u.server);
  v.send({ type: "peek", code: u.code, token: u.tokens[1] });
  assert.equal((await v.until((m) => m.type === "peek")).held, false, "a bot has the chair now");
});

// catches: a crash or an unplayable match when nobody can fill the chair.
test("no bot plays this size: the table goes back to filling chairs", async () => {
  const t = await finished({ people: 3, agents: {}, rankedBots: {} });
  t.c[1].send({ type: "leave" });
  await t.c[0].until(lobby((m) => !m.seats[1].connected));
  for (const i of [0, 2]) t.c[i].send({ type: "nextHand" });
  const m = await t.c[0].until(lobby((x) => x.phase === "lobby"));
  assert.deepEqual([m.seats.map((s) => s.kind), m.scores, m.ready], [["human", "open", "human"], [0, 0, 0], []]);
  const back = await client(t.server);
  back.send({ type: "join", code: t.code, name: "New" });
  assert.equal((await back.until((x) => x.type === "joined")).seat, 1);
  t.c[0].send({ type: "start" });
  await t.c[0].until(ended);
});
