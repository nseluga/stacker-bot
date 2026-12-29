// Edge cases for Play again (`nextHand` at matchOver): the ready-then-dropped seat, who must press, what a person who
// left can still do, one-match-one-record, and the unchanged 3/4 rule between hands.
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { PASS, legalActions } from "../engine/game.js";
import { SCRIPTS } from "../client/tutorial.js";
import { startServer } from "../server/index.js";

const servers = [], sockets = [];
after(() => (sockets.forEach((w) => w.terminate()), Promise.all(servers.map((s) => s.close()))));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function client(server) {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`), msgs = [], all = [];
  sockets.push(ws);
  const c = { ws, msgs, all, auto: true, tutorial: false, send: (m) => ws.send(JSON.stringify(m)) };
  ws.on("message", (d) => {
    const m = JSON.parse(d);
    msgs.push(m);
    all.push(m);
    if (m.type === "state" && m.turn === m.seat && !m.sweep) {
      const step = c.tutorial ? SCRIPTS[c.hand ?? 0]?.[m.history.length] : null;
      if (step) return c.send({ type: "move", action: step.action });
      const hands = m.cardsLeft.map(() => []);
      hands[m.seat] = m.hand;
      const [first] = legalActions({ hands, numDecks: m.numDecks, table: m.table, turn: m.turn, openingCard: m.openingCard });
      c.send({ type: "move", action: first === PASS ? PASS : first.cards });
    } else if (m.type === "handOver" && m.matchWinner === null && c.auto) {
      c.hand = (c.hand ?? 0) + 1;
      c.send({ type: "nextHand" });
    }
  });
  await new Promise((r) => ws.once("open", r));
  c.until = async (pred, ms = 15000) => {
    for (const t0 = Date.now(); Date.now() - t0 < ms; await sleep(5)) {
      const m = msgs.find(pred);
      if (m) return m;
    }
    throw new Error("timeout " + JSON.stringify(msgs.slice(-2)).slice(0, 600));
  };
  c.fresh = () => (msgs.length = 0);
  return c;
}
const ended = (m) => m.type === "handOver" && m.matchWinner !== null;
const lobby = (f) => (m) => m.type === "lobby" && f(m);
const error = (m) => m.type === "error";
const pid = (i) => `qaedge-pid-000${i}`;

async function boot(opts = {}) {
  const dir = mkdtempSync(path.join(tmpdir(), "qa-again-")), gamesFile = path.join(dir, "g.jsonl");
  const server = await startServer({ botDelayMs: 0, models: [], gamesFile, resultsFile: path.join(dir, "r.jsonl"), rankedBots: { greedy: "stackerbot" }, ...opts });
  servers.push(server);
  return { server, gamesFile, resultsFile: path.join(dir, "r.jsonl") };
}

async function table({ people = 2, numPlayers = 3, target = 1, auto = true, ...opts } = {}) {
  const { server, resultsFile } = await boot(opts);
  const c = [], tokens = [];
  for (let i = 0; i < people; i++) {
    c.push(await client(server));
    c[i].auto = auto;
    c[i].send({ type: "rename", pid: pid(i), name: "Q" + i });
    await c[i].until((m) => m.type === "profile");
  }
  c[0].send({ type: "create", name: "Q0", pid: pid(0), numPlayers, target, moveSecs: 30 });
  const { code, token } = await c[0].until((m) => m.type === "joined");
  tokens.push(token);
  for (let s = people; s < numPlayers; s++) c[0].send({ type: "setSeat", seat: s, agent: "greedy" });
  for (let i = 1; i < people; i++) {
    c[i].send({ type: "join", code, name: "Q" + i, pid: pid(i) });
    tokens.push((await c[i].until((m) => m.type === "joined")).token);
  }
  await c[0].until(lobby((m) => m.seats.every((s) => s.kind !== "open")));
  c[0].send({ type: "start" });
  return { server, c, code, tokens, matches: () => readFileSync(resultsFile, "utf8").trim().split("\n").map((l) => JSON.parse(l)).filter((l) => l.type === "match") };
}

async function finished(opts) {
  const t = await table(opts);
  t.over = await t.c[0].until(ended);
  await Promise.all(t.c.map((x) => x.until(lobby((m) => m.phase === "matchOver"))));
  t.c.forEach((x) => x.fresh());
  return t;
}

// catches: the away-loss clock taking the chair of someone who pressed Play again and then lost the connection,
// when the others take longer than awayLossMs (60 s live) to press.
test("ready, then dropped, and the others are slow: the seat is still kept", async () => {
  const t = await finished({ awayLossMs: 150 });
  t.c[1].send({ type: "nextHand" });
  await t.c[0].until(lobby((m) => m.ready.length === 1));
  t.c[1].ws.terminate();
  await t.c[0].until(lobby((m) => !m.seats[1].connected));
  await sleep(400);
  t.c[0].send({ type: "nextHand" });
  const on = await t.c[0].until(lobby((m) => m.phase === "hand"));
  assert.deepEqual([on.seats[1].kind, on.seats[1].name], ["human", "Q1"]);
});

// catches: a match against a bot dealt on return, when the other person's leaving cancelled it; a table stuck after that.
test("ready, dropped, the other leaves, then back: cancelled, and pressing again starts", async () => {
  const t = await finished();
  t.c[1].send({ type: "nextHand" });
  await t.c[0].until(lobby((m) => m.ready.length === 1));
  t.c[1].ws.terminate();
  await t.c[0].until(lobby((m) => !m.seats[1].connected));
  t.c[0].send({ type: "leave" });
  await sleep(100);
  const back = await client(t.server);
  back.send({ type: "rejoin", code: t.code, token: t.tokens[1] });
  await back.until((m) => m.type === "joined");
  const off = await back.until(lobby(() => true));
  assert.deepEqual([off.phase, off.ready], ["matchOver", []]);
  back.send({ type: "nextHand" });
  const on = await back.until(lobby((m) => m.phase === "hand"));
  assert.deepEqual([on.phase, on.scores, on.handNumber, on.seats[0].kind, on.seats[1].kind, on.host], ["hand", [0, 0, 0], 1, "bot", "human", 1]);
  await back.until((m) => m.type === "state");
});

// catches: a double tap counting as two people; a late tap after the deal breaking the table.
test("pressing twice counts once; pressing after the deal is refused and changes nothing", async () => {
  const t = await finished();
  t.c[0].send({ type: "nextHand" });
  t.c[0].send({ type: "nextHand" });
  await sleep(150);
  const m = t.c[0].msgs.filter((x) => x.type === "lobby").at(-1);
  assert.deepEqual([m.phase, m.ready, m.readyNeeded], ["matchOver", [0], 2]);
  t.c[1].auto = t.c[0].auto = false;
  t.c[1].send({ type: "nextHand" });
  await t.c[1].until(lobby((x) => x.phase === "hand"));
  t.c[1].send({ type: "nextHand" });
  assert.equal((await t.c[1].until(error)).message, "no next hand to start");
});

// catches: a watcher counting towards Play again, or taking a chair; seats being changed at the results.
test("a watcher cannot press Play again; seats cannot change at the results", async () => {
  const t = await finished();
  const w = await client(t.server);
  w.send({ type: "spectate", code: t.code });
  await w.until((m) => m.type === "watching");
  w.send({ type: "nextHand" });
  assert.match((await w.until(error)).message, /not in a lobby/);
  t.c[0].send({ type: "setSeat", seat: 2, agent: null });
  assert.equal((await t.c[0].until(error)).message, "seats can only change in the lobby");
  assert.equal(w.msgs.filter((m) => m.type === "lobby").at(-1).phase, "matchOver");
});

// catches: the old socket of someone who went home still acting at the new match.
test("after leaving, the old socket and token can do nothing at the new match", async () => {
  const t = await finished();
  t.c[1].send({ type: "leave" });
  await t.c[0].until(lobby((m) => !m.seats[1].connected));
  t.c[0].send({ type: "nextHand" });
  await t.c[0].until(lobby((m) => m.phase === "hand"));
  t.c[1].fresh();
  for (const m of [{ type: "nextHand" }, { type: "move", action: PASS }, { type: "leave" }]) {
    t.c[1].send(m);
    assert.match((await t.c[1].until(error)).message, /not in a lobby/);
    t.c[1].fresh();
  }
  t.c[1].send({ type: "rejoin", code: t.code, token: t.tokens[1] });
  assert.equal((await t.c[1].until(error)).message, "unknown lobby or token");
});

// catches: a forfeit at the results leaving the forfeiter's seat in the next match, or blocking the others.
test("forfeit at the results: play again is cancelled; asking again goes on, a bot takes the chair", async () => {
  const t = await finished();
  t.c[0].send({ type: "nextHand" });
  await t.c[0].until(lobby((m) => m.ready.length === 1));
  const other = await client(t.server);
  other.send({ type: "forfeit", code: t.code, token: t.tokens[1] });
  await other.until((m) => m.type === "forfeited");
  const off = await t.c[0].until(lobby((m) => !m.seats[1].connected));
  assert.deepEqual([off.phase, off.ready], ["matchOver", []]);
  t.c[0].send({ type: "nextHand" });
  const on = await t.c[0].until(lobby((m) => m.phase === "hand"));
  assert.equal(on.seats[1].kind, "bot");
});

// catches: a return from a drop (before pressing) being counted as a yes.
test("dropped before pressing and back in time: their own press is still needed", async () => {
  const t = await finished({ people: 3, numPlayers: 3 });
  t.c[2].ws.terminate();
  await t.c[0].until(lobby((m) => !m.seats[2].connected));
  t.c[0].send({ type: "nextHand" });
  await t.c[0].until(lobby((m) => m.ready.length === 1));
  const back = await client(t.server);
  back.send({ type: "rejoin", code: t.code, token: t.tokens[2] });
  await back.until((m) => m.type === "joined");
  t.c[1].send({ type: "nextHand" });
  const m = await t.c[0].until(lobby((x) => x.ready.length === 2));
  assert.deepEqual([m.phase, m.readyNeeded], ["matchOver", 3]);
  back.send({ type: "nextHand" });
  await t.c[0].until(lobby((x) => x.phase === "hand"));
});

// catches: the tutorial table being restarted through nextHand.
test("tutorial table: nextHand at the end of the match is refused", async () => {
  const { server } = await boot({ agents: {}, rankedBots: {} });
  const me = await client(server);
  me.tutorial = true;
  me.send({ type: "create", name: "newq", tutorial: true });
  await me.until(ended, 30000);
  await me.until(lobby((m) => m.phase === "matchOver"));
  me.fresh();
  me.send({ type: "nextHand" });
  assert.equal((await me.until(error)).message, "no next hand to start");
});

// catches: a match recorded twice (rejoin at the results, a second press) or the second match not recorded; XP
// drifting from what the table was told; stale ready marks dealing the new match's next hand on their own.
test("two rated matches at one table: one record each, XP adds up, each match's XP counted apart", async () => {
  const t = await finished({ people: 2, numPlayers: 4, target: 6 });
  assert.ok(t.over.ratings, "first match is rated");
  const back = await client(t.server); // a reload at the results re-reads them; it must not record them again
  back.send({ type: "rejoin", code: t.code, token: t.tokens[1] });
  await back.until(ended);
  back.send({ type: "nextHand" });
  t.c[0].send({ type: "nextHand" });
  const over2 = await t.c[0].until(ended, 30000);
  assert.ok(over2.ratings, "second match is rated");
  assert.equal(t.matches().length, 2);

  t.c[0].send({ type: "profile", pid: pid(0) });
  const p = await t.c[0].until((m) => m.type === "profile");
  assert.deepEqual([p.played, p.rated.matches], [2, 2]);

  const mine = (msgs, seat) => msgs.filter((m) => m.type === "handOver").flatMap((m) => m.xp.filter((x) => x.seat === seat));
  // c[0].all holds both matches; split at the first match end.
  const hands = t.c[0].all.filter((m) => m.type === "handOver");
  const cut = hands.findIndex((m) => m.matchWinner !== null) + 1;
  const sum = (list) => mine(list, 0).reduce((n, x) => n + x.xp, 0);
  assert.equal(mine(hands.slice(0, cut), 0).at(-1).matchXp, sum(hands.slice(0, cut)), "match 1 XP");
  assert.equal(mine(hands.slice(cut), 0).at(-1).matchXp, sum(hands.slice(cut)), "match 2 XP counted apart");
  t.c[0].fresh();
  t.c[0].send({ type: "locker", pid: pid(0) });
  assert.equal((await t.c[0].until((m) => m.type === "locker")).pass.xp, sum(hands), "pass XP is the two matches, once each");
});

// catches: the 3/4 rule between hands changing along with the match-end rule.
test("between hands, three of four ready still deals", async () => {
  const t = await table({ people: 4, numPlayers: 4, target: 50, auto: false });
  const first = await t.c[0].until((m) => m.type === "handOver", 30000);
  assert.equal(first.matchWinner, null);
  await t.c[0].until(lobby((m) => m.phase === "handOver"));
  t.c[0].fresh();
  for (const i of [0, 1]) t.c[i].send({ type: "nextHand" });
  const m = await t.c[0].until(lobby((x) => x.ready.length === 2));
  assert.deepEqual([m.phase, m.readyNeeded], ["handOver", 3]);
  t.c[2].send({ type: "nextHand" });
  await t.c[0].until(lobby((x) => x.phase === "hand" && x.handNumber === 2));
});
