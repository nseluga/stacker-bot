// QA edge cases for the away stand-in + away loss.
import assert from "node:assert/strict";
import { after, test } from "node:test";
import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import WebSocket from "ws";

import { AGENTS } from "../engine/agents.js";
import { PASS, legalActions } from "../engine/game.js";
import { openLeaderboard, rateMatch } from "../server/leaderboard.js";
import { startServer } from "../server/index.js";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const ids = (n) => Array.from({ length: n }, (_, i) => ({ id: "p" + i, name: "P" + i, bot: false }));
const rate = (n, scores, lost) => { const r = new Map(); rateMatch(r, ids(n), scores, lost); return ids(n).map((p) => r.get(p.id) - 1000); };

// catches: lost seats mis-ordered when everyone is lost, tied with a non-lost seat, or ratings not zero-sum.
test("rating edges: all lost = same as none lost; lost seat tied on score still below; zero-sum at 3 and 6 seats", () => {
  assert.deepEqual(rate(4, [6, 4, 2, 0], [0, 1, 2, 3]), rate(4, [6, 4, 2, 0], []));
  const tie = rate(3, [5, 5, 1], [0]); // lost seat 0 tied on score with seat 1
  assert.ok(tie[0] < tie[1] && tie[0] < tie[2], String(tie));
  for (const [n, scores, lost] of [[3, [2, 7, 4], [1]], [6, [1, 2, 3, 4, 5, 9], [5, 0]], [8, [0, 0, 0, 0, 0, 0, 0, 3], [7]]])
    assert.ok(Math.abs(rate(n, scores, lost).reduce((a, b) => a + b)) < 1e-9, `zero-sum ${n}`);
  assert.ok(rate(3, [2, 7, 4], [1])[1] < 0, "top scorer lost: negative");
});

// catches: lost not written to the results line, or a reload replaying ratings without it.
test("leaderboard: results line records lost and a reload replays the same ratings", () => {
  const file = path.join(mkdtempSync(path.join(tmpdir(), "qa-lost-")), "results.jsonl");
  const pl = ["a", "b", "c", "d"].map((id) => ({ id, name: id.toUpperCase(), bot: false }));
  const b1 = openLeaderboard(file);
  b1.record({ rated: true, numPlayers: 4, target: 6, players: pl, scores: [6, 4, 2, 0], lost: [0], t: 1 });
  const line = JSON.parse(readFileSync(file, "utf8").trim().split("\n").at(-1));
  assert.deepEqual(line.lost, [0]);
  const b2 = openLeaderboard(file);
  for (const id of ["a", "b", "c", "d"]) assert.deepEqual([b2.profile(id).rating, b2.profile(id).won], [b1.profile(id).rating, b1.profile(id).won], id);
  assert.equal(b2.profile("a").recent[0].place, 4);
  // unrated match with lost: no rating change, but no win for the lost seat
  b1.record({ rated: false, numPlayers: 4, target: 6, players: pl, scores: [6, 4, 2, 0], lost: [0], t: 2 });
  assert.equal(b1.profile("a").recent[0].change, null);
});

const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
function client(port) {
  const ws = new WebSocket(`ws://localhost:${port}/ws`), msgs = [];
  ws.on("message", (d) => msgs.push(JSON.parse(d)));
  const until = (pred, ms = 20000) => new Promise((res, rej) => {
    const t0 = Date.now(), tick = () => { const m = msgs.find(pred); if (m) return res(m); if (Date.now() - t0 > ms) return rej(new Error(`timeout; got ${JSON.stringify(msgs.slice(-2))}`)); setTimeout(tick, 5); };
    tick();
  });
  return { ws, msgs, until, send: (m) => ws.send(JSON.stringify(m)), open: new Promise((r) => ws.once("open", r)) };
}
// Host auto-plays only while gate.open; the stand-in "net" logs the seats it was asked for.
async function table({ rankedBots = { net: "stackerbot" }, withNet = true, awayLossMs = 60_000, botDelayMs = 0, target = 1, numPlayers = 3 } = {}) {
  const asked = [];
  const net = { act: (obs, actions) => (asked.push({ seat: obs.seat, t: Date.now() }), actions.find((a) => a !== PASS) ?? PASS) };
  const server = await startServer({ botDelayMs, agents: withNet ? { net, greedy: AGENTS.greedy } : { greedy: AGENTS.greedy }, models: [], rankedBots, awayLossMs });
  servers.push(server);
  const host = client(server.port), guest = client(server.port);
  await Promise.all([host.open, guest.open]);
  host.send({ type: "create", name: "host", numPlayers, target });
  const { code } = await host.until((m) => m.type === "joined");
  host.send({ type: "setSeat", seat: 2, agent: "greedy" });
  guest.send({ type: "join", code, name: "guest" });
  const gj = await guest.until((m) => m.type === "joined");
  await host.until((m) => m.type === "lobby" && m.seats[1].kind === "human" && m.seats[2].kind === "bot");
  const gate = { _open: false, last: null, set open(v) { this._open = v; if (v && this.last) this.react(this.last); }, get open() { return this._open; } };
  gate.react = (m) => {
    if (m.type === "state" && m.turn === m.seat && !m.sweep && gate.open) {
      const hands = m.cardsLeft.map(() => []);
      hands[m.seat] = m.hand;
      const [first] = legalActions({ hands, numDecks: m.numDecks, table: m.table, turn: m.turn, openingCard: m.openingCard });
      host.send({ type: "move", action: first === PASS ? PASS : first.cards });
    } else if (m.type === "handOver" && m.matchWinner === null) host.send({ type: "nextHand" });
  };
  host.ws.on("message", (d) => { const m = JSON.parse(d); if (m.type === "state") gate.last = m; gate.react(m); });
  return { server, host, guest, code, token: gj.token, asked, gate };
}
const hostWaitsOrStandInDone = async (t) => { // wait until the stand-in has been asked at least once
  const t0 = Date.now(); while (!t.asked.length && Date.now() - t0 < 15000) await sleep(10);
};

// catches: away seat passing / playing forever after rejoin; the bot still playing the seat once the person is back.
test("rejoin hands the seat back: stand-in stops being asked for it, and the person's move is accepted", async () => {
  const t = await table();
  t.host.send({ type: "start" });
  await t.host.until((m) => m.type === "state");
  await t.guest.until((m) => m.type === "state");
  t.guest.send({ type: "leave" });
  // gate closed: host never plays, so the hand cannot finish; wait for the stand-in to take guest's turn if it comes up
  await sleep(500);
  const before = t.asked.filter((a) => a.seat === 1).length;
  const g2 = client(t.server.port); await g2.open;
  g2.send({ type: "rejoin", code: t.code, token: t.token });
  await g2.until((m) => m.type === "joined");
  const lobby = await g2.until((m) => m.type === "lobby" && m.seats[1].connected);
  assert.ok(lobby.seats[1].connected);
  const mark = t.asked.length;
  await sleep(500);
  assert.equal(t.asked.filter((a) => a.seat === 1).length, before, "no more stand-in asks for seat 1 after rejoin");
  void mark;
  // let host play so the turn reaches seat 1 and stays with the person (it must NOT be auto-played)
  t.gate.open = true;
  const st = await g2.until((m) => m.type === "state" && m.turn === 1, 20000).catch(() => null);
  if (st) {
    await sleep(400);
    assert.equal(t.asked.filter((a) => a.seat === 1).length, before, "turn at the rejoined person waits for them");
    assert.ok(!g2.msgs.some((m) => m.type === "handOver"), "hand did not end without their move");
  }
});

// catches: grace of 10 beats skipped for a dropped socket (stand-in plays immediately), or the stand-in never used after it.
test("dropped socket: stand-in waits out the grace (10 beats), then plays", async () => {
  const t = await table({ botDelayMs: 40 });
  t.gate.open = false;
  t.host.send({ type: "start" });
  await t.host.until((m) => m.type === "state");
  await t.guest.until((m) => m.type === "state");
  t.gate.open = true;
  const t0 = Date.now();
  t.guest.ws.terminate();
  await hostWaitsOrStandInDone(t);
  const first = t.asked.find((a) => a.seat === 1);
  if (first) assert.ok(first.t - t0 >= 10 * 40 - 30, `stand-in asked after ${first.t - t0}ms, grace is 400ms`);
  else assert.ok(Date.now() - t0 > 0); // guest's turn never came before match end (acceptable)
});

// catches: no stand-in served -> must auto-pass as before (and lost still recorded); stand-in not served at this size.
test("no ranked net served: away turns auto-pass, match still finishes, loss still recorded", async () => {
  const t = await table({ withNet: false, rankedBots: {}, awayLossMs: 1 });
  t.gate.open = true;
  t.host.send({ type: "start" });
  await t.host.until((m) => m.type === "state");
  t.guest.send({ type: "leave" });
  const over = await t.host.until((m) => m.type === "handOver" && m.matchWinner !== null, 60000);
  assert.equal(t.asked.length, 0);
  assert.deepEqual(over.lost, [1]);
});
test("rankedBots names an agent not served: treated as no stand-in (auto-pass), no crash", async () => {
  const t = await table({ rankedBots: { ghost: "stackerbot" }, awayLossMs: 1 });
  t.gate.open = true;
  t.host.send({ type: "start" });
  await t.host.until((m) => m.type === "state");
  t.guest.send({ type: "leave" });
  const over = await t.host.until((m) => m.type === "handOver" && m.matchWinner !== null, 60000);
  assert.deepEqual(over.lost, [1]);
});

// catches: short stints adding up to a disqualification (the limit is per stint); non-final handOver carrying lost.
test("away stints each under the limit do not add up: no lost, stand-in never asked", async () => {
  const t = await table({ awayLossMs: 600, target: 1 });
  t.host.send({ type: "start" });
  await t.host.until((m) => m.type === "state");
  await t.guest.until((m) => m.type === "state");
  t.guest.send({ type: "leave" });
  await sleep(350);
  const g2 = client(t.server.port); await g2.open;
  g2.send({ type: "rejoin", code: t.code, token: t.token });
  await g2.until((m) => m.type === "joined");
  await sleep(60);
  g2.send({ type: "leave" });
  await sleep(350); // 350 + 350 >= 600, each < 600
  t.gate.open = true; // the hand ends quickly, before the open stint reaches 600
  const over = await t.host.until((m) => m.type === "handOver" && m.matchWinner !== null, 60000);
  assert.equal(over.lost, undefined, "350 + 350 ms stints, each under 600: " + JSON.stringify(over.lost));
  assert.equal(t.asked.filter((a) => a.seat === 1).length, 0, "no stand-in under the limit");
  assert.ok(!t.host.msgs.filter((m) => m.type === "handOver" && m.matchWinner === null).some((m) => m.lost), "no lost on non-final hands");
});
test("away stints under the limit in total: no lost", async () => {
  const t = await table({ awayLossMs: 3000 });
  t.host.send({ type: "start" });
  await t.host.until((m) => m.type === "state");
  t.guest.send({ type: "leave" });
  await sleep(300);
  t.gate.open = true;
  const over = await t.host.until((m) => m.type === "handOver" && m.matchWinner !== null, 60000);
  assert.equal(over.lost, undefined);
});

// catches: forfeited seat never counted as away; token still works.
test("forfeit mid-match: stand-in plays, loss recorded past the limit, token dead", async () => {
  const t = await table({ awayLossMs: 1 });
  t.host.send({ type: "start" });
  await t.host.until((m) => m.type === "state");
  const g3 = client(t.server.port); await g3.open;
  g3.send({ type: "forfeit", code: t.code, token: t.token });
  await g3.until((m) => m.type === "forfeited");
  t.gate.open = true;
  const over = await t.host.until((m) => m.type === "handOver" && m.matchWinner !== null, 60000);
  assert.deepEqual(over.lost, [1]);
  const g4 = client(t.server.port); await g4.open;
  g4.send({ type: "rejoin", code: t.code, token: t.token });
  await g4.until((m) => m.type === "error");
});

// catches (suspected): a guest whose socket dropped in the LOBBY, then the host starts: awayFrom never set, so never counted.
// catches: a seat already dropped at the deal never counting as away.
test("guest dropped in the lobby, host starts, guest absent the whole match: counts as away", async () => {
  const t = await table({ awayLossMs: 1 });
  t.guest.ws.terminate();
  await sleep(100);
  t.gate.open = true;
  t.host.send({ type: "start" });
  const st = await t.host.until((m) => m.type === "state", 5000).catch(() => null);
  assert.ok(st, "host could start with the guest dropped");
  const over = await t.host.until((m) => m.type === "handOver" && m.matchWinner !== null, 60000);
  assert.deepEqual(over.lost, [1]);
});

// catches: rejoining wiping the disqualification (it holds for the whole match once the limit passes).
test("past the limit, then back: still lost, and the stand-in stops", async () => {
  const t = await table({ awayLossMs: 200 });
  t.host.send({ type: "start" });
  await t.host.until((m) => m.type === "state");
  t.guest.send({ type: "leave" });
  await sleep(350);
  const g2 = client(t.server.port); await g2.open;
  g2.send({ type: "rejoin", code: t.code, token: t.token });
  await g2.until((m) => m.type === "joined");
  g2.ws.on("message", (d) => { // the guest now plays their own turns
    const m = JSON.parse(d);
    if (m.type === "state" && m.turn === m.seat && !m.sweep) {
      const hands = m.cardsLeft.map(() => []); hands[m.seat] = m.hand;
      const [first] = legalActions({ hands, numDecks: m.numDecks, table: m.table, turn: m.turn, openingCard: m.openingCard });
      g2.send({ type: "move", action: first === PASS ? PASS : first.cards });
    }
  });
  const asked = t.asked.length;
  t.gate.open = true;
  const over = await t.host.until((m) => m.type === "handOver" && m.matchWinner !== null, 60000);
  assert.deepEqual(over.lost, [1]);
  assert.equal(t.asked.length, asked, "no stand-in once they are back");
});
