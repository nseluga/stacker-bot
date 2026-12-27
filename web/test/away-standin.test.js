// Away players: stackerbot plays their seat, and 1+ minute away in a match records it as a loss for them.
import assert from "node:assert/strict";
import { after, test } from "node:test";
import WebSocket from "ws";

import { AGENTS } from "../engine/agents.js";
import { PASS, legalActions } from "../engine/game.js";
import { openLeaderboard, rateMatch } from "../server/leaderboard.js";
import { startServer } from "../server/index.js";

const players = ["a", "b", "c", "d"].map((id) => ({ id, name: id.toUpperCase(), bot: false }));

// catches: a lost seat still ranked by score, a win/place given to it, or no-lost results changed.
test("rating: a lost seat ranks last whatever it scored; no lost seats rates as before", () => {
  const rate = (scores, lost) => { const r = new Map(); rateMatch(r, players, scores, lost); return players.map((p) => r.get(p.id) - 1000); };
  assert.deepEqual(rate([6, 4, 2, 0], []), rate([6, 4, 2, 0]));
  const away = rate([6, 4, 2, 0], [0]); // the top scorer was away: last place, beaten by everyone
  assert.ok(away[0] < 0 && away[0] < Math.min(...away.slice(1)), String(away));
  assert.ok(away[1] > away[2] && away[2] > away[3], "the rest keep their score order");
  assert.ok(Math.abs(away.reduce((a, b) => a + b)) < 1e-9, "zero-sum");
  const both = rate([6, 4, 2, 0], [0, 1]); // two away: below the others, ordered by score among themselves
  assert.ok(both[2] > both[3] && both[3] > both[0] && both[0] > both[1], String(both));

  const board = openLeaderboard(null);
  board.record({ rated: true, numPlayers: 4, target: 6, players, scores: [6, 4, 2, 0], lost: [0] });
  assert.deepEqual([board.profile("a").won, board.profile("a").recent[0].place], [0, 4]);
  assert.deepEqual([board.profile("b").won, board.profile("b").recent[0].place], [1, 1]);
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

// catches: an away seat still passing past the limit when a ranked net is served, the stand-in asked under it,
// the loss not recorded once past the limit, or recorded under it.
test("away: under the limit the seat auto-passes; past it stackerbot plays and the match is a loss for them", async () => {
  const run = async (awayLossMs) => {
    let calls = 0;
    const net = { act: (obs, actions) => (calls++, actions.find((a) => a !== PASS) ?? PASS) };
    const server = await startServer({ botDelayMs: 0, agents: { net, greedy: AGENTS.greedy }, models: [], rankedBots: { net: "stackerbot" }, awayLossMs });
    servers.push(server);
    const host = client(server.port), guest = client(server.port);
    await Promise.all([host.open, guest.open]);
    host.send({ type: "create", name: "host", numPlayers: 3, target: 1 });
    const { code } = await host.until((m) => m.type === "joined");
    host.send({ type: "setSeat", seat: 2, agent: "greedy" });
    guest.send({ type: "join", code, name: "guest" });
    await guest.until((m) => m.type === "joined");
    await host.until((m) => m.type === "lobby" && m.seats[1].kind === "human" && m.seats[2].kind === "bot");
    host.ws.on("message", (d) => { // host: plays its first legal play (else passes), and readies every next hand
      const m = JSON.parse(d);
      if (m.type === "state" && m.turn === m.seat && !m.sweep) {
        const hands = m.cardsLeft.map(() => []);
        hands[m.seat] = m.hand;
        const [first] = legalActions({ hands, numDecks: m.numDecks, table: m.table, turn: m.turn, openingCard: m.openingCard });
        host.send({ type: "move", action: first === PASS ? PASS : first.cards });
      } else if (m.type === "handOver" && m.matchWinner === null) host.send({ type: "nextHand" });
    });
    host.send({ type: "start" });
    await host.until((m) => m.type === "state");
    guest.send({ type: "leave" });
    return { over: await host.until((m) => m.type === "handOver" && m.matchWinner !== null, 60000).catch(() => null), host, getCalls: () => calls };
  };
  const r = await run(1);
  assert.ok(r.getCalls() > 0, "the stand-in was asked");
  assert.ok(r.over, "match finished");
  assert.deepEqual(r.over.lost, [1]);
  const k = await run(60_000);
  assert.ok(k.over);
  assert.equal(k.getCalls(), 0, "under a minute away: auto-pass, no stand-in");
  assert.equal(k.over.lost, undefined, "under a minute away: no loss");
});

// catches: the stand-in thinking for the table's bot setting, or the auto-pass beat added on top of its second.
test("away: the stand-in takes 1 beat a move at a slow-bot table; real bots keep the table's setting", async () => {
  const BEAT = 100;
  const net = { act: (obs, actions) => actions.find((a) => a !== PASS) ?? PASS };
  const server = await startServer({ botDelayMs: BEAT, agents: { net, greedy: AGENTS.greedy }, models: [], rankedBots: { net: "stackerbot" }, awayLossMs: 1 });
  servers.push(server);
  const host = client(server.port), guest = client(server.port);
  await Promise.all([host.open, guest.open]);
  const thinks = []; // [seat, planned wait, time since the turn reached the seat]
  let turn = null, since = 0;
  host.ws.on("message", (d) => {
    const m = JSON.parse(d);
    if (m.type !== "state" || m.sweep) return;
    const key = `${m.turn}/${m.history.length}`;
    if (key !== turn) (turn = key), (since = Date.now());
    if (m.thinking !== null && m.thinkMs) thinks.push([m.thinking, m.thinkMs[1], Date.now() - since, m.history.length]);
    if (m.turn === m.seat) {
      const hands = m.cardsLeft.map(() => []);
      hands[m.seat] = m.hand;
      const [first] = legalActions({ hands, numDecks: m.numDecks, table: m.table, turn: m.turn, openingCard: m.openingCard });
      host.send({ type: "move", action: first === PASS ? PASS : first.cards });
    }
  });
  host.send({ type: "create", name: "host", numPlayers: 3, target: 1, botWait: "6-8" });
  const { code } = await host.until((m) => m.type === "joined");
  host.send({ type: "setSeat", seat: 2, agent: "greedy" });
  guest.send({ type: "join", code, name: "guest" });
  await host.until((m) => m.type === "lobby" && m.seats[1].kind === "human" && m.seats[2].kind === "bot");
  host.send({ type: "start" });
  await host.until((m) => m.type === "state");
  guest.send({ type: "leave" });
  await host.until((m) => m.type === "handOver", 60000);
  const away = thinks.filter(([s]) => s === 1), bots = thinks.filter(([s]) => s === 2);
  assert.ok(away.length && bots.length, "both seats thought");
  for (const [, ms] of away) assert.equal(ms, BEAT);
  for (const [, ms] of bots) assert.ok(ms >= 6 * BEAT && ms <= 8 * BEAT, String(ms));
  // Past the opening (the deal has its own pause), thinking starts as the turn arrives.
  const late = away.filter(([, , , n]) => n > 1);
  assert.ok(late.length && late.every(([, , wait]) => wait < BEAT * 0.8), JSON.stringify(late));
});
