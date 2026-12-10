// Solo table (one person, every other seat a bot): when they're gone the match waits for them, frozen, for up to
// soloAbandonMs, and time away never disqualifies them. A two-person table keeps the away-loss rule.
import assert from "node:assert/strict";
import { after, test } from "node:test";
import WebSocket from "ws";

import { AGENTS } from "../engine/agents.js";
import { PASS, legalActions } from "../engine/game.js";
import { startServer } from "../server/index.js";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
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
const lowest = (m) => {
  const hands = m.cardsLeft.map(() => []); hands[m.seat] = m.hand;
  const [first] = legalActions({ hands, numDecks: m.numDecks, table: m.table, turn: m.turn, openingCard: m.openingCard });
  return first === PASS ? PASS : first.cards;
};
// Plays every turn with its lowest move and readies every next hand.
const autoplay = (c) => c.ws.on("message", (d) => {
  const m = JSON.parse(d);
  if (m.type === "state" && m.turn === m.seat && !m.sweep) c.send({ type: "move", action: lowest(m) });
  else if (m.type === "handOver" && m.matchWinner === null) c.send({ type: "nextHand" });
});
const peek = async (port, code) => {
  const c = client(port); await c.open;
  c.send({ type: "peek", code });
  const m = await c.until((x) => x.type === "peek");
  c.ws.close();
  return m.lobby;
};

// Host alone with two greedy bots (guest: a second person in seat 2 instead).
async function table({ guest = false, ...opts }) {
  const server = await startServer({ botDelayMs: 0, agents: { greedy: AGENTS.greedy }, models: [], awayLossMs: 50, abandonMs: 100, soloAbandonMs: 600, ...opts });
  servers.push(server);
  const host = client(server.port); await host.open;
  host.send({ type: "create", name: "host", numPlayers: 3, target: 2 });
  const { code, token } = await host.until((m) => m.type === "joined");
  host.send({ type: "setSeat", seat: 1, agent: "greedy" });
  let other = null;
  if (guest) {
    other = client(server.port); await other.open;
    other.send({ type: "join", code, name: "guest" });
    await other.until((m) => m.type === "joined");
  } else host.send({ type: "setSeat", seat: 2, agent: "greedy" });
  await host.until((m) => m.type === "lobby" && m.seats.every((s) => s.kind !== "open"));
  host.send({ type: "start" });
  await host.until((m) => m.type === "state");
  return { server, host, code, token, other };
}
const rejoin = async (t) => {
  const c = client(t.server.port); await c.open;
  autoplay(c);
  c.send({ type: "rejoin", code: t.code, token: t.token });
  await c.until((m) => m.type === "joined");
  return c;
};

// catches: bots playing on (or turns auto-passing) while the only person is gone, the 60 s away clock disqualifying
// them at a solo table, and the solo wait not resuming where it stopped.
test("solo table: gone past the away limit, the match freezes and they are not disqualified", async () => {
  const t = await table({});
  const watch = client(t.server.port); await watch.open;
  watch.send({ type: "spectate", code: t.code });
  await watch.until((m) => m.type === "state");
  t.host.ws.close();
  await sleep(100); // the close lands; a bot move already in flight settles
  const seen = watch.msgs.filter((m) => m.type === "state").length;
  await sleep(300); // 6× the away limit
  assert.equal(watch.msgs.filter((m) => m.type === "state").length, seen, "nothing moved while gone");
  const back = await rejoin(t);
  const over = await back.until((m) => m.type === "handOver" && m.matchWinner !== null, 60000);
  assert.equal(over.lost, undefined, "no disqualification at a solo table");
});

// catches: the solo table closing on the 2-minute abandon timer, or never closing.
test("solo table: closes after soloAbandonMs with nobody back, not after abandonMs", async () => {
  const t = await table({});
  t.host.ws.close();
  await sleep(300); // past abandonMs (100), inside soloAbandonMs (600)
  assert.ok(await peek(t.server.port, t.code), "still open inside the solo wait");
  await sleep(500);
  assert.equal(await peek(t.server.port, t.code), null, "closed after the solo wait");
});

// catches: the solo rule leaking to a table with a second person: there the away limit still disqualifies.
// The guest only starts playing once the host has been gone past the limit, so the match can't end before it.
test("two people: gone past the away limit still disqualifies", async () => {
  const t = await table({ guest: true });
  t.host.ws.close();
  await sleep(300);
  autoplay(t.other);
  const last = t.other.msgs.filter((m) => m.type === "state").at(-1);
  if (last && last.turn === last.seat && !last.sweep) t.other.send({ type: "move", action: lowest(last) });
  const back = await rejoin(t);
  const over = await back.until((m) => m.type === "handOver" && m.matchWinner !== null, 60000);
  assert.deepEqual(over.lost, [0]);
});
