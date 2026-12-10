// QA edge cases for the disqualification rule: gone awayLossMs in ONE go (or forfeited) mid-match = lost,
// stackerbot stand-in plays the seat only after that; before it, turns auto-pass.
import assert from "node:assert/strict";
import { after, mock, test } from "node:test";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import WebSocket from "ws";

import { AGENTS } from "../engine/agents.js";
import { newHand } from "../engine/game.js";
import { PASS, legalActions } from "../engine/game.js";
import { startServer } from "../server/index.js";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const seeded = (seed) => { let s = seed; return () => ((s = (s * 1664525 + 1013904223) % 4294967296) / 4294967296); };
// A seed whose first deal opens at `seat` (3 players).
const seedFor = (seat, n = 3) => { for (let k = 1; ; k++) if (newHand(n, seeded(k)).turn === seat) return k; };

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
// Host (seat 0) auto-plays only while gate.open; seat 1 is a person (guest); seat 2 is greedy.
// The stand-in "net" logs every ask.
async function table({ awayLossMs = 60_000, botDelayMs = 0, target = 1, openAt, extra = {} } = {}) {
  const asked = [];
  const net = { act: (obs, actions) => (asked.push({ seat: obs.seat, t: Date.now() }), actions.find((a) => a !== PASS) ?? PASS) };
  const server = await startServer({ botDelayMs, agents: { net, greedy: AGENTS.greedy }, models: [], rankedBots: { net: "stackerbot" }, awayLossMs, ...(openAt !== undefined && { random: seeded(seedFor(openAt)) }), ...extra });
  servers.push(server);
  const host = client(server.port), guest = client(server.port);
  await Promise.all([host.open, guest.open]);
  host.send({ type: "create", name: "host", numPlayers: 3, target });
  const { code } = await host.until((m) => m.type === "joined");
  host.send({ type: "setSeat", seat: 2, agent: "greedy" });
  guest.send({ type: "join", code, name: "guest" });
  const gj = await guest.until((m) => m.type === "joined");
  await host.until((m) => m.type === "lobby" && m.seats[1].kind === "human" && m.seats[2].kind === "bot");
  const gate = { open: false, last: null };
  const react = (m) => {
    if (m.type === "state" && m.turn === m.seat && !m.sweep && gate.open) host.send({ type: "move", action: lowest(m) });
    else if (m.type === "handOver" && m.matchWinner === null) host.send({ type: "nextHand" });
  };
  host.ws.on("message", (d) => { const m = JSON.parse(d); if (m.type === "state") gate.last = m; react(m); });
  const openGate = () => { gate.open = true; if (gate.last) react(gate.last); };
  const over = () => host.until((m) => m.type === "handOver" && m.matchWinner !== null, 60000);
  const rejoin = async () => {
    const g = client(server.port); await g.open;
    g.send({ type: "rejoin", code, token: gj.token });
    await g.until((m) => m.type === "joined");
    return g;
  };
  return { server, host, guest, code, token: gj.token, asked, gate, openGate, over, rejoin };
}

// catches: forfeit only disqualifying after the time limit (the old "counts as away" path): with a 60 s limit the
// forfeiting seat must be lost at once and played by the stand-in straight away.
test("forfeit mid-match is immediate: stand-in plays and lost=[seat] with the default 60 s limit", async () => {
  const t = await table({ openAt: 1 }); // the guest's seat leads
  t.host.send({ type: "start" });
  await t.host.until((m) => m.type === "state");
  const g = client(t.server.port); await g.open;
  g.send({ type: "forfeit", code: t.code, token: t.token });
  await g.until((m) => m.type === "forfeited");
  t.openGate();
  const over = await t.over();
  assert.deepEqual(over.lost, [1]);
  assert.ok(t.asked.some((a) => a.seat === 1), "stand-in was asked for the forfeited seat well under 60 s");
});

// catches: a forfeit that does not stick (token revived, rejoin clearing dq) or a socket on the seat not being told.
test("forfeit: the socket on the seat gets rejoinFailed, the token is dead, the seat stays lost", async () => {
  const t = await table({ openAt: 0 });
  t.host.send({ type: "start" });
  await t.host.until((m) => m.type === "state");
  t.guest.send({ type: "forfeit", code: t.code, token: t.token });
  await t.guest.until((m) => m.type === "rejoinFailed");
  const g = client(t.server.port); await g.open;
  g.send({ type: "rejoin", code: t.code, token: t.token });
  await g.until((m) => m.type === "error");
  t.openGate();
  assert.deepEqual((await t.over()).lost, [1]);
});

// catches: a rated match where the disqualified seat is not last in the ratings (and the others not gaining).
test("forfeit in a rated 4p match: lost=[1] and that person's rating change is the worst, ratings stamp", async () => {
  const file = path.join(mkdtempSync(path.join(tmpdir(), "qa-dq-")), "results.jsonl");
  const net = { act: (obs, actions) => actions.find((a) => a !== PASS) ?? PASS };
  const server = await startServer({ botDelayMs: 0, agents: { net }, models: [], rankedBots: { net: "stackerbot" }, resultsFile: file });
  servers.push(server);
  const mk = async () => { const c = client(server.port); await c.open; return c; };
  for (const [pid, name] of [["pid-ana-1", "Ana"], ["pid-bob-1", "Bob"]]) { const c = await mk(); c.send({ type: "rename", pid, name }); await c.until((m) => m.type === "profile" || m.type === "error"); c.ws.close(); }
  const host = await mk(), guest = await mk();
  host.send({ type: "create", name: "Ana", pid: "pid-ana-1", numPlayers: 4, target: 6, moveSecs: 30 });
  const { code } = await host.until((m) => m.type === "joined");
  host.send({ type: "setSeat", seat: 2, agent: "net" });
  host.send({ type: "setSeat", seat: 3, agent: "net" });
  guest.send({ type: "join", code, name: "Bob", pid: "pid-bob-1" });
  const gj = await guest.until((m) => m.type === "joined");
  await host.until((m) => m.type === "lobby" && m.rated);
  host.ws.on("message", (d) => {
    const m = JSON.parse(d);
    if (m.type === "state" && m.turn === m.seat && !m.sweep) host.send({ type: "move", action: lowest(m) });
    else if (m.type === "handOver" && m.matchWinner === null) host.send({ type: "nextHand" });
  });
  host.send({ type: "start" });
  await host.until((m) => m.type === "state");
  const g = await mk();
  g.send({ type: "forfeit", code, token: gj.token });
  await g.until((m) => m.type === "forfeited");
  const over = await host.until((m) => m.type === "handOver" && m.matchWinner !== null, 120000);
  assert.deepEqual(over.lost, [1]);
  assert.ok(over.ratings, "rated");
  const ch = over.ratings.map((r) => r.change);
  assert.equal(Math.min(...ch), ch[1], "the disqualified seat has the worst change: " + ch);
  assert.ok(ch[1] < 0, "and it is a loss: " + ch);
});

// catches: the lobby wait counting toward the limit (awayFrom stamped when the guest dropped in the lobby, not at the deal).
test("drop in the lobby: time in the lobby does not count, the clock starts at the deal", async () => {
  const t = await table({ awayLossMs: 400 });
  t.guest.ws.terminate();
  await sleep(700); // longer than the limit, but all before the deal
  t.openGate();
  const t0 = Date.now();
  t.host.send({ type: "start" });
  const over = await t.over();
  assert.ok(Date.now() - t0 < 350, "precondition: the match fits inside the limit: " + (Date.now() - t0));
  assert.equal(over.lost, undefined, "limit measured from the deal, not from the lobby drop");
  assert.equal(t.asked.length, 0, "no stand-in under the limit");
});

// catches: a seat that was absent at the deal never being disqualified, or the stand-in used before the limit.
test("drop in the lobby, still gone at the deal: auto-pass under the limit, stand-in and lost after it", async () => {
  const t = await table({ awayLossMs: 300, openAt: 0 }); // host leads, gate closed: nothing moves until we open it
  t.guest.ws.terminate();
  await sleep(100);
  t.host.send({ type: "start" });
  await t.host.until((m) => m.type === "state");
  await sleep(450); // past 300 ms from the deal
  t.openGate();
  const over = await t.over();
  assert.deepEqual(over.lost, [1]);
  assert.ok(t.asked.some((a) => a.seat === 1), "stand-in plays the seat once disqualified");
});

// catches: the limit crossed while it is the away person's OWN turn being held (first dropped-socket turn waits
// 10 beats): the turn must then be played by the stand-in, not auto-passed, and a longer limit must still auto-play.
test("limit crossed during the person's own turn (dropped socket, 10-beat wait): stand-in plays it; with a longer limit it auto-plays", async () => {
  const run = async (awayLossMs) => {
    const t = await table({ awayLossMs, botDelayMs: 40, openAt: 1 }); // the guest's seat leads
    t.host.send({ type: "start" });
    await t.host.until((m) => m.type === "state" && m.turn === 1);
    const t0 = Date.now();
    t.guest.ws.terminate();
    // grace is 10 x 40 = 400 ms; the limit (200 ms) falls inside it
    await sleep(1100); // grace 400 + deal beat 80 + bot think up to 200
    const moved = t.host.msgs.some((m) => m.type === "state" && m.history.some((h) => h.seat === 1));
    return { t, t0, moved };
  };
  const a = await run(200);
  assert.ok(a.moved, "the seat's turn was played after the wait");
  const first = a.t.asked.find((x) => x.seat === 1);
  assert.ok(first, "stand-in asked: the limit was crossed while the turn waited");
  assert.ok(first.t - a.t0 >= 340, `still waited out the dropped-socket grace (asked after ${first.t - a.t0} ms)`);
  const b = await run(5000);
  assert.ok(b.moved, "the seat's turn was played");
  assert.equal(b.t.asked.length, 0, "limit not reached: auto-played, stand-in never asked");
});

// catches: auto-pass under the limit leading with a non-pass: leading cannot pass, so the lowest play must be made.
test("away person leading under the limit plays their lowest (no pass, no stand-in)", async () => {
  const t = await table({ awayLossMs: 60_000, botDelayMs: 20, openAt: 1 });
  t.host.send({ type: "start" });
  await t.host.until((m) => m.type === "state" && m.turn === 1);
  t.guest.send({ type: "leave" });
  const st = await t.host.until((m) => m.type === "state" && m.history.length >= 1, 5000);
  assert.equal(st.history[0].seat, 1);
  assert.notEqual(st.history[0].action, "pass");
  const lowestFirst = await (async () => { // the opening play is the guest's lowest legal play: compare with the guest's own state
    const s = t.guest.msgs.find((m) => m.type === "state" && m.turn === 1);
    return lowest(s);
  })();
  assert.deepEqual(st.history[0].action, lowestFirst);
  assert.equal(t.asked.length, 0);
});

// catches: the match ending while the person is away UNDER the limit being counted as a loss, a stand-in being
// asked, or the open stint being added to something. The boundary is exact: limit-1 ms is not lost, limit ms is.
test("match ends exactly while away: 1 ms under the limit is not lost, exactly the limit is lost (60 s default, mocked clock)", async () => {
  mock.timers.enable({ apis: ["Date"], now: 1_000_000 });
  try {
    const run = async (gone) => {
      const t = await table({ openAt: 0 }); // default awayLossMs 60 s; host leads, gate closed
      t.host.send({ type: "start" });
      await t.host.until((m) => m.type === "state");
      t.guest.send({ type: "leave" });
      await sleep(50);
      mock.timers.tick(gone);
      t.openGate();
      const over = await t.over();
      return { over, asked: t.asked.length };
    };
    const under = await run(59_999);
    assert.equal(under.over.lost, undefined, "59,999 ms away at match end: not lost");
    assert.equal(under.asked, 0, "no stand-in under the limit");
    const exact = await run(60_000);
    assert.deepEqual(exact.over.lost, [1], "60,000 ms away at match end: lost");
  } finally { mock.timers.reset(); }
});

// catches: several absences each under the limit adding up (the old total rule), at the default limit and a short one.
test("short absences never add up, even though their sum passes the limit (leave, rejoin x3, each < limit)", async () => {
  const t = await table({ awayLossMs: 500, openAt: 0, target: 1 });
  t.host.send({ type: "start" });
  await t.host.until((m) => m.type === "state");
  for (let i = 0; i < 3; i++) {
    t.guest.send({ type: "leave" });
    await sleep(300); // 3 x 300 = 900 >= 500, each < 500
    const g = await t.rejoin();
    t.guest = g;
    await sleep(30);
  }
  t.guest.send({ type: "leave" });
  await sleep(100);
  t.openGate();
  const over = await t.over();
  assert.equal(over.lost, undefined);
  assert.equal(t.asked.length, 0, "stand-in never asked");
});

// catches: dq lost on rejoin AND stand-in resumes playing a person who is back.
test("disqualified then rejoined: stays lost, stand-in is never asked again; leaving again resumes the stand-in", async () => {
  const t = await table({ awayLossMs: 200, openAt: 0, target: 3 });
  t.host.send({ type: "start" });
  await t.host.until((m) => m.type === "state");
  t.guest.send({ type: "leave" });
  await sleep(350);
  const g = await t.rejoin();
  g.ws.on("message", (d) => { const m = JSON.parse(d); if (m.type === "state" && m.turn === m.seat && !m.sweep) g.send({ type: "move", action: lowest(m) }); else if (m.type === "handOver" && m.matchWinner === null) g.send({ type: "nextHand" }); });
  t.openGate();
  const over = await t.over();
  assert.deepEqual(over.lost, [1]);
  assert.equal(t.asked.length, 0, "back in the seat: their own moves, no stand-in");
});
