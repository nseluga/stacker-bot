// QA edge cases: the away stand-in takes 1 beat a move whatever botWait the table picked.
// A set-up position: seat 0 (host) leads, seat 1 (guest) is the away one, seat 2 is a real bot.
// The host moves on command, so "the turn arrives at seat 1" is the moment that move is sent.
import assert from "node:assert/strict";
import { after, test } from "node:test";
import WebSocket from "ws";

import { AGENTS } from "../engine/agents.js";
import { PASS } from "../engine/game.js";
import { startServer } from "../server/index.js";

const BEAT = 100;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const HANDS = [[1, 21, 41, 61, 81], [9, 29, 49, 69, 89], [17, 37, 57, 77, 93]]; // one-deck card ids are odd
const scenario = { numPlayers: 3, hands: HANDS, turn: 0, table: null, tableSeat: null, passed: [false, false, false], finishOrder: [], openingCard: null };

const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
function client(port) {
  const ws = new WebSocket(`ws://localhost:${port}/ws`), msgs = [], at = [];
  ws.on("message", (d) => { msgs.push(JSON.parse(d)); at.push(performance.now()); });
  const until = (pred, ms = 8000) => new Promise((res, rej) => {
    const t0 = Date.now(), tick = () => {
      const i = msgs.findIndex(pred);
      if (i >= 0) return res({ ...msgs[i], at: at[i] });
      if (Date.now() - t0 > ms) return rej(new Error(`timeout; got ${JSON.stringify(msgs.slice(-2))}`));
      setTimeout(tick, 3);
    };
    tick();
  });
  return { ws, msgs, until, send: (m) => ws.send(JSON.stringify(m)), open: new Promise((r) => ws.once("open", r)) };
}

async function table({ botWait = "6-8", awayLossMs = 1, ranked = true } = {}) {
  const asked = [];
  const net = { act: (obs, actions) => (asked.push(obs.seat), actions.find((a) => a !== PASS) ?? PASS) };
  const server = await startServer({ botDelayMs: BEAT, agents: { net, greedy: AGENTS.greedy }, models: [], rankedBots: ranked ? { net: "stackerbot" } : {}, awayLossMs, trollChance: 0 });
  servers.push(server);
  const host = client(server.port), guest = client(server.port);
  await Promise.all([host.open, guest.open]);
  host.send({ type: "create", name: "host", numPlayers: 3, target: 1, botWait, scenario });
  const { code } = await host.until((m) => m.type === "joined");
  host.send({ type: "setSeat", seat: 2, agent: "greedy" });
  guest.send({ type: "join", code, name: "guest" });
  const { token } = await guest.until((m) => m.type === "joined");
  await host.until((m) => m.type === "lobby" && m.seats[1].kind === "human" && m.seats[2].kind === "bot");
  host.send({ type: "start" });
  await host.until((m) => m.type === "state");
  const left = async () => { guest.send({ type: "leave" }); await host.until((m) => m.type === "lobby" && m.phase !== "lobby" && !m.seats[1].connected); };
  const rejoin = async () => {
    const g = client(server.port); await g.open;
    g.send({ type: "rejoin", code, token });
    await g.until((m) => m.type === "state");
    return g;
  };
  // Seat 0 leads its lowest card: the turn arrives at seat 1.
  const lead = () => { const t = performance.now(); host.send({ type: "move", action: [1] }); return t; };
  const moved = (n) => host.until((m) => m.type === "state" && !m.sweep && m.history.length >= n);
  const thinkOf = (seat) => host.msgs.filter((m) => m.type === "state" && m.thinking === seat && m.thinkMs);
  return { server, host, guest, code, token, asked, left, rejoin, lead, moved, thinkOf };
}
const beats = (ms) => ms / BEAT;
const within = (x, lo, hi, what) => assert.ok(x >= lo && x <= hi, `${what}: ${x.toFixed(2)} beats, wanted ${lo}..${hi}`);

for (const [botWait, lo, hi] of [["3-5", 3, 5], ["6-8", 6, 8]]) {
  // catches: the stand-in using the table's setting, or waiting 2 beats; the real bot losing the table's setting.
  test(`botWait ${botWait}: stand-in moves 1 beat after its turn arrives, the real bot still takes ${botWait}`, async () => {
    const t = await table({ botWait });
    await t.left();
    const t0 = t.lead();
    const first = await t.moved(2);
    within(beats(first.at - t0), 0.9, 1.6, "stand-in turn");
    assert.deepEqual([first.history[1].seat, first.history[1].action === PASS], [1, false], "the net's play, not a pass");
    assert.equal(t.thinkOf(1)[0].thinkMs[1], BEAT);
    const second = await t.moved(3);
    const ms = t.thinkOf(2)[0].thinkMs[1];
    within(beats(ms), lo, hi, "bot thinkMs");
    within(beats(second.at - first.at), beats(ms) - 0.2, beats(ms) + 0.7, "bot turn");
  });

  // catches: the dropped auto-pass beat applying to a seat that only passes (under the limit, or no ranked net).
  for (const [name, opts] of [["under the limit", { awayLossMs: 1e9 }], ["no ranked net served", { ranked: false }]]) {
    test(`botWait ${botWait}, ${name}: the away seat auto-passes after 1 beat`, async () => {
      const t = await table({ botWait, ...opts });
      await t.left();
      const t0 = t.lead();
      const s = await t.moved(2);
      within(beats(s.at - t0), 0.9, 1.6, "auto-pass");
      assert.deepEqual(s.history[1], { seat: 1, action: PASS });
      assert.equal(t.thinkOf(1).length, 0);
      assert.ok(!t.asked.includes(1));
    });
  }
}

// catches: an explicit forfeit (disqualified at once, limit not reached) not getting the 1-beat stand-in.
test("forfeit under the limit: the stand-in moves 1 beat after the turn arrives", async () => {
  const t = await table({ awayLossMs: 1e9 });
  const g = client(t.server.port); await g.open;
  g.send({ type: "forfeit", code: t.code, token: t.token });
  await g.until((m) => m.type === "forfeited");
  const t0 = t.lead();
  const s = await t.moved(2);
  within(beats(s.at - t0), 0.9, 1.6, "stand-in turn");
  assert.equal(t.thinkOf(1)[0].thinkMs[1], BEAT);
});

// catches: the 0 ms pre-wait for the stand-in cutting a dropped socket's 10-beat grace.
test("dropped socket, past the limit: nothing before the 10-beat grace, then 1 beat of thinking", async () => {
  const t = await table({ awayLossMs: 1 });
  const dropped = performance.now();
  t.guest.ws.terminate();
  await t.host.until((m) => m.type === "lobby" && m.seats[1].kind === "human" && !m.seats[1].connected);
  t.lead();
  await sleep(9 * BEAT - (performance.now() - dropped));
  assert.equal(t.thinkOf(1).length, 0, "not thinking inside the grace");
  assert.ok(!t.asked.includes(1));
  const s = await t.moved(2);
  within(beats(s.at - dropped), 10.9, 12, "drop to move (10 grace + 1 think)");
});
test("dropped socket, under the limit: auto-pass exactly at the 10-beat grace", async () => {
  const t = await table({ awayLossMs: 1e9 });
  const dropped = performance.now();
  t.guest.ws.terminate();
  await t.host.until((m) => m.type === "lobby" && m.seats[1].kind === "human" && !m.seats[1].connected);
  t.lead();
  const s = await t.moved(2);
  within(beats(s.at - dropped), 9.9, 11, "drop to pass");
  assert.deepEqual(s.history[1], { seat: 1, action: PASS });
});
test("dropped socket with the grace already spent: the stand-in moves 1 beat after the turn arrives", async () => {
  const t = await table({ awayLossMs: 1 });
  t.guest.ws.terminate();
  await sleep(12 * BEAT);
  const t0 = t.lead();
  const s = await t.moved(2);
  within(beats(s.at - t0), 0.9, 1.6, "stand-in turn");
});

// catches: a rejoin inside the grace still being passed or played for.
test("rejoin inside the grace: seat is theirs, no pass, no stand-in", async () => {
  const t = await table({ awayLossMs: 1 });
  t.guest.ws.terminate();
  await t.host.until((m) => m.type === "lobby" && m.seats[1].kind === "human" && !m.seats[1].connected);
  t.lead();
  await sleep(3 * BEAT);
  const g = await t.rejoin();
  await sleep(11 * BEAT);
  assert.equal((await t.moved(1)).history.length, 1);
  assert.ok(!t.host.msgs.some((m) => m.type === "state" && m.history.length > 1), "nobody moved for them");
  assert.ok(!t.asked.includes(1));
  g.send({ type: "move", action: [9] });
  assert.deepEqual((await t.moved(2)).history[1], { seat: 1, action: [9] });
});

// catches: the stand-in's pending move landing after the person is back.
test("rejoin while the stand-in is thinking: its move is dropped and theirs is accepted", async () => {
  const t = await table();
  await t.left();
  t.lead();
  await t.host.until((m) => m.type === "state" && m.thinking === 1);
  const g = await t.rejoin();
  await sleep(4 * BEAT);
  assert.ok(!t.host.msgs.some((m) => m.type === "state" && m.history.length > 1), "stand-in did not play");
  assert.equal(t.host.msgs.filter((m) => m.type === "state").at(-1).thinking, null);
  g.send({ type: "move", action: [9] });
  assert.deepEqual((await t.moved(2)).history[1], { seat: 1, action: [9] });
  assert.equal((await t.moved(3)).history[2].seat, 2, "the real bot carries on");
});

// catches: a move made during the stand-in's pending second stalling the table (drive() already running).
test("rejoin and move while the stand-in is still thinking: one move each, the table carries on", async () => {
  const t = await table();
  await t.left();
  t.lead();
  await t.host.until((m) => m.type === "state" && m.thinking === 1);
  const g = await t.rejoin();
  g.send({ type: "move", action: [9] });
  const s = await t.moved(3);
  assert.deepEqual(s.history.slice(0, 2), [{ seat: 0, action: [1] }, { seat: 1, action: [9] }]);
  assert.equal(s.history[2].seat, 2);
});
