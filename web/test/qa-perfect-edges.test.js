// QA edge cases for handOver.perfect (server/index.js scorePick / play / hand-end send).
import assert from "node:assert/strict";
import { after, test } from "node:test";
import WebSocket from "ws";

import { AGENTS } from "../engine/agents.js";
import { PASS, legalActions, newHand } from "../engine/game.js";
import { startServer } from "../server/index.js";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));

// rank(obs, actions) -> ranked list; `grade(call, obs, actions)` may throw, hang, or return a custom list. Default: first action is the top.
function agentsWith(grade = null, delayMs = 0, topIdx = () => 0) {
  let call = 0;
  return {
    greedy: AGENTS.greedy,
    topnet: {
      name: "topnet",
      act: async (o, a) => a[0],
      rank: async (o, a) => {
        const n = call++;
        if (delayMs) await sleep(delayMs);
        const custom = grade && (await grade(n, o, a));
        const t = topIdx(a);
        return custom ?? [a[t], ...a.filter((_, i) => i !== t)].map((action, i) => ({ action, value: 1 - i / 10 }));
      },
    },
  };
}
const models = [{ agent: "topnet", label: "x", numPlayers: [4], model: "x" }];

// A person's ws. skip(handIdx, choiceIdx): leave that real choice to the move clock. gateNext(handOver): ready up for the next hand?
function person(server, { skip = () => false, gateNext = () => true, pickIdx = () => 0 } = {}) {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  const c = { msgs: [], overs: [], seen: new Map(), now: 0, lastMove: 0, send: (m) => ws.send(JSON.stringify(m)), close: () => ws.close(), ws };
  ws.on("message", (d) => {
    const m = JSON.parse(d);
    c.msgs.push(m);
    if (m.type === "joined") (c.code = m.code), (c.token = m.token), (c.seat = m.seat);
    if (m.type === "state" && m.seat !== null && m.turn === m.seat && !m.sweep) {
      const hands = m.cardsLeft.map(() => []);
      hands[m.seat] = m.hand;
      const acts = legalActions({ hands, numDecks: m.numDecks, table: m.table, turn: m.turn, openingCard: m.openingCard });
      const at = `${c.overs.length}:${m.history.length}`;
      if (acts.length > 1 && !c.seen.has(at)) (c.seen.set(at, c.now), c.now++);
      const skipped = acts.length > 1 && skip(c.overs.length, c.seen.get(at));
      if (!skipped) {
        const pick = acts[pickIdx(acts)];
        c.lastMove = Date.now();
        c.send({ type: "move", action: pick === PASS ? PASS : pick.cards });
      }
    }
    if (m.type === "handOver") {
      c.overs.push({ ...m, n: c.now, at: Date.now(), sinceMove: Date.now() - c.lastMove });
      c.now = 0;
      if (m.matchWinner === null && gateNext(m)) setTimeout(() => c.send({ type: "nextHand" }), 50);
    }
  });
  c.open = new Promise((r) => ws.once("open", r));
  c.waitFor = async (pred, ms = 60000) => { for (let i = 0; i < ms / 10; i++) { const h = c.msgs.find(pred); if (h) return h; await sleep(10); } throw new Error("timeout waiting; last " + JSON.stringify(c.msgs.at(-1))?.slice(0, 200)); };
  return c;
}
async function named(server, opts) {
  const pid = "pid-qa-perf-" + Math.random().toString(36).slice(2, 8);
  const c = person(server, opts);
  await c.open;
  c.send({ type: "rename", pid, name: "Q" + pid.slice(-5) });
  await c.waitFor((m) => m.type === "profile");
  c.pid = pid;
  return c;
}
async function boot(o = {}) {
  const server = await startServer({ botDelayMs: 0, trollChance: 0, agents: o.agents ?? agentsWith(), models: o.models ?? models, clockMs: o.clockMs ?? 1000 });
  servers.push(server);
  return server;
}
// host + greedy bots in the other seats; plays to the match end
async function match(server, { host, numPlayers = 4, moveSecs = 0, scenario, bots = [1, 2, 3] } = {}) {
  host.send({ type: "create", name: "host", pid: host.pid, numPlayers, target: 6, moveSecs, ...(scenario ? { scenario } : {}) });
  await host.waitFor((m) => m.type === "joined");
  for (const s of bots) host.send({ type: "setSeat", seat: s, agent: "greedy" });
  return host.code;
}
const done = (c) => c.waitFor((m) => m.type === "handOver" && m.matchWinner !== null);

// catches: a failed / malformed / rejected grade counted as top (or crashing the hand end); every hand has 1+ choices somewhere.
for (const mode of ["throw", "reject", "novalue", "missing"]) {
  test(`edge: one bad grade per 3 (${mode}) -> no perfect that hand, hand still ends`, async () => {
    const grade = (n, o, a) => {
      if (n % 3 !== 0) return null;
      if (mode === "throw") throw new Error("boom");
      if (mode === "reject") return Promise.reject(new Error("nope"));
      if (mode === "novalue") return a.map((action) => ({ action }));
      return [{ action: { cards: [] }, value: 9 }, ...a.slice(1).map((action) => ({ action, value: 0 }))]; // top move's key absent from the list
    };
    const server = await boot({ agents: agentsWith(grade) });
    const h = await named(server);
    await match(server, { host: h });
    h.send({ type: "start" });
    await done(h);
    assert.ok(h.overs.some((o) => o.n >= 1), "some hand had 1+ choices");
    for (const o of h.overs) assert.equal(o.perfect, undefined, `n=${o.n}`);
    h.close();
  });
}

// catches: perfect given although one real choice timed out (no grade, no top); and the other choices staying perfect when not timed out.
test("edge: a timed-out choice breaks perfect for that hand only", async () => {
  const server = await boot({ clockMs: 20 });
  const h = await named(server, { skip: (hand, choice) => hand === 0 && choice === 2 });
  await match(server, { host: h, moveSecs: 10 });
  h.send({ type: "start" });
  await done(h);
  const [first, ...rest] = h.overs;
  assert.ok(first.n >= 3, "first hand had the skipped choice");
  assert.equal(first.perfect, undefined, "hand with the timeout");
  assert.ok(rest.some((o) => o.n >= 1), "a later hand had 1+ choices");
  for (const o of rest) assert.deepEqual(o.perfect, o.n >= 1 ? [{ seat: 0, moves: o.n }] : undefined, `later hand n=${o.n}`);
  h.close();
});

// catches: two perfect people not both listed; a no-pid guest or a bot listed; watcher / late spectator / rejoiner not getting perfect.
test("edge: two people perfect in one hand, guest + bots never, watcher and rejoin see it", async () => {
  const server = await boot();
  const gate = (m) => !m.perfect; // stop at the first hand with a perfect
  const a = await named(server, { gateNext: gate });
  const b = await named(server, { gateNext: gate });
  const guest = person(server, { gateNext: gate }); // no pid
  await guest.open;
  a.send({ type: "create", name: "host", pid: a.pid, numPlayers: 4, target: 6 });
  const code = (await a.waitFor((m) => m.type === "joined")).code;
  const watcher = person(server);
  await watcher.open;
  watcher.send({ type: "spectate", code, name: "w" });
  b.send({ type: "join", code, name: "bee", pid: b.pid });
  await b.waitFor((m) => m.type === "joined");
  guest.send({ type: "join", code, name: "guesty" });
  await guest.waitFor((m) => m.type === "joined");
  a.send({ type: "setSeat", seat: 3, agent: "greedy" });
  a.send({ type: "start" });
  const withPerfect = await a.waitFor((m) => m.type === "handOver" && m.perfect, 120000);
  await sleep(300);
  const k = a.overs.length - 1;
  const [ea, eb, eg] = [a.overs[k], b.overs[k], guest.overs[k]];
  const expect = [ea, eb].flatMap((o, i) => (o.n >= 1 ? [{ seat: i, moves: o.n }] : []));
  assert.deepEqual(withPerfect.perfect, expect);
  assert.ok(!withPerfect.perfect.some((p) => p.seat >= 2), "guest (seat 2) and bot (seat 3) never listed");
  assert.equal(eg.perfect?.length, withPerfect.perfect.length, "guest receives the same broadcast");
  assert.deepEqual(eb.perfect, withPerfect.perfect);
  assert.deepEqual(watcher.msgs.filter((m) => m.type === "handOver").at(-1).perfect, withPerfect.perfect, "watcher");
  // rejoin between hands: b drops, comes back by token, gets the same results
  b.close();
  await sleep(100);
  const b2 = person(server);
  await b2.open;
  b2.send({ type: "rejoin", code, token: b.token });
  const re = await b2.waitFor((m) => m.type === "handOver");
  assert.deepEqual(re.perfect, withPerfect.perfect, "rejoined player");
  // late spectator
  const late = person(server);
  await late.open;
  late.send({ type: "spectate", code });
  assert.deepEqual((await late.waitFor((m) => m.type === "handOver")).perfect, withPerfect.perfect, "late spectator");
  for (const c of [a, guest, watcher, b2, late]) c.close();
});

// catches: a slow grade not waited for (perfect lost), or a stuck grade holding handOver past ~3 s.
test("edge: 1 s grades are waited for; 5 s grades release handOver at ~3 s without perfect", async () => {
  {
    const server = await boot({ agents: agentsWith(null, 1000) });
    const h = await named(server);
    await match(server, { host: h });
    h.send({ type: "start" });
    const o = await h.waitFor((m) => m.type === "handOver", 60000);
    await sleep(50);
    const mine = h.overs[0];
    assert.deepEqual(o.perfect, mine.n >= 1 ? [{ seat: 0, moves: mine.n }] : undefined, `n=${mine.n}`);
    if (mine.n >= 1) assert.ok(mine.sinceMove >= 800 && mine.sinceMove < 2500, `held for the last grade: ${mine.sinceMove}ms`);
    h.close();
  }
  {
    const server = await boot({ agents: agentsWith(null, 5000) });
    const h = await named(server);
    await match(server, { host: h });
    h.send({ type: "start" });
    const t0 = Date.now();
    const o = await h.waitFor((m) => m.type === "handOver", 60000);
    const mine = h.overs[0];
    assert.equal(o.perfect, undefined);
    assert.ok(mine.sinceMove >= 2800 && mine.sinceMove < 4500, `3 s cap: ${mine.sinceMove}ms (hand took ${Date.now() - t0}ms)`);
    h.close();
  }
});

// catches: grading net not served for this table size, or a scenario deal, still earning a seal.
test("edge: table size the net does not cover, and a scenario deal -> never perfect", async () => {
  let server = await boot();
  let h = await named(server);
  await match(server, { host: h, numPlayers: 3, bots: [1, 2] });
  h.send({ type: "start" });
  await done(h);
  assert.ok(h.overs.some((o) => o.n >= 1));
  for (const o of h.overs) assert.equal(o.perfect, undefined, "3-player table");
  h.close();

  server = await boot();
  h = await named(server);
  const s = newHand(4, Math.random, 1);
  const scenario = { numPlayers: 4, hands: s.hands, turn: s.turn, table: null, tableSeat: null, passed: [false, false, false, false], finishOrder: [], openingCard: s.openingCard };
  await match(server, { host: h, scenario });
  h.send({ type: "start" });
  await h.waitFor((m) => m.type === "handOver", 60000);
  assert.ok(h.overs[0].n >= 1, `scenario hand had ${h.overs[0].n} choices`);
  assert.equal(h.overs[0].perfect, undefined, "scenario");
  h.close();
});

// catches: the late send firing after the next hand started (stale handOver), or doubling.
test("edge: one handOver per hand, in order, no duplicates", async () => {
  const server = await boot({ agents: agentsWith(null, 200) });
  const h = await named(server);
  await match(server, { host: h });
  h.send({ type: "start" });
  await done(h);
  const overs = h.msgs.filter((m) => m.type === "handOver");
  assert.equal(overs.length, h.overs.length);
  overs.forEach((o, i) => i && assert.ok(o.scores.some((s, j) => s !== overs[i - 1].scores[j]) || o.points.some((p) => p !== 0) , "distinct hand"));
  h.close();
});
