// Net v1.0 switch: its ruler, which net's grades count, and ranked seats split evenly between v1.0 and v0.1 from its debut season on.
// All data here is made up.
import assert from "node:assert/strict";
import { after, test } from "node:test";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import WebSocket from "ws";

import { AGENTS } from "../engine/agents.js";
import { legalPlays } from "../engine/moves.js";
import { CLIENT_VERSION } from "../client/net.js";
import { openLeaderboard } from "../server/leaderboard.js";
import { startServer } from "../server/index.js";

const OLD = "specialist-v0.1", NEW = "specialist-v1.0";
const json = (f) => JSON.parse(readFileSync(new URL(`../${f}`, import.meta.url), "utf8"));
const file = (lines) => {
  const f = path.join(mkdtempSync(path.join(tmpdir(), "qa-net-")), "r.jsonl");
  writeFileSync(f, lines.map((l) => JSON.stringify(l)).join("\n") + "\n");
  return f;
};

// catches: models.json naming a new net with no ruler built for that checkpoint (strength would answer null).
test("every served net has a ruler built from its checkpoint, at each table size", () => {
  for (const m of json("models.json"))
    for (const n of m.numPlayers) {
      const r = json(`strength/${m.agent}-${n}p.json`);
      assert.deepEqual([r.agent, r.numPlayers, r.model], [m.agent, n, m.model]);
      assert.equal(r.values.length, r.n);
      assert.ok(r.values.every((v, i) => Number.isFinite(v) && (i === 0 || r.values[i - 1] <= v)), "ascending");
    }
});

test("value score: which grades count, by the list of served nets", () => {
  const f = file([
    { type: "value", id: "p", moves: 20, lost: 10, range: 20 }, // untagged: v0.1
    { type: "value", id: "p", agent: NEW, moves: 30, lost: 3, range: 30 },
    { type: "value", id: "p", agent: "someone-else", moves: 99, lost: 99, range: 99 },
    { type: "pick", id: "p", agent: "someone-else", best: true, lost: 0, range: 5 },
    { type: "pick", id: "p", agent: NEW, best: true }, // from before range was logged
  ]);
  const moves = (graders) => openLeaderboard(f, [], {}, 1, Date.now, graders).profile("p").value.moves;
  assert.equal(moves([NEW]), 30);
  assert.equal(moves([OLD]), 20);
  assert.equal(moves([OLD, NEW]), 50);
  assert.equal(moves([]), 0, "no net served: nothing counts");
  assert.equal(moves(null), 150, "no list given: all count, with the one pick that has a range");
});

const DEC = Date.UTC(2026, 11, 24, 12), JAN = Date.UTC(2027, 0, 5, 12);
const ME = "qa-made-up-pid", ROW = { [OLD]: "stackerbot v0.1", [NEW]: "stackerbot v1.0" };

// A server on the real models.json and ranked bots, with a scripted stand-in for each net.
async function table(now, lines = []) {
  const resultsFile = file([
    { type: "season", n: 2, t: DEC },
    { type: "name", name: "Made Up", id: ME },
    { type: "value", id: ME, moves: 25, lost: 5, range: 25 },
    ...lines,
  ]);
  const server = await startServer({ botDelayMs: 0, now: () => now, resultsFile, gamesFile: null, agents: { [NEW]: AGENTS.greedy, [OLD]: AGENTS.greedy } });
  after(() => server.close());
  const connect = async () => {
    const ws = new WebSocket(`ws://localhost:${server.port}/ws?v=${CLIENT_VERSION}`);
    const inbox = [];
    let wake = () => {};
    ws.on("message", (d) => (inbox.push(JSON.parse(d)), wake()));
    const next = async (type) => {
      for (;;) {
        const i = inbox.findIndex((m) => m.type === type || m.type === "error");
        if (i >= 0) return inbox.splice(0, i + 1).at(-1);
        await new Promise((r) => (wake = r));
      }
    };
    const any = async () => { while (!inbox.length) await new Promise((r) => (wake = r)); return inbox.shift(); };
    const ask = (m, type) => (ws.send(JSON.stringify(m)), next(type));
    await next("hello");
    return { ws, next, any, ask };
  };
  // Seats three bots, whatever was picked, at a table of these settings; returns the lobby before and after the deal.
  const deal = async (c, pick, settings = {}) => {
    const made = await c.ask({ type: "create", name: "Made Up", pid: ME, numPlayers: 4, target: 6, moveSecs: 30, ...settings }, "lobby");
    assert.equal(made.type, "lobby", made.message);
    let before;
    for (const seat of [1, 2, 3]) before = await c.ask({ type: "setSeat", seat, agent: pick }, "lobby");
    c.ws.send(JSON.stringify({ type: "start" }));
    let dealt = await c.next("lobby");
    while (dealt.phase === "lobby") dealt = await c.next("lobby");
    return { before, dealt };
  };
  return { connect, deal, resultsFile };
}
const bots = (l) => l.seats.slice(1).map((s) => s.agent);

// catches: v1.0 playing before its season (the iOS app lists every served net and asks for the first), its names free to take.
test("before its debut season v1.0 sits nowhere: a seat asked for it goes to v0.1, ranked or casual", async () => {
  const t = await table(DEC + 1000);
  const c = await t.connect();
  for (const name of ["STACKERBOT V0.1", "Specialist-V0.1", "stackerbot V1.0", "SPECIALIST-v1.0"])
    assert.equal((await c.ask({ type: "rename", pid: "qa-other-pid-1", name }, "profile")).message, "that name is taken", name);
  assert.equal((await c.ask({ type: "profile", pid: ME }, "profile")).value.moves, 0, "only v1.0's grades count, though v0.1 is served too");
  for (const settings of [{}, { target: 3 }]) {
    const { before, dealt } = await t.deal(await t.connect(), NEW, settings);
    assert.deepEqual(before.bots, [OLD]);
    assert.deepEqual(bots(before), [OLD, OLD, OLD]);
    assert.deepEqual(bots(dealt), [OLD, OLD, OLD]);
    assert.equal(dealt.seats[1].name, "stackerbot v0.1 #2");
  }
  c.ws.close();
});

// catches: the version picked in the lobby being kept, seats going to the version that is ahead, names not following the deal.
test("from its debut season on, ranked seats go to the version that has played less; casual tables keep the pick", async () => {
  const seat = (a) => ({ id: "bot:" + a, name: ROW[a], bot: true });
  const played = (a, n) => Array(n).fill({ type: "match", t: JAN, rated: true, numPlayers: 4, target: 6, players: [{ id: ME, name: "Made Up", bot: false }, seat(a), seat(a), seat(a)], scores: [6, 4, 2, 0] });
  const january = [{ type: "season", n: 3, t: JAN }, { type: "name", name: "Made Up", id: ME }];
  const first = async (lines, settings) => { const t = await table(JAN + 1000, [...january, ...lines]); return t.deal(await t.connect(), NEW, settings); };
  assert.deepEqual(bots((await first(played(NEW, 2))).dealt), [OLD, OLD, OLD]);
  const behind = await first(played(OLD, 2));
  assert.deepEqual(behind.before.bots, [NEW, OLD]);
  assert.deepEqual(bots(behind.dealt), [NEW, NEW, NEW]);
  assert.deepEqual(new Set(bots((await first([])).dealt)), new Set([NEW, OLD]), "level: both play");
  for (const s of behind.dealt.seats.slice(1)) assert.match(s.name, /^stackerbot v1\.0 #[234]$/);
  assert.deepEqual(bots((await first(played(NEW, 2), { target: 3 })).dealt), [NEW, NEW, NEW], "casual: as picked");
});

// catches: the season not turning at the first January deal, December's matches counting toward the split, versions drifting apart.
test("four ranked matches across New Year: v1.0 starts in January and the two end within one seat of each other", async () => {
  const december = Array(3).fill({ type: "match", t: DEC, rated: true, numPlayers: 4, target: 6, players: [{ id: ME, name: "Made Up", bot: false }, ...Array(3).fill({ id: "bot:" + OLD, name: ROW[OLD], bot: true })], scores: [6, 4, 2, 0] });
  const t = await table(JAN, december);
  for (let match = 0; match < 4; match++) {
    const c = await t.connect();
    await c.ask({ type: "rename", pid: ME, name: "Made Up" }, "profile");
    await t.deal(c, OLD);
    for (let over = false; !over; ) {
      const m = await c.any();
      if (m.type === "state" && m.turn === m.seat) {
        const plays = legalPlays(m.hand, m.numDecks, m.table ? m.table.pattern : null, m.openingCard);
        c.ws.send(JSON.stringify({ type: "move", action: plays.length ? plays[0].cards : "pass" }));
      }
      if (m.type === "handOver") m.matchWinner !== null ? (over = true) : c.ws.send(JSON.stringify({ type: "nextHand" }));
    }
    c.ws.close();
  }
  const lines = readFileSync(t.resultsFile, "utf8").trim().split("\n").map((l) => JSON.parse(l));
  const mine = lines.slice(lines.findIndex((l) => l.type === "season" && l.n === 3)).filter((l) => l.type === "match");
  assert.equal(mine.length, 4);
  const seats = (a) => mine.flatMap((l) => l.players).filter((p) => p.id === "bot:" + a).length;
  assert.equal(seats(OLD) + seats(NEW), 12);
  assert.ok(Math.abs(seats(OLD) - seats(NEW)) <= 1, `${seats(OLD)} and ${seats(NEW)}`);
});
