// Ranked move time: 30s through server season 2, 20s from season 3 (shown as Season 2). cosmetics.js rankedSecs.
import { after, test } from "node:test";
import assert from "node:assert/strict";
import { register } from "node:module";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import WebSocket from "ws";
import { startServer } from "../server/index.js";
import { legalPlays } from "../engine/moves.js";
import { rankedSecs } from "../client/cosmetics.js";

register("./qa-ui-hooks.mjs", import.meta.url); // client imports "/engine/..."
const { howtoHtml, isRankedSetup } = await import("../client/render.js");

const DEC = Date.parse("2026-12-20T12:00:00-08:00"), JAN = Date.parse("2027-01-01T00:00:00-08:00");
const PID = "pid-ranked-20", OLD = { numPlayers: 4, target: 6, moveSecs: 30 };

async function boot(t0) {
  const clock = { t: t0 }, file = path.join(mkdtempSync(path.join(tmpdir(), "r20-")), "r.jsonl");
  const lines = [{ type: "season", n: 2, t: DEC }, ...(t0 >= JAN ? [{ type: "season", n: 3, t: JAN }] : []), { type: "name", name: "Racer", id: PID }];
  writeFileSync(file, lines.map((l) => JSON.stringify(l)).join("\n") + "\n");
  const server = await startServer({ botDelayMs: 0, now: () => clock.t, resultsFile: file, gamesFile: null, models: [], rulers: {}, rankedBots: { greedy: "stackerbot v0.1" } });
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  after(() => (ws.close(), server.close()));
  const c = { clock, file, auto: false, waiters: [], send: (m) => ws.send(JSON.stringify(m)) };
  c.until = (pred) => new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error("timeout")), 20000);
    c.waiters.push((m) => pred(m) && (clearTimeout(timer), resolve(m), true));
  });
  c.ask = (m, pred = (x) => x.type === "lobby" || x.type === "error") => { const got = c.until(pred); c.send(m); return got; };
  c.answer = (m) => {
    const plays = legalPlays(m.hand, m.numDecks, m.table ? m.table.pattern : null, m.openingCard);
    c.send({ type: "move", action: plays.length ? plays[0].cards : "pass" });
  };
  ws.on("message", (d) => {
    const m = JSON.parse(d);
    if (m.type === "state") c.last = m;
    if (c.auto && m.type === "state" && m.turn === m.seat && !m.sweep) c.answer(m);
    if (c.auto && m.type === "handOver" && m.matchWinner === null) c.send({ type: "nextHand" });
    c.waiters = c.waiters.filter((w) => !w(m));
  });
  c.hello = await c.until((m) => m.type === "hello");
  c.create = async (more = {}) => {
    c.leave?.();
    await c.ask({ type: "create", name: "Racer", pid: PID, ...OLD, ...more }, (m) => m.type === "joined"); // past the last table's messages
    const full = c.until((m) => m.type === "lobby" && m.seats[3].kind === "bot");
    for (const seat of [1, 2, 3]) c.send({ type: "setSeat", seat, agent: "greedy" });
    const l = await full;
    c.leave = () => c.send({ type: "leave" });
    return [l.moveSecs, l.rankedSecs, l.rated];
  };
  return c;
}

test("Season 1 still ranks 30s, and 20s is casual", async () => {
  const c = await boot(DEC + 1000);
  assert.equal(c.hello.season, 2);
  assert.deepEqual(await c.create(), [30, 30, true]);
  assert.deepEqual(await c.create({ moveSecs: 20, rankedSecs: 30 }), [20, 30, false]);
});

test("Season 2 ranks 20s; an older client's ranked table becomes 20s; a 30 picked on purpose stays, casual", async () => {
  const c = await boot(JAN + 1000);
  assert.equal(c.hello.season, 3);
  assert.deepEqual(await c.create({ moveSecs: 20, rankedSecs: 20 }), [20, 20, true]);
  assert.deepEqual(await c.create(), [20, 20, true], "no rankedSecs: an older build");
  assert.deepEqual(await c.create({ rankedSecs: 20 }), [30, 20, false], "30 on purpose");
  assert.deepEqual(await c.create({ moveSecs: 60 }), [60, 20, false]);
});

test("a match running when the season turns keeps 30s and counts; Play again then deals at 20s, ranked", async () => {
  const c = await boot(DEC + 1000);
  await c.create();
  const dealt = await c.ask({ type: "start" }, (m) => m.type === "lobby" && m.phase !== "lobby");
  assert.deepEqual([dealt.moveSecs, dealt.rated], [30, true]);
  c.clock.t = JAN + 1000;
  const done = c.until((m) => m.type === "handOver" && m.matchWinner !== null);
  c.auto = true;
  if (c.last?.turn === c.last?.seat && c.last) c.answer(c.last);
  await done;
  const match = readFileSync(c.file, "utf8").trim().split("\n").map((l) => JSON.parse(l)).find((l) => l.type === "match");
  assert.equal(match.rated, true);
  const again = await c.ask({ type: "nextHand" }, (m) => m.type === "lobby" && m.phase === "hand");
  assert.deepEqual([again.moveSecs, again.rankedSecs, again.rated], [20, 20, true]);
});

test("a ranked lobby opened before the season turns is dealt at 20s", async () => {
  const c = await boot(DEC + 1000);
  await c.create();
  c.clock.t = JAN + 1000;
  const dealt = await c.ask({ type: "start" }, (m) => m.type === "lobby" && m.phase !== "lobby");
  assert.deepEqual([dealt.moveSecs, dealt.rated], [20, true]);
});

test("client: a kept ranked setup follows the season once; other setups and a later 30 are left alone", () => {
  const src = readFileSync(new URL("../client/app.js", import.meta.url), "utf8"), i = src.indexOf("function syncRanked");
  const S = {}, saved = {};
  const sync = new Function("S", "pref", "rankedSecs", "isRankedSetup", `${src.slice(i, src.indexOf("\n}", i) + 2)}; return syncRanked;`)(S, { set: (k, v) => (saved[k] = v) }, rankedSecs, isRankedSetup);
  S.setup = { numPlayers: 4, target: 6, clock: 30, rankedSecs: 30 };
  sync(undefined); sync(2);
  assert.equal(S.setup.clock, 30);
  sync(3);
  assert.deepEqual([S.setup.clock, JSON.parse(saved.setup).clock], [20, 20]);
  S.setup.clock = 30; sync(3);
  assert.equal(S.setup.clock, 30);
  S.setup = { numPlayers: 5, target: 6, clock: 30, rankedSecs: 30 }; sync(3);
  assert.equal(S.setup.clock, 30);
});

test("the ratings guide says the season's move time", () => {
  assert.match(howtoHtml(0, "ratings", false, 2), /30 seconds a move/);
  assert.match(howtoHtml(0, "ratings", false, 3), /20 seconds a move/);
});
