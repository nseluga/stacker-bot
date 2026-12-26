// Walking out on a ranked table of bots: last place once a hand has finished, void before that; and the one-off backfill of old ones.
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { AGENTS } from "../engine/agents.js";
import { PASS, legalActions } from "../engine/game.js";
import { crateLines, findQuits, fixLines, merge } from "../scripts/backfill-quits.js";
import { openLeaderboard } from "../server/leaderboard.js";
import { NOTICE, startServer } from "../server/index.js";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
const PID = "solo-quit-pid-0001";
async function client(port) {
  const ws = new WebSocket(`ws://localhost:${port}/ws`), msgs = [];
  ws.on("message", (d) => msgs.push(JSON.parse(d)));
  await new Promise((r) => ws.once("open", r));
  const until = async (pred) => { for (let i = 0; i < 4000; i++) { const m = msgs.find(pred); if (m) return m; await sleep(5); } throw new Error("timeout " + JSON.stringify(msgs.slice(-2))); };
  return { ws, msgs, until, send: (m) => ws.send(JSON.stringify(m)) };
}
const lowest = (m) => {
  const hands = m.cardsLeft.map(() => []); hands[m.seat] = m.hand;
  const [first] = legalActions({ hands, numDecks: m.numDecks, table: m.table, turn: m.turn, openingCard: m.openingCard });
  return first === PASS ? PASS : first.cards;
};
// A ranked table against three bots, played through its first hand when play is set.
async function table({ play, moveSecs = 30 }) {
  const file = join(mkdtempSync(join(tmpdir(), "solo-quit-")), "results.jsonl");
  const server = await startServer({ botDelayMs: 0, agents: { greedy: AGENTS.greedy }, models: [], rankedBots: { greedy: "greedy bot" }, debuts: {}, soloAbandonMs: 150, resultsFile: file, gamesFile: null, lockerFile: null, sourcesFile: null, push: null });
  servers.push(server);
  const c = await client(server.port);
  c.send({ type: "rename", name: "quitter", pid: PID });
  await sleep(50);
  c.send({ type: "create", name: "quitter", pid: PID, numPlayers: 4, target: 6, moveSecs });
  const { code, token } = await c.until((m) => m.type === "joined");
  for (const seat of [1, 2, 3]) c.send({ type: "setSeat", seat, agent: "greedy" });
  await c.until((m) => m.type === "lobby" && m.seats.every((s) => s.kind !== "open"));
  if (play) c.ws.on("message", (d) => { const m = JSON.parse(d); if (m.type === "state" && m.turn === m.seat && !m.sweep) c.send({ type: "move", action: lowest(m) }); });
  c.send({ type: "start" });
  await c.until((m) => (play ? m.type === "handOver" : m.type === "state"));
  return { server, c, code, token, matches: () => readFileSync(file, "utf8").split("\n").filter(Boolean).map((s) => JSON.parse(s)).filter((x) => x.type === "match") };
}

// catches: a quit left out of the ratings, counted twice, or scored by points instead of as last place.
for (const how of ["close", "leave", "forfeit", "new table"])
  test(`ranked solo, ${how} after hand 1: one match, last place`, async () => {
    const t = await table({ play: true });
    if (how === "close") t.c.ws.close();
    else if (how === "forfeit") t.c.send({ type: "forfeit", code: t.code, token: t.token });
    else t.c.send({ type: "leave" });
    if (how === "new table") { await sleep(30); t.c.send({ type: "create", name: "quitter", pid: PID, numPlayers: 4, target: 6, moveSecs: 30 }); }
    await sleep(400);
    const got = t.matches();
    assert.equal(got.length, 1);
    assert.deepEqual([got[0].rated, got[0].lost], [true, [0]]);
    const board = openLeaderboard(null); // the rating it moves: the worst change at the table
    assert.equal(Math.min(...board.record(got[0]).map((r) => r.change)), board.profile(PID).rating - 1000);
    assert.equal(board.profile(PID).recent[0].place, 4);
  });

// catches: the void before hand 1 ends lost, a casual table counted, a server restart counted as a quit.
test("nothing recorded: gone before hand 1 ends, a casual table, a server restart, back inside the wait", async () => {
  const early = await table({ play: false });
  early.c.ws.close();
  const casual = await table({ play: true, moveSecs: 0 });
  casual.c.ws.close();
  const restart = await table({ play: true });
  restart.c.ws.close();
  await restart.server.close();
  const back = await table({ play: true });
  back.c.ws.close();
  await sleep(50);
  const again = await client(back.server.port);
  again.send({ type: "rejoin", code: back.code, token: back.token });
  await again.until((m) => m.type === "joined");
  await sleep(400);
  for (const t of [early, casual, restart, back]) assert.deepEqual(t.matches(), []);
});

test("backfill: only this season's quits, not finished, casual, restarted or already added ones; other lines untouched", () => {
  const B = "stackerbot v0.1", M = 60_000;
  const hand = (id, pid, t, scores, more = {}) => ({ id, t, hand: 1, numPlayers: 4, target: 6, names: ["a", `${B} #2`, `${B} #3`, `${B} #4`], pids: [pid, null, null, null], record: { numDecks: 1 }, scores, ...more });
  const done = (id, t, rated) => ({ type: "match", t, rated, numPlayers: 4, target: 6, players: [{ id, name: "a", bot: false }, ...[1, 2, 3].map(() => ({ id: "bot:specialist-v0.1", name: B, bot: true }))], scores: [6, 1, 2, 3] });
  const results = [done("p1", 50 * M, true), { type: "season", n: 2, t: 100 * M }, done("p1", 200 * M, true), { type: "pick", id: "p1" }, done("cas", 300 * M, false), done("p1", 400 * M, true)];
  const hands = [
    hand("old", "p1", 60 * M, [0, 2, 1, 0]), // last season
    hand("quit", "p1", 210 * M, [0, 2, 1, 0]), hand("quit", "p1", 215 * M, [0, 4, 2, 0], { hand: 2 }),
    hand("fin", "p1", 200 * M, [6, 1, 2, 3]),
    hand("cut", "p2", 250 * M, [2, 1, 0, 0]), // restart 5 min later, no match after it
    hand("quit2", "p3", 246 * M, [0, 2, 1, 0]), hand("next", "p3", 250 * M, [6, 1, 2, 3]), // restart, but they had already moved on
    hand("cas1", "cas", 310 * M, [0, 2, 1, 0]),
    hand("two", "p1", 320 * M, [0, 2, 1, 0], { pids: ["p1", "p2", null, null] }),
    hand("late", "p1", 500 * M, [0, 2, 1, 0]),
    hand("new", "p1", 700 * M, [0, 2, 1, 0]), // after the deploy: the server recorded it
  ];
  const { quits, skipped } = findQuits(results, hands, [255 * M, 600 * M]);
  assert.deepEqual(quits.map((q) => [q.game, q.lost, q.scores]), [["quit", [0], [0, 4, 2, 0]], ["quit2", [0], [0, 2, 1, 0]], ["late", [0], [0, 2, 1, 0]]]);
  assert.deepEqual(skipped, { restart: 1, casual: 1 });
  const texts = results.map((r) => JSON.stringify(r)), out = merge(texts, quits);
  assert.deepEqual(out.filter((s) => !s.includes("backfill")), texts);
  assert.deepEqual(out.map((s) => JSON.parse(s)).filter((x) => x.type === "match").map((x) => x.t / M), [50, 200, 215, 246, 300, 400, 500]);
  assert.throws(() => findQuits(out.map((s) => JSON.parse(s)), hands, []), /already/);
});

// catches: a wrong count or before/after, one player told another's numbers, told twice, or told once the season is over.
test("the apology: each person's own count, before and after, in their profile and once on their phone", async () => {
  const B = "stackerbot v0.1", dir = mkdtempSync(join(tmpdir(), "solo-fix-")), file = join(dir, "results.jsonl");
  const match = (id, t, more) => ({ type: "match", t, rated: true, numPlayers: 4, target: 6, players: [{ id, name: id.slice(0, 5), bot: false }, ...[1, 2, 3].map(() => ({ id: "bot:specialist-v0.1", name: B, bot: true }))], scores: [6, 1, 2, 3], ...more });
  const Q = "quits-pid-000001", N = "never-pid-000001";
  const now = () => Date.UTC(2026, 11, 27, 2); // 6 pm Pacific, December 26
  const texts = [{ type: "season", n: 2, t: Date.UTC(2026, 11, 8, 9) }, match(Q, now() - 9e6), match(Q, now() - 8e6), match(N, now() - 7e6),
    { type: "push", id: Q, token: "ab".repeat(32), on: true, t: 1 }, { type: "push", id: N, token: "cd".repeat(32), on: true, t: 1 }].map((x) => JSON.stringify(x));
  const quits = [1, 2].map((n) => match(Q, now() - n * 1e6, { scores: [0, 3, 1, 0], lost: [0], backfill: "quit" })).reverse();
  const merged = merge(texts, quits), fixes = fixLines(texts, merged, quits), of = (id) => fixes.find((f) => f.id === id);
  assert.equal(fixes.length, 2); // people only, no bots
  assert.equal(of(Q).quits, 2);
  assert.deepEqual([of(Q).before.rank, of(N).before.rank, of(N).after.rank], [1, 2, 1]);
  assert.ok(of(Q).after.rating < of(Q).before.rating && of(Q).after.rank > of(Q).before.rank);
  assert.deepEqual([of(N).quits, of(N).after.rating], [0, of(N).before.rating]);
  writeFileSync(file, [...merged, ...fixes.map((f) => JSON.stringify(f))].join("\n") + "\n");
  const G = "guest-pid-000001"; // a locker, never a match
  const old = [{ type: "crate", id: G, tier: "common", t: 1 }, { type: "crate", id: Q, tier: "common", t: 1 }], crates = crateLines(old, texts.map((x) => JSON.parse(x)));
  assert.deepEqual(crates.map((x) => x.id).sort(), [G, N, Q]);
  assert.deepEqual(crateLines([...old, ...crates], texts.map((x) => JSON.parse(x))), []); // once each
  writeFileSync(join(dir, "l.jsonl"), [...old, ...crates].map((x) => JSON.stringify(x)).join("\n") + "\n");
  writeFileSync(file, readFileSync(file, "utf8") + JSON.stringify({ type: "push", id: G, token: "ef".repeat(32), on: true, t: 1 }) + "\n");
  const sent = [];
  const s = await startServer({ models: [], rulers: {}, resultsFile: file, gamesFile: null, lockerFile: join(dir, "l.jsonl"), sourcesFile: null, debuts: {}, now, notice: NOTICE, push: async (token, m) => (sent.push([token.slice(0, 2), m.title, m.body]), "ok") });
  servers.push(s);
  s.remindCrates();
  for (let i = 0; i < 400 && sent.length < 3; i++) await sleep(5);
  await sleep(100); s.remindCrates(); await sleep(100); // once each
  assert.equal(sent.length, 3);
  const body = (tok) => sent.find((x) => x[0] === tok)[2], q = of(Q);
  assert.ok(body("ab").includes(`You did this 2 times this season. We've now added those matches, which changed your rating:\nRating: ${q.before.rating} → ${q.after.rating}\nLeaderboard place: #${q.before.rank} → #${q.after.rank}`), body("ab"));
  assert.match(body("cd"), /You never did this[^]*#2 → #1/);
  assert.ok(!/undefined|null|You did|→/.test(body("ef")), body("ef"));
  for (const tok of ["ab", "cd", "ef"]) assert.match(body(tok), /sorry[^]*Epic crate/);
  const c = await client(s.port);
  c.send({ type: "profile", pid: Q });
  assert.deepEqual((await c.until((m) => m.type === "profile")).fix, { quits: 2, before: q.before, after: q.after });
  c.send({ type: "locker", pid: Q });
  assert.equal((await c.until((m) => m.type === "locker")).crates.epic, 1);
  c.send({ type: "profile", pid: "brand-new-pid-01" }); // came after: no apology, no crate
  assert.equal((await c.until((m) => m.type === "profile" && m.name === null)).fix, null);
  const over = join(dir, "next.jsonl");
  writeFileSync(over, readFileSync(file, "utf8") + JSON.stringify({ type: "season", n: 3, t: Date.UTC(2027, 0, 1, 8) }) + "\n");
  assert.equal(openLeaderboard(over).fixOf(Q), null);
});
