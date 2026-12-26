// QA edge cases for the ranked-solo quit rule, the one-off backfill and the apology (popup, push, crate) (solo-quit.test.js has the main paths).
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { register } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";
import WebSocket from "ws";

import { AGENTS } from "../engine/agents.js";
import { PASS, legalActions } from "../engine/game.js";
import { SORRY } from "../client/cosmetics.js";
import { openLeaderboard } from "../server/leaderboard.js";
import { NOTICE, startServer } from "../server/index.js";

register("./qa-ui-hooks.mjs", import.meta.url); // the client imports /engine/ by URL
const { seatBanner } = await import("../client/render.js");
const { fixHtml } = await import("../client/locker.js");

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const servers = [], sockets = [];
after(() => Promise.all([...sockets.map((ws) => ws.terminate()), ...servers.map((s) => s.close())]));
const tmp = () => mkdtempSync(join(tmpdir(), "qa-quit-"));
const lines = (f) => readFileSync(f, "utf8").split("\n").filter(Boolean);

async function client(port) {
  const ws = new WebSocket(`ws://localhost:${port}/ws`), msgs = [];
  sockets.push(ws);
  ws.on("message", (d) => msgs.push(JSON.parse(d)));
  await new Promise((r) => ws.once("open", r));
  const until = async (pred, from = 0) => { for (let i = 0; i < 4000; i++) { const m = msgs.slice(from).find(pred); if (m) return m; await sleep(5); } throw new Error("timeout " + JSON.stringify(msgs.slice(-2)).slice(0, 600)); };
  return { ws, msgs, until, send: (m) => ws.send(JSON.stringify(m)) };
}
const lowest = (m) => {
  const hands = m.cardsLeft.map(() => []); hands[m.seat] = m.hand;
  const [first] = legalActions({ hands, numDecks: m.numDecks, table: m.table, turn: m.turn, openingCard: m.openingCard });
  return first === PASS ? PASS : first.cards;
};
// Plays this socket's turns with its lowest move while c.playing.
function autoPlay(c) {
  c.playing = true;
  c.ws.on("message", (d) => { const m = JSON.parse(d); if (c.playing && m.type === "state" && m.turn === m.seat && !m.sweep) c.send({ type: "move", action: lowest(m) }); });
}
async function server(more = {}) {
  const file = join(tmp(), "results.jsonl");
  const s = await startServer({ botDelayMs: 0, agents: { greedy: AGENTS.greedy }, models: [], rankedBots: { greedy: "greedy bot" }, debuts: {}, soloAbandonMs: 150, abandonMs: 150, resultsFile: file, gamesFile: null, lockerFile: null, sourcesFile: null, reportsFile: join(tmp(), "rep.jsonl"), push: null, ...more });
  servers.push(s);
  return { s, matches: () => lines(file).map((x) => JSON.parse(x)).filter((x) => x.type === "match") };
}
const create = (c, pid, name, more = {}) => c.send({ type: "create", name, pid, numPlayers: 4, target: 6, moveSecs: 30, ...more });
async function sit(port, pid, name) {
  const c = await client(port);
  c.send({ type: "rename", name, pid });
  await c.until((m) => m.type === "profile");
  return c;
}
async function solo(port, pid = "qa-solo-pid-000001", name = "solo") {
  const c = await sit(port, pid, name);
  create(c, pid, name);
  const { code, token } = await c.until((m) => m.type === "joined");
  for (const seat of [1, 2, 3]) c.send({ type: "setSeat", seat, agent: "greedy" });
  await c.until((m) => m.type === "lobby" && m.seats.every((s) => s.kind !== "open"));
  autoPlay(c);
  c.send({ type: "start" });
  return { c, code, token, pid, name };
}
// Play on until the match is over.
async function finish(c) {
  let seen = 0;
  for (;;) {
    const m = await c.until((x) => x.type === "handOver", seen);
    seen = c.msgs.indexOf(m) + 1;
    if (m.matchWinner !== null) return m;
    c.send({ type: "nextHand" });
  }
}

test("a finished ranked solo match is recorded once, with nobody lost, and leaving afterwards adds nothing", async () => {
  const t = await server();
  const a = await solo(t.s.port);
  const over = await finish(a.c);
  a.c.send({ type: "leave" });
  await sleep(400);
  const got = t.matches();
  assert.equal(got.length, 1);
  assert.equal(got[0].lost, undefined);
  assert.equal(got[0].rated, true);
  assert.deepEqual(got[0].scores, over.scores);
  assert.deepEqual(Object.keys(got[0]).sort(), ["numPlayers", "players", "rated", "scores", "t", "target", "type"]);
});

test("rematch: quitting before its first hand ends adds nothing; after it, one more last place", async () => {
  const t = await server();
  for (const [pid, name, hands] of [["qa-rematch-pid-001", "early", 0], ["qa-rematch-pid-002", "late", 1]]) {
    const a = await solo(t.s.port, pid, name);
    await finish(a.c);
    a.c.playing = hands > 0;
    const from = a.c.msgs.length, before = t.matches().length;
    a.c.send({ type: "nextHand" });
    await a.c.until((m) => m.type === (hands ? "handOver" : "state"), from);
    a.c.ws.close();
    await sleep(400);
    const got = t.matches().slice(before);
    assert.equal(got.length, hands, name);
    if (hands) assert.deepEqual(got[0].lost, [0]);
  }
});

test("quit in the middle of hand 2: one match, last place", async () => {
  const t = await server();
  const a = await solo(t.s.port);
  const first = await a.c.until((m) => m.type === "handOver");
  assert.equal(first.matchWinner, null);
  a.c.playing = false;
  const from = a.c.msgs.length;
  a.c.send({ type: "nextHand" });
  await a.c.until((m) => m.type === "state", from);
  a.c.ws.close();
  await sleep(400);
  assert.deepEqual(t.matches().map((m) => [m.lost, m.scores]), [[[0], first.scores]]);
});

test("forfeit then a new table, or a new table from a second device: recorded exactly once", async () => {
  const t = await server({ soloAbandonMs: 300 });
  const a = await solo(t.s.port, "qa-forfeit-pid-001", "forf");
  await a.c.until((m) => m.type === "handOver");
  a.c.send({ type: "forfeit", code: a.code, token: a.token });
  await sleep(40);
  create(a.c, a.pid, a.name);
  await sleep(600);
  assert.equal(t.matches().length, 1);

  const b = await solo(t.s.port, "qa-device-pid-001", "device");
  await b.c.until((m) => m.type === "handOver");
  const other = await client(t.s.port);
  create(other, b.pid, b.name);
  await other.until((m) => m.type === "joined");
  await b.c.until((m) => m.type === "replaced");
  b.c.ws.close();
  await sleep(600);
  assert.deepEqual(t.matches().map((m) => m.lost), [[0], [0]]);
});

test("two people at the table, both gone, or a tutorial: nothing is recorded", async () => {
  const t = await server();
  const a = await sit(t.s.port, "qa-duo-pid-000001", "duo1"), b = await sit(t.s.port, "qa-duo-pid-000002", "duo2");
  create(a, "qa-duo-pid-000001", "duo1");
  const { code } = await a.until((m) => m.type === "joined");
  b.send({ type: "join", code, name: "duo2", pid: "qa-duo-pid-000002" });
  await b.until((m) => m.type === "joined");
  for (const seat of [2, 3]) a.send({ type: "setSeat", seat, agent: "greedy" });
  await a.until((m) => m.type === "lobby" && m.seats.every((s) => s.kind !== "open"));
  autoPlay(a), autoPlay(b);
  a.send({ type: "start" });
  await a.until((m) => m.type === "handOver");
  a.send({ type: "leave" });
  b.ws.close();
  const tut = await client(t.s.port);
  tut.send({ type: "create", tutorial: true, name: "learner" });
  await tut.until((m) => m.type === "state");
  autoPlay(tut);
  await sleep(100);
  tut.ws.close();
  await sleep(500);
  assert.deepEqual(t.matches(), []);
});

// The host opens a table, a friend joins, the host leaves before the deal; the friend plays the bots there, drops, and is
// inside their 5 minutes when the old host opens a new table.
test("someone else's new table does not take the 5 minute wait from the person playing bots on the old one", async () => {
  const t = await server({ soloAbandonMs: 60_000 });
  const host = await sit(t.s.port, "qa-host-pid-000001", "oldhost"), guest = await sit(t.s.port, "qa-guest-pid-00001", "guest");
  create(host, "qa-host-pid-000001", "oldhost");
  const { code } = await host.until((m) => m.type === "joined");
  guest.send({ type: "join", code, name: "guest", pid: "qa-guest-pid-00001" });
  const { token } = await guest.until((m) => m.type === "joined");
  host.send({ type: "leave" });
  await guest.until((m) => m.type === "lobby" && m.host === 1);
  for (const seat of [0, 2, 3]) guest.send({ type: "setSeat", seat, agent: "greedy" });
  await guest.until((m) => m.type === "lobby" && m.seats.every((s) => s.kind !== "open"));
  autoPlay(guest);
  guest.send({ type: "start" });
  await guest.until((m) => m.type === "handOver");
  guest.ws.close();
  await sleep(100);
  create(host, "qa-host-pid-000001", "oldhost");
  await host.until((m) => m.type === "joined" && m.code !== undefined, 2);
  await sleep(100);
  assert.deepEqual(t.matches(), [], "the guest was recorded as last place before their 5 minutes were up");
  const back = await client(t.s.port);
  back.send({ type: "rejoin", code, token });
  assert.equal((await back.until((m) => m.type === "joined" || m.type === "error")).type, "joined");
});

test("seat note: last place only warned where it can happen", () => {
  const seats = (n) => [...Array(n).fill({ kind: "human" }), ...Array(4 - n).fill({ kind: "bot" })];
  const note = (lobby) => seatBanner({ code: "AB12", here: false, lobby: { phase: "hand", handNumber: 2, ...lobby } });
  assert.match(note({ seats: seats(1), rated: true, scores: [0, 2, 1, 0] }), /within 5 minutes or it counts as last place/);
  assert.match(note({ seats: seats(1), rated: true, scores: [0, 0, 0, 0] }), /waits 5 minutes for you/);
  assert.match(note({ seats: seats(1), rated: false, scores: [0, 2, 1, 0] }), /waits 5 minutes for you/);
  assert.match(note({ seats: seats(2), rated: true, scores: [0, 2, 1, 0] }), /your turns pass/);
});

// ---- the apology ----
const B = "stackerbot v0.1";
const bots = [1, 2, 3].map(() => ({ id: "bot:specialist-v0.1", name: B, bot: true }));
const match = (id, t, more) => ({ type: "match", t, rated: true, numPlayers: 4, target: 6, players: [{ id, name: id.slice(0, 6), bot: false }, ...bots], scores: [6, 1, 2, 3], ...more });
const day = (d, h) => Date.UTC(2026, 11, d, h + 8); // h o'clock Pacific, December d
const jsonl = (xs) => xs.map((x) => JSON.stringify(x)).join("\n") + "\n";
const sorry = (id) => ({ type: "crate", id, tier: "epic", gift: "solo-quit", t: 1 });
// P and Q: a fix line and the crate. Z: the crate only.
const P = "qa-push-pid-000001", Q = "qa-othr-pid-000001", Z = "qa-only-pid-000001";
function seeded() {
  const dir = tmp(), results = join(dir, "results.jsonl"), locker = join(dir, "l.jsonl");
  const fix = (id, n) => ({ type: "fix", id, quits: n, before: { rating: 1111 + n, rank: n }, after: { rating: 999 - n, rank: n + 1 } });
  const names = [[P, "pushy"], [Q, "other"], [Z, "only"]];
  writeFileSync(results, jsonl([{ type: "season", n: 2, t: day(8, 1) }, ...names.map(([id, name]) => ({ type: "name", id, name, season: 2 })),
    match(P, day(20, 12)), match(Q, day(20, 13)), ...[P, Z].map((id) => ({ type: "push", id, token: id.slice(3, 7).split("").map((c) => c.charCodeAt(0).toString(16)).join("").repeat(8), on: true, t: 1 })),
    fix(P, 2), fix(Q, 7)]));
  // P claimed a daily crate yesterday, so they are also due a crate notice.
  writeFileSync(locker, jsonl([sorry(P), sorry(Q), sorry(Z), { type: "crate", id: P, tier: "common", daily: "2026-12-25", t: day(25, 12) }]));
  return { results, locker };
}
async function pushes(f, start) {
  const sent = [], o = { ok: true, t: start };
  const { s } = await server({ resultsFile: f.results, lockerFile: f.locker, now: () => o.t, notice: NOTICE, push: async (token, m) => (sent.push({ token, ...m }), o.ok ? "ok" : "fail") });
  const run = async (at) => { o.t = at; s.remindCrates(); await sleep(40); return sent.splice(0); };
  return { s, o, run };
}

test("push: only 5 to 9 pm Pacific, in place of the crate notice, retried the next day, once", async () => {
  const { o, run } = await pushes(seeded(), day(26, 16));
  const titles = async (at) => (await run(at)).map((m) => m.title).sort();
  o.ok = false;
  assert.deepEqual(await titles(day(26, 16)), []); // 4 pm
  assert.deepEqual(await titles(day(26, 21)), []); // 9 pm
  assert.deepEqual(await titles(day(26, 17)), [NOTICE.title, NOTICE.title]); // P and Z, both fail
  assert.deepEqual(await titles(day(26, 18)), []); // nothing else that day, no crate notice either
  o.ok = true;
  const got = await run(day(27, 20));
  assert.deepEqual(got.map((m) => m.title), [NOTICE.title, NOTICE.title]);
  const numbers = got.filter((m) => /Rating:/.test(m.body));
  assert.equal(numbers.length, 1);
  assert.match(numbers[0].body, /You did this 2 times[^]*Rating: 1113 → 997\nLeaderboard place: #2 → #3/);
  assert.doesNotMatch(got.find((m) => m !== numbers[0]).body, /You did|→|\d{3}|undefined|null/);
  assert.deepEqual(await titles(day(28, 17)), ["Your daily crate is ready"]); // told once: P's crate notice is back
});

test("push and profile stop when season 3 starts", async () => {
  const jan = Date.UTC(2027, 0, 2, 2); // 6 pm Pacific, January 1
  const { s, run } = await pushes(seeded(), jan);
  assert.ok(!(await run(jan)).some((m) => m.title === NOTICE.title));
  const c = await client(s.port);
  const got = [];
  for (const pid of [P, Z]) {
    const from = c.msgs.length;
    c.send({ type: "profile", pid });
    const reply = await c.until((m) => m.type === "profile", from);
    got.push([reply.season, reply.fix]);
  }
  assert.deepEqual(got, [[3, null], [3, null]], "season 3 profiles still carry the season 2 apology (the popup shows it)");
});

test("replies carry only your own fix: {} without one, none for a stranger, another player or the leaderboard", async () => {
  const f = seeded();
  const { s } = await server({ resultsFile: f.results, lockerFile: f.locker, now: () => day(26, 12) });
  const c = await client(s.port);
  const profile = async (pid) => {
    const from = c.msgs.length;
    c.send({ type: "profile", pid });
    return (await c.until((m) => m.type === "profile", from)).fix;
  };
  assert.equal((await profile(P)).quits, 2);
  assert.deepEqual(await profile(Z), {});
  assert.equal(await profile("qa-brand-new-000001"), null);
  for (const name of ["other", "pushy"]) {
    const from = c.msgs.length;
    c.send({ type: "player", name, pid: P });
    c.send({ type: "leaderboard", pid: P, all: true });
    const player = await c.until((m) => m.type === "player", from), lb = await c.until((m) => m.type === "leaderboard", from);
    for (const reply of [player, lb]) assert.doesNotMatch(JSON.stringify(reply), /"fix"|"quits"|"before"|"after"|1118|1113/);
  }
});

test("popup and push carry the same full text, for every kind of person", () => {
  const at = (rating, rank) => ({ rating, rank });
  for (const fix of [{ quits: 1, before: at(1010, 3), after: at(990, 8) }, { quits: 12, before: at(1010, 3), after: at(900, 20) },
    { quits: 0, before: at(1000, 5), after: at(1000, 4) }, { quits: 2, before: null, after: at(985, 9) }, {}]) {
    const popup = fixHtml(fix).replace(/<svg[^]*?<\/svg>/g, "").replace(/<[^>]*>/g, "").replace(/\s+/g, " ");
    const push = NOTICE.body(fix);
    assert.ok(popup.includes(NOTICE.title));
    assert.doesNotMatch(push + popup, /undefined|null|NaN/);
    for (const text of [SORRY.bug, SORRY.effect(fix), SORRY.count(fix), SORRY.close, SORRY.crate]) {
      assert.ok(popup.includes(text), "popup lacks: " + text);
      assert.ok(push.includes(text), "push lacks: " + text);
    }
    const rows = [...push.matchAll(/^(Rating|Leaderboard place): (.*)$/gm)];
    assert.equal(rows.length, fix.after ? 2 : 0);
    for (const [, name, value] of rows) assert.ok(popup.includes(value + name), "popup lacks: " + name + " " + value);
  }
  assert.match(fixHtml({ quits: 0, before: at(1000, 5), after: at(1000, 4) }), /You never did this/);
});

// ---- the backfill script, as run ----
const script = fileURLToPath(new URL("../scripts/backfill-quits.js", import.meta.url));
const ME = "qa-back-pid-000001", ONLY_LOCKER = "qa-lock-pid-000001", ONLY_MATCH = "qa-mtch-pid-000001", GONE = "deleted:qa-gone";
function stateDir() {
  const dir = tmp(), M = 60_000, t0 = day(20, 12);
  const results = [{ type: "season", n: 2, t: day(8, 1) }, match(ME, t0), { type: "bio", id: ME, bio: 'says "type":"match" \u2660' }, match(ME, t0 + 20 * M), match(ONLY_MATCH, t0 + 21 * M), match(GONE, t0 + 22 * M)];
  const hand = (id, t, scores) => ({ id, code: "AAAA", t, hand: 1, numPlayers: 4, target: 6, names: ["me", `${B} #2`, `${B} #3`, `${B} #4`], pids: [ME, null, null, null], record: { numDecks: 1 }, scores });
  writeFileSync(join(dir, "results.jsonl"), jsonl(results));
  writeFileSync(join(dir, "games.jsonl"), jsonl([hand("g1", t0 + 10 * M, [0, 2, 1, 0])]));
  // ONLY_LOCKER never finished a match; GONE's locker is still in the file.
  writeFileSync(join(dir, "lockers.jsonl"), jsonl([{ type: "crate", id: ME, tier: "common", t: 1 }, { type: "xp", id: ONLY_LOCKER, season: "2026-12", xp: 5, t: 1 }, { type: "crate", id: GONE, tier: "rare", t: 1 }]));
  writeFileSync(join(dir, "restarts"), `${Math.floor((t0 + 600 * M) / 1000)}\n\n`);
  return { dir, file: join(dir, "results.jsonl"), lockers: join(dir, "lockers.jsonl") };
}
const run = (dir, ...more) => execFileSync(process.execPath, [script, dir, join(dir, "restarts"), ...more], { encoding: "utf8", stdio: "pipe" });
const epics = (file) => lines(file).map((x) => JSON.parse(x)).filter((x) => x.gift === "solo-quit").map((x) => `${x.tier} ${x.id}`).sort();
const everyone = [ME, ONLY_LOCKER, ONLY_MATCH].map((id) => `epic ${id}`).sort();

test("backfill as run: a dry run writes nothing; --write keeps every old line, adds the quit and one epic crate each; a second run refuses", () => {
  const { dir, file, lockers } = stateDir(), before = [file, lockers].map((f) => readFileSync(f, "utf8"));
  const old = lines(file), oldLockers = lines(lockers);
  const dry = run(dir);
  assert.match(dry, /1 quits by 1 people/);
  assert.match(dry, /3 epic crates/);
  assert.doesNotMatch(dry, new RegExp(ME)); // no pid in the report
  assert.deepEqual([file, lockers].map((f) => readFileSync(f, "utf8")), before);
  run(dir, "--write");
  const now = lines(file), added = now.filter((s) => !old.includes(s)).map((s) => JSON.parse(s));
  assert.deepEqual(now.filter((s) => old.includes(s)), old);
  const quit = added.filter((x) => x.type === "match");
  assert.deepEqual(quit.map((x) => [x.backfill, x.lost, x.players[0].id]), [["quit", [0], ME]]);
  assert.equal(now.indexOf(JSON.stringify(quit[0])), 3); // before the later match
  const mine = added.find((x) => x.type === "fix" && x.id === ME);
  assert.equal(mine.quits, 1);
  assert.deepEqual(openLeaderboard(file, [], {}, 2, () => day(26, 12)).fixOf(ME).after, mine.after);
  assert.deepEqual(lines(lockers).slice(0, oldLockers.length), oldLockers);
  assert.deepEqual(epics(lockers), everyone);
  const written = [file, lockers].map((f) => readFileSync(f, "utf8"));
  assert.throws(() => run(dir, "--write"), /already backfilled/);
  assert.deepEqual([file, lockers].map((f) => readFileSync(f, "utf8")), written);
});

test("backfill stopped between its two writes: the rerun adds the quit and no second crate; old gifts still arrive", async () => {
  const { dir, file, lockers } = stateDir(), original = readFileSync(file, "utf8");
  run(dir, "--write");
  writeFileSync(file, original); // lockers written, results not
  run(dir, "--write");
  assert.deepEqual(epics(lockers), everyone);
  assert.equal(lines(file).filter((s) => s.includes('"backfill":"quit"')).length, 1);
  const gift = { key: "xmas-s1", crates: ["common", "rare", "epic"], title: "gift", message: "thanks" };
  const { s } = await server({ resultsFile: file, lockerFile: lockers, gift, now: () => day(26, 12), crateRandom: () => 0 });
  const c = await client(s.port);
  c.send({ type: "locker", pid: ONLY_MATCH });
  const got = await c.until((m) => m.type === "locker");
  assert.deepEqual(got.gift.crates, ["common", "rare", "epic"]);
  assert.equal(got.crates.epic, 2); // the gift's and the apology's
});

test("backfill: someone whose only match is the one they quit, with no locker yet, gets the crate and so the apology", async () => {
  const { dir, file, lockers } = stateDir(), QUITTER = "qa-quit-pid-000001", games = join(dir, "games.jsonl");
  const [hand] = lines(games).map((x) => JSON.parse(x));
  writeFileSync(games, jsonl([hand, { ...hand, id: "g2", t: hand.t + 1, pids: [QUITTER, null, null, null] }]));
  run(dir, "--write");
  assert.ok(lines(file).some((x) => x.includes('"type":"fix"') && x.includes(QUITTER)), "their rating and place were changed");
  assert.ok(epics(lockers).includes(`epic ${QUITTER}`), "no crate, and without one profile.fix is null: no popup, no push");
  // What the server then does with those files: the popup's data, and the push to a phone that signed up.
  writeFileSync(file, readFileSync(file, "utf8") + jsonl([{ type: "push", id: QUITTER, token: "ab".repeat(32), on: true, t: 1 }]));
  const sent = [];
  const { s } = await server({ resultsFile: file, lockerFile: lockers, now: () => day(26, 18), notice: NOTICE, push: async (token, m) => (sent.push(m), "ok") });
  const c = await client(s.port);
  c.send({ type: "profile", pid: QUITTER });
  assert.equal((await c.until((m) => m.type === "profile")).fix?.quits, 1);
  s.remindCrates();
  for (let i = 0; i < 400 && !sent.length; i++) await sleep(5);
  assert.deepEqual(sent.map((m) => m.title), [NOTICE.title]);
  assert.match(sent[0].body, /Rating:/);
});
