// QA edges for Stacked (PROTOCOL.md, "Stacked"): what leaves the server, bad input, the one crate, the phone notice.
import assert from "node:assert/strict";
import { appendFileSync, existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { startServer } from "../server/index.js";

const c = (rank, suit = 0) => rank * 8 + suit * 2 + 1;
const jsonl = (list) => list.map((l) => JSON.stringify(l)).join("\n") + "\n";
const DEC = Date.UTC(2026, 11, 1, 8), JAN = Date.UTC(2027, 0, 1, 8), FEB = Date.UTC(2027, 1, 1, 8);
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const until = async (f) => { for (let i = 0; i < 400; i++) { if (await f()) return; await wait(25); } assert.fail("never happened"); };

const NAMES = { "pid-zed-secret": "Zed Quill", "pid-yan-secret": "Yannick", "pid-new-secret": "Newt", "pid-cas-secret": "Casey" };
const [ZED, YAN, NEW, CAS] = Object.keys(NAMES), GONE = "deleted:abcdefgh";
const win = [[2, 2, 0, 0], [4, 4, 0, 0], [6, 4, 0, 0]];
const game = (id, t, pids) => win.map((after, i) => ({
  id, code: "AAAA", t: t + i, numPlayers: 4, target: 6, hand: i + 1, names: pids.map((p) => NAMES[p] ?? "Robo"), pids,
  points: after.map((x, j) => x - (win[i - 1]?.[j] ?? 0)), scores: after,
  record: { numPlayers: 4, numDecks: 1, hands: [[c(12)], [c(2), c(7)], [c(3), c(8)], [c(4), c(9)]], aside: [], start: { turn: 0, openingCard: null }, history: [{ seat: 0, action: [c(12)] }] },
}));
const match = (t, pids, rated = true) => ({ type: "match", t, rated, numPlayers: 4, target: 6, players: pids.map((id, i) => ({ id: id ?? `bot:${i}`, name: "x", bot: !id })), scores: win.at(-1) });

const dirs = [], servers = [];
after(async () => { await Promise.all(servers.map((s) => s.close().catch(() => {}))); dirs.forEach((d) => rmSync(d, { recursive: true, force: true })); });

// Zed, Yannick and a deleted account: 6 ranked together. Newt: 2 matches. Casey: 6 casual matches, none ranked.
function season() {
  const dir = mkdtempSync(path.join(tmpdir(), "qa-stacked-"));
  dirs.push(dir);
  const tables = [...Array(6).fill([[ZED, YAN, GONE, null], true]), ...Array(2).fill([[NEW, null, null, null], true]), ...Array(6).fill([[CAS, null, null, null], false])];
  writeFileSync(path.join(dir, "results.jsonl"), jsonl([{ type: "season", n: 2, t: DEC }, ...Object.entries(NAMES).map(([id, name]) => ({ type: "name", name, id })),
    ...tables.map(([p, rated], i) => match(DEC + i * 1000, p, rated))]));
  writeFileSync(path.join(dir, "games.jsonl"), jsonl(tables.flatMap(([p], i) => game(`g${i}`, DEC + i * 1000, p))) + '{"id":"torn","t":'); // a crash mid-write
  return dir;
}
const boot = async (dir, clock, extra = {}) => {
  // crateRandom 0: the day's free crate is always Common, so the Epic count is the recap's alone.
  const s = await startServer({ botDelayMs: 0, models: [], rulers: {}, gift: null, crateRandom: () => 0, resultsFile: path.join(dir, "results.jsonl"), gamesFile: path.join(dir, "games.jsonl"), now: () => clock.t, ...extra });
  servers.push(s);
  return s;
};
const connect = async (s) => {
  const ws = new WebSocket(`ws://localhost:${s.port}/ws`);
  await new Promise((r) => ws.once("open", r));
  ws.ask = (m, type) => new Promise((resolve) => {
    const on = (d) => { const x = JSON.parse(d); if (x.type === type || x.type === "error") ws.off("message", on), resolve(x); };
    ws.on("message", on);
    ws.send(typeof m === "string" ? m : JSON.stringify(m));
  });
  return ws;
};
const ready = (ws, pid) => until(async () => (await ws.ask({ type: "profile", pid }, "profile")).stacked);

test("no pid ever leaves the server, and a shared link carries nobody else's name", async () => {
  const s = await boot(season(), { t: JAN + 1000 }), ws = await connect(s);
  await ready(ws, ZED);
  for (const pid of [ZED, YAN, NEW, CAS]) {
    const own = await ws.ask({ type: "stacked", pid }, "stacked");
    assert.ok(own.recap, NAMES[pid]);
    assert.ok(!/pid-|deleted:|bot:/.test(JSON.stringify(own)), JSON.stringify(own));
    const shared = await ws.ask({ type: "stacked", pid: "a-stranger-000", code: own.code }, "stacked"), text = JSON.stringify(shared);
    assert.equal(shared.mine, false);
    assert.equal(shared.recap.crate, false);
    assert.equal("code" in shared || "claimed" in shared, false);
    assert.ok(!/pid-|deleted:|bot:/.test(text), text);
    for (const other of Object.values(NAMES)) if (other !== NAMES[pid]) assert.ok(!text.includes(other), `${NAMES[pid]}'s link names ${other}: ${text}`);
  }
});

test("bad and malformed codes and pids fail safely and the server keeps answering", async () => {
  const s = await boot(season(), { t: JAN + 1000 }), ws = await connect(s);
  await ready(ws, ZED);
  for (const code of ["nope", "", "__proto__", "constructor", "toString", "../../etc/passwd", "x".repeat(100000), "%00"]) {
    const r = await ws.ask({ type: "stacked", pid: "a-stranger-000", code }, "stacked");
    assert.deepEqual([r.type, r.recap], ["stacked", null], code.slice(0, 20));
  }
  // A code that is not a string is no code: the asker's own recap (none here), never someone else's.
  for (const code of [7, null, ["x"], { toString: "x" }, true]) assert.equal((await ws.ask({ type: "stacked", pid: "a-stranger-000", code }, "stacked")).recap, null);
  for (const pid of [undefined, null, 7, "", "short77", "x".repeat(65), ["pid-zed-secret"], { length: 12 }]) {
    for (const type of ["stacked", "claimStacked"]) assert.equal((await ws.ask({ type, pid }, type === "stacked" ? "stacked" : "locker")).message, "bad pid", `${type} ${JSON.stringify(pid)}`);
  }
  for (const pid of ["__proto__", "constructor", "hasOwnProperty"]) {
    assert.equal((await ws.ask({ type: "stacked", pid }, "stacked")).recap, null, pid);
    assert.equal((await ws.ask({ type: "claimStacked", pid }, "locker")).stacked, false, pid);
  }
  assert.ok((await ws.ask({ type: "stacked", pid: ZED }, "stacked")).recap);
});

test("the crate: once across two tabs and a restart, never for casual-only, newcomers or a visitor, gone a season later", async () => {
  const dir = season(), clock = { t: JAN - 60000 };
  let s = await boot(dir, clock), a = await connect(s), b = await connect(s);
  assert.equal((await a.ask({ type: "claimStacked", pid: ZED }, "locker")).stacked, false, "before the season ended");
  clock.t = JAN + 1000;
  await ready(a, ZED);
  const own = await a.ask({ type: "stacked", pid: ZED }, "stacked");
  await a.ask({ type: "stacked", pid: "a-stranger-000", code: own.code }, "stacked");
  assert.equal((await a.ask({ type: "claimStacked", pid: "a-stranger-000", code: own.code }, "locker")).stacked, false, "a visitor");
  const both = await Promise.all([a, b].map((ws) => ws.ask({ type: "claimStacked", pid: ZED }, "locker")));
  assert.deepEqual(both.map((r) => r.stacked).sort(), [false, true]);
  assert.equal((await a.ask({ type: "locker", pid: ZED }, "locker")).crates.epic, 1);
  const cas = await a.ask({ type: "stacked", pid: CAS }, "stacked");
  assert.deepEqual([cas.recap.full, cas.recap.crate], [true, false]);
  for (const pid of [CAS, NEW]) assert.equal((await a.ask({ type: "claimStacked", pid }, "locker")).stacked, false, pid);

  await s.close();
  s = await boot(dir, clock); a = await connect(s);
  assert.deepEqual((await a.ask({ type: "profile", pid: ZED }, "profile")).stacked, { season: 2, claimed: true });
  const again = await a.ask({ type: "claimStacked", pid: ZED }, "locker");
  assert.deepEqual([again.stacked, again.crates.epic], [false, 1], "after a restart");
  clock.t = FEB + 1000;
  await until(async () => existsSync(path.join(dir, "recaps-3.json")) || (await a.ask({ type: "ping" }, "pong"), false));
  assert.equal((await a.ask({ type: "claimStacked", pid: YAN }, "locker")).stacked, false, "a season later");
});

test("phone notice: a newcomer gets one; a crate already taken or no recap means none", async () => {
  const sent = [], clock = { t: Date.UTC(2027, 0, 3, 20) };
  const s = await boot(season(), clock, { push: async (token, msg) => (sent.push([token.slice(0, 2), msg.title]), "ok") }), ws = await connect(s);
  await ready(ws, ZED);
  for (const [token, pid] of [["aa", ZED], ["bb", NEW], ["cc", "a-stranger-000"]]) ws.send(JSON.stringify({ type: "pushToken", pid, token: token.repeat(32) }));
  await ws.ask({ type: "claimStacked", pid: ZED }, "locker");
  clock.t = Date.UTC(2027, 0, 5, 2); // 6 pm Pacific on the 4th, the New Year notice over
  s.remindCrates();
  await wait(50);
  assert.deepEqual(sent.filter(([, t]) => /Stacked/.test(t)).map(([k]) => k), ["bb"]);
});
