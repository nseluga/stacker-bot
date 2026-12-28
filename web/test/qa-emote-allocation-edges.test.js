// QA edge cases for emote/background allocation: Season-1 cutoff at the Pacific midnight boundary, replay across a
// restart, nothing written for kept items, locked phrases refused over the wire, renamed phrase, removed pictures.
import assert from "node:assert/strict";
import { appendFileSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { EMOTES, ITEMS, KEPT, LOOT, RARITIES } from "../client/cosmetics.js";
import { CUSTOM, PHRASES } from "../client/emote.js";
import { startServer } from "../server/index.js";
import { openLeaderboard } from "../server/leaderboard.js";
import { existsSync } from "node:fs";

const servers = [];
const dir = () => mkdtempSync(path.join(tmpdir(), "emqa-"));
const boot = async (o = {}) => { const s = await startServer({ botDelayMs: 0, models: [], gamesFile: null, ...o }); servers.push(s); return s; };
after(() => Promise.all(servers.map((s) => s.close())));
async function client(server) {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  const msgs = [];
  ws.on("message", (d) => msgs.push(JSON.parse(d)));
  await new Promise((r) => ws.once("open", r));
  const c = { msgs, send: (m) => ws.send(JSON.stringify(m)), close: () => ws.close() };
  c.until = async (f, from = 0) => { for (let i = 0; i < 400; i++) { const h = msgs.slice(from).find(f); if (h) return h; await new Promise((r) => setTimeout(r, 10)); } throw new Error("timeout"); };
  c.ask = (m, t) => { const from = msgs.length; c.send(m); return c.until((x) => x.type === "error" || x.type === t, from); };
  return c;
}
const PT = (s) => Date.parse(s);

test("season-1 cutoff: named 23:59:59 Pacific Dec 31 is kept, named at 00:00:00 Jan 1 is not, even with no hourly roll", async () => {
  let t = PT("2026-12-20T12:00:00-08:00");
  const dirp = dir(), resultsFile = path.join(dirp, "results.jsonl");
  const s = await boot({ resultsFile, now: () => t });
  const c = await client(s);
  const LATE = "late-dec-pid-0001", JAN = "jan-first-pid-001", BEFORE = "mid-dec-pid-00001";
  assert.equal((await c.ask({ type: "rename", pid: BEFORE, name: "Mid" }, "profile")).type, "profile");
  t = PT("2026-12-31T23:59:59-08:00");
  assert.equal((await c.ask({ type: "rename", pid: LATE, name: "LateDec" }, "profile")).type, "profile");
  t = PT("2027-01-01T00:00:00-08:00"); // exactly the end; the hourly timer has not run
  assert.equal((await c.ask({ type: "rename", pid: JAN, name: "JanFirst" }, "profile")).type, "profile");
  const own = async (pid) => (await c.ask({ type: "locker", pid }, "locker")).owned;
  for (const id of KEPT) { assert.ok((await own(BEFORE)).includes(id), "before " + id); assert.ok((await own(LATE)).includes(id), "late " + id); assert.ok(!(await own(JAN)).includes(id), "jan " + id); }
  // nothing about KEPT is written anywhere
  const lockers = path.join(dirp, "lockers.jsonl");
  const txt = existsSync(lockers) ? readFileSync(lockers, "utf8") : "";
  assert.ok(!/beech|rooftop|drop-sack/.test(txt), "no kept line is written: " + txt);
  // restart on the same files, clock at March 2027: derived again, same answer
  await s.close(); servers.splice(servers.indexOf(s), 1);
  t = PT("2027-03-05T12:00:00-08:00");
  const s2 = await boot({ resultsFile, now: () => t });
  const c2 = await client(s2);
  const own2 = async (pid) => (await c2.ask({ type: "locker", pid }, "locker")).owned;
  assert.ok((await own2(LATE)).includes("bg:rooftop"));
  assert.ok(!(await own2(JAN)).includes("bg:rooftop"));
  // a season-1 account renamed in a later season is still kept (first name decides)
  assert.equal((await c2.ask({ type: "rename", pid: LATE, name: "LateDec2" }, "profile")).type, "profile");
  assert.ok((await own2(LATE)).includes("emote:beech"));
  // a newcomer can never become kept by renaming
  assert.equal((await c2.ask({ type: "rename", pid: JAN, name: "JanFirst2" }, "profile")).type, "profile");
  assert.ok(!(await own2(JAN)).includes("emote:beech"));
  c.close(); c2.close();
});

test("leaderboard.namedBy: legacy file with names before any season line counts as season 1; names after a season-3 line do not; unnamed/odd ids are false", () => {
  const f = path.join(dir(), "r.jsonl");
  writeFileSync(f, [{ type: "name", name: "Legacy", id: "legacy-id-0001" }, { type: "season", n: 2, t: 1 }, { type: "name", name: "Two", id: "two-id-000001" }, { type: "season", n: 3, t: 2 }, { type: "name", name: "Three", id: "three-id-00001" }].map((x) => JSON.stringify(x)).join("\n") + "\n");
  const b = openLeaderboard(f, [], {}, 2, () => 0);
  assert.ok(b.namedBy("legacy-id-0001", 2)); assert.ok(b.namedBy("two-id-000001", 2)); assert.ok(!b.namedBy("three-id-00001", 2));
  assert.ok(b.namedBy("three-id-00001", 3));
  for (const x of [undefined, null, "", "nobody", 5, "__proto__", "constructor"]) assert.ok(!b.namedBy(x, 2), String(x));
});

test("over the wire: a newcomer is refused every locked phrase and the picture; free phrases pass; Go high is relayed as Lay it down; a kept account sends all; removed pictures are plain text", async () => {
  const resultsFile = path.join(dir(), "r.jsonl");
  const lockerFile = path.join(dir(), "l.jsonl");
  const OLD = "wire-old-pid-0001", NEW = "wire-new-pid-0001";
  writeFileSync(resultsFile, [{ type: "season", n: 2, t: PT("2026-12-01T00:00:00-08:00") }, { type: "name", name: "OldAcct", id: OLD }, { type: "season", n: 3, t: Date.now() }].map((x) => JSON.stringify(x)).join("\n") + "\n");
  const s = await boot({ resultsFile, lockerFile });
  const [o, n] = [await client(s), await client(s)];
  assert.equal((await n.ask({ type: "rename", pid: NEW, name: "Newbie" }, "profile")).type, "profile");
  assert.equal((await o.ask({ type: "rename", pid: OLD, name: "OldAcct" }, "profile")).type, "profile"); // season-3 name; first name was season 2
  o.send({ type: "create", name: "OldAcct", pid: OLD, numPlayers: 3, target: 1 });
  const { code } = await o.until((m) => m.type === "joined");
  n.send({ type: "join", code, name: "Newbie", pid: NEW });
  await n.until((m) => m.type === "joined");
  const tick = () => new Promise((r) => setTimeout(r, 1050));
  const errs = (c) => c.msgs.filter((m) => m.type === "error").map((m) => m.message);
  for (const e of ["beech", "chajo", "cyp", "water", "nudie watch", "drop-sack"]) {
    const before = errs(n).length;
    n.send({ type: "emote", emoji: e });
    await n.until((m) => m.type === "error" && errs(n).length > before);
    assert.equal(errs(n).at(-1), "unlock that emote in your Locker first", e);
  }
  assert.ok(!o.msgs.some((m) => m.type === "emote"), "nothing relayed for refused emotes");
  // refused emotes do not consume the one-a-second slot, and free ones pass
  const relayed = (c, e) => c.msgs.find((m) => m.type === "emote" && m.emoji === e);
  n.send({ type: "emote", emoji: "Keep it calm" }); await o.until((m) => m.emoji === "Keep it calm"); await tick();
  n.send({ type: "emote", emoji: "not calm enough" }); await o.until((m) => m.emoji === "not calm enough"); await tick();
  n.send({ type: "emote", emoji: "Go high" }); await o.until((m) => m.emoji === "Lay it down");
  assert.ok(!relayed(o, "Go high"), "the old name never goes out"); await tick();
  // removed pictures are no longer tokens: they travel as typed text (masked/trimmed), never as a picture
  assert.ok(!Object.keys(CUSTOM).some((k) => ["mic-drop", "salt", "big-brain"].includes(k)));
  n.send({ type: "emote", emoji: "mic-drop" }); await o.until((m) => m.emoji === "mic-drop"); await tick();
  // the kept account sends every kept phrase and picture
  for (const e of ["beech", "chajo", "cyp", "water", "nudie watch", "drop-sack"]) { o.send({ type: "emote", emoji: e }); await n.until((m) => m.type === "emote" && m.seat === 0 && m.emoji === e); await tick(); }
  o.close(); n.close();
});

test("lock bypass probe: a padded locked phrase sent raw (client trims, server does not) must not reach the table", async () => {
  const resultsFile = path.join(dir(), "r.jsonl");
  writeFileSync(resultsFile, JSON.stringify({ type: "season", n: 3, t: Date.now() }) + "\n");
  const s = await boot({ resultsFile, lockerFile: path.join(dir(), "l.jsonl") });
  const a = await client(s), b = await client(s);
  const A = "probe-pid-aaaa01", B = "probe-pid-bbbb01";
  await a.ask({ type: "rename", pid: A, name: "ProbeA" }, "profile"); await b.ask({ type: "rename", pid: B, name: "ProbeB" }, "profile");
  a.send({ type: "create", name: "ProbeA", pid: A, numPlayers: 3, target: 1 });
  const { code } = await a.until((m) => m.type === "joined");
  b.send({ type: "join", code, name: "ProbeB", pid: B }); await b.until((m) => m.type === "joined");
  const got = [];
  for (const sneaky of [" beech", "drop-sack ", " cyp"]) {
    const from = a.msgs.length;
    b.send({ type: "emote", emoji: sneaky });
    await new Promise((r) => setTimeout(r, 1100));
    got.push(...a.msgs.slice(from).filter((m) => m.type === "emote").map((m) => m.emoji));
  }
  assert.deepEqual(got.filter((e) => PHRASES.includes(e) || Object.hasOwn(CUSTOM, e)), [], `locked tokens got through as: ${JSON.stringify(got)}`);
  a.close(); b.close();
});

test("catalog: removed pictures gone everywhere; rarities valid; every non-free item is crate loot or pass-exclusive (unlockable); KEPT items are all non-free", () => {
  for (const id of ["emote:mic-drop", "emote:salt", "emote:big-brain"]) assert.ok(!ITEMS.has(id), id);
  for (const f of ["mic-drop", "salt", "big-brain"]) assert.ok(!existsSync(new URL(`../client/emotes/${f}.svg`, import.meta.url)), f);
  assert.ok(existsSync(new URL("../client/emotes/drop-sack.svg", import.meta.url)));
  assert.deepEqual(Object.keys(CUSTOM), ["drop-sack", "shaka", "shave ice"]);
  for (const [, , r] of EMOTES) assert.ok(r === "free" || RARITIES.includes(r));
  assert.deepEqual(PHRASES.slice().sort(), EMOTES.filter(([k]) => !CUSTOM[k]).map(([k]) => k).sort(), "every phrase is an item and vice versa");
  assert.ok(!PHRASES.includes("Go high"));
  const loot = new Set(LOOT.map((i) => i.id));
  const unreachable = [...ITEMS.values()].filter((it) => it.rarity !== "free" && !it.exclusive && !it.personal && !it.from && !loot.has(it.id)).map((i) => i.id);
  assert.deepEqual(unreachable, [], "non-free, non-exclusive items missing from crate loot");
  for (const id of KEPT) assert.ok(ITEMS.has(id) && ITEMS.get(id).rarity !== "free", id);
  for (const id of ["bg:patio", "emote:Keep it calm", "emote:Lay it down", "emote:not calm enough"]) assert.equal(ITEMS.get(id).rarity, "free", id);
});
