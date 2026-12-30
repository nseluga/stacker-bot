// The smaller free set: yes king, Wide, Grin, Blush and Side part are locked (accounts named by the end of server
// season 2 keep them), and yes king, beech, cyp, chajo, water and four scenes are re-tiered.
import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { CRAFT_COST, DEFAULT_LOOK, ITEMS, KEPT, LOOT, cleanLook, reelItems, rollCrate, seeded } from "../client/cosmetics.js";
import { startServer } from "../server/index.js";

const NEWLY = ["emote:yes king", "eyes:wide", "mouth:grin", "face:blush", "hair:part"];
const PARTS_LOOK = { ...DEFAULT_LOOK, base: "custom", eyes: "wide", mouth: "grin", face: "blush", hair: "part" };
const LOCKED = "unlock that emote in your Locker first";

const servers = [];
const tmp = () => path.join(mkdtempSync(path.join(tmpdir(), "freeset-")), "r.jsonl");
const boot = async (o) => { const s = await startServer({ botDelayMs: 0, models: [], gamesFile: null, ...o }); servers.push(s); return s; };
after(() => Promise.all(servers.map((s) => s.close())));
async function client(server) {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  const msgs = [];
  ws.on("message", (d) => msgs.push(JSON.parse(d)));
  await new Promise((r) => ws.once("open", r));
  const ask = async (m, t) => {
    const from = msgs.length;
    ws.send(JSON.stringify(m));
    for (let i = 0; i < 400; i++) {
      const hit = msgs.slice(from).find((x) => x.type === "error" || x.type === t);
      if (hit) return hit;
      await new Promise((r) => setTimeout(r, 10));
    }
    throw new Error("no reply " + JSON.stringify(m));
  };
  return { ask, close: () => ws.close() };
}
const at = (iso) => Date.parse(iso);
const parts = (l) => [l.eyes, l.mouth, l.face, l.hair];

test("catalog: exact rarities, and the exact free set of every slot that changed", () => {
  const want = { "emote:yes king": "epic", "emote:beech": "rare", "emote:cyp": "rare", "emote:chajo": "epic", "emote:water": "epic", "emote:guau": "epic", "emote:I hate you stackerbot": "common",
    "bg:beach": "epic", "bg:alpine": "epic", "bg:rooftop": "rare", "bg:moon": "rare",
    "eyes:wide": "common", "mouth:grin": "common", "face:blush": "common", "hair:part": "common" };
  for (const [id, r] of Object.entries(want)) assert.equal(ITEMS.get(id).rarity, r, id);
  const free = (p) => [...ITEMS.keys()].filter((id) => id.startsWith(p) && ITEMS.get(id).rarity === "free").map((id) => id.slice(p.length)).sort();
  assert.deepEqual(free("emote:"), ["Keep it calm", "Lay it down", "not calm enough"]);
  assert.deepEqual(free("eyes:"), ["dots", "happy", "none"]);
  assert.deepEqual(free("mouth:"), ["flat", "none", "smile"]);
  assert.deepEqual(free("face:"), ["none"]);
  assert.deepEqual(free("hair:"), ["long", "none", "short"]);
  assert.deepEqual(free("bg:"), ["dark", "light", "patio"]);
  for (const id of NEWLY) assert.ok(KEPT.has(id) && LOOT.some((it) => it.id === id), id);
});

test("cleanLook drops the locked parts for someone without them, keeps them for someone with them", () => {
  assert.deepEqual(parts(cleanLook(PARTS_LOOK)), ["dots", "smile", "none", "short"]);
  assert.deepEqual(parts(cleanLook(PARTS_LOOK, KEPT)), ["wide", "grin", "blush", "part"]);
});

test("crates and reel: each newly locked item can be rolled; the reel never shows a free item", () => {
  const rand = seeded(7), seen = new Set();
  for (let i = 0; i < 20000; i++) seen.add(rollCrate("epic", new Set(), rand)[0]);
  for (const id of NEWLY) assert.ok(seen.has(id), id);
  for (let s = 0; s < 100; s++) for (const id of reelItems("common", 49, seeded(s))) assert.notEqual(ITEMS.get(id).rarity, "free", id);
});

// The boundary is midnight Pacific on Jan 1 2027, with the server running across it.
test("named at Dec 31 23:59:59.999 PT keeps everything and can wear and send it; named at Jan 1 00:00 cannot; both survive a restart", async () => {
  let t = at("2026-12-20T12:00:00-08:00");
  const results = tmp(), now = () => t;
  let s = await boot({ resultsFile: results, now });
  const c = await client(s);
  const OLD = "freeset-old-pid1", NEW = "freeset-new-pid1";
  t = at("2026-12-31T23:59:59.999-08:00");
  assert.equal((await c.ask({ type: "rename", pid: OLD, name: "Lastsecond" }, "profile")).type, "profile");
  t = at("2027-01-01T00:00:00-08:00");
  assert.equal((await c.ask({ type: "rename", pid: NEW, name: "Firstsecond" }, "profile")).type, "profile");

  const old = await c.ask({ type: "locker", pid: OLD }, "locker"), fresh = await c.ask({ type: "locker", pid: NEW }, "locker");
  for (const id of NEWLY) assert.ok(old.owned.includes(id) && !fresh.owned.includes(id), id);
  assert.deepEqual(parts((await c.ask({ type: "setLook", pid: OLD, look: PARTS_LOOK }, "locker")).look), ["wide", "grin", "blush", "part"]);
  assert.deepEqual(parts((await c.ask({ type: "setLook", pid: NEW, look: PARTS_LOOK }, "locker")).look), ["dots", "smile", "none", "short"]);

  // At a table. (A new season: the old account picks its name again, and still keeps the items.)
  for (const [pid, name] of [[OLD, "Lastsecond"], [NEW, "Firstsecond"]]) {
    const p = await client(s);
    if (pid === OLD) assert.equal((await p.ask({ type: "rename", pid, name }, "profile")).type, "profile");
    assert.equal((await p.ask({ type: "create", name, pid, numPlayers: 4 }, "joined")).type, "joined");
    if (pid === OLD) assert.equal((await p.ask({ type: "emote", emoji: "yes king" }, "emote")).emoji, "yes king");
    else for (const emoji of ["yes king", "  yes king  "]) assert.equal((await p.ask({ type: "emote", emoji }, "emote")).message, LOCKED, emoji);
    p.close();
  }
  c.close();

  await s.close();
  servers.splice(servers.indexOf(s), 1);
  s = await boot({ resultsFile: results, now });
  const d = await client(s);
  assert.deepEqual(parts((await d.ask({ type: "locker", pid: OLD }, "locker")).look), ["wide", "grin", "blush", "part"]);
  assert.deepEqual(parts((await d.ask({ type: "locker", pid: NEW }, "locker")).look), ["dots", "smile", "none", "short"]);
  d.close();
});

test("a season 1 account (named before the season 2 line) keeps them too", async () => {
  const results = tmp();
  writeFileSync(results, JSON.stringify({ type: "name", id: "freeset-s1-pid01", name: "Firstgen" }) + "\n");
  const c = await client(await boot({ resultsFile: results, now: () => at("2027-03-01T12:00:00-08:00") }));
  const lk = await c.ask({ type: "locker", pid: "freeset-s1-pid01" }, "locker");
  for (const id of NEWLY) assert.ok(lk.owned.includes(id), id);
  c.close();
});

test("in December a pid holds them only once it has picked a name", async () => {
  const c = await client(await boot({ resultsFile: tmp(), now: () => at("2026-12-23T12:00:00-08:00") }));
  const pid = "freeset-late-pid";
  const before = await c.ask({ type: "locker", pid }, "locker");
  for (const id of NEWLY) assert.ok(!before.owned.includes(id), id);
  await c.ask({ type: "rename", pid, name: "Latenamer" }, "profile");
  const after_ = await c.ask({ type: "locker", pid }, "locker");
  for (const id of NEWLY) assert.ok(after_.owned.includes(id), id);
  c.close();
});

test("a newcomer unlocks them with fragments at their rarity's cost, then can wear them", async () => {
  const results = tmp(), lockerFile = tmp(), pid = "freeset-craft-pid";
  writeFileSync(lockerFile, JSON.stringify({ type: "open", id: pid, tier: "common", items: [], frags: CRAFT_COST.epic + CRAFT_COST.common }) + "\n");
  const c = await client(await boot({ resultsFile: results, lockerFile, now: () => at("2026-12-23T12:00:00-08:00") }));
  assert.equal((await c.ask({ type: "craft", pid, item: "emote:yes king" }, "locker")).crafted, "emote:yes king");
  const got = await c.ask({ type: "craft", pid, item: "eyes:wide" }, "locker");
  assert.equal(got.frags, 0);
  assert.equal((await c.ask({ type: "setLook", pid, look: PARTS_LOOK }, "locker")).look.eyes, "wide");
  c.close();
});
