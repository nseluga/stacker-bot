// QA edge cases for wild-card fragments: any crate item repeats for FRAGMENTS, craft unlocks any LOOT item for
// CRAFT_COST, refuses free / pass-exclusive / keepsake / junk ids, over the wire too; Tired eyes render and are wearable.
import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync } from "node:fs";
import { register } from "node:module";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { CRAFT_COST, DEFAULT_LOOK, FRAGMENTS, ITEMS, LOOT, CRATES, cleanLook, craftable, rollCrate } from "../client/cosmetics.js";
import { startServer } from "../server/index.js";
import { openLocker } from "../server/locker.js";

register("./qa-ui-hooks.mjs", import.meta.url);
const { avatarSvg } = await import("../client/avatars.js");

const PID = "wildcard-pid-0001";
const servers = [];
const dir = () => mkdtempSync(path.join(tmpdir(), "wc-"));
after(() => Promise.all(servers.map((s) => s.close())));
const giveFrags = (file, frags) => writeFileSync(file, JSON.stringify({ type: "open", id: PID, tier: "common", items: [], frags }) + "\n", { flag: "a" });

test("craftable: exactly the crate loot; never free, pass exclusive, keepsake, deck-theme leftovers or junk", () => {
  for (const it of LOOT) assert.ok(craftable(it.id), it.id);
  for (const it of ITEMS.values()) if (!LOOT.includes(it)) assert.equal(craftable(it.id), false, it.id);
  for (const id of ["eyes:dots", "hat:frostcrown", "base:bug", "", "constructor", "__proto__", "toString", "eyes:", "eyes:nope", "deck:animals:9"]) assert.equal(craftable(id), false, id);
  for (const bad of [undefined, null, 5, {}, [], ["eyes:tired"]]) assert.equal(craftable(bad), false, String(bad));
  assert.equal(craftable("eyes:tired"), true);
});

test("craft: every LOOT item costs exactly CRAFT_COST[rarity]: one fragment short refuses, exact buys, balance hits 0", () => {
  for (const it of LOOT) {
    const file = path.join(dir(), "l.jsonl");
    giveFrags(file, CRAFT_COST[it.rarity] - 1);
    let lk = openLocker(file);
    assert.equal(lk.craft(PID, it.id).error, "not enough fragments", it.id);
    assert.equal(lk.get(PID).frags, CRAFT_COST[it.rarity] - 1, "a refusal spends nothing");
    assert.ok(!lk.get(PID).owned.includes(it.id));
    giveFrags(file, 1);
    lk = openLocker(file);
    assert.deepEqual(lk.craft(PID, it.id), { item: it.id });
    assert.equal(lk.get(PID).frags, 0, it.id);
    assert.ok(lk.get(PID).owned.includes(it.id));
    assert.equal(lk.craft(PID, it.id).error, "already yours");
  }
  assert.deepEqual(CRAFT_COST, { common: 20, rare: 40, epic: 100, legendary: 240 });
  assert.deepEqual(FRAGMENTS, { common: 10, rare: 20, epic: 50, legendary: 120 }); // half of CRAFT_COST
});

test("craft: refusals even with a fortune; junk payloads never throw and never spend", () => {
  const file = path.join(dir(), "l.jsonl");
  giveFrags(file, 100000);
  const lk = openLocker(file);
  for (const id of ["eyes:dots", "hat:frostcrown", "base:bug", "constructor", "__proto__", "", "deck:animals:7", undefined, null, 7, {}, ["eyes:tired"]]) {
    assert.equal(lk.craft(PID, id).error, "can't be unlocked with fragments", String(id));
  }
  assert.equal(lk.get(PID).frags, 100000);
});

test("open: every LOOT item can drop new (0 frags) then again (FRAGMENTS[rarity]); crates never give free/exclusive items", () => {
  const order = ["common", "rare", "epic", "legendary"], odds = CRATES.rare.odds;
  const lk = openLocker(path.join(dir(), "l.jsonl"));
  for (const it of LOOT) {
    const pool = LOOT.filter((x) => x.rarity === it.rarity), at = pool.indexOf(it);
    const before = order.slice(0, order.indexOf(it.rarity)).reduce((n, r) => n + odds[r], 0);
    let k = 0; // first draw picks the rarity band, second the index in its pool
    const r = () => (k++ % 2 ? (at + 0.5) / pool.length : (before + odds[it.rarity] / 2) / 100);
    lk.grant(PID, "rare"); lk.grant(PID, "rare");
    const a = lk.open(PID, "rare", r); k = 0;
    const b = lk.open(PID, "rare", r);
    assert.deepEqual(a, { items: [it.id], frags: 0 }, it.id);
    assert.deepEqual(b, { items: [it.id], frags: FRAGMENTS[it.rarity] }, it.id);
  }
  let seed = 7;
  const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const owned = new Set(LOOT.map((x) => x.id)), kinds = new Set();
  for (let i = 0; i < 4000; i++) for (const id of rollCrate("legendary", owned, rand)) { const it = ITEMS.get(id); assert.ok(!it.exclusive && !it.personal && it.rarity !== "free", id); kinds.add(it.kind); }
  assert.ok(kinds.size > 3, `all-owned crates still give many kinds: ${[...kinds]}`);
});

test("ws: craft end to end - unlock tired, refusals, errors, replay across restart", async () => {
  const d = dir(), file = path.join(d, "lockers.jsonl");
  giveFrags(file, 250);
  const s = await startServer({ botDelayMs: 0, models: [], gamesFile: null, resultsFile: path.join(d, "results.jsonl") });
  servers.push(s);
  const ws = new WebSocket(`ws://localhost:${s.port}/ws`), msgs = [];
  ws.on("message", (x) => msgs.push(JSON.parse(x)));
  await new Promise((r) => ws.once("open", r));
  const ask = async (m, t) => { const from = msgs.length; ws.send(JSON.stringify(m)); for (let i = 0; i < 300; i++) { const h = msgs.slice(from).find((x) => x.type === "error" || x.type === t); if (h) return h; await new Promise((r) => setTimeout(r, 10)); } throw new Error("no reply"); };
  for (const item of ["eyes:dots", "hat:frostcrown", "base:bug", "nope", 5, null]) {
    const e = await ask({ type: "craft", pid: PID, item }, "locker");
    assert.deepEqual([e.type, e.message ?? e.error ?? e.text], ["error", "can't be unlocked with fragments"], String(item));
  }
  const ok = await ask({ type: "craft", pid: PID, item: "eyes:tired" }, "locker");
  assert.equal(ok.type, "locker");
  assert.equal(ok.crafted, "eyes:tired");
  assert.ok(ok.owned.includes("eyes:tired"));
  assert.equal(ok.frags, 250 - CRAFT_COST.legendary);
  const again = await ask({ type: "craft", pid: PID, item: "eyes:tired" }, "locker");
  assert.match(JSON.stringify(again), /already yours/);
  const poor = await ask({ type: "craft", pid: PID, item: "eyes:laser" }, "locker");
  assert.match(JSON.stringify(poor), /not enough fragments/);
  const cheap = await ask({ type: "craft", pid: PID, item: "mouth:o" }, "locker"); // 10 left, Common costs 20
  assert.match(JSON.stringify(cheap), /not enough fragments/);
  // wear it
  const worn = await ask({ type: "setLook", pid: PID, look: { ...DEFAULT_LOOK, base: "custom", eyes: "tired" } }, "locker");
  assert.equal(worn.look.eyes, "tired");
  ws.close();
  await s.close(); servers.pop();
  const lk = openLocker(file);
  assert.ok(lk.get(PID).owned.includes("eyes:tired"));
  assert.equal(lk.get(PID).frags, 10);
});

test("tired eyes: in PARTS as Legendary, wearable only when owned, renders distinct from other eyes and on a skin-less look", () => {
  assert.deepEqual([ITEMS.get("eyes:tired")?.name, ITEMS.get("eyes:tired")?.rarity], ["Tired", "legendary"]);
  const look = { ...DEFAULT_LOOK, base: "custom", eyes: "tired" };
  assert.equal(cleanLook(look, new Set()).eyes === "tired", false, "not owned: falls back");
  assert.equal(cleanLook(look, new Set(["eyes:tired"])).eyes, "tired");
  const svg = avatarSvg(look), others = ["none", "dots", "laser", "sleepy", "stars"].map((e) => avatarSvg({ ...look, eyes: e }));
  assert.ok(svg.startsWith("<svg") && svg.includes("</svg>"));
  assert.ok(!/undefined|NaN|\[object/.test(svg), "no broken numbers in the markup");
  for (const o of others) assert.notEqual(svg, o);
  assert.equal((svg.match(/<svg/g) ?? []).length, 1);
  assert.equal((svg.match(/<path/g) ?? []).length > (others[1].match(/<path/g) ?? []).length, true);
});
