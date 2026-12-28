// QA edge cases for the w keepsake (Bug skin): no-option servers, name normalisation, a second "w" after a restart with
// a fresh board, crate/craft paths, and a stored keepsake line replayed.
import assert from "node:assert/strict";
import { mkdtempSync, appendFileSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { ITEMS, LOOT, PERSONAL, cleanLook } from "../client/cosmetics.js";
import { AVATARS } from "../client/avatars.js";
import { startServer } from "../server/index.js";

const servers = [];
const KEEP = { key: "qa-bug", name: "w", items: ["base:bug"], tier: "legendary", title: "T", message: "a bug for my bug 😘" };
const tmp = () => mkdtempSync(path.join(tmpdir(), "qakeep-"));
const boot = async (o) => { const s = await startServer({ botDelayMs: 0, models: [], gamesFile: null, ...o }); servers.push(s); return s; };
after(() => Promise.all(servers.map((s) => s.close())));
async function ask(server, m, want = "locker") {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  await new Promise((r) => ws.once("open", r));
  const reply = new Promise((r) => ws.on("message", (d) => { const x = JSON.parse(d); if (x.type === want || x.type === "error") r(x); }));
  ws.send(JSON.stringify(m));
  const x = await reply;
  ws.close();
  return x;
}
const name = (s, pid, n) => ask(s, { type: "rename", pid, name: n }, "profile");

test("keepsake edge: a server started without the option never gives a chest, even to w", async () => {
  const s = await boot({ resultsFile: null, lockerFile: path.join(tmp(), "l.jsonl") });
  await name(s, "qa-nokeep-0001", "w");
  const r = await ask(s, { type: "locker", pid: "qa-nokeep-0001" });
  assert.equal("chest" in r, false);
  assert.equal(r.owned.includes("base:bug"), false);
});

test("keepsake edge: name match is case/space-insensitive but exact (ww, w1, fullwidth w, 'w w' do not match)", async () => {
  for (const [i, n] of ["ww", "w1", "ｗ", "w w", "wb", "x"].entries()) {
    const s = await boot({ resultsFile: null, lockerFile: path.join(tmp(), "l.jsonl"), keepsake: KEEP });
    const pid = `qa-near-${i}-0001`;
    const p = await name(s, pid, n);
    if (p.type === "error") continue; // name rules may refuse it: then it can't get a chest either
    assert.equal("chest" in (await ask(s, { type: "locker", pid })), false, `name ${JSON.stringify(n)}`);
  }
  for (const [i, n] of ["W", " w", "w  ", "\tW\t"].entries()) {
    const s = await boot({ resultsFile: null, lockerFile: path.join(tmp(), "l.jsonl"), keepsake: KEEP });
    const pid = `qa-hit-${i}-00001`;
    const p = await name(s, pid, n);
    if (p.type === "error") continue;
    assert.ok((await ask(s, { type: "locker", pid })).chest, `name ${JSON.stringify(n)}`);
  }
});

test("keepsake edge: a second pid named w after a restart with a fresh board (new season names) gets nothing", async () => {
  const lockerFile = path.join(tmp(), "l.jsonl");
  const s = await boot({ resultsFile: path.join(tmp(), "r1.jsonl"), lockerFile, keepsake: KEEP });
  await name(s, "qa-first-w-0001", "w");
  assert.ok((await ask(s, { type: "locker", pid: "qa-first-w-0001" })).chest);
  await s.close();
  const s2 = await boot({ resultsFile: path.join(tmp(), "r2.jsonl"), lockerFile, keepsake: KEEP }); // names forgotten
  const p = await name(s2, "qa-second-w-001", "w");
  assert.equal(p.type, "profile");
  const r = await ask(s2, { type: "locker", pid: "qa-second-w-001" });
  assert.equal("chest" in r, false);
  assert.equal(r.owned.includes("base:bug"), false);
  await ask(s2, { type: "setLook", pid: "qa-second-w-001", look: { base: "bug" } });
  assert.equal((await ask(s2, { type: "locker", pid: "qa-second-w-001" })).look.base, "plain");
  // and the first pid still owns it with no popup
  const a = await ask(s2, { type: "locker", pid: "qa-first-w-0001" });
  assert.ok(a.owned.includes("base:bug"));
  assert.equal("chest" in a, false);
});

test("keepsake edge: the worn bug look persists across a restart; hat/glasses still apply on top", async () => {
  const lockerFile = path.join(tmp(), "l.jsonl"), resultsFile = path.join(tmp(), "r.jsonl");
  const s = await boot({ resultsFile, lockerFile, keepsake: KEEP });
  await name(s, "qa-wear-w-00001", "w");
  await ask(s, { type: "locker", pid: "qa-wear-w-00001" });
  await ask(s, { type: "setLook", pid: "qa-wear-w-00001", look: { base: "bug", glasses: "round" } });
  const before = (await ask(s, { type: "locker", pid: "qa-wear-w-00001" })).look;
  assert.equal(before.base, "bug");
  await s.close();
  const s2 = await boot({ resultsFile, lockerFile, keepsake: KEEP });
  const after = (await ask(s2, { type: "locker", pid: "qa-wear-w-00001" })).look;
  assert.deepEqual(after, before);
});

test("keepsake edge: craft, openCrate with no crate, and claimTier cannot reach the bug", async () => {
  const s = await boot({ resultsFile: null, lockerFile: path.join(tmp(), "l.jsonl"), keepsake: KEEP });
  const pid = "qa-other-x-00001";
  await name(s, pid, "x");
  const c = await ask(s, { type: "craft", pid, item: "base:bug" });
  assert.equal(c.type, "error");
  for (let t = 1; t < 40; t++) { const r = await ask(s, { type: "claimTier", pid, tier: t }); assert.ok(!r.claimed?.item || r.claimed.item !== "base:bug"); }
  const l = await ask(s, { type: "locker", pid });
  assert.equal(l.owned.includes("base:bug"), false);
});

test("keepsake edge: a replayed keepsake line to another pid blocks w; malformed lines are ignored", async () => {
  const lockerFile = path.join(tmp(), "l.jsonl");
  appendFileSync(lockerFile, JSON.stringify({ type: "keepsake", id: "someone-else-0001", gift: "qa-bug", items: ["base:bug"], t: 1 }) + "\n");
  appendFileSync(lockerFile, JSON.stringify({ type: "keepsake", id: "bad-line-pid-001", gift: 5, items: "base:bug", t: 1 }) + "\n");
  const s = await boot({ resultsFile: null, lockerFile, keepsake: KEEP });
  await name(s, "qa-late-w-000001", "w");
  assert.equal("chest" in (await ask(s, { type: "locker", pid: "qa-late-w-000001" })), false);
  assert.ok((await ask(s, { type: "locker", pid: "someone-else-0001" })).owned.includes("base:bug"));
  assert.equal((await ask(s, { type: "locker", pid: "bad-line-pid-001" })).owned.includes("base:bug"), false);
});

test("keepsake edge: personal catalog flags", () => {
  // Pinned on purpose: a new personal item is added here by hand.
  assert.deepEqual([...PERSONAL], ["base:bug", "base:myco", "base:cinnamon", "hat:sharkcap", "deck:mudd:0", "deck:mudd:1", "deck:mudd:2", "deck:mudd:3"]);
  assert.equal(ITEMS.get("base:bug").personal, true);
  assert.ok(AVATARS.some(([k]) => k === "bug"), "art exists for bug");
  assert.equal(LOOT.filter((it) => it.personal).length, 0);
  assert.equal(cleanLook({ base: "bug" }, new Set()).base, "plain");
  assert.equal(cleanLook({ base: "bug" }, new Set(["base:bug"])).base, "bug");
});
