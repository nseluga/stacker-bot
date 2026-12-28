// QA edges for marsz's North Shore cap (hat:sharkcap): no route to it but her keepsake, and others at her table see it.
import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { register } from "node:module";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { AVATARS, avatarSvg } from "../client/avatars.js";
import { CRATES, ITEMS, bases, craftable, passFor, reelItems, rollCrate, seeded, tradable } from "../client/cosmetics.js";
import { KEEPSAKES, startServer } from "../server/index.js";
import { openLocker } from "../server/locker.js";

register("./qa-ui-hooks.mjs", import.meta.url);
globalThis.location = { hash: "" };
globalThis.dispatchEvent ??= () => {};
const { lockerHtml, onLocker, onLockerClick, peekHtml } = await import("../client/locker.js");
const CAP = "hat:sharkcap";
const CAP_FILL = "#5f7f9f"; // the brim band: in the SVG only when the cap is drawn
const servers = [], sockets = [];
after(async () => { for (const ws of sockets) ws.terminate(); await Promise.all(servers.map((s) => s.close())); });

const start = async (lockerFile, extra = {}) => {
  const s = await startServer({ botDelayMs: 0, models: [], gamesFile: null, resultsFile: null, lockerFile, keepsake: KEEPSAKES, ...extra });
  servers.push(s);
  return s;
};
const tmp = () => path.join(mkdtempSync(path.join(tmpdir(), "capqa-")), "l.jsonl");
async function client(s) {
  const ws = new WebSocket(`ws://localhost:${s.port}/ws`);
  sockets.push(ws);
  const inbox = [], waiters = [];
  ws.on("message", (d) => { const m = JSON.parse(d); inbox.push(m); for (const w of [...waiters]) if (w.ok(m)) { waiters.splice(waiters.indexOf(w), 1); w.res(m); } });
  await new Promise((r) => ws.once("open", r));
  const next = (ok) => new Promise((res, rej) => { const t = setTimeout(() => rej(new Error("no reply")), 5000); waiters.push({ ok, res: (m) => (clearTimeout(t), res(m)) }); });
  const ask = (m, want = "locker") => { const p = next((x) => x.type === want || x.type === "error"); ws.send(JSON.stringify(m)); return p; };
  return { ws, inbox, next, ask };
}

test("edge: name variants; near misses get nothing", async () => {
  const s = await start(tmp()), c = await client(s);
  for (const [i, name] of ["marsz1", "mars", "marsz marsz", "m arsz", "marsz."].entries()) {
    const pid = `near-miss-pid-${i}`;
    await c.ask({ type: "rename", pid, name }, "profile");
    const got = await c.ask({ type: "locker", pid });
    assert.equal("chest" in got, false, name);
    assert.equal(got.owned.includes(CAP), false, name);
  }
  await c.ask({ type: "rename", pid: "marsz-caps-pid-1", name: "  MaRsZ  " }, "profile");
  const got = await c.ask({ type: "locker", pid: "marsz-caps-pid-1" });
  assert.deepEqual(got.chest, { title: "A gift for you", message: "straight from the North Shore", tier: "legendary", items: [CAP] });
});

test("edge: once ever, across a restart and a second holder of the name; hers stays worn", async () => {
  const file = tmp();
  const a = await start(file), c = await client(a);
  await c.ask({ type: "rename", pid: "marsz-first-pid-1", name: "marsz" }, "profile");
  await c.ask({ type: "locker", pid: "marsz-first-pid-1" });
  const worn = await c.ask({ type: "setLook", pid: "marsz-first-pid-1", look: { base: "custom", hat: "sharkcap" } });
  assert.equal(worn.look.hat, "sharkcap");
  // A fresh server on the same locker file (names fresh, as in a new season).
  const b = await start(file), d = await client(b);
  await d.ask({ type: "rename", pid: "marsz-second-pid-1", name: "marsz" }, "profile");
  const second = await d.ask({ type: "locker", pid: "marsz-second-pid-1" });
  assert.equal("chest" in second, false);
  assert.equal(second.owned.includes(CAP), false);
  const first = await d.ask({ type: "locker", pid: "marsz-first-pid-1" });
  assert.equal("chest" in first, false);
  assert.ok(first.owned.includes(CAP));
  assert.equal(first.look.hat, "sharkcap");
});

test("edge: crates, reels, pass, craft and trade never touch the cap", () => {
  for (const tier of Object.keys(CRATES)) {
    const rand = seeded(7);
    for (let i = 0; i < 5000; i++) assert.notEqual(rollCrate(tier, new Set(), rand)[0], CAP);
    assert.equal(reelItems(tier, 500, rand).includes(CAP), false);
  }
  for (const season of ["2026-11", "2026-12", "2027-01", "2027-02"]) assert.equal(passFor(season).tiers.some((t) => t.item === CAP), false, season);
  assert.equal(craftable(CAP), false);
  assert.equal(tradable(CAP), false);
  const L = openLocker(null);
  L.keepsake("m", "marsz-sharkcap", [CAP]);
  assert.match(L.craft("o", CAP).error, /fragments|unlocked/);
  assert.equal(L.tradeInv("m", "o").mine.includes(CAP), false);
  assert.equal(L.tradeInv("o", "m").theirs.includes(CAP), false);
  assert.deepEqual(L.offer("m", "o", { give: [CAP], get: [] }), { error: "that can't be traded" });
  assert.deepEqual(L.offer("o", "m", { give: [], get: [CAP] }), { error: "that can't be traded" });
});

test("edge: a forged setLook / craft is refused; the table sees marsz's cap and not the forger's", async () => {
  const s = await start(tmp()), m = await client(s), o = await client(s);
  await m.ask({ type: "rename", pid: "marsz-table-pid-1", name: "Marsz" }, "profile");
  await m.ask({ type: "locker", pid: "marsz-table-pid-1" });
  await o.ask({ type: "rename", pid: "other-table-pid-1", name: "buddy" }, "profile");
  const forged = await o.ask({ type: "setLook", pid: "other-table-pid-1", look: { base: "custom", hat: "sharkcap" } });
  assert.equal(forged.look.hat, "none");
  assert.equal(forged.owned.includes(CAP), false);
  assert.equal((await o.ask({ type: "craft", pid: "other-table-pid-1", item: CAP })).type, "error");
  await m.ask({ type: "setLook", pid: "marsz-table-pid-1", look: { base: "custom", hat: "sharkcap" } });
  const made = await m.ask({ type: "create", pid: "marsz-table-pid-1", name: "Marsz", numPlayers: 4 }, "lobby");
  assert.equal(made.type, "lobby", made.message);
  const seen = await o.ask({ type: "join", code: made.code, pid: "other-table-pid-1", name: "buddy" }, "lobby");
  const seat = (name, lobby) => lobby.seats.find((x) => x.lb?.toLowerCase() === name);
  assert.equal(seat("marsz", seen).look.hat, "sharkcap");
  assert.equal(seat("buddy", seen).look.hat, "none");
});

test("edge: Locker hides it everywhere from a non-holder, in the popup too; hat:false skins draw no cap", () => {
  const open = (owned, look, tab) => {
    onLocker({ type: "locker", crates: {}, owned, frags: 1e6, pass: { season: "2026-12", xp: 0, claimed: [] }, look, cards: null, picked: true });
    onLockerClick("lkTab", { dataset: { tab } });
    if (tab === "build") onLockerClick("lkSlot", { dataset: { slot: "hat" } });
  };
  for (const tab of ["build", "skins", "decks", "scenes", "emotes", "bombs", "crates"]) {
    open([], null, tab);
    for (const popup of [false, true]) assert.equal(/sharkcap|North Shore/.test(lockerHtml(popup)), false, `${tab} popup=${popup}`);
  }
  // The count under "Locker" leaves personal items out.
  open([CAP], null, "build");
  assert.match(lockerHtml(), />0 of \d+ unlocked/);
  // A non-holder reading someone else's Locker without it sees no cap either.
  assert.equal(peekHtml("buddy", { name: "buddy", locker: { owned: [], look: { base: "plain", hat: "none", glasses: "none" }, cards: {}, bomb: "normal" } }).includes(CAP), false);
  for (const b of bases()) {
    if (b.key === "custom" || !AVATARS.some(([k]) => k === b.key)) continue;
    const drawn = avatarSvg({ base: b.key, hat: "sharkcap" }).includes(CAP_FILL);
    assert.equal(drawn, ITEMS.get(b.id).hat !== false, b.key);
  }
});
