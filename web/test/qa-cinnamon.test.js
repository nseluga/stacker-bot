// Edge cases for the Cinnamon Roll keepsake (base:cinnamon, only the player named "ozziedafart").
import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { AVATARS, avatarSvg, lookInner, seatAvatar } from "../client/avatars.js";
import { ITEMS, LOOT, PASSES, RARITIES, SLOTS, TRADE_ITEMS, cleanLook, craftable, partsOf, passFor, reelItems, rollCrate, seeded, tradable } from "../client/cosmetics.js";
import { KEEPSAKES, startServer } from "../server/index.js";

const ID = "base:cinnamon", OZ = "cin-pid-ozzie", OTHER = "cin-pid-other";
const servers = [], sockets = [];
const files = () => { const d = mkdtempSync(path.join(tmpdir(), "cin-")); return { lockerFile: path.join(d, "l.jsonl"), resultsFile: path.join(d, "r.jsonl") }; };
const boot = async (opts = {}) => {
  const s = await startServer({ botDelayMs: 0, models: [], gamesFile: null, resultsFile: null, lockerFile: files().lockerFile, keepsake: KEEPSAKES, ...opts });
  servers.push(s);
  return s;
};
after(async () => { sockets.forEach((w) => w.terminate()); await Promise.all(servers.map((s) => s.close().catch(() => {}))); });

async function open(server) {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  sockets.push(ws);
  const got = [];
  ws.on("message", (d) => got.push(JSON.parse(d)));
  await new Promise((r) => ws.once("open", r));
  return {
    send: (m) => ws.send(JSON.stringify(m)),
    async next(pred, ms = 3000) {
      const end = Date.now() + ms;
      for (;;) {
        const i = got.findIndex(pred);
        if (i >= 0) return got.splice(0, i + 1).at(-1);
        if (Date.now() > end) throw new Error("timeout; got " + JSON.stringify(got.map((x) => x.type)));
        await new Promise((r) => setTimeout(r, 10));
      }
    },
  };
}
async function ask(server, m, want = "locker") {
  const c = await open(server);
  c.send(m);
  return c.next((x) => x.type === want || x.type === "error");
}
const name = (s, pid, n) => ask(s, { type: "rename", pid, name: n }, "profile");
const locker = (s, pid) => ask(s, { type: "locker", pid });

test("cinnamon: name matches in any case and with spaces; near names get nothing", async () => {
  for (const near of ["ozziedafart2", "ozzie dafart", "ozziedafar", "0zziedafart"]) {
    const s = await boot();
    const r = await name(s, OTHER, near);
    assert.equal(r.type, "profile", `${near}: ${JSON.stringify(r)}`);
    const l = await locker(s, OTHER);
    assert.equal("chest" in l, false, near);
    assert.equal(l.owned.includes(ID), false, near);
  }
  const s = await boot();
  assert.equal((await name(s, OZ, "  OzzieDaFart ")).type, "profile");
  assert.deepEqual((await locker(s, OZ)).chest, { title: "A gift for you", message: "fresh out the oven", tier: "legendary", items: [ID] });
});

test("cinnamon: a second pid cannot take the name; a restart keeps the look and gives no second chest", async () => {
  const f = files();
  const s = await boot(f);
  await name(s, OZ, "ozziedafart");
  assert.ok((await locker(s, OZ)).chest);
  await ask(s, { type: "setLook", pid: OZ, look: { base: "cinnamon", hat: "crown", glasses: "shades" } });
  assert.equal((await name(s, OTHER, "OZZIEDAFART")).type, "error");
  assert.equal((await locker(s, OTHER)).owned.includes(ID), false);
  await s.close();
  const s2 = await boot(f);
  const l = await locker(s2, OZ);
  assert.equal("chest" in l, false);
  assert.ok(l.owned.includes(ID));
  assert.equal(l.look.base, "cinnamon");
});

test("cinnamon: whoever takes the name next season gets nothing, and the owner keeps it", async () => {
  let t = Date.UTC(2026, 11, 15, 20);
  const s = await boot({ ...files(), now: () => t });
  await name(s, OZ, "ozziedafart");
  assert.ok((await locker(s, OZ)).chest);
  t = Date.UTC(2027, 0, 15, 20);
  await ask(s, { type: "profile", pid: OTHER }, "profile");
  const r = await name(s, OTHER, "ozziedafart");
  // the roll happens on the first claim; either way no second copy may exist
  const l = await locker(s, OTHER);
  assert.equal("chest" in l, false, JSON.stringify(r.type));
  assert.equal(l.owned.includes(ID), false);
  assert.ok((await locker(s, OZ)).owned.includes(ID));
});

test("cinnamon: raw setLook shapes from a non-owner never wear it", async () => {
  const s = await boot();
  await name(s, OTHER, "rawsender");
  for (const look of [{ base: "cinnamon" }, { base: "cinnamon", hat: "crown" }, { base: ["cinnamon"] }, { base: "base:cinnamon" }, { base: "Cinnamon" }, { base: { toString: "cinnamon" } }]) {
    await ask(s, { type: "setLook", pid: OTHER, look });
    const l = await locker(s, OTHER);
    assert.notEqual(l.look?.base, "cinnamon", JSON.stringify(look));
    assert.equal(l.owned.includes(ID), false);
  }
});

test("cinnamon: no crate, reel, fragment unlock, pass tier or trade can hand it out", async () => {
  assert.equal(craftable(ID), false);
  assert.equal(tradable(ID), false);
  assert.equal(LOOT.some((it) => it.id === ID), false);
  const rand = seeded(7);
  for (const tier of ["common", "rare", "epic", "legendary"])
    for (let i = 0; i < 4000; i++) assert.notEqual(rollCrate(tier, new Set(), rand)[0], ID);
  assert.equal(reelItems("legendary", 500, rand).includes(ID), false);
  for (const season of [...Object.keys(PASSES), "2027-01", "2027-02"]) assert.equal(passFor(season).tiers.some((t) => t.item === ID), false, season);
  assert.ok(TRADE_ITEMS > 0 && RARITIES.includes(ITEMS.get(ID).rarity));
  const s = await boot();
  await name(s, OTHER, "crafter");
  for (let tier = 1; tier <= 20; tier++) await ask(s, { type: "claimTier", pid: OTHER, tier });
  assert.equal((await locker(s, OTHER)).owned.includes(ID), false);
  assert.equal((await ask(s, { type: "craft", pid: OTHER, item: ID })).type, "error");
});

test("cinnamon: friends cannot trade it in either direction", async () => {
  const s = await boot();
  await name(s, OZ, "ozziedafart");
  await name(s, OTHER, "buddy");
  await locker(s, OZ);
  await ask(s, { type: "addFriend", pid: OZ, name: "buddy" }, "friends");
  await ask(s, { type: "addFriend", pid: OTHER, name: "ozziedafart" }, "friends");
  const inv = await ask(s, { type: "tradeInv", pid: OTHER, name: "ozziedafart" }, "tradeInv");
  assert.equal(inv.type, "tradeInv", JSON.stringify(inv));
  assert.equal(inv.theirs.includes(ID), false);
  assert.equal((await ask(s, { type: "tradeInv", pid: OZ, name: "buddy" }, "tradeInv")).mine.includes(ID), false);
  for (const m of [{ pid: OZ, to: "buddy", give: [ID], get: [] }, { pid: OTHER, to: "ozziedafart", give: [], get: [ID] }]) {
    const r = await ask(s, { type: "offerTrade", ...m }, "tradeSent");
    assert.equal(r.type, "error", JSON.stringify(r));
    assert.match(r.message ?? r.error, /can't be traded/);
  }
});

test("cinnamon: the other player at the table gets the look on ozzie's seat, and it follows changes", async () => {
  const s = await boot();
  await name(s, OZ, "ozziedafart");
  await name(s, OTHER, "tablemate");
  await locker(s, OZ);
  const a = await open(s), b = await open(s);
  a.send({ type: "create", name: "ozziedafart", pid: OZ, numPlayers: 4 });
  const made = await a.next((x) => x.type === "lobby" || x.type === "error");
  assert.equal(made.type, "lobby", JSON.stringify(made));
  b.send({ type: "join", code: made.code, name: "tablemate", pid: OTHER });
  const joined = await b.next((x) => x.type === "lobby" || x.type === "error");
  assert.equal(joined.type, "lobby", JSON.stringify(joined));
  a.send({ type: "setLook", pid: OZ, look: { base: "cinnamon", hat: "crown" } });
  const upd = await b.next((x) => x.type === "lobby" && x.seats.some((q) => q.look?.base === "cinnamon"));
  const seat = upd.seats.find((q) => q.name === "ozziedafart");
  assert.equal(avatarSvg(seatAvatar(seat)), avatarSvg(seat.look));
  assert.ok(lookInner(seatAvatar(seat)).startsWith(AVATARS.find(([k]) => k === "cinnamon")[2]));
  assert.notEqual(upd.seats.find((q) => q.name === "tablemate").look?.base, "cinnamon");
});

test("cinnamon: every hat and glasses draws on it with finite numbers; a non-owner's cleaned look falls back", () => {
  const art = AVATARS.find(([k]) => k === "cinnamon")[2];
  assert.ok(SLOTS.includes("hat") && SLOTS.includes("glasses"));
  for (const h of partsOf("hat"))
    for (const g of partsOf("glasses")) {
      const out = lookInner({ base: "cinnamon", hat: h.key, glasses: g.key });
      assert.ok(out.startsWith(art), `${h.key}/${g.key}`);
      assert.doesNotMatch(out, /NaN|undefined|Infinity/, `${h.key}/${g.key}`);
      assert.equal(out.length > art.length, h.key !== "none" || g.key !== "none", `${h.key}/${g.key}`);
    }
  assert.equal(cleanLook({ base: "cinnamon" }, new Set()).base, "plain");
  assert.equal(cleanLook({ base: "cinnamon" }, new Set([ID])).base, "cinnamon");
});

test("cinnamon: the eyes sit above a seat's card fan and glasses land on them", () => {
  const art = AVATARS.find(([k]) => k === "cinnamon")[2];
  const eyeY = Number(lookInner({ base: "cinnamon", glasses: "shades" }).slice(art.length).match(/translate\(32 ([\d.]+)\)/)[1]);
  assert.match(art, new RegExp(`cx="26" cy="${eyeY}"`));
  assert.ok(eyeY <= 36, `eyes at ${eyeY}; the fan starts near 48 and the mouth sits under the eyes`);
});
