// Referrals (PROTOCOL.md, "Locker"): a new player who opens someone's #ref link sends refer; both get a Legendary
// crate, the inviter only for their first REF_CAP invites. Kept across a restart.
import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { startServer } from "../server/index.js";

const servers = [];
const boot = async (dir) => { const s = await startServer({ botDelayMs: 0, models: [], gamesFile: null, resultsFile: path.join(dir, "results.jsonl"), crateRandom: () => 0 }); servers.push(s); return s; };
after(() => Promise.all(servers.map((s) => s.close())));
async function open(server) {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  const got = [];
  ws.on("message", (d) => got.push(JSON.parse(d)));
  await new Promise((r) => ws.once("open", r));
  ws.next = async (types) => { for (;;) { const i = got.findIndex((x) => types.includes(x.type)); if (i >= 0) return got.splice(i, 1)[0]; await new Promise((r) => setTimeout(r, 5)); } };
  return ws;
}
async function ask(server, m) {
  const ws = await open(server);
  ws.send(JSON.stringify(m));
  const x = await ws.next(["locker", "error", "profile"]);
  ws.close();
  return x;
}
const legendary = async (s, pid) => (await ask(s, { type: "locker", pid })).crates.legendary;

test("refer: both get a Legendary crate, the inviter live if online; rejects and the cap; kept after a restart", async () => {
  const dir = mkdtempSync(path.join(tmpdir(), "ref-"));
  const INV = "ref-inviter-01", VET = "ref-veteran-01";
  writeFileSync(path.join(dir, "results.jsonl"), JSON.stringify({ type: "match", t: Date.now(), rated: false, numPlayers: 3, target: 6, players: [{ id: VET, name: "vet", bot: false }, { id: "bot:greedy", name: "greedy", bot: true }, { id: "bot:random", name: "random", bot: true }], scores: [6, 0, 0] }) + "\n");
  const s = await boot(dir);
  assert.equal((await ask(s, { type: "rename", pid: INV, name: "Inviter" })).type, "profile");

  // The inviter is online (identified by friends) and gets their crate pushed with a gift popup.
  const inv = await open(s);
  inv.send(JSON.stringify({ type: "friends", pid: INV }));
  await inv.next(["friends"]);
  const r = await ask(s, { type: "refer", pid: "ref-newbie-00", name: " Inviter " });
  assert.equal(r.type, "locker");
  assert.equal(r.crates.legendary, 1);
  assert.equal(r.gift.title, "Welcome to Stacker");
  assert.equal(r.referred, true);
  assert.equal((await ask(s, { type: "refer", pid: "ref-newbie-cs", name: "iNVITER" })).crates.legendary, 1, "a typed name matches in any case");
  assert.match(r.gift.message, /Inviter invited you/);
  const pushed = await inv.next(["locker"]);
  assert.equal(pushed.crates.legendary, 1);
  assert.equal(pushed.gift.title, "Your invite worked");
  inv.close();

  const err = async (m) => (await ask(s, { type: "refer", ...m })).message;
  assert.equal(await err({ pid: "ref-newbie-00", name: "Inviter" }), "invites are for new players", "once per pid");
  assert.equal(await err({ pid: VET, name: "Inviter" }), "invites are for new players", "someone who finished a match");
  assert.equal(await err({ pid: INV, name: "Inviter" }), "you can't invite yourself");
  assert.equal(await err({ pid: "ref-newbie-xx", name: "nobody here" }), "no player goes by that name");
  assert.equal(await err({ pid: "ref-newbie-xx", name: 5 }), "no player goes by that name");
  assert.equal(await err({ pid: "short", name: "Inviter" }), "bad pid");

  // Nine more pay the inviter (10 in all); past that only the newcomer gets one.
  for (let i = 2; i <= 11; i++) assert.equal((await ask(s, { type: "refer", pid: `ref-newbie-${String(i).padStart(2, "0")}`, name: "Inviter" })).crates.legendary, 1);
  assert.equal(await legendary(s, INV), 10, "capped at 10");

  const s2 = await boot(dir);
  assert.equal(await legendary(s2, INV), 10, "the inviter's crates survive a restart");
  assert.equal((await ask(s2, { type: "refer", pid: "ref-newbie-00", name: "Inviter" })).message, "invites are for new players", "and who was referred");
  assert.equal((await ask(s2, { type: "refer", pid: "ref-newbie-99", name: "Inviter" })).crates.legendary, 1);
  assert.equal(await legendary(s2, INV), 10, "still capped after a restart");
});

test("code STACK: any case, a new player's Legendary crate with no inviter; once; never for a played pid; not a claimable name", async () => {
  const s = await boot(mkdtempSync(path.join(tmpdir(), "promo-")));
  const r = await ask(s, { type: "refer", pid: "promo-newbie-01", name: " Stack " });
  assert.equal(r.type, "locker");
  assert.equal(r.referred, true);
  assert.deepEqual(r.gift.crates, ["legendary"]);
  assert.match(r.gift.message, /STACK/);
  assert.equal(r.crates.legendary, 1);
  assert.equal((await ask(s, { type: "refer", pid: "promo-newbie-01", name: "STACK" })).message, "invites are for new players");
  assert.equal(await legendary(s, "promo-newbie-01"), 1);
  assert.equal((await ask(s, { type: "refer", pid: "promo-newbie-02", name: "stack" })).crates.legendary, 1);
  assert.equal((await ask(s, { type: "rename", pid: "promo-namer-001", name: "Stack" })).type, "error");
});
