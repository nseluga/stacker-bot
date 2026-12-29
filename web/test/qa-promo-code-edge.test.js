// QA edge cases for the universal code STACK (refer with name "STACK"): who gets a crate, who is refused, the name stays reserved.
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
  ws.got = got;
  ws.next = async (types) => { for (;;) { const i = got.findIndex((x) => types.includes(x.type)); if (i >= 0) return got.splice(i, 1)[0]; await new Promise((r) => setTimeout(r, 5)); } };
  return ws;
}
async function ask(server, m) {
  const ws = await open(server);
  ws.send(JSON.stringify(m));
  const x = await ws.next(["locker", "error", "profile", "leaderboard"]);
  ws.close();
  return x;
}
const crates = async (s, pid) => (await ask(s, { type: "locker", pid })).crates;
const matchLine = (pid) => JSON.stringify({ type: "match", t: Date.now(), rated: false, numPlayers: 3, target: 6, players: [{ id: pid, name: "vet", bot: false }, { id: "bot:greedy", name: "greedy", bot: true }, { id: "bot:random", name: "random", bot: true }], scores: [6, 0, 0] }) + "\n";

test("STACK: every spelling works once, pays no inviter, nobody else gets a crate", async () => {
  const dir = mkdtempSync(path.join(tmpdir(), "promo-q-"));
  const s = await boot(dir);
  // A bystander who is online must receive nothing.
  const by = await open(s);
  by.send(JSON.stringify({ type: "rename", pid: "bystander-001", name: "Bystander" })); await by.next(["profile"]);
  by.send(JSON.stringify({ type: "friends", pid: "bystander-001" })); await by.next(["friends"]);
  const before = await crates(s, "bystander-001");
  for (const [i, typed] of ["STACK", "stack", "sTaCk", "  Stack  ", "\tSTACK\n", "\u00a0stack\u00a0"].entries()) {
    const r = await ask(s, { type: "refer", pid: `promo-case-${i}-xx`, name: typed });
    assert.equal(r.type, "locker", JSON.stringify(typed));
    assert.equal(r.crates.legendary, 1, JSON.stringify(typed));
    assert.equal(r.crates.common + r.crates.rare + r.crates.epic, 0, "only the one Legendary");
    assert.equal(r.gift.title, "Welcome to Stacker");
    assert.equal(r.gift.message, "Code STACK worked. Here's a Legendary crate.");
  }
  assert.deepEqual(await crates(s, "bystander-001"), before, "bystander unchanged");
  assert.equal((await crates(s, "code:stack")).legendary, 0, "the code is not a payee (the locker query itself grants only the daily common)");
  await new Promise((r) => setTimeout(r, 100));
  assert.equal(by.got.filter((x) => x.type === "locker").length, 0, "no push to anyone online");
  by.close();
});

test("STACK: not-quite codes are an unknown name; refused for repeat, referred-by-friend, played pids; survives restart", async () => {
  const dir = mkdtempSync(path.join(tmpdir(), "promo-r-"));
  writeFileSync(path.join(dir, "results.jsonl"), matchLine("promo-veteran-1"));
  const s = await boot(dir);
  const err = async (m) => { const r = await ask(s, { type: "refer", ...m }); assert.equal(r.type, "error"); return r.message; };
  for (const bad of ["stacks", "stack12345", "s tack", "stack.", "stac", "STACK STACK", ""]) assert.equal(await err({ pid: "promo-badtry-01", name: bad }), "no player goes by that name", bad);
  assert.equal(await err({ pid: "promo-badtry-01", name: null }), "no player goes by that name");
  assert.equal(await err({ pid: "promo-veteran-1", name: "STACK" }), "invites are for new players", "finished a match");
  assert.equal(await err({ pid: "short", name: "STACK" }), "bad pid");
  assert.equal((await crates(s, "promo-veteran-1")).legendary, 0);
  // Friend referral first, then the code: refused. Code first, then a friend: refused.
  assert.equal((await ask(s, { type: "rename", pid: "promo-friend-01", name: "Pal" })).type, "profile");
  assert.equal((await ask(s, { type: "refer", pid: "promo-fr-then-c", name: "Pal" })).crates.legendary, 1);
  assert.equal(await err({ pid: "promo-fr-then-c", name: "STACK" }), "invites are for new players");
  assert.equal((await ask(s, { type: "refer", pid: "promo-c-then-fr", name: "STACK" })).crates.legendary, 1);
  assert.equal(await err({ pid: "promo-c-then-fr", name: "Pal" }), "invites are for new players");
  assert.equal((await crates(s, "promo-friend-01")).legendary, 1, "Pal was paid once, for the friend referral only");
  // Twice in a row, same pid.
  assert.equal((await ask(s, { type: "refer", pid: "promo-twice-001", name: "STACK" })).crates.legendary, 1);
  assert.equal(await err({ pid: "promo-twice-001", name: "stack" }), "invites are for new players");
  assert.equal((await crates(s, "promo-twice-001")).legendary, 1);
  // Restart: still refused, still one crate.
  await s.close();
  const s2 = await boot(dir);
  assert.equal((await ask(s2, { type: "refer", pid: "promo-twice-001", name: "STACK" })).message, "invites are for new players");
  assert.equal((await crates(s2, "promo-twice-001")).legendary, 1);
  assert.equal((await ask(s2, { type: "refer", pid: "promo-veteran-1", name: "STACK" })).message, "invites are for new players");
});

test("STACK: nobody can take it as a leaderboard name, in any case or with spaces; it is not a leaderboard row", async () => {
  const dir = mkdtempSync(path.join(tmpdir(), "promo-n-"));
  const s = await boot(dir);
  for (const [i, n] of ["Stack", "STACK", "stack", " stack ", "sTaCk"].entries()) {
    const r = await ask(s, { type: "rename", pid: `promo-namer-0${i}`, name: n });
    assert.equal(r.type, "error", n); assert.equal(r.message, "that name is taken", n);
  }
  assert.equal((await ask(s, { type: "rename", pid: "promo-namer-ok", name: "Stacker" })).type, "profile", "Stacker is still free");
  assert.equal((await ask(s, { type: "rename", pid: "promo-namer-ok2", name: "Stack2" })).message, "that name is taken", "Stack2 is a post's code");
  assert.equal((await ask(s, { type: "rename", pid: "promo-namer-ok3", name: "Stack2x" })).type, "profile", "Stack2x is still free");
  const lb = await ask(s, { type: "leaderboard", all: true });
  assert.ok(!lb.rows.some((r) => String(r.name).toLowerCase() === "stack"), "no Stack row");
});
