// QA edge cases for profile rename / table code and bot thinking time. Mocked clock via botDelayMs.
import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { PASS, legalActions } from "../engine/game.js";
import { startServer } from "../server/index.js";

const servers = [];
const boot = async (o = {}) => {
  const s = await startServer({ botDelayMs: 0, models: [], resultsFile: path.join(mkdtempSync(path.join(tmpdir(), "qa-")), "r.jsonl"), gamesFile: path.join(mkdtempSync(path.join(tmpdir(), "qa-")), "g.jsonl"), ...o });
  servers.push(s);
  return s;
};
after(() => Promise.all(servers.map((s) => s.close())));

async function client(server) {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  const msgs = [];
  ws.on("message", (d) => msgs.push({ ...JSON.parse(d), at: Date.now() }));
  await new Promise((r) => ws.once("open", r));
  const c = { ws, msgs, send: (m) => ws.send(JSON.stringify(m)), close: () => ws.close() };
  // Send, then return the next reply of type `t` (or error).
  c.ask = async (m, ...t) => {
    const from = msgs.length;
    c.send(m);
    for (let i = 0; i < 400; i++) {
      const hit = msgs.slice(from).find((x) => x.type === "error" || t.includes(x.type));
      if (hit) return hit;
      await new Promise((r) => setTimeout(r, 10));
    }
    throw new Error("no reply " + JSON.stringify(m));
  };
  c.autoplay = () => ws.on("message", (d) => {
    const m = JSON.parse(d);
    if (m.type === "state" && m.turn === m.seat && !m.sweep) {
      const hands = m.cardsLeft.map(() => []);
      hands[m.seat] = m.hand;
      const [first] = legalActions({ hands, numDecks: m.numDecks, table: m.table, turn: m.turn, openingCard: m.openingCard });
      c.send({ type: "move", action: first === PASS ? PASS : first.cards });
    }
  });
  return c;
}

const PID = (n) => `qa-pid-${n}-xxxxxxxx`;
// A player code picks its season name before its first table.
const pick = async (c, n, name) => assert.equal((await c.ask({ type: "rename", pid: PID(n), name }, "profile")).name, name);

test("setCode: trims, uppercases, enforces 3-8 alnum, rejects non-strings and bad pids", async () => {
  const s = await boot();
  const c = await client(s);
  assert.equal((await c.ask({ type: "setCode", pid: PID(1), code: "  abc " }, "profile")).code, "ABC");
  assert.equal((await c.ask({ type: "setCode", pid: PID(1), code: "abcdefgh" }, "profile")).code, "ABCDEFGH", "8 ok");
  for (const bad of ["ab", "abcdefghi", "ab c", "ab-c", "ab_c", "é1é1", "", "   ", null, 123, ["ABC"], { a: 1 }])
    assert.match((await c.ask({ type: "setCode", pid: PID(1), code: bad }, "profile")).message ?? "NOT-AN-ERROR", /3 to 8/, `bad code ${JSON.stringify(bad)}`);
  assert.equal((await c.ask({ type: "setCode", pid: "short", code: "ABC" }, "profile")).message, "bad pid");
  assert.equal((await c.ask({ type: "setCode", code: "ABC" }, "profile")).message, "bad pid");
  assert.equal((await c.ask({ type: "profile", pid: PID(1) }, "profile")).code, "ABCDEFGH", "failed attempts changed nothing");
  c.close();
});

test("setCode: unique across players, case-insensitive, re-saving your own is fine, changing frees the old one", async () => {
  const s = await boot();
  const c = await client(s);
  await c.ask({ type: "setCode", pid: PID(1), code: "patio7" }, "profile");
  assert.equal((await c.ask({ type: "setCode", pid: PID(1), code: "PATIO7" }, "profile")).code, "PATIO7", "own code again");
  assert.equal((await c.ask({ type: "setCode", pid: PID(2), code: "Patio7" }, "profile")).message, "that table code is taken");
  await c.ask({ type: "setCode", pid: PID(1), code: "OTHER1" }, "profile");
  assert.equal((await c.ask({ type: "setCode", pid: PID(2), code: "PATIO7" }, "profile")).code, "PATIO7", "freed code is reusable");
  c.close();
});

test("random first code is stable, 4 letters, and never equals another player's custom code", async () => {
  const s = await boot();
  const a = await client(s);
  await pick(a, 3, "QaA");
  a.send({ type: "create", name: "QaA", pid: PID(3), numPlayers: 3 });
  const j = await (async () => { for (;;) { const m = a.msgs.find((x) => x.type === "joined"); if (m) return m; await new Promise((r) => setTimeout(r, 10)); } })();
  assert.match(j.code, /^[A-Z]{4}$/);
  const prof = await a.ask({ type: "profile", pid: PID(3) }, "profile");
  assert.equal(prof.code, j.code, "profile shows the code the first table used");
  // someone else can't take it
  const b = await client(s);
  assert.equal((await b.ask({ type: "setCode", pid: PID(4), code: j.code.toLowerCase() }, "profile")).message, "that table code is taken");
  [a, b].forEach((x) => x.close());
});

test("a host with a custom code opens at it; a second table while the first is live gets a random one; players join by it", async () => {
  const s = await boot();
  const a = await client(s);
  await a.ask({ type: "setCode", pid: PID(5), code: "qa5code" }, "profile");
  await pick(a, 5, "QaFive");
  await pick(a, 6, "QaGuest");
  assert.equal((await a.ask({ type: "create", name: "QaFive", pid: PID(5), numPlayers: 3 }, "joined")).code, "QA5CODE");
  const g = await client(s);
  assert.equal((await g.ask({ type: "join", code: "QA5CODE", name: "QaGuest", pid: PID(6) }, "joined")).code, "QA5CODE");
  const a2 = await client(s);
  const second = await a2.ask({ type: "create", name: "QaFive", pid: PID(5), numPlayers: 3 }, "joined");
  assert.notEqual(second.code, "QA5CODE", "live table still holds the personal code");
  assert.match(second.code, /^[A-Z]{4}$/);
  [a, g, a2].forEach((x) => x.close());
});

test("a code held by a live random table can still be saved (documents current behaviour: next table then gets a random code)", async () => {
  const s = await boot();
  const a = await client(s);
  await pick(a, 7, "QaSix");
  const live = (await a.ask({ type: "create", name: "QaSix", pid: PID(7), numPlayers: 3 }, "joined")).code;
  const b = await client(s);
  const r = await b.ask({ type: "setCode", pid: PID(8), code: live }, "profile");
  console.log("live-lobby code collision result:", r.type === "error" ? r.message : "accepted");
  [a, b].forEach((x) => x.close());
});

test("rename: the season name shows on the profile; refuses taken (any case), bot name, unsafe, long, empty; one name a season", async () => {
  const file = path.join(mkdtempSync(path.join(tmpdir(), "qa-")), "r.jsonl");
  const s = await boot({ resultsFile: file });
  const c = await client(s);
  const LOCKED = "your name is locked until next season";
  assert.equal((await c.ask({ type: "rename", pid: PID(10), name: "Old Name" }, "profile")).name, "Old Name");
  assert.equal((await c.ask({ type: "rename", pid: PID(10), name: "New Name" }, "profile")).message, LOCKED);
  assert.equal((await c.ask({ type: "rename", pid: PID(10), name: "OLD NAME" }, "profile")).message, LOCKED, "not even a case change");
  assert.equal((await c.ask({ type: "rename", pid: PID(11), name: "old name" }, "profile")).message, "that name is taken");
  assert.equal((await c.ask({ type: "rename", pid: PID(11), name: "stackerbot" }, "profile")).message, "that name is taken");
  assert.equal((await c.ask({ type: "rename", pid: PID(11), name: "greedy" }, "profile")).message, "that name is taken");
  assert.equal((await c.ask({ type: "rename", pid: PID(11), name: "x".repeat(25) }, "profile")).message, "name must be 1 to 24 characters");
  assert.equal((await c.ask({ type: "rename", pid: PID(11), name: "   " }, "profile")).message, "name must be 1 to 24 characters");
  assert.equal((await c.ask({ type: "rename", pid: PID(11), name: 42 }, "profile")).message, "name must be 1 to 24 characters");
  assert.match((await c.ask({ type: "rename", pid: PID(11), name: "fuck" }, "profile")).message, /isn't allowed/);
  assert.equal((await c.ask({ type: "rename", name: "NoPid" }, "profile")).message, "bad pid");
  assert.equal((await c.ask({ type: "rename", pid: "short", name: "NoPid" }, "profile")).message, "bad pid");
  // None of the refusals used up PID(11)'s one pick.
  const p = await c.ask({ type: "rename", pid: PID(11), name: "  Padded  " }, "profile");
  assert.deepEqual([p.name, p.named], ["Padded", true], "trimmed");
  assert.equal((await c.ask({ type: "profile", pid: PID(11) }, "profile")).name, "Padded");
  assert.equal((await c.ask({ type: "profile", pid: PID(10) }, "profile")).name, "Old Name");
  c.close();
});

test("the season name is the leaderboard row and the player lookup after a rated match, whatever the table name", async () => {
  const s = await boot({ rankedBots: { greedy: "stackerbot v0.1" } });
  const h = await client(s);
  h.autoplay();
  await h.ask({ type: "rename", pid: PID(20), name: "SeasonRN" }, "profile");
  h.send({ type: "create", name: "TableRN", pid: PID(20), numPlayers: 4, target: 6, moveSecs: 30 });
  for (let i = 0; i < 300 && !h.msgs.some((m) => m.type === "joined"); i++) await new Promise((r) => setTimeout(r, 10));
  for (let i = 1; i <= 3; i++) h.send({ type: "setSeat", seat: i, agent: "greedy" });
  h.send({ type: "start" });
  for (let i = 0; i < 2000 && !h.msgs.some((m) => m.type === "handOver" && m.matchWinner !== null); i++) {
    if (h.msgs.at(-1)?.type === "handOver") h.send({ type: "nextHand" });
    await new Promise((r) => setTimeout(r, 20));
  }
  assert.ok(h.msgs.some((m) => m.type === "handOver" && m.matchWinner !== null), "match finished");
  const q = await client(s);
  assert.equal((await q.ask({ type: "rename", pid: PID(20), name: "AfterRN" }, "profile")).message, "your name is locked until next season");
  const rows = (await q.ask({ type: "leaderboard", pid: PID(20), all: true }, "leaderboard")).rows;
  assert.ok(rows.some((r) => r.name === "SeasonRN" && r.me), "leaderboard shows the season name");
  assert.ok(!rows.some((r) => r.name === "TableRN" || r.name === "AfterRN"), JSON.stringify(rows.map((r) => r.name)));
  assert.equal((await q.ask({ type: "player", name: "SeasonRN" }, "player")).name, "SeasonRN");
  assert.equal((await q.ask({ type: "player", name: "TableRN" }, "player")).missing, true);
  [h, q].forEach((x) => x.close());
});

test("botWait: accepted values echo in lobby; prototype / numeric / null / object values are refused", async () => {
  const s = await boot();
  for (const w of ["1", "3-5", "6-8"]) {
    const c = await client(s);
    assert.equal((await c.ask({ type: "create", name: "W" + w.replace("-", ""), numPlayers: 3, botWait: w }, "lobby")).botWait, w);
    c.close();
  }
  const c = await client(s);
  for (const bad of ["2-9", "__proto__", "toString", "constructor", "", 3, null, { a: 1 }, "1 ", "6-8 "])
    assert.match((await c.ask({ type: "create", name: "WBad", numPlayers: 3, botWait: bad }, "lobby")).message ?? "ACCEPTED " + JSON.stringify(bad), /botWait/, JSON.stringify(bad));
  c.close();
});

// Time between a bot being shown "thinking" and its move arriving, as seen by the human.
async function gaps(botWait, unitMs) {
  const s = await boot({ botDelayMs: unitMs });
  const h = await client(s);
  h.autoplay();
  h.send({ type: "create", name: "T" + botWait.replace("-", ""), numPlayers: 3, target: 1, botWait });
  for (let i = 0; i < 300 && !h.msgs.some((m) => m.type === "joined"); i++) await new Promise((r) => setTimeout(r, 10));
  h.send({ type: "setSeat", seat: 1, agent: "greedy" });
  h.send({ type: "setSeat", seat: 2, agent: "greedy" });
  await new Promise((r) => setTimeout(r, 100));
  h.send({ type: "start" });
  for (let i = 0; i < 3000 && !h.msgs.some((m) => m.type === "handOver"); i++) await new Promise((r) => setTimeout(r, 20));
  const st = h.msgs.filter((m) => m.type === "state");
  const out = [];
  for (let i = 0; i < st.length - 1; i++) if (st[i].thinking != null && st[i + 1].thinking == null) out.push(st[i + 1].at - st[i].at);
  h.close();
  return out;
}

test("botWait timing: '1' waits ~1 unit, '6-8' waits 6-8 units and varies (unit = 40ms)", async () => {
  const one = await gaps("1", 40);
  const long = await gaps("6-8", 40);
  console.log("gaps 1:", one.join(","), " gaps 6-8:", long.join(","));
  assert.ok(one.length >= 3 && long.length >= 3, "enough samples");
  assert.ok(Math.min(...one) >= 35 && Math.max(...one) < 150, "1 second ~ 1 unit");
  assert.ok(Math.min(...long) >= 230 && Math.max(...long) < 420, "6-8 within [240, 320] + slack");
  assert.ok(new Set(long.map((g) => Math.round(g / 5))).size > 1, "uniform draw, not a constant");
});

// Type confusion: a number or array whose string form is a key must not become lobby.botWait (the client calls .replace on it).
test("botWait: non-string values whose string form is a valid key are refused", async () => {
  const s = await boot();
  const c = await client(s);
  for (const bad of [1, ["1"], ["3-5"], [["6-8"]]]) {
    const r = await c.ask({ type: "create", name: "TC", numPlayers: 3, botWait: bad }, "lobby");
    assert.equal(r.type, "error", `botWait ${JSON.stringify(bad)} was accepted and echoed as ${JSON.stringify(r.botWait)}`);
    assert.match(r.message, /botWait/);
  }
  c.close();
});
