// QA edge cases for referrals: bot names, name case/space, not-a-string pid, no crate on any rejection, cap boundary.
import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";
import { startServer } from "../server/index.js";

const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
async function ask(server, m) {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  const got = [];
  ws.on("message", (d) => got.push(JSON.parse(d)));
  await new Promise((r) => ws.once("open", r));
  ws.send(JSON.stringify(m));
  for (let i = 0; i < 400; i++) { const x = got.find((y) => ["locker", "error", "profile"].includes(y.type)); if (x) { ws.close(); return x; } await new Promise((r) => setTimeout(r, 5)); }
  throw new Error("no reply");
}
test("refer edges: bot names, rejections leave no crate, name match is exact, cap boundary is exactly 10", async () => {
  const dir = mkdtempSync(path.join(tmpdir(), "refq-"));
  const s = await startServer({ botDelayMs: 0, models: [], gamesFile: null, resultsFile: path.join(dir, "results.jsonl"), crateRandom: () => 0 }); servers.push(s);
  assert.equal((await ask(s, { type: "rename", pid: "qa-inviter-001", name: "QaInviter" })).type, "profile");
  for (const bot of ["greedy", "random", "Greedy", " random "]) {
    const r = await ask(s, { type: "refer", pid: "qa-newbie-bot0", name: bot });
    assert.equal(r.type, "error", `bot name ${bot}`);
    assert.equal(r.message, "no player goes by that name");
  }
  for (const bad of [null, 12, {}, ["QaInviter"], ""]) assert.equal((await ask(s, { type: "refer", pid: "qa-newbie-bad0", name: bad })).type, "error");
  for (const pid of [null, 12, {}, "x".repeat(65)]) assert.equal((await ask(s, { type: "refer", pid, name: "QaInviter" })).message, "bad pid");
  // after all rejections: no crate for the would-be newcomer or the inviter
  assert.equal((await ask(s, { type: "locker", pid: "qa-newbie-bot0" })).crates.legendary, 0);
  assert.equal((await ask(s, { type: "locker", pid: "qa-newbie-bad0" })).crates.legendary, 0);
  assert.equal((await ask(s, { type: "locker", pid: "qa-inviter-001" })).crates.legendary, 0);
  // case-insensitive name works
  assert.equal((await ask(s, { type: "refer", pid: "qa-newbie-c001", name: "QaInviter" })).crates.legendary, 1);
  // 9 more -> inviter at exactly 10; the 11th gives newcomer only
  for (let i = 2; i <= 10; i++) await ask(s, { type: "refer", pid: `qa-newbie-c${String(i).padStart(3, "0")}`, name: "QaInviter" });
  assert.equal((await ask(s, { type: "locker", pid: "qa-inviter-001" })).crates.legendary, 10);
  assert.equal((await ask(s, { type: "refer", pid: "qa-newbie-c011", name: "QaInviter" })).crates.legendary, 1);
  assert.equal((await ask(s, { type: "locker", pid: "qa-inviter-001" })).crates.legendary, 10);
});
