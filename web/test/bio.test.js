// Profile bio: setBio saves a masked one-line bio, others see it by name, "" clears it, it survives a restart.
import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { startServer } from "../server/index.js";

const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
const boot = async (resultsFile) => { const s = await startServer({ botDelayMs: 0, models: [], resultsFile, gamesFile: null }); servers.push(s); return s; };
async function client(server) {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  const msgs = [];
  ws.on("message", (d) => msgs.push(JSON.parse(d)));
  await new Promise((r) => ws.once("open", r));
  return { close: () => ws.close(), ask: async (m, t) => {
    const from = msgs.length;
    ws.send(JSON.stringify(m));
    for (let i = 0; i < 400; i++) {
      const hit = msgs.slice(from).find((x) => x.type === "error" || x.type === t);
      if (hit) return hit;
      await new Promise((r) => setTimeout(r, 10));
    }
    throw new Error("no reply " + JSON.stringify(m));
  } };
}

// catches: bio not saved or not shown to others, profanity stored raw, multi-line or over-long bios accepted,
// clearing not possible, bios lost on restart.
test("setBio: saves trimmed and masked, others see it, limits enforced, empty clears, survives restart", async () => {
  const file = path.join(mkdtempSync(path.join(tmpdir(), "bio-")), "r.jsonl");
  const pid = "bio-pid-0001";
  let c = await client(await boot(file));
  assert.equal((await c.ask({ type: "profile", pid }, "profile")).bio, "");
  assert.equal((await c.ask({ type: "rename", pid, name: "Bia" }, "profile")).name, "Bia");
  assert.equal((await c.ask({ type: "setBio", pid, bio: "  Big Two since 2009  " }, "profile")).bio, "Big Two since 2009");
  assert.equal((await c.ask({ type: "setBio", pid, bio: "what the fuck" }, "profile")).bio.includes("fuck"), false);
  for (const bad of ["two\nlines", "x".repeat(121), 7, "a‮b"])
    assert.match((await c.ask({ type: "setBio", pid, bio: bad }, "profile")).message, /bio/, JSON.stringify(bad));
  assert.equal((await c.ask({ type: "setBio", pid, bio: "x".repeat(120) }, "profile")).bio.length, 120);
  assert.equal((await c.ask({ type: "setBio", pid: "short", bio: "hi" }, "profile")).message, "bad pid");
  assert.equal((await c.ask({ type: "setBio", pid, bio: "Plays fast" }, "profile")).bio, "Plays fast");
  c.close();

  c = await client(await boot(file)); // restart: replayed from the file
  assert.equal((await c.ask({ type: "profile", pid }, "profile")).bio, "Plays fast");
  assert.equal((await c.ask({ type: "setBio", pid, bio: "   " }, "profile")).bio, "");
  assert.equal((await c.ask({ type: "profile", pid }, "profile")).bio, "");
  c.close();
});
