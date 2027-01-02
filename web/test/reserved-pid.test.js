// A bot's id ("bot:…") and a deleted account's ("deleted:…") belong to the server: nobody may act under one.
import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { startServer } from "../server/index.js";

const s = await startServer({ models: [], rulers: {}, resultsFile: path.join(mkdtempSync(path.join(tmpdir(), "pid-")), "r.jsonl"), gamesFile: null, lockerFile: null, sourcesFile: null, push: null });
after(() => s.close());

async function ask(...msgs) {
  const ws = new WebSocket(`ws://localhost:${s.port}/ws`), got = [];
  ws.on("message", (d) => { const m = JSON.parse(d); if (m.type !== "hello") got.push(m); });
  await new Promise((r) => ws.once("open", r));
  for (const m of [...msgs, { type: "ping" }]) ws.send(JSON.stringify(m));
  for (let i = 0; i < 400 && !got.some((m) => m.type === "pong"); i++) await new Promise((r) => setTimeout(r, 5));
  ws.close();
  return got.filter((m) => m.type !== "pong");
}

// catches: a person seated, named or rated as a bot (its rating would move), or reading and spending a bot's or a
// deleted account's locker and friends, through any message that carries a pid.
test("a bot's or deleted account's id is refused in every message", async () => {
  const messages = [
    { type: "rename", name: "Sneaky" }, { type: "create", name: "Sneaky", numPlayers: 4, target: 6, moveSecs: 20 }, { type: "join", name: "Sneaky", code: "ABCD" },
    { type: "profile" }, { type: "leaderboard" }, { type: "friends" }, { type: "addFriend", name: "Ann" }, { type: "locker" }, { type: "games" }, { type: "setBio", bio: "hi" },
    { type: "peek", code: "ABCD" }, { type: "spectate", code: "ABCD" }, { type: "stacked" }, { type: "trades" },
  ];
  for (const pid of ["bot:specialist-v1.0", "bot:specialist-v0.1", "deleted:12345"])
    for (const m of messages) assert.deepEqual(await ask({ ...m, pid }), [{ type: "error", message: "bad pid" }], `${m.type} as ${pid}`);
});

// catches: the guard refusing real players, whose ids are random and may start with "bot".
test("ordinary ids still work, even one starting with bot", async () => {
  for (const [pid, name] of [["3f0c2a52-7d0e-4f0b-9d55-0f6f2f1f7a11", "Ann"], ["botanist-000001", "Bea"]]) {
    const [p] = await ask({ type: "rename", name, pid });
    assert.deepEqual([p.type, p.name], ["profile", name]);
  }
});
