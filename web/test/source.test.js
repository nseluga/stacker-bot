// First-touch sources (PROTOCOL.md, `source`): a new player's ?src= tag goes to sources.jsonl once; kept across a restart.
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { startServer } from "../server/index.js";

const servers = [];
const boot = async (dir) => { const s = await startServer({ botDelayMs: 0, models: [], gamesFile: null, resultsFile: path.join(dir, "results.jsonl"), sourcesFile: path.join(dir, "sources.jsonl") }); servers.push(s); return s; };
after(() => Promise.all(servers.map((s) => s.close())));
// No reply to `source`: send it, then a `profile` on the same socket, whose reply means the first was handled.
async function send(server, m) {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  await new Promise((r) => ws.once("open", r));
  const got = [];
  ws.on("message", (d) => got.push(JSON.parse(d)));
  ws.send(JSON.stringify(m));
  ws.send(JSON.stringify({ type: "profile", pid: "src-probe-00" }));
  while (!got.some((x) => x.type === "profile")) await new Promise((r) => setTimeout(r, 5));
  ws.close();
  return got.filter((x) => x.type !== "profile" && x.type !== "hello");
}
const lines = (dir) => readFileSync(path.join(dir, "sources.jsonl"), "utf8").trim().split("\n").map((l) => JSON.parse(l));

test("source: a new player logs once; repeats, veterans and bad input ignored; kept after a restart", async () => {
  const dir = mkdtempSync(path.join(tmpdir(), "src-"));
  const VET = "src-veteran-01";
  writeFileSync(path.join(dir, "results.jsonl"), JSON.stringify({ type: "match", t: Date.now(), rated: false, numPlayers: 3, target: 6, players: [{ id: VET, name: "vet", bot: false }, { id: "bot:greedy", name: "greedy", bot: true }, { id: "bot:random", name: "random", bot: true }], scores: [6, 0, 0] }) + "\n");
  const s = await boot(dir);
  assert.deepEqual(await send(s, { type: "source", pid: "src-newbie-01", src: "tt-ai-03" }), [], "no reply");
  await send(s, { type: "source", pid: "src-newbie-01", src: "ig-story-01" });
  await send(s, { type: "source", pid: VET, src: "tt-ai-03" });
  await send(s, { type: "source", pid: "src-newbie-02", src: "Bad Tag!" });
  await send(s, { type: "source", pid: "src-newbie-03", src: "x".repeat(33) });
  await send(s, { type: "source", pid: "short", src: "direct" });
  let got = lines(dir);
  assert.equal(got.length, 1);
  assert.equal(got[0].pid, "src-newbie-01");
  assert.equal(got[0].src, "tt-ai-03");
  assert.equal(typeof got[0].at, "number");

  const s2 = await boot(dir);
  await send(s2, { type: "source", pid: "src-newbie-01", src: "yt-clutch-02" });
  await send(s2, { type: "source", pid: "src-newbie-04", src: "yt-clutch-02" });
  got = lines(dir);
  assert.deepEqual(got.map((x) => [x.pid, x.src]), [["src-newbie-01", "tt-ai-03"], ["src-newbie-04", "yt-clutch-02"]]);
});
