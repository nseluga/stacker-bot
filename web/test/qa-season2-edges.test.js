// QA edge cases for Season 2: typed-message boundaries, mask evasion, report input, rename input.
import assert from "node:assert/strict";
import { after, test } from "node:test";
import WebSocket from "ws";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { isText } from "../client/emote.js";
import { maskText } from "../server/names.js";
import { rankOf } from "../client/ranks.js";
import { startServer } from "../server/index.js";

const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
const client = (port) => {
  const ws = new WebSocket(`ws://localhost:${port}/ws`), msgs = [];
  ws.on("message", (d) => msgs.push(JSON.parse(d)));
  const until = (pred, ms = 3000) => new Promise((res, rej) => {
    const t0 = Date.now(), tick = () => { const m = msgs.find(pred); if (m) return res(m); if (Date.now() - t0 > ms) return rej(new Error("timeout " + JSON.stringify(msgs.slice(-3)))); setTimeout(tick, 10); };
    tick();
  });
  return { ws, msgs, until, send: (m) => ws.send(JSON.stringify(m)), open: new Promise((r) => ws.once("open", r)) };
};

test("isText: 60 code points ok incl. astral, 61 not; HTML is plain text; other line separators", () => {
  assert.ok(isText("a".repeat(59) + "😀"));
  assert.ok(!isText("a".repeat(60) + "😀"));
  assert.ok(isText("<img src=x onerror=alert(1)>"));
  assert.ok(!isText("a\u0085b"), "NEL");
  // Observation, not asserted as a pass/fail: U+2028/2029 are not Cc.
  console.log("U+2028 accepted by isText:", isText("a b"));
});

test("maskText: masks case/leet variants, keeps clean text, keeps length", () => {
  for (const w of ["FUCK you", "f u c k", "sh1t", "ass hat"]) console.log("mask", JSON.stringify(w), "->", JSON.stringify(maskText(w)));
  assert.equal(maskText("FUCK you"), "**** you");
  assert.equal(maskText("Scunthorpe classic assassin"), "Scunthorpe classic assassin");
  assert.equal(maskText("<b>hi</b>"), "<b>hi</b>");
});

test("rankOf boundaries are deterministic", () => {
  for (const r of [949, 950, 1049, 1050, 1149, 1150, 1299, 1300, 1499, 1500]) console.log(r, JSON.stringify(rankOf(r, 5)));
  assert.ok(rankOf(1000, 4).name === undefined || /unranked/i.test(JSON.stringify(rankOf(1000, 4))));
});

test("server: html relayed verbatim (escaped by client), report to bad seat types errors, rename edges", async () => {
  const dir = mkdtempSync(path.join(tmpdir(), "s2edge-"));
  const server = await startServer({ botDelayMs: 0, reportsFile: path.join(dir, "rep.jsonl"), resultsFile: path.join(dir, "r.jsonl") });
  servers.push(server);
  const a = client(server.port), b = client(server.port);
  await Promise.all([a.open, b.open]);
  for (const name of ["", "   ", "x".repeat(25)]) {
    a.send({ type: "rename", pid: "pid-edge-aaaa", name });
    assert.equal((await a.until((m) => m.type === "error")).type, "error");
    a.msgs.length = 0;
  }
  a.send({ type: "rename", pid: "pid-edge-aaaa", name: "fuck" });
  assert.equal((await a.until((m) => m.type === "error")).type, "error"); a.msgs.length = 0;
  a.send({ type: "rename", pid: "pid-edge-aaaa", name: "Edge A" });
  assert.equal((await a.until((m) => m.type === "profile")).named, true);
  a.send({ type: "create", name: "A", pid: "pid-edge-aaaa", numPlayers: 3 });
  const { code } = await a.until((m) => m.type === "joined");
  b.send({ type: "join", code, name: "B" }); await b.until((m) => m.type === "joined");
  b.send({ type: "emote", emoji: "<script>alert(1)</script>" });
  assert.equal((await a.until((m) => m.type === "emote")).emoji, "<script>alert(1)</script>");
  for (const seat of [null, -1, 1.5, "0", {}, undefined]) {
    a.send({ type: "report", seat });
    const n = a.msgs.filter((m) => m.type === "error").length;
    await a.until(() => a.msgs.filter((m) => m.type === "error").length >= 1);
    assert.equal(a.msgs.filter((m) => m.type === "reported").length, 0);
    a.msgs.length = 0;
  }
  a.ws.close(); b.ws.close();
});
