// QA verify of the Season 2 review-fix commit: report seat change / repeat, typed-text refusals, season roll on any message.
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, existsSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";
import { startServer } from "../server/index.js";

const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function client(server) {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`), msgs = [];
  ws.on("message", (d) => msgs.push(JSON.parse(d)));
  await new Promise((r) => ws.once("open", r));
  const c = { ws, msgs, send: (m) => ws.send(typeof m === "string" ? m : JSON.stringify(m)) };
  c.wait = async (pred, from = 0) => { for (let i = 0; i < 300; i++) { const h = msgs.slice(from).find(pred); if (h) return h; await sleep(10); } throw new Error("timeout " + JSON.stringify(msgs.slice(-3))); };
  c.ask = (m, ...types) => { const from = msgs.length; c.send(m); return c.wait((x) => x.type === "error" || types.includes(x.type), from); };
  return c;
}
const boot = async (dir, o = {}) => {
  const s = await startServer({ botDelayMs: 0, models: [], reportsFile: path.join(dir, "rep.jsonl"), resultsFile: path.join(dir, "r.jsonl"), gamesFile: path.join(dir, "g.jsonl"), ...o });
  servers.push(s);
  return s;
};
const lines = (f) => (existsSync(f) ? readFileSync(f, "utf8").trim().split("\n").filter(Boolean).map((l) => JSON.parse(l)) : []);

test("criterion 2+3: X talks from seat 1 and leaves, Y takes seat 1, third reports it: names Y, no X messages; a repeat adds no line", async () => {
  const dir = mkdtempSync(path.join(tmpdir(), "qa-s2v-")), rep = path.join(dir, "rep.jsonl");
  const s = await boot(dir);
  const host = await client(s), x = await client(s), third = await client(s), y = await client(s);
  const { code } = await host.ask({ type: "create", name: "host", numPlayers: 4 }, "joined");
  await x.ask({ type: "join", code, name: "Xavier" }, "joined");       // seat 1
  await third.ask({ type: "join", code, name: "third" }, "joined");    // seat 2
  x.send({ type: "emote", emoji: "X says hello" });
  await third.wait((m) => m.type === "emote" && m.emoji === "X says hello");
  // Reporter reports X first (seat 1), proving the report set does not carry over to the next person in the chair.
  assert.equal((await third.ask({ type: "report", seat: 1 }, "reported")).type, "reported");
  assert.equal((await third.ask({ type: "report", seat: 1 }, "reported")).type, "reported"); // repeat -> reported again
  assert.equal(lines(rep).length, 1, "repeat wrote no second line");
  assert.deepEqual([lines(rep)[0].about.name, lines(rep)[0].messages], ["Xavier", ["X says hello"]]);
  x.send({ type: "leave" });
  await host.wait((m) => m.type === "lobby" && m.seats[1].kind === "open");
  await y.ask({ type: "join", code, name: "Yolanda" }, "joined");
  assert.equal((await host.ask({ type: "report", seat: 1 }, "reported")).type, "reported"); // a different reporter, to dodge the 10 s cooldown
  const all = lines(rep);
  assert.equal(all.length, 2);
  assert.equal(all[1].about.name, "Yolanda");
  assert.deepEqual(all[1].messages, []);
  assert.ok(!JSON.stringify(all[1]).includes("Xavier") && !JSON.stringify(all[1]).includes("X says hello"));
  for (const c of [host, x, third, y]) c.ws.close();
});

test("criterion 4: emote text with U+2028/2029/202E/2066 is refused; plain, accented, emoji text is relayed", async () => {
  const dir = mkdtempSync(path.join(tmpdir(), "qa-s2v-"));
  const s = await boot(dir);
  const a = await client(s), b = await client(s);
  const { code } = await a.ask({ type: "create", name: "A", numPlayers: 3 }, "joined");
  await b.ask({ type: "join", code, name: "B" }, "joined");
  for (const bad of ["a b", "a b", "a‮b", "a⁦b"]) {
    const r = await a.ask({ type: "emote", emoji: bad }, "emote");
    assert.equal(r.type, "error", JSON.stringify(bad));
    await sleep(1050); // per-seat 1/s limiter
  }
  for (const ok of ["hello there", "héllo wörld café", "nice 😀 hand", "ñandú 🎉"]) {
    a.send({ type: "emote", emoji: ok });
    assert.equal((await b.wait((m) => m.type === "emote" && m.emoji === ok)).seat, 0);
    await sleep(1050);
  }
  a.ws.close(); b.ws.close();
});

test("criterion 5: after 14 days, the next message of any kind rolls the season (results file gets season line), no timer", async () => {
  const DAY = 86400000;
  for (const [label, msg] of [["leaderboard", { type: "leaderboard" }], ["unknown type", { type: "nope" }], ["bad json", "{not json"], ["profile", { type: "profile", pid: "qa-s2v-roll-pid-1234" }]]) {
    const dir = mkdtempSync(path.join(tmpdir(), "qa-s2v-")), rf = path.join(dir, "r.jsonl");
    let t = Date.UTC(2026, 11, 7);
    const s = await boot(dir, { now: () => t });
    const c = await client(s);
    const before = (await c.ask({ type: "leaderboard" }, "leaderboard")).season;
    t += 14 * DAY - 1000;
    c.send(msg); await sleep(150);
    assert.equal(lines(rf).filter((l) => l.type === "season" && l.n > before).length, 0, label + ": not early");
    t += 1000;
    c.send(msg); await sleep(150);
    assert.ok(lines(rf).some((l) => l.type === "season" && l.n === before + 1), label + ": rolled on the message itself: " + readFileSync(rf, "utf8"));
    const after_ = await c.ask({ type: "leaderboard" }, "leaderboard");
    assert.equal(after_.season, before + 1, label);
    assert.equal(after_.seasonEnds, t + 14 * DAY, label);
    c.ws.close();
  }
});
