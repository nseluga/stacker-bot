// QA edge cases for the "guau" phrase emote: ownership on the wire (seat and watcher), unlock paths (fragments,
// crates), persistence across a restart, and the reel / orbit CSS.
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { CRAFT_COST, ITEMS, KEPT, rollCrate, seeded } from "../client/cosmetics.js";
import { ANIMS, emoteMs } from "../client/emote.js";
import { startServer } from "../server/index.js";

const LOCKED = "unlock that emote in your Locker first";
const servers = [];
const tmp = (f) => path.join(mkdtempSync(path.join(tmpdir(), "guau-")), f);
const boot = async (o) => { const s = await startServer({ botDelayMs: 0, models: [], gamesFile: null, ...o }); servers.push(s); return s; };
after(() => Promise.all(servers.map((s) => s.close())));
async function client(server) {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  const msgs = [];
  ws.on("message", (d) => msgs.push(JSON.parse(d)));
  await new Promise((r) => ws.once("open", r));
  const c = { msgs, send: (m) => ws.send(JSON.stringify(m)), close: () => ws.close() };
  c.until = async (f, from = 0) => { for (let i = 0; i < 400; i++) { const h = msgs.slice(from).find(f); if (h) return h; await new Promise((r) => setTimeout(r, 10)); } throw new Error("timeout"); };
  c.ask = (m, t) => { const from = msgs.length; c.send(m); return c.until((x) => x.type === "error" || x.type === t, from); };
  c.emotes = () => msgs.filter((m) => m.type === "emote");
  return c;
}
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const OWNER = "guau-owner-pid-01", NEWBIE = "guau-newbie-pid-1";

test("guau over the wire: owner's reaches the whole table and watchers; a newcomer and a watcher without it relay nothing", async () => {
  const lockerFile = tmp("l.jsonl");
  writeFileSync(lockerFile, JSON.stringify({ type: "open", id: OWNER, tier: "epic", items: ["emote:guau"] }) + "\n");
  const s = await boot({ resultsFile: tmp("r.jsonl"), lockerFile });
  const [o, n, w] = [await client(s), await client(s), await client(s)];
  for (const [c, pid, name] of [[o, OWNER, "Owner"], [n, NEWBIE, "Newbie"]]) assert.equal((await c.ask({ type: "rename", pid, name }, "profile")).type, "profile");
  o.send({ type: "create", name: "Owner", pid: OWNER, numPlayers: 3 });
  const made = await o.until((m) => m.type === "joined" || m.type === "error");
  assert.equal(made.type, "joined", made.message);
  const { code } = made;
  n.send({ type: "join", code, name: "Newbie", pid: NEWBIE });
  await n.until((m) => m.type === "joined");
  w.send({ type: "spectate", code, name: "Watcher", pid: "guau-watcher-pid1" });
  await w.until((m) => m.type === "lobby");

  for (const c of [n, w]) for (const emoji of ["guau", " guau", "guau  "]) assert.equal((await c.ask({ type: "emote", emoji }, "emote")).message, LOCKED, JSON.stringify(emoji));
  await wait(100);
  assert.deepEqual([o, n, w].flatMap((c) => c.emotes()), [], "nothing relayed");

  o.send({ type: "emote", emoji: "guau" });
  for (const c of [o, n, w]) assert.deepEqual(await c.until((m) => m.type === "emote"), { type: "emote", seat: 0, emoji: "guau" });
  // one a second still applies: an immediate second guau is dropped quietly
  o.send({ type: "emote", emoji: "guau" });
  await wait(150);
  assert.equal(n.emotes().length, 1);
  o.close(); n.close(); w.close();
});

test("guau unlocks with exactly the epic fragment cost, not one less, and survives a restart", async () => {
  const lockerFile = tmp("l.jsonl"), resultsFile = tmp("r.jsonl");
  writeFileSync(lockerFile, [{ type: "open", id: OWNER, tier: "common", items: [], frags: CRAFT_COST.epic }, { type: "open", id: NEWBIE, tier: "common", items: [], frags: CRAFT_COST.epic - 1 }].map((x) => JSON.stringify(x)).join("\n") + "\n");
  let s = await boot({ resultsFile, lockerFile });
  let c = await client(s);
  assert.equal((await c.ask({ type: "craft", pid: NEWBIE, item: "emote:guau" }, "locker")).message, "not enough fragments");
  const got = await c.ask({ type: "craft", pid: OWNER, item: "emote:guau" }, "locker");
  assert.equal(got.crafted, "emote:guau");
  assert.equal(got.frags, 0);
  c.close();
  await s.close(); servers.splice(servers.indexOf(s), 1);
  s = await boot({ resultsFile, lockerFile });
  c = await client(s);
  assert.ok((await c.ask({ type: "locker", pid: OWNER }, "locker")).owned.includes("emote:guau"));
  assert.ok(!(await c.ask({ type: "locker", pid: NEWBIE }, "locker")).owned.includes("emote:guau"));
  c.close();
});

test("guau is an epic crate drop and is not handed to kept (early) accounts", () => {
  assert.equal(ITEMS.get("emote:guau").rarity, "epic");
  assert.ok(!KEPT.has("emote:guau"));
  const rand = seeded(11), seen = new Set();
  for (let i = 0; i < 20000 && !seen.has("emote:guau"); i++) seen.add(rollCrate("epic", new Set(), rand)[0]);
  assert.ok(seen.has("emote:guau"));
});

test("guau css: reel and orbit end at rest and invisible inside the bubble's 2.5 s; reduced motion covers both targets", () => {
  const css = readFileSync(new URL("../client/camera.css", import.meta.url), "utf8");
  assert.deepEqual(ANIMS.guau, ["reel", "⭐"]);
  assert.equal(emoteMs("guau"), 2500);
  assert.match(css, /\.pod\.emo-reel \{ --emo: reel 2\.5s ease-in-out both; \}/);
  assert.match(css, /\.pod\.emo-reel \.emofx \{[^}]*animation: orbit 2\.5s linear var\(--tel, 0ms\) both;/);
  assert.match(css, /@keyframes reel \{[^\n]*\n[^\n]*87%, 100% \{ transform: none; \} \}/);
  assert.match(css, /@keyframes orbit \{[\s\S]*?92%, 100% \{ opacity: 0;/);
  const still = css.split("\n").find((l) => l.startsWith("@media (prefers-reduced-motion: reduce)") && l.includes(".pod .face"));
  assert.ok(still?.includes(".pod .emofx") && still.includes("animation: none !important"));
});
