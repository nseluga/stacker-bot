// Nate's Seed 0 items (the Mudd deck and Myco): given by the live KEEPSAKES list to his season name only, never in a
// crate or craftable, and playable once held.
import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { LOOT, cleanCards, cleanLook, craftable, deckPieces, themeOf } from "../client/cosmetics.js";
import { AVATARS } from "../client/avatars.js";
import { FULL_CSS, fullBack, isFullArt } from "../client/card-full.js";
import { KEEPSAKES, startServer } from "../server/index.js";

const MUDD = [...deckPieces("mudd"), "base:myco"];
const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
async function ask(server, m, want = "locker") {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  await new Promise((r) => ws.once("open", r));
  const reply = new Promise((r) => ws.on("message", (d) => { const x = JSON.parse(d); if (x.type === want || x.type === "error") r(x); }));
  ws.send(JSON.stringify(m));
  const x = await reply;
  ws.close();
  return x;
}

test("mudd: catalog, art and personal flags", () => {
  assert.equal(themeOf("mudd").cards["0:2"], "The Diamond");
  assert.ok(isFullArt("mudd"));
  assert.ok(AVATARS.some(([k]) => k === "myco"));
  for (const id of MUDD) assert.equal(craftable(id), false, id);
  assert.equal(LOOT.some((it) => MUDD.includes(it.id)), false);
  assert.match(FULL_CSS, /ca-chaos/);
  assert.equal(cleanCards({ 0: "mudd" }, new Set()).toString(), cleanCards({}, new Set()).toString());
  assert.equal(cleanCards({ 0: "mudd" }, new Set(MUDD))[0], "mudd");
  assert.equal(cleanLook({ base: "myco" }, new Set()).base, "plain");
  assert.equal(cleanLook({ base: "myco" }, new Set(MUDD)).base, "myco");
});

test("mudd: the live keepsake gives every piece to its name, once, and nobody else", async () => {
  const k = KEEPSAKES.find((x) => x.key === "seed0-mudd");
  assert.deepEqual(k.items, MUDD);
  const lockerFile = path.join(mkdtempSync(path.join(tmpdir(), "mudd-")), "l.jsonl");
  const s = await startServer({ botDelayMs: 0, models: [], gamesFile: null, resultsFile: null, lockerFile, keepsake: KEEPSAKES });
  servers.push(s);
  await ask(s, { type: "rename", pid: "mudd-other-00001", name: "someone" }, "profile");
  const other = await ask(s, { type: "locker", pid: "mudd-other-00001" });
  assert.equal(other.chest?.title === k.title, false);
  assert.equal(other.owned.some((id) => MUDD.includes(id)), false);
  await ask(s, { type: "rename", pid: "mudd-nate-000001", name: k.name }, "profile");
  const first = await ask(s, { type: "locker", pid: "mudd-nate-000001" });
  assert.deepEqual(first.chest.items, MUDD);
  for (const id of MUDD) assert.ok(first.owned.includes(id), id);
  assert.equal("chest" in (await ask(s, { type: "locker", pid: "mudd-nate-000001" })), false);
});

test("the deck is named Seed 0 and has its own myco back, in its own colours; other decks keep line-work backs", () => {
  assert.equal(themeOf("mudd").name, "Seed 0");
  assert.match(fullBack("mudd"), /back-own/);
  assert.match(fullBack("mudd"), />0<\/text>/);
  assert.doesNotMatch(fullBack("cms"), /back-own/);
});
