// marsz's North Shore cap: her keepsake gives it once, nobody else gets it, can unlock it or sees it in the Locker.
import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { register } from "node:module";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { avatarSvg } from "../client/avatars.js";
import { LOOT, cleanLook, craftable } from "../client/cosmetics.js";
import { KEEPSAKES, startServer } from "../server/index.js";

register("./qa-ui-hooks.mjs", import.meta.url);
globalThis.location = { hash: "" };
globalThis.dispatchEvent ??= () => {};
const { lockerHtml, onLocker, onLockerClick } = await import("../client/locker.js");
const CAP = "hat:sharkcap", LOOK = { base: "custom", hat: "sharkcap" };
let server;
after(() => server?.close());
async function ask(m, want = "locker") {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  await new Promise((r) => ws.once("open", r));
  const reply = new Promise((r) => ws.on("message", (d) => { const x = JSON.parse(d); if (x.type === want || x.type === "error") r(x); }));
  ws.send(JSON.stringify(m));
  const x = await reply;
  ws.close();
  return x;
}

test("the cap: never loot or craftable, worn only when held, and drawn", () => {
  assert.equal(LOOT.some((it) => it.id === CAP), false);
  assert.equal(craftable(CAP), false);
  assert.equal(cleanLook(LOOK, new Set()).hat, "none");
  assert.equal(cleanLook(LOOK, new Set([CAP])).hat, "sharkcap");
  assert.notEqual(avatarSvg(LOOK), avatarSvg({ ...LOOK, hat: "none" }));
});

test("the live keepsake gives it to marsz, any case, once, and to nobody else", async () => {
  const lockerFile = path.join(mkdtempSync(path.join(tmpdir(), "cap-")), "l.jsonl");
  server = await startServer({ botDelayMs: 0, models: [], gamesFile: null, resultsFile: null, lockerFile, keepsake: KEEPSAKES });
  await ask({ type: "rename", pid: "cap-other-000001", name: "someone" }, "profile");
  assert.equal((await ask({ type: "locker", pid: "cap-other-000001" })).owned.includes(CAP), false);
  await ask({ type: "rename", pid: "cap-marsz-000001", name: "Marsz" }, "profile");
  const got = await ask({ type: "locker", pid: "cap-marsz-000001" });
  assert.deepEqual(got.chest.items, [CAP]);
  assert.ok(got.owned.includes(CAP));
  assert.equal("chest" in (await ask({ type: "locker", pid: "cap-marsz-000001" })), false);
});

// catches: the cap showing as a locked tile to everyone else, in the Hat tab or under the premade skins.
test("the Locker lists it only to whoever holds it", () => {
  const html = (owned, tab) => {
    onLocker({ type: "locker", crates: {}, owned, frags: 0, pass: { season: "2026-12", xp: 0, claimed: [] }, look: null, cards: null, picked: false });
    onLockerClick("lkTab", { dataset: { tab } });
    if (tab === "build") onLockerClick("lkSlot", { dataset: { slot: "hat" } });
    return lockerHtml();
  };
  for (const tab of ["build", "skins"]) {
    assert.equal(html([], tab).includes(CAP), false, tab);
    assert.ok(html([CAP], tab).includes(CAP), tab);
  }
});
