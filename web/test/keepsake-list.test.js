// Edge cases for the keepsake list (startServer's keepsake option: one object, an array, or nothing).
import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { ITEMS, LOOT } from "../client/cosmetics.js";
import { KEEPSAKES, startServer } from "../server/index.js";

const servers = [];
const BUG = { key: "t-bug", name: "w", items: ["base:bug"], tier: "legendary", title: "A chest for you", message: "bug" };
const MILK = { key: "t-milk", name: "burgerboy", items: ["bomb:milk"], tier: "legendary", title: "A gift for you", message: "milk on them" };
const boot = async (keepsake, lockerFile = path.join(mkdtempSync(path.join(tmpdir(), "kl-")), "l.jsonl")) => {
  const s = await startServer({ botDelayMs: 0, models: [], gamesFile: null, resultsFile: null, lockerFile, ...(keepsake === undefined ? {} : { keepsake }) });
  servers.push(s);
  return s;
};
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
const name = (s, pid, n) => ask(s, { type: "rename", pid, name: n }, "profile");

test("keepsake list: case and surrounding space still match; the chest is the exact milk shape", async () => {
  const s = await boot([BUG, MILK]);
  const r = await name(s, "kl-pid-pad01", "  BURGERBOY ");
  assert.equal(r.type, "profile", JSON.stringify(r));
  const l = await ask(s, { type: "locker", pid: "kl-pid-pad01" });
  assert.deepEqual(l.chest, { title: "A gift for you", message: "milk on them", tier: "legendary", items: ["bomb:milk"] });
});

test("keepsake list: only the exact name matches (burger boy, burgerboy2, burgerboyy get nothing)", async () => {
  const s = await boot([BUG, MILK]);
  for (const [i, n] of ["burger boy", "burgerboy2", "burgerboyy", "xburgerboy"].entries()) {
    const pid = `kl-pid-near${i}`;
    const r = await name(s, pid, n);
    if (r.type === "error") continue;
    const l = await ask(s, { type: "locker", pid });
    assert.equal("chest" in l, false, n);
    assert.equal(l.owned.includes("bomb:milk"), false, n);
  }
});

test("keepsake list: w gets only the bug, burgerboy only the milk, and each other's item is not shared", async () => {
  const s = await boot([BUG, MILK]);
  await name(s, "kl-pid-w0001", "w");
  await name(s, "kl-pid-b0001", "burgerboy");
  const w = await ask(s, { type: "locker", pid: "kl-pid-w0001" });
  assert.deepEqual(w.chest.items, ["base:bug"]);
  assert.equal(w.owned.includes("bomb:milk"), false);
  const b = await ask(s, { type: "locker", pid: "kl-pid-b0001" });
  assert.deepEqual(b.chest.items, ["bomb:milk"]);
  assert.equal(b.owned.includes("base:bug"), false);
  await ask(s, { type: "setLook", pid: "kl-pid-w0001", bomb: "milk" });
  assert.notEqual((await ask(s, { type: "locker", pid: "kl-pid-w0001" })).bomb, "milk", "a non-owner cannot set milk");
});

test("keepsake list: a second pid cannot take the name, and a restart on the same file gives no second chest", async () => {
  const file = path.join(mkdtempSync(path.join(tmpdir(), "kl-")), "l.jsonl");
  const s = await boot([BUG, MILK], file);
  await name(s, "kl-pid-b0001", "burgerboy");
  assert.ok((await ask(s, { type: "locker", pid: "kl-pid-b0001" })).chest);
  const dup = await name(s, "kl-pid-b0002", "BurgerBoy");
  assert.equal(dup.type, "error");
  assert.equal("chest" in (await ask(s, { type: "locker", pid: "kl-pid-b0002" })), false);
  await s.close();
  const s2 = await boot([BUG, MILK], file);
  const again = await ask(s2, { type: "locker", pid: "kl-pid-b0001" });
  assert.equal("chest" in again, false, "once ever across a restart");
  assert.ok(again.owned.includes("bomb:milk"));
  // a different pid holding the name after the restart (the board is replayed from the same file only if a leaderboard
  // file is shared; here a fresh pid names itself) still gets nothing: the gift key is already spent.
  await name(s2, "kl-pid-b0003", "burgerboy");
  assert.equal("chest" in (await ask(s2, { type: "locker", pid: "kl-pid-b0003" })), false, "another pid named burgerboy later");
});

test("keepsake list: no option, null, an empty list, or a single object all behave", async () => {
  for (const opt of [undefined, null, []]) {
    const s = await boot(opt);
    await name(s, "kl-pid-b0001", "burgerboy");
    const l = await ask(s, { type: "locker", pid: "kl-pid-b0001" });
    assert.equal("chest" in l, false, String(JSON.stringify(opt)));
    assert.equal(l.owned.includes("bomb:milk"), false);
  }
  const s = await boot(MILK); // a single object still works
  await name(s, "kl-pid-b0001", "burgerboy");
  assert.deepEqual((await ask(s, { type: "locker", pid: "kl-pid-b0001" })).chest.items, ["bomb:milk"]);
});

test("keepsake list: two entries for the same name give one chest per reply, the next on the next ask", async () => {
  const TWO = { key: "t-two", name: "burgerboy", items: ["base:bug"], tier: "epic", title: "t2", message: "m2" };
  const s = await boot([MILK, TWO]);
  await name(s, "kl-pid-b0001", "burgerboy");
  const a = await ask(s, { type: "locker", pid: "kl-pid-b0001" });
  assert.equal(a.chest.message, "milk on them");
  const b = await ask(s, { type: "locker", pid: "kl-pid-b0001" });
  assert.equal(b.chest.message, "m2");
  assert.equal("chest" in (await ask(s, { type: "locker", pid: "kl-pid-b0001" })), false);
});

// catches: the live list losing macarena extra slowed's Casino or Baseball suit, or one not reaching them as a chest they can wear.
test("keepsake list (live): macarena extra slowed gets the Casino scene, then the Baseball suit, each as a chest once", async () => {
  const s = await boot(KEEPSAKES);
  await name(s, "kl-pid-mac01", "macarena extra slowed");
  const l = await ask(s, { type: "locker", pid: "kl-pid-mac01" });
  assert.deepEqual(l.chest?.items, ["bg:casino"]);
  assert.ok(l.owned.includes("bg:casino"));
  // The next visit brings the second gift, the Sports deck's Baseball suit; after that, nothing more.
  const l2 = await ask(s, { type: "locker", pid: "kl-pid-mac01" });
  assert.deepEqual(l2.chest?.items, ["deck:cms:2"]);
  assert.ok(l2.owned.includes("deck:cms:2"));
  assert.equal("chest" in (await ask(s, { type: "locker", pid: "kl-pid-mac01" })), false, "no third chest");
  await ask(s, { type: "setLook", pid: "kl-pid-mac01", bg: "casino" });
  assert.equal((await ask(s, { type: "locker", pid: "kl-pid-mac01" })).bg, "casino");
});

// catches: the Cinnamon Roll reaching anyone but ozziedafart: by name, crate, fragments or by asking to wear it.
test("keepsake list (live): the Cinnamon Roll is a legendary only ozziedafart gets", async () => {
  assert.equal(ITEMS.get("base:cinnamon").rarity, "legendary");
  assert.equal(LOOT.some((it) => it.id === "base:cinnamon"), false);
  const s = await boot(KEEPSAKES);
  await name(s, "kl-pid-other1", "someone else");
  assert.equal((await ask(s, { type: "locker", pid: "kl-pid-other1" })).owned.includes("base:cinnamon"), false);
  assert.equal((await ask(s, { type: "craft", pid: "kl-pid-other1", item: "base:cinnamon" })).type, "error");
  await ask(s, { type: "setLook", pid: "kl-pid-other1", look: { base: "cinnamon" } });
  assert.equal((await ask(s, { type: "locker", pid: "kl-pid-other1" })).look?.base === "cinnamon", false);
  await name(s, "kl-pid-ozzie1", "ozziedafart");
  const l = await ask(s, { type: "locker", pid: "kl-pid-ozzie1" });
  assert.deepEqual(l.chest?.items, ["base:cinnamon"]);
  await ask(s, { type: "setLook", pid: "kl-pid-ozzie1", look: { base: "cinnamon" } });
  const again = await ask(s, { type: "locker", pid: "kl-pid-ozzie1" });
  assert.equal(again.look.base, "cinnamon");
  assert.equal("chest" in again, false, "once");
});
