// QA edges for the read-only peek at someone else's Locker (#locker=NAME) and the 1 s bot-wait default.
import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import { register } from "node:module";
import WebSocket from "ws";

import { startServer } from "../server/index.js";

register("./qa-ui-hooks.mjs", import.meta.url);
// locker.js reads location/localStorage/dispatchEvent at call time: stub just enough for node.
const sent = [];
globalThis.location = { hash: "" };
globalThis.dispatchEvent ??= () => {};
const { peekHtml, lockerOpen, onLocker, onLockerClick, lockerHtml } = await import("../client/locker.js");
const { profileHtml } = await import("../client/render.js");

const dir = () => mkdtempSync(path.join(tmpdir(), "qapeek-"));
const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
async function client(server) {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  const msgs = [];
  ws.on("message", (d) => msgs.push(JSON.parse(d)));
  await new Promise((r) => ws.once("open", r));
  return {
    ws, msgs,
    async ask(m, t) {
      const from = msgs.length;
      ws.send(JSON.stringify(m));
      for (let i = 0; i < 300; i++) {
        const hit = msgs.slice(from).find((x) => x.type === "error" || x.type === t);
        if (hit) return hit;
        await new Promise((r) => setTimeout(r, 10));
      }
      throw new Error("no reply " + JSON.stringify(m));
    },
  };
}

test("player reply: a bot has locker null, a ranked human has it, never any pid", async () => {
  const d = dir(), file = path.join(d, "results.jsonl");
  writeFileSync(file, JSON.stringify({ type: "season", n: 2, t: Date.now() }) + "\n" + JSON.stringify({ type: "match", t: 1, rated: true, numPlayers: 4, target: 6, scores: [6, 2, 1, 0],
    players: [{ id: "pid-secret-aaaa", name: "Ana", bot: false }, { id: "bot:x", name: "stackerbot v0.1", bot: true }, { id: "bot:x", name: "stackerbot v0.1", bot: true }, { id: "pid-secret-cccc", name: "Cy", bot: false }] }) + "\n");
  const s = await startServer({ botDelayMs: 0, models: [], resultsFile: file, gamesFile: path.join(d, "g.jsonl") });
  servers.push(s);
  const c = await client(s);
  const bot = await c.ask({ type: "player", name: "stackerbot v0.1" }, "player");
  assert.equal(bot.bot, true);
  assert.equal(bot.locker, null);
  const ana = await c.ask({ type: "player", name: "Ana" }, "player");
  assert.equal(ana.bot, false);
  assert.deepEqual(Object.keys(ana.locker).sort(), ["bomb", "cards", "look", "owned", "picked"]);
  assert.equal(ana.locker.picked, false); // never set a look: server default, not a crash
  assert.ok(ana.locker.look && typeof ana.locker.look === "object");
  assert.ok(!JSON.stringify(c.msgs).includes("pid-secret"));
  c.ws.close();
});

test("player reply: name-only unranked player gets a locker; a keepsake account's owned list carries the kept items", async () => {
  const d = dir();
  const s = await startServer({ botDelayMs: 0, models: [], resultsFile: path.join(d, "r.jsonl"), gamesFile: path.join(d, "g.jsonl") });
  servers.push(s);
  const c = await client(s);
  await c.ask({ type: "rename", pid: "named-only-pid-1", name: "Newbie" }, "profile");
  const p = await c.ask({ type: "player", name: "Newbie" }, "player");
  assert.equal(p.rating, null); // unranked
  assert.ok(p.locker, "named but unranked still has a locker");
  assert.ok(Array.isArray(p.locker.owned));
  assert.equal(p.locker.bomb, "normal");
  assert.ok(!JSON.stringify(p).includes("named-only-pid-1"));
  assert.ok(!("crates" in p.locker) && !("frags" in p.locker) && !("pass" in p.locker) && !("bg" in p.locker));
  // Case: the lookup is exact, so another casing is missing, not someone else's locker.
  assert.equal((await c.ask({ type: "player", name: "newbie" }, "player")).missing, true);
  // Junk names never throw.
  for (const name of [null, 5, {}, "", "__proto__"]) {
    const r = await c.ask({ type: "player", name }, "player");
    assert.equal(r.missing, true);
  }
  c.ws.close();
});

test("peek a locker is read-only on the server: asking for a player changes neither locker", async () => {
  const d = dir();
  const s = await startServer({ botDelayMs: 0, models: [], resultsFile: path.join(d, "r.jsonl"), gamesFile: path.join(d, "g.jsonl"), crateRandom: () => 0 });
  servers.push(s);
  const a = await client(s), b = await client(s);
  await a.ask({ type: "rename", pid: "owner-pid-aaaa", name: "Owner" }, "profile");
  await b.ask({ type: "rename", pid: "viewer-pid-bbbb", name: "Viewer" }, "profile");
  const before = { a: await a.ask({ type: "locker", pid: "owner-pid-aaaa" }, "locker"), b: await b.ask({ type: "locker", pid: "viewer-pid-bbbb" }, "locker") };
  for (let i = 0; i < 3; i++) await b.ask({ type: "player", name: "Owner" }, "player");
  const strip = ({ daily, gift, chest, ...x }) => x;
  assert.deepEqual(strip(await a.ask({ type: "locker", pid: "owner-pid-aaaa" }, "locker")), strip({ ...before.a, daily: 0 }));
  assert.deepEqual(strip(await b.ask({ type: "locker", pid: "viewer-pid-bbbb" }, "locker")), strip({ ...before.b, daily: 0 }));
  a.ws.close(); b.ws.close();
});

// ---- client: the peek screen ----
const own = { type: "locker", crates: { common: 2, rare: 0, epic: 0, legendary: 0 }, owned: ["bg:notebook"], frags: 77, pass: { season: 3, xp: 5, claimed: [] }, look: { base: "custom", eyes: "sleepy" }, cards: {}, bg: "patio", bomb: "normal", picked: true };
const theirs = { owned: ["base:bug"], look: { base: "custom", eyes: "happy" }, cards: {}, bomb: "normal", picked: true };
function setup(hash) {
  sent.length = 0;
  globalThis.location.hash = hash;
  lockerOpen((m) => sent.push(m), "viewer-pid");
  onLocker(own);
  sent.length = 0;
}

test("peekHtml: title, no Crates tab, no craft/Play/pick actions, no nudge, no own numbers; own state is restored after", () => {
  setup("#locker=Ada");
  const ownBefore = lockerHtml();
  for (const tab of ["build", "skins", "decks", "scenes", "emotes", "bombs", "crates"]) {
    onLockerClick("lkTab", { dataset: { tab } });
    const h = peekHtml("Ada", { name: "Ada", ask: "Ada", locker: { ...theirs, owned: ["base:bug", "deck:animals:0"] } });
    assert.match(h, /Ada's Locker/);
    assert.doesNotMatch(h, /data-tab="crates"/, tab);
    assert.doesNotMatch(h, /data-act="lkCraft"|data-act="lkPlay"|data-act="lkOpen"|nudge|save your code|77 fragments/i, tab);
    assert.doesNotMatch(h, />Stacker Pass<|data-act="passPop"/, tab);
    assert.match(h, /href="#player=Ada"/);
  }
  assert.equal(lockerHtml(), ownBefore, "own screen draws from own state afterwards");
  assert.match(lockerHtml(), /77 fragments/);
});

test("peek click guard: pick/play/craft/open/base/bg/bomb/save do nothing and send nothing", async () => {
  setup("#locker=Ada");
  peekHtml("Ada", { name: "Ada", ask: "Ada", locker: theirs });
  for (const act of ["lkPick", "lkBase", "lkPlay", "lkCraft", "lkOpen", "lkBg", "lkBomb"]) {
    const el = { dataset: { item: "skin:tan", theme: "animals", tier: "common" }, disabled: false };
    assert.equal(onLockerClick(act, el), false, act);
    assert.equal(el.disabled, false, act + " did not touch the button");
  }
  await new Promise((r) => setTimeout(r, 450)); // past the 350 ms save debounce
  assert.deepEqual(sent, [], "nothing sent to the server");
  assert.match(lockerHtml(), /sleepy|77 fragments/); // own draft untouched
});

test("peek allowed clicks: tabs, slots, deck view still redraw; a null-locker player and a loading state render a stub", () => {
  setup("#locker=Ada");
  assert.equal(onLockerClick("lkTab", { dataset: { tab: "decks" } }), true);
  assert.equal(onLockerClick("lkSlot", { dataset: { slot: "hat" } }), true);
  assert.equal(onLockerClick("lkView", { dataset: { theme: "animals" } }), true);
  assert.match(peekHtml("Bot", { name: "Bot", ask: "Bot", locker: null }), /Nothing to show/);
  assert.match(peekHtml("Bot", undefined), /Loading/);
  assert.match(peekHtml("<b>x</b>", { ask: "<b>x</b>", locker: theirs }), /&#60;b&#62;x&#60;\/b&#62;'s Locker/); // name escaped
  assert.doesNotMatch(peekHtml("<b>x</b>", { ask: "<b>x</b>", locker: theirs }), /<b>x<\/b>'s/);
});

test("Player page: bot (locker null) or unranked-without-locker shows no avatar badge or Locker button; name is URL-encoded", () => {
  const base = { name: "A B&C", ask: "A B&C", rating: null, rated: { matches: 0, wins: 0 }, recent: [], picks: { moves: 0, best: 0 }, value: null, medals: [] };
  const h = profileHtml({ ...base, locker: theirs }, null);
  assert.match(h, /href="#locker=A%20B%26C"/);
  assert.doesNotMatch(profileHtml({ ...base, bot: true, locker: null }, null), /#locker|pbadge/);
  assert.doesNotMatch(profileHtml({ ...base }, null), /#locker|pbadge/); // old server: no locker field
});

test("create without botWait on a live server: bots wait 1 s, not 3-5 (BOT_WAITS fallback + lobby)", async () => {
  const { BOT_WAITS } = await import("../server/index.js");
  assert.deepEqual(BOT_WAITS["1"], [1, 1]);
  const d = dir();
  const s = await startServer({ botDelayMs: 0, models: [], resultsFile: path.join(d, "r.jsonl"), gamesFile: path.join(d, "g.jsonl") });
  servers.push(s);
  const c = await client(s);
  assert.equal((await c.ask({ type: "create", name: "Q", numPlayers: 3, botWait: undefined }, "lobby")).botWait, "1");
  // an explicit value is untouched, junk still refused
  const e = await client(s);
  assert.equal((await e.ask({ type: "create", name: "R", numPlayers: 3, botWait: "3-5" }, "lobby")).botWait, "3-5");
  const f = await client(s);
  assert.match((await f.ask({ type: "create", name: "R", numPlayers: 3, botWait: "2" }, "error")).message, /botWait/);
  c.ws.close(); e.ws.close(); f.ws.close();
});
