// Season 2 (January 2027): its Stacker Pass, the days its items come out, the New Year notice, and Season 1's
// unclaimed rewards.
import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { register } from "node:module";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { AURAS, ITEMS, LOOT, PASSES, XP_PER_TIER, craftable, isOut, stockCrates } from "../client/cosmetics.js";
import { openLocker } from "../server/locker.js";
import { NEW_YEAR, startServer } from "../server/index.js";

register("./qa-ui-hooks.mjs", import.meta.url); // client imports "/engine/..."
globalThis.location = { hash: "" };
globalThis.dispatchEvent ??= () => {};
const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const MIDNIGHT = Date.UTC(2027, 0, 1, 8), HOUR = 3600_000; // Jan 1, Pacific
const EARLY = ["hat:straw", "hat:visor", "glasses:snorkel", "emote:shave ice", "hat:palm", "bomb:coconut", "base:pineapple", "base:volcano"];
const PASS = ["emote:shaka", "hairColor:sunset", "face:sunscreen", "glasses:plumeria", "outfit:lei", "hat:sunflower", "face:hibiscus", "base:surfer", "bg:falls", "emote:cold brew"];
const HATE = "emote:I hate you stackerbot"; // straight to the crates, no pass

test("the pass: 30 tiers, Nate's rewards where he put them, only the last one pass-only", () => {
  const { tiers } = PASSES["2027-01"];
  assert.equal(tiers.length, 30);
  assert.deepEqual(Object.fromEntries(tiers.flatMap((t, i) => (t.item ? [[i + 1, t.item]] : []))), {
    1: "emote:shaka", 3: "hairColor:sunset", 5: "face:sunscreen", 8: "glasses:plumeria", 12: "outfit:lei", 15: "hat:sunflower",
    18: "face:hibiscus", 20: "base:surfer", 25: "bg:falls", 28: "emote:cold brew", 30: "base:luau" });
  assert.deepEqual(tiers.filter((t) => ITEMS.get(t.item)?.exclusive).map((t) => t.item), ["base:luau"]);
  assert.equal(AURAS["base:luau"], "bloom");
});

test("the days: nothing new before Jan 1; crates take one emote that day, the eight on Jan 15 and the pass's ten on Feb 1, never Luau", () => {
  const all = [...EARLY, ...PASS, "base:luau", HATE];
  const at = (day) => { stockCrates(day); return [all.filter((id) => isOut(ITEMS.get(id))), all.filter(craftable), LOOT.length]; };
  const [, , base] = at("2026-12-31");
  assert.deepEqual(at("2026-12-31"), [[], [], base]);
  assert.deepEqual(at("2027-01-01"), [[...PASS, "base:luau", HATE], [HATE], base + 1]);
  assert.deepEqual(at("2027-01-14"), [[...PASS, "base:luau", HATE], [HATE], base + 1]);
  assert.deepEqual(at("2027-01-15"), [all, [...EARLY, HATE], base + 9]);
  assert.deepEqual(at("2027-02-01"), [all, [...EARLY, ...PASS, HATE], base + 19]);
  stockCrates();
});

const DIR = () => mkdtempSync(path.join(tmpdir(), "season2-"));
const boot = async (clock, opts = {}) => {
  const s = await startServer({ botDelayMs: 0, resultsFile: null, gamesFile: null, models: [], rulers: {}, gift: null, now: () => clock.t, ...opts });
  servers.push(s);
  return s;
};
const connect = async (s) => {
  const ws = new WebSocket(`ws://localhost:${s.port}/ws`);
  await new Promise((r) => ws.once("open", r));
  ws.ask = (m, type) => new Promise((resolve) => {
    const on = (d) => { const x = JSON.parse(d); if (x.type === type || x.type === "error") ws.off("message", on), resolve(x); };
    ws.on("message", on);
    ws.send(JSON.stringify(m));
  });
  return ws;
};

test("server: the locker names the day, and an item can be unlocked with fragments only once crates hold it", async () => {
  const dir = DIR(), pid = "aaaaaaaa-season-2";
  const clock = { t: MIDNIGHT - 1000 }, s = await boot(clock, { resultsFile: path.join(dir, "results.jsonl") }), ws = await connect(s);
  assert.equal((await ws.ask({ type: "locker", pid }, "locker")).day, "2026-12-31");
  clock.t = MIDNIGHT;
  const jan = await ws.ask({ type: "locker", pid }, "locker");
  assert.deepEqual([jan.day, jan.pass.season], ["2027-01-01", "2027-01"]);
  assert.match((await ws.ask({ type: "craft", pid, item: "hat:straw" }, "locker")).message, /can't be/);
  clock.t = MIDNIGHT + 14 * 24 * HOUR;
  assert.match((await ws.ask({ type: "craft", pid, item: "hat:straw" }, "locker")).message, /fragments/); // allowed now, just too poor
  assert.match((await ws.ask({ type: "craft", pid, item: "base:luau" }, "locker")).message, /can't be/);
});

test("Season 1 rewards reached but never claimed go in by themselves, once, and only when the season is over", async () => {
  const dir = DIR(), pid = "aaaaaaaa-season-2", l = openLocker(path.join(dir, "lockers.jsonl"));
  l.addXp(pid, "2026-12", XP_PER_TIER * 4 + 10, { t: MIDNIGHT - HOUR }); // tiers 1 to 4: crate, party hat, smirk, rare crate
  l.claim(pid, "2026-12", 2, MIDNIGHT - HOUR);
  const clock = { t: MIDNIGHT - 1000 }, s = await boot(clock, { resultsFile: path.join(dir, "results.jsonl") }), ws = await connect(s);
  const dec = await ws.ask({ type: "locker", pid }, "locker");
  assert.ok(!dec.gift && !dec.owned.includes("mouth:smirk"), "still claimable by hand");
  clock.t = MIDNIGHT;
  const jan = await ws.ask({ type: "locker", pid }, "locker");
  assert.equal(jan.gift.title, "Your Season 1 rewards");
  assert.match(jan.gift.message, /Smirk and 2 crates/i);
  assert.deepEqual(jan.gift.crates, ["common", "rare"]);
  assert.ok(jan.owned.includes("mouth:smirk"));
  assert.deepEqual([jan.pass.xp, jan.pass.claimed], [0, []], "Season 2 starts at zero");
  assert.equal((await ws.ask({ type: "locker", pid }, "locker")).gift, undefined);
});

test("New Year notice: every phone once from 10 am Pacific on Jan 1, again the next day if it never arrived, over after the 3rd", async () => {
  const sent = [], clock = { t: MIDNIGHT - 6 * HOUR };
  let reply = "ok";
  const s = await boot(clock, { push: async (token, msg) => (sent.push([token.slice(0, 2), msg.title, msg.data?.open]), reply) }), ws = await connect(s);
  for (const [k, pid] of [["aa", "aaaaaaaa-season-2"], ["bb", "bbbbbbbb-season-2"]]) await ws.ask({ type: "pushToken", pid, token: k.repeat(32) }, "friends");
  ws.close();
  await wait(50);
  const at = async (day, hour) => { clock.t = MIDNIGHT + ((day - 1) * 24 + hour) * HOUR; s.remindCrates(); await wait(30); return sent.splice(0).filter(([, t]) => t === NEW_YEAR.title); };
  assert.deepEqual(await at(0, 18), [], "New Year's Eve");
  assert.deepEqual(await at(1, 9), [], "too early");
  reply = "failed";
  assert.equal((await at(1, 10)).length, 2);
  assert.deepEqual(await at(1, 11), [], "one try a day");
  reply = "ok";
  assert.deepEqual(await at(2, 10), [["aa", NEW_YEAR.title, "#pass"], ["bb", NEW_YEAR.title, "#pass"]]);
  assert.deepEqual(await at(3, 10), [], "arrived: never again");
  const late = await connect(s);
  await late.ask({ type: "pushToken", pid: "cccccccc-season-2", token: "cc".repeat(32) }, "friends");
  late.close();
  await wait(50);
  assert.deepEqual(await at(4, 10), [], "over");
});

test("the Locker: a pass item says where it comes from; an owned one is listed whatever the day", async () => {
  const { lockerHtml, onLocker, onLockerClick, lockerSummary } = await import("../client/locker.js");
  const msg = (day, owned = []) => ({ type: "locker", day, crates: {}, owned, frags: 0, pass: { season: day.slice(0, 7), xp: 0, claimed: [] }, look: null, cards: null, picked: false });
  const skins = () => (onLockerClick("lkTab", { dataset: { tab: "skins" } }), lockerHtml());
  onLocker(msg("2026-12-31"));
  assert.doesNotMatch(skins(), /base:(luau|surfer|volcano|pineapple)/);
  const all = lockerSummary().all;
  onLocker(msg("2026-12-31", ["base:luau"]));
  assert.match(skins(), /base:luau/);
  assert.deepEqual([lockerSummary().have, lockerSummary().all], [1, all + 1]);
  onLocker(msg("2027-01-01"));
  assert.match(skins(), /base:luau/);
  assert.doesNotMatch(skins(), /base:(volcano|pineapple)/);
  onLockerClick("lkPick", { dataset: { item: "base:surfer" } });
  assert.match(lockerHtml(), /On the Stacker Pass now, in crates from Feb 1/);
  onLockerClick("lkPick", { dataset: { item: "base:luau" } });
  assert.match(lockerHtml(), /Only from the Stacker Pass/);
  stockCrates();
});

test("bloom: a Luau wearer's quarter of the table flowers, nobody else's", async () => {
  const { lobbyHtml } = await import("../client/render.js");
  const seat = (name, look) => ({ kind: "human", name, lb: null, look, bomb: "normal", frame: null, connected: true });
  const html = lobbyHtml({ seat: 0, agents: [], link: "x", friends: null, lobby: { code: "ABCD", phase: "lobby", numPlayers: 3, numDecks: 1, scenario: false, tutorial: false, target: 50, host: 0, deck: null,
    seats: [seat("Me", null), seat("Ann", { base: "luau" }), seat("Bo", { base: "surfer" })], scores: [0, 0, 0], handNumber: 0, watchers: 0, ready: [], readyNeeded: 0 } });
  assert.equal(html.match(/class="icerim"/g).length, 1);
  assert.equal(html.match(/aura-bloom/g).length, 1);
  assert.match(html, /class="pod [^"]*aura-bloom[^"]*" data-seat="1"/);
});
