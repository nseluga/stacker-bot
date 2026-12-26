// Locker: crates earned at match end, opened on the server, decks collected a suit at a time, looks and decks
// checked against what you own, seats carry looks and the host's deck is the table's.
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { register } from "node:module";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { CRAFT_COST, CRATES, DECK_LOOT, DEFAULT_LOOK, FRAGMENTS, ITEMS, KEPT, LOOT, PASSES, SUIT_RARITY, THEMES, XP, XP_PER_TIER, canGive, cleanCards, cleanLook, deckCards, deckId, deckPieces, oldPieceFrags,
  passFor, reelItems, rollCrate, seasonOf, seeded, tierOf } from "../client/cosmetics.js";
import { PASS, legalActions } from "../engine/game.js";
import { startServer } from "../server/index.js";
import { openLocker } from "../server/locker.js";

register("./qa-ui-hooks.mjs", import.meta.url); // cards-svg.js imports "/engine/..." as the browser does

const servers = [];
const tmp = () => path.join(mkdtempSync(path.join(tmpdir(), "locker-")), "r.jsonl");
const boot = async (o = {}) => { const s = await startServer({ botDelayMs: 0, models: [], gamesFile: null, ...o }); servers.push(s); return s; };
after(() => Promise.all(servers.map((s) => s.close())));
async function client(server) {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  const msgs = [];
  ws.on("message", (d) => msgs.push(JSON.parse(d)));
  await new Promise((r) => ws.once("open", r));
  const c = { msgs, send: (m) => ws.send(JSON.stringify(m)), close: () => ws.close() };
  c.ask = async (m, t) => {
    const from = msgs.length;
    c.send(m);
    for (let i = 0; i < 400; i++) {
      const hit = msgs.slice(from).find((x) => x.type === "error" || x.type === t);
      if (hit) return hit;
      await new Promise((r) => setTimeout(r, 10));
    }
    throw new Error("no reply " + JSON.stringify(m));
  };
  c.autoplay = () => ws.on("message", (d) => {
    const m = JSON.parse(d);
    if (m.type === "state" && m.turn === m.seat && !m.sweep) {
      const hands = m.cardsLeft.map(() => []);
      hands[m.seat] = m.hand;
      const [first] = legalActions({ hands, numDecks: m.numDecks, table: m.table, turn: m.turn, openingCard: m.openingCard });
      c.send({ type: "move", action: first === PASS ? PASS : first.cards });
    }
  });
  return c;
}
const PID = "locker-pid-0001";

// catches: a crate that won't repeat what you own (repeats pay fragments), giving a pass exclusive, never giving
// deck suits, ignoring its odds, or running dry once you own everything.
test("rollCrate: one item, anything can repeat, no exclusives, each quality's odds", () => {
  let seed = 1;
  const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const owned = new Set();
  for (let i = 0; owned.size < LOOT.length; i++) {
    assert.ok(i < 20000, "everything is reachable");
    const got = rollCrate("epic", owned, rand);
    assert.equal(got.length, 1, `roll ${i}`);
    const [item] = got, it = ITEMS.get(item);
    assert.ok(it && !it.exclusive && it.rarity !== "free", `roll ${i}: ${item}`);
    owned.add(item);
  }
  // Everything owned: crates still give, and every kind still comes up (each a repeat, so fragments).
  assert.equal(canGive("common", owned), true);
  const kinds = new Set();
  for (let i = 0; i < 2000; i++) kinds.add(ITEMS.get(rollCrate("common", owned, rand)[0]).kind);
  assert.deepEqual([...kinds].sort(), [...new Set(LOOT.map((it) => it.kind))].sort());
  for (const [tier, { odds }] of Object.entries(CRATES)) {
    const counts = { common: 0, rare: 0, epic: 0, legendary: 0 };
    for (let i = 0; i < 20000; i++) counts[ITEMS.get(rollCrate(tier, new Set(), rand)[0]).rarity]++;
    for (const [r, pct] of Object.entries(odds)) assert.ok(Math.abs(counts[r] / 200 - pct) < 1.5, `${tier} ${r}: ${counts[r] / 200}% vs ${pct}%`);
  }
  assert.deepEqual(rollCrate("constructor", new Set()), []);
});

// catches: the opening reel showing an item twice, or the prize also turning up as filler; a reel that differs for the
// same seed (a watcher's screen would roll another one).
test("reelItems: every tile different, never the prize, the same for the same seed", () => {
  for (const tier of Object.keys(CRATES))
    for (let s = 0; s < 200; s++) {
      const prize = LOOT[s % LOOT.length].id, reel = reelItems(tier, 49, seeded(s), prize);
      assert.equal(reel.length, 49, `${tier} ${s}`);
      assert.equal(new Set(reel).size, reel.length, `${tier} ${s}: a repeat`);
      assert.ok(!reel.includes(prize), `${tier} ${s}: the prize in the filler`);
      assert.deepEqual(reelItems(tier, 49, seeded(s), prize), reel);
    }
  assert.equal(reelItems("common", LOOT.length + 10, seeded(1)).length, LOOT.length, "more tiles than items: each item once");
});

// catches: deck ids or rarities drifting from the contract (four suits per deck, ♠ common … ♥ legendary), an old
// deck or the card pack coming back, or single face cards still being items.
test("decks: Sports, Animals and Places, four suit pieces each, rarity by suit; no packs, no single cards", () => {
  // mudd is Nate's own (PERSONAL): a deck, but never loot.
  assert.deepEqual(THEMES.map((t) => t.key), ["cms", "animals", "places", "mudd"]);
  assert.deepEqual(SUIT_RARITY, ["common", "rare", "epic", "legendary"]);
  assert.equal(DECK_LOOT.length, (THEMES.length - 1) * 4);
  for (const t of THEMES)
    for (let s = 0; s < 4; s++) {
      const it = ITEMS.get(deckId(t.key, s));
      assert.ok(it, deckId(t.key, s));
      assert.equal(it.kind, "deck");
      assert.equal(it.rarity, SUIT_RARITY[s]);
      assert.equal(it.suit, s);
      assert.ok(it.name.startsWith(t.name) && !/undefined/.test(it.name), it.name);
    }
  assert.ok(![...ITEMS.keys()].some((id) => id.startsWith("card:")), "single face cards are gone");
  assert.deepEqual(Object.keys(CRATES), ["common", "rare", "epic", "legendary"]);
});

// catches: an old deck piece worth nothing (or something unknown worth fragments), or a new suit read as an old one.
test("oldPieceFrags: the decks before suit pieces are worth a repeat's fragments by their old rarity", () => {
  assert.equal(oldPieceFrags("deck:garden"), 5); // what a repeat was worth then, not today's FRAGMENTS
  assert.equal(oldPieceFrags("deck:pirates:2"), 10);
  assert.equal(oldPieceFrags("deck:space:0"), 25);
  assert.equal(oldPieceFrags("deck:royal:r12"), 60);
  for (const id of ["deck:cms:0", "deck:nope:1", "card:cms:0:J", "hat:crown", "deck:constructor", null]) assert.equal(oldPieceFrags(id), 0, String(id));
});

// catches: wearing locked parts or cards, unknown keys reaching other players, or the old per-suit shape surviving.
test("cleanLook / cleanCards: unowned or unknown parts fall back, free parts always allowed, old card shape dropped", () => {
  assert.deepEqual(cleanLook(null), DEFAULT_LOOK);
  const l = cleanLook({ base: "custom", hat: "crown", eyes: "happy", skin: "gilded", hair: "<script>", outfit: "tux" }, new Set(["outfit:tux"]));
  assert.equal(l.base, "custom");
  assert.equal(l.hat, "none");
  assert.equal(l.eyes, "happy");
  assert.equal(l.skin, DEFAULT_LOOK.skin);
  assert.equal(l.hair, DEFAULT_LOOK.hair);
  assert.equal(l.outfit, "tux");
  assert.equal(cleanLook({ base: "vampire" }).base, "plain");
  assert.equal(cleanLook({ base: "vampire" }, new Set(["base:vampire"])).base, "vampire");
  const none = { 0: null, 1: null, 2: null, 3: null };
  assert.deepEqual(cleanCards(null), none);
  // A deck plays only once all four of its suits are yours, and then on every suit.
  const cms = new Set(deckPieces("cms"));
  assert.deepEqual(cleanCards({ 0: "cms" }, new Set(deckPieces("cms").slice(0, 3))), none, "three of four is not enough");
  assert.deepEqual(cleanCards({ 2: "cms" }, cms), deckCards("cms"));
  assert.deepEqual(cleanCards({ 0: "nope", 1: "constructor", 3: "cms" }, cms), deckCards("cms"));
  // Older shapes: the per-card map, and a deck since taken out.
  assert.deepEqual(cleanCards({ "2:J": "cms", "2:Q": "cms" }, cms), none);
  assert.deepEqual(cleanCards({ 0: "pirates", 1: "pirates", 2: "pirates", 3: "pirates" }, new Set(["deck:pirates:0", "deck:pirates:1", "deck:pirates:2", "deck:pirates:3"])), none);
});

// catches: opening crates you don't have, unlocks lost on restart, setLook accepting what you don't own, or old
// lines (runner-up crates, card packs, single cards from a build that never shipped) turning into something.
test("openLocker: grant, open, wear a whole deck; replayed from the file", async () => {
  const { appendFileSync } = await import("node:fs");
  const file = tmp();
  appendFileSync(file, [{ type: "crate", id: PID, tier: "second" }, { type: "crate", id: PID, tier: "pack" }, { type: "open", id: PID, tier: "pack", items: ["card:cms:2:J", deckId("cms", 0)] },
    { type: "open", id: PID, tier: "constructor", items: [] }].map((x) => JSON.stringify(x) + "\n").join(""));
  let lk = openLocker(file);
  assert.deepEqual(lk.get(PID).crates, { common: 1, rare: 0, epic: 0, legendary: 0 }, "second and pack replay as common; the pack's open uses one");
  assert.deepEqual(lk.get(PID).owned, [deckId("cms", 0)]);
  assert.equal(lk.open(PID, "rare").error, "no crate to open");
  assert.equal(lk.open(PID, "pack").error, "no such crate");
  assert.equal(lk.grant(PID, "pack"), false);
  lk.grant(PID, "rare");
  const { items: [item] } = lk.open(PID, "common", () => 0.999);
  assert.equal(ITEMS.get(item).rarity, "legendary");
  assert.equal(lk.open(PID, "common").error, "no crate to open");
  // The rest of the cms deck, then wear it.
  appendFileSync(file, [1, 2, 3].map((s) => JSON.stringify({ type: "open", id: PID, tier: "common", items: [deckId("cms", s)] }) + "\n").join(""));
  lk = openLocker(file);
  const got = lk.get(PID);
  assert.deepEqual(got.crates, { common: 0, rare: 1, epic: 0, legendary: 0 });
  assert.deepEqual(got.owned.sort(), [...new Set([...deckPieces("cms"), item])].sort());
  assert.equal(lk.lookOf(PID), null);
  lk.setLook(PID, { base: "custom", hat: "crown", eyes: "wink" }, { 2: "cms", 0: "animals" });
  assert.equal(lk.lookOf(PID).hat, item === "hat:crown" ? "crown" : "none");
  assert.equal(lk.lookOf(PID).eyes, "dots", "wink is a crate item");
  assert.equal(openLocker(file).lookOf(PID).base, "custom");
  assert.deepEqual(openLocker(file).get(PID).cards, deckCards("cms"), "the whole deck");
});

// catches: a repeat (an avatar part here) giving nothing, or fragments for a new item; unlocking without the
// fragments, something owned (a kept item too), free, a pass exclusive or unknown; cosmetics not unlockable; fragments
// and unlocks lost on restart.
test("openLocker: a repeat gives fragments, and fragments unlock a missing suit or cosmetic", () => {
  const file = tmp();
  let lk;
  const suit = DECK_LOOT.find((x) => x.rarity === "common").id;
  writeFileSync(file, JSON.stringify({ type: "open", id: PID, tier: "common", items: [suit] }) + "\n");
  lk = openLocker(file);
  lk.grant(PID, "common");
  lk.grant(PID, "common");
  const first = lk.open(PID, "common", () => 0); // the lowest roll: a common, the first common item (an avatar part)
  assert.equal(first.items.length, 1);
  const [got] = first.items, it = ITEMS.get(got);
  assert.equal(it.kind, "part");
  assert.equal(first.frags, 0, "a new item gives no fragments");
  const again = lk.open(PID, "common", () => 0);
  assert.deepEqual(again, { items: [got], frags: FRAGMENTS[it.rarity] }, "the same part again: fragments");
  assert.equal(lk.get(PID).frags, FRAGMENTS[it.rarity]);
  assert.equal(lk.craft(PID, "hat:crown").error, "not enough fragments", "a cosmetic can be unlocked, at its rarity's cost");
  for (const id of ["card:cms:0:J", "hat:none", "skin:light", "hat:frostcrown", "constructor", null]) assert.equal(lk.craft(PID, id).error, "can't be unlocked with fragments", String(id));
  assert.equal(lk.craft(PID, suit).error, "already yours");
  const missing = DECK_LOOT.find((x) => x.rarity === "common" && x.id !== suit).id; // suit: held since the first line
  assert.equal(lk.craft(PID, missing).error, "not enough fragments");
  for (let i = 0; i < 3; i++) { lk.grant(PID, "common"); lk.open(PID, "common", () => 0); }
  assert.equal(lk.get(PID).frags, 4 * FRAGMENTS.common);
  assert.deepEqual(lk.craft(PID, missing), { item: missing });
  lk = openLocker(file);
  assert.equal(lk.get(PID).frags, 4 * FRAGMENTS.common - CRAFT_COST.common);
  assert.ok(lk.get(PID).owned.includes(missing));
  // A cosmetic: a common hat for two common repeats, so the balance ends where it was.
  const had = lk.get(PID).frags;
  for (let i = 0; i < 2; i++) { lk.grant(PID, "common"); lk.open(PID, "common", () => 0); }
  assert.equal(lk.craft(PID, "hat:beanie").error, undefined);
  assert.equal(lk.get(PID).frags, had);
  assert.equal(lk.craft(PID, "hat:beanie").error, "already yours");
  assert.ok(openLocker(file).get(PID).owned.includes("hat:beanie"));
  // An account from before the Locker already holds the kept items: no paying for one.
  assert.equal(openLocker(file, () => true).craft(PID, [...KEPT][0]).error, "already yours");
});

// catches: a repeated avatar item giving nothing, the wild-card craft refusing a non-deck item, or crafting a free
// item, a pass exclusive or a keepsake (none come from crates, so none are bought with fragments).
test("openLocker: a repeated hat gives fragments, and fragments unlock any missing crate item, like Tired eyes", () => {
  const file = tmp();
  let lk = openLocker(file);
  assert.equal(ITEMS.get("eyes:tired").rarity, "legendary");
  const commons = LOOT.filter((it) => it.rarity === "common");
  const hat = commons.findLast((it) => it.slot === "hat"), at = commons.indexOf(hat);
  let k = 0; // rollCrate draws twice: 0 picks Common, the second lands on the hat
  const r = () => (k++ % 2 ? (at + 0.5) / commons.length : 0);
  for (let i = 0; i < 2; i++) lk.grant(PID, "common");
  const first = lk.open(PID, "common", r), again = lk.open(PID, "common", r);
  assert.equal(first.items[0], hat.id);
  assert.equal(first.frags, 0);
  assert.deepEqual(again, { items: first.items, frags: FRAGMENTS.common }, "a repeated avatar item gives fragments");
  assert.equal(lk.craft(PID, "eyes:tired").error, "not enough fragments");
  for (const id of ["eyes:dots", "hat:frostcrown", "base:bug"]) assert.equal(lk.craft(PID, id).error, "can't be unlocked with fragments", id);
  writeFileSync(file, JSON.stringify({ type: "open", id: PID, tier: "common", items: [], frags: CRAFT_COST.legendary }) + "\n", { flag: "a" });
  lk = openLocker(file);
  assert.deepEqual(lk.craft(PID, "eyes:tired"), { item: "eyes:tired" });
  assert.equal(lk.craft(PID, "eyes:tired").error, "already yours");
  lk = openLocker(file);
  assert.ok(lk.get(PID).owned.includes("eyes:tired"));
  assert.equal(lk.get(PID).frags, FRAGMENTS.common);
});

// catches: no crate for the winner, crates for bots or for losing seats, crates in a scenario, or seats not
// showing the look their player picked.
test("server: daily crate on the day's first locker ask; match winner gets a crate, the look shows on the seat, openCrate unlocks", async () => {
  const s = await boot({ resultsFile: tmp(), rankedBots: { greedy: "stackerbot v0.1" }, crateRandom: () => 0 }); // every drop rolls Common
  const h = await client(s);
  h.autoplay();
  await h.ask({ type: "rename", pid: PID, name: "Locky" }, "profile");
  const empty = await h.ask({ type: "locker", pid: PID }, "locker");
  assert.equal(empty.daily, "common", "the day's first ask brings the daily crate");
  assert.deepEqual(empty.crates, { common: 1, rare: 0, epic: 0, legendary: 0 });
  assert.deepEqual(empty.cards, { 0: null, 1: null, 2: null, 3: null });
  assert.equal(empty.picked, false);
  assert.equal((await h.ask({ type: "setLook", pid: PID, look: { base: "custom", eyes: "happy", outfit: "redtee" } }, "locker")).daily, undefined);
  h.send({ type: "create", name: "Locky", pid: PID, numPlayers: 3, target: 3 }); // 2+ hands: the popup total covers them all
  for (let i = 0; i < 300 && !h.msgs.some((m) => m.type === "joined"); i++) await new Promise((r) => setTimeout(r, 10));
  h.send({ type: "setSeat", seat: 1, agent: "greedy" });
  h.send({ type: "setSeat", seat: 2, agent: "greedy" });
  const lobby = await h.ask({ type: "start" }, "lobby");
  assert.equal(lobby.seats[0].look.outfit, "redtee");
  assert.equal(lobby.seats[1].look, null);
  assert.equal(lobby.deck, null, "the host plays the classic deck");
  for (let i = 0; i < 2000 && !h.msgs.some((m) => m.type === "handOver" && m.matchWinner !== null); i++) {
    if (h.msgs.at(-1)?.type === "handOver") h.send({ type: "nextHand" });
    await new Promise((r) => setTimeout(r, 20));
  }
  const over = h.msgs.find((m) => m.type === "handOver" && m.matchWinner !== null);
  assert.ok(over, "match finished");
  const scores = over.scores, mine = scores[0], better = scores.filter((x) => x > mine).length;
  const tier = better === 0 ? "common" : null;
  assert.deepEqual(over.crates ?? [], tier ? [{ seat: 0, tier }] : []);
  const after = await h.ask({ type: "locker", pid: PID }, "locker");
  assert.equal(after.daily, undefined, "one daily crate a day");
  assert.equal(after.crates.common, tier ? 2 : 1);
  // XP: every hand, a placing bonus at match end, and the day's first win.
  const hands = h.msgs.filter((m) => m.type === "handOver").length, place = better;
  const bonus = XP.place[place] + (place === 0 ? XP.firstWin : 0);
  assert.equal(after.pass.xp, hands * XP.hand + bonus, `${hands} hands, place ${place}`);
  assert.deepEqual(over.xp, [{ seat: 0, xp: XP.hand + bonus, matchXp: hands * XP.hand + bonus, ...(place === 0 ? { firstWin: true } : {}) }]);
  assert.ok(h.msgs.filter((m) => m.type === "handOver" && m.matchWinner === null).every((m) => !("matchXp" in m.xp[0])), "matchXp only at match end");
  if (tier) {
    const opened = await h.ask({ type: "openCrate", pid: PID, tier }, "locker");
    assert.equal(opened.opened.tier, tier);
    assert.equal(opened.opened.items.length, 1);
    assert.ok(opened.opened.items.every((id) => ITEMS.has(id)));
    const [item] = opened.opened.items; // a Season 1 account already holds KEPT, so rolling one of those pays fragments
    assert.equal(opened.opened.frags, KEPT.has(item) ? FRAGMENTS[ITEMS.get(item).rarity] : 0);
    assert.deepEqual(opened.owned.filter((id) => !KEPT.has(id)), [item].filter((id) => !KEPT.has(id)));
  }
  assert.equal((await h.ask({ type: "openCrate", pid: PID, tier: "rare" }, "locker")).message, "no crate to open");
  assert.equal((await h.ask({ type: "openCrate", pid: PID, tier: "constructor" }, "locker")).message, "no such crate");
  assert.equal((await h.ask({ type: "claimTier", pid: PID, tier: 1 }, "locker")).message, "not reached yet");
  const held = (await h.ask({ type: "locker", pid: PID }, "locker")).owned, missing = deckPieces("cms").find((id) => !held.includes(id));
  assert.equal((await h.ask({ type: "craft", pid: PID, item: missing }, "locker")).message, "not enough fragments");
  assert.equal((await h.ask({ type: "setLook", pid: PID, look: "x" }, "locker")).message, "bad look");
  h.close();
});

// catches: second place getting anything, or a guest's deck (or no deck) dressing the table instead of the host's.
test("server: three people at one table, only first gets a crate; everyone plays with the host's deck", async () => {
  const lockerFile = tmp();
  const pids = ["locker-trio-0001", "locker-trio-0002", "locker-trio-0003"];
  // The host holds all of Animals; a guest holds all of Places and plays with it.
  writeFileSync(lockerFile, [{ type: "open", id: pids[0], tier: "common", items: deckPieces("animals") }, { type: "open", id: pids[1], tier: "common", items: deckPieces("places") },
    { type: "look", id: pids[1], look: DEFAULT_LOOK, cards: deckCards("places"), bg: "patio" }].map((l) => JSON.stringify(l)).join("\n") + "\n");
  const s = await boot({ resultsFile: tmp(), lockerFile, crateRandom: () => 0 }); // every drop rolls Common
  const cs = [];
  for (const [i, pid] of pids.entries()) {
    const c = await client(s);
    c.autoplay();
    await c.ask({ type: "rename", pid, name: `Trio${i}` }, "profile");
    cs.push(c);
  }
  const joined = await cs[0].ask({ type: "create", name: "Trio0", pid: pids[0], numPlayers: 3, target: 1 }, "joined");
  for (const i of [1, 2]) await cs[i].ask({ type: "join", code: joined.code, name: `Trio${i}`, pid: pids[i] }, "joined");
  const lobbyAt = (c) => c.msgs.findLast((m) => m.type === "lobby");
  assert.equal(lobbyAt(cs[2]).deck, null, "the host plays classic, whatever a guest wears");
  assert.ok(lobbyAt(cs[2]).seats.every((seat) => !("deck" in seat)), "no per-seat decks");
  // The host puts on Animals: every seat's lobby now carries it.
  await cs[0].ask({ type: "setLook", pid: pids[0], cards: deckCards("animals") }, "locker");
  for (let i = 0; i < 100 && lobbyAt(cs[2]).deck === null; i++) await new Promise((r) => setTimeout(r, 10));
  for (const c of cs) assert.deepEqual(lobbyAt(c).deck, deckCards("animals"));
  cs[0].send({ type: "start" });
  let over;
  for (let i = 0; i < 1500 && !(over = cs[0].msgs.find((m) => m.type === "handOver" && m.matchWinner !== null)); i++) await new Promise((r) => setTimeout(r, 20));
  assert.ok(over, "match finished");
  const order = [0, 1, 2].sort((a, b) => over.scores[b] - over.scores[a]);
  assert.ok(over.scores[order[0]] > over.scores[order[1]] && over.scores[order[1]] > over.scores[order[2]], `no ties: ${over.scores}`);
  assert.deepEqual(over.crates, [{ seat: order[0], tier: "common" }]);
  const lk = await cs[order[1]].ask({ type: "locker", pid: pids[order[1]] }, "locker");
  assert.deepEqual(lk.crates, { common: 1, rare: 0, epic: 0, legendary: 0 }, "only the daily crate");
  for (const c of cs) c.close();
});

// catches: the bug's art moved without its anchor, so a hat and glasses sit beside its off-centre head.
test("the bug's hat and glasses land on its head", async () => {
  const { avatarSvg } = await import("../client/avatars.js");
  const at = [...avatarSvg({ ...DEFAULT_LOOK, base: "bug", hat: "crown", glasses: "shades" }).matchAll(/<g transform="translate\(([\d.]+ [\d.]+)\) scale\(([\d.]+)\)/g)].map((m) => [m[1], Number(m[2])]);
  assert.equal(at.length, 3, "the bug, its glasses, its hat");
  assert.deepEqual(at[1], at[0], "glasses");
  assert.deepEqual(at[2], at[0], "hat");
});

// catches: a catalog item with no drawing (an empty or "undefined" bust), or art that writes NaN into the SVG.
test("every catalog item draws: parts, skins with a hat and glasses, every deck's face cards in every suit", async () => {
  const { avatarSvg, PART_DRAW, AVATARS } = await import("../client/avatars.js");
  const { themedCenter } = await import("../client/card-art.js");
  const { cardSvg } = await import("../client/cards-svg.js");
  const bad = (s) => /undefined|NaN|\[object/.test(s);
  for (const it of ITEMS.values()) {
    if (it.kind === "part") {
      const svg = avatarSvg({ ...DEFAULT_LOOK, base: "custom", [it.slot]: it.key });
      assert.ok(!bad(svg), it.id);
      if (PART_DRAW[it.slot]) assert.ok(PART_DRAW[it.slot][it.key], `no drawing for ${it.id}`);
    } else if (it.kind === "base" && it.key !== "custom") {
      assert.ok(AVATARS.some(([k]) => k === it.key), `no skin ${it.key}`);
      const svg = avatarSvg({ ...DEFAULT_LOOK, base: it.key, hat: "crown", glasses: "shades" });
      assert.ok(!bad(svg) && svg.includes("<g transform"), it.id);
    } else if (it.kind === "deck") {
      // Every face card of the suit is drawn whole, in the deck's art; the number cards stay classic.
      for (const r of [8, 9, 10, 11, 12]) {
        const id = r * 8 + it.suit * 2 + 1, svg = cardSvg(id, { themes: deckCards(it.theme) }), s = themedCenter(it.theme, r, it.suit);
        assert.ok(!bad(svg) && !bad(s) && s.length > 200, `${it.id} rank ${r}`);
        assert.match(svg, /class="card [^"]*themed/, `${it.id} rank ${r}`);
      }
      assert.doesNotMatch(cardSvg(7 * 8 + it.suit * 2 + 1, { themes: deckCards(it.theme) }), /themed/, `${it.id}: a 10 stays classic`);
    }
  }
});

// catches: a deck its player hasn't completed, old deck pieces or single cards dressing the table, or classic sent
// as if worn.
test("cardsOf: the whole deck worn, only a complete one, null when classic", () => {
  const file = tmp();
  // An old PR 6 log (a "win" crate and a piece of a deck since taken out) and three of the four Places suits.
  const lines = [{ type: "crate", id: PID, tier: "win" }, { type: "open", id: PID, tier: "win", item: "deck:spooky:0" },
    { type: "open", id: PID, tier: "common", items: ["card:cms:3:J", ...deckPieces("places").slice(0, 3)] }];
  writeFileSync(file, lines.map((l) => JSON.stringify(l)).join("\n") + "\n");
  let lk = openLocker(file);
  assert.equal(lk.cardsOf(PID), null);
  lk.setLook(PID, { base: "plain" }, { 0: "spooky" });
  assert.equal(lk.cardsOf(PID), null, "an old deck piece plays nothing");
  lk.setLook(PID, { base: "plain" }, deckCards("places"));
  assert.equal(lk.cardsOf(PID), null, "three suits of four");
  writeFileSync(file, readFileSync(file, "utf8") + JSON.stringify({ type: "open", id: PID, tier: "common", items: [deckId("places", 3)] }) + "\n");
  lk = openLocker(file);
  lk.setLook(PID, { base: "plain" }, { 1: "places" });
  assert.deepEqual(lk.cardsOf(PID), deckCards("places"));
  lk.setLook(PID, { base: "plain" }, {});
  assert.equal(lk.cardsOf(PID), null, "an empty cards map is classic");
});

// catches: a theme with no art drawing an empty middle instead of the classic face.
test("cardSvg: a deck themes face cards only; an unknown theme draws the classic face", async () => {
  const { cardSvg } = await import("../client/cards-svg.js");
  const kSpades = 10 * 8 + 1, kHearts = 10 * 8 + 3 * 2 + 1;
  assert.match(cardSvg(kHearts, { themes: deckCards("animals") }), /class="card [^"]*themed[^"]*"[\s\S]*art-animals full/);
  assert.doesNotMatch(cardSvg(kSpades, { themes: { 3: "animals" } }), /themed/, "only the suits the map names");
  const noArt = cardSvg(kSpades, { themes: { 0: "substances" } });
  assert.doesNotMatch(noArt, /themed|class="art/, "Substances is gone");
  assert.match(noArt, /class="face"[^>]*>K</);
  assert.doesNotMatch(cardSvg(kHearts, { themes: { "3:K": "animals" } }), /themed/, "the old per-card shape draws nothing");
});

test("crate tiers that are only Object.prototype keys are refused and write nothing", () => {
  const file = tmp();
  const lk = openLocker(file);
  for (const tier of ["constructor", "toString", "__proto__", "hasOwnProperty"]) {
    assert.deepEqual(lk.open("someone-123", tier), { error: "no such crate" });
    assert.equal(lk.grant("someone-123", tier), false);
  }
  assert.deepEqual(lk.get("someone-123").crates, { common: 0, rare: 0, epic: 0, legendary: 0 });
  assert.deepEqual(openLocker(file).get("someone-123").crates, { common: 0, rare: 0, epic: 0, legendary: 0 }); // nothing was written
});

// catches: old fragments lost on replay, an old deck piece paid twice (or its repeat paid again), or a pass item
// you hold giving nothing.
test("fragments: kept from old lines, old deck pieces paid once, pass repeats", () => {
  const file = tmp();
  // Nate's old deck pieces: pirates ♠ (rare) and its repeat (which already logged its fragments), a garden (common,
  // one piece), a royal rank piece (legendary), and an old craft of a pirates piece.
  writeFileSync(file, [{ type: "crate", id: PID, tier: "common" }, { type: "open", id: PID, tier: "common", item: "deck:pirates:0" },
    { type: "open", id: PID, tier: "common", item: "deck:pirates:0", frags: 10 }, { type: "open", id: PID, tier: "rare", item: "deck:garden" },
    { type: "claim", id: PID, season: "2026-12", tier: 99, item: "deck:royal:r3" }, { type: "craft", id: PID, item: "deck:pirates:1", cost: 40 }].map((l) => JSON.stringify(l)).join("\n") + "\n");
  let lk = openLocker(file);
  const old = 10 + 10 + 5 + 60 - 40 + 10; // old pieces pay what a repeat was worth then
  assert.equal(lk.get(PID).frags, old);
  assert.deepEqual(lk.get(PID).owned, []);
  assert.equal(openLocker(file).get(PID).frags, old, "the same on every replay");
  // A pass item you already hold turns into fragments.
  lk.addXp(PID, "2026-12", XP_PER_TIER * 3);
  assert.deepEqual(lk.claim(PID, "2026-12", 2), { item: "hat:party", frags: 0 });
  writeFileSync(file, readFileSync(file, "utf8") + JSON.stringify({ type: "open", id: PID, tier: "common", items: ["mouth:smirk"] }) + "\n");
  lk = openLocker(file);
  assert.deepEqual(lk.claim(PID, "2026-12", 3), { item: "mouth:smirk", frags: FRAGMENTS[ITEMS.get("mouth:smirk").rarity] });
  assert.equal(openLocker(file).get(PID).frags, old + FRAGMENTS[ITEMS.get("mouth:smirk").rarity]);
});

// catches: claiming a tier before its XP, twice, or past the track; XP or claims lost on restart; seasons that are
// not calendar months in Pacific time.
test("Stacker Pass: XP reaches tiers, each tier claims once, past the track a Common crate repeats", () => {
  assert.equal(seasonOf(Date.parse("2026-12-31T23:30:00-08:00")), "2026-12");
  assert.equal(seasonOf(Date.parse("2027-01-01T00:30:00-08:00")), "2027-01");
  assert.equal(passFor("2026-12").tiers.length, 15);
  assert.equal(passFor("2027-02").tiers.length, 30);
  for (const [season, { tiers }] of Object.entries(PASSES)) for (const t of tiers) assert.ok(t.item ? ITEMS.has(t.item) : CRATES[t.crate], `${season}: ${JSON.stringify(t)}`);
  assert.equal(ITEMS.get("hat:frostcrown").exclusive, "2026-12");
  const file = tmp(), S = "2026-12";
  let lk = openLocker(file);
  assert.equal(lk.claim(PID, S, 1).error, "not reached yet");
  lk.addXp(PID, S, XP_PER_TIER * 2);
  assert.deepEqual(lk.claim(PID, S, 1), { crate: "common" });
  assert.equal(lk.claim(PID, S, 1).error, "already claimed");
  assert.deepEqual(lk.claim(PID, S, 2), { item: "hat:party", frags: 0 });
  assert.equal(lk.claim(PID, S, 3).error, "not reached yet");
  assert.equal(lk.claim(PID, S, 0).error, "no such tier");
  assert.equal(lk.claim(PID, S, "1").error, "no such tier");
  assert.equal(tierOf(S, 16).xp, 15 * XP_PER_TIER + 2 * XP_PER_TIER);
  lk = openLocker(file);
  const g = lk.get(PID, S);
  assert.deepEqual(g.pass, { season: S, xp: XP_PER_TIER * 2, claimed: [1, 2] });
  assert.equal(g.crates.common, 1);
  assert.ok(g.owned.includes("hat:party"));
  assert.equal(lk.get(PID, "2027-01").pass.xp, 0, "XP stays in its season");
  lk.addXp(PID, S, 100, { firstWin: "2026-12-13" });
  assert.ok(lk.firstWinDone(PID, "2026-12-13"));
  assert.ok(!openLocker(file).firstWinDone(PID, "2026-12-14"));
  assert.ok(openLocker(file).firstWinDone(PID, "2026-12-13"));
});

// catches: a match's XP and crate not reaching the results screen (it opens the crate there), and the Locker showing
// the crate counts fetched at connect (a crate just won shows ×0).
test("the results screen gets the match's XP and crate; opening #locker refetches the locker", () => {
  const app = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
  assert.match(app, /if \(m\.matchWinner != null\)[^]{0,400}earned\(xp, crate\)/);
  assert.match(app, /if \(route\(\)\.locker\) fetchLocker\(\);/);
});

// catches: Season 1 accounts losing what was free before the Locker, newcomers getting it free, or the free phrases
// being locked. The clock starts in December (server season 2, shown as Season 1) and moves past the Jan 1 rollover.
test("kept items: an account named in Season 1 keeps the old scenes and phrases; one named after unlocks them", async () => {
  let t = Date.parse("2026-12-20T12:00:00-08:00");
  const s = await boot({ resultsFile: tmp(), now: () => t });
  const c = await client(s);
  const OLD = "old-account-pid1", NEW = "new-account-pid1";
  assert.equal((await c.ask({ type: "rename", pid: OLD, name: "Oldtimer" }, "profile")).type, "profile");
  t = Date.parse("2027-01-02T12:00:00-08:00");
  assert.equal((await c.ask({ type: "rename", pid: NEW, name: "Newcomer" }, "profile")).type, "profile");
  const oldOwns = (await c.ask({ type: "locker", pid: OLD }, "locker")).owned, newOwns = (await c.ask({ type: "locker", pid: NEW }, "locker")).owned;
  for (const id of KEPT) assert.ok(oldOwns.includes(id) && !newOwns.includes(id), id);
  assert.equal((await c.ask({ type: "setLook", pid: OLD, bg: "rooftop" }, "locker")).bg, "rooftop");
  assert.equal((await c.ask({ type: "setLook", pid: NEW, bg: "rooftop" }, "locker")).bg, "patio");
  // Free phrases need no unlock; the kept ones are crate loot for newcomers.
  for (const p of ["Keep it calm", "Lay it down", "not calm enough"]) assert.equal(ITEMS.get(`emote:${p}`).rarity, "free", p);
  for (const id of KEPT) assert.ok(LOOT.some((it) => it.id === id), id);
  c.close();
});
