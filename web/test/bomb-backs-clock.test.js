// Bomb animations as Locker items (the bomber's pick plays for the whole table), card backs that follow the deck
// (classic: a diamond grid), and the move clock draining by transform only.
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { register } from "node:module";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

register("./qa-ui-hooks.mjs", import.meta.url); // cards-svg.js imports "/engine/..." as the browser does
const { BOMBS, ITEMS, LOOT, cleanBomb, deckCards } = await import("../client/cosmetics.js");
const { BOMB_FX } = await import("../client/bombfx.js");
const { cardBackSvg } = await import("../client/cards-svg.js");
const { tableHtml } = await import("../client/render.js");
const { openLocker } = await import("../server/locker.js");
const { startServer } = await import("../server/index.js");

const read = (f) => readFileSync(new URL(`../${f}`, import.meta.url), "utf8");
const tmp = () => path.join(mkdtempSync(path.join(tmpdir(), "bombs-")), "l.jsonl");
const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
async function client(server) {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  const msgs = [];
  ws.on("message", (d) => msgs.push(JSON.parse(d)));
  await new Promise((r) => ws.once("open", r));
  const c = { msgs, send: (m) => ws.send(JSON.stringify(m)), close: () => ws.close() };
  c.until = async (f, from = 0) => { for (let i = 0; i < 400; i++) { const h = msgs.slice(from).find(f); if (h) return h; await new Promise((r) => setTimeout(r, 10)); } throw new Error("timeout"); };
  c.ask = (m, t) => { const from = msgs.length; c.send(m); return c.until((x) => x.type === "error" || x.type === t, from); };
  return c;
}

// catches: a wrong rarity, Normal locked or in crates, an animation with no item (or an item no bomb can play).
test("bomb animations: Normal free for everyone, Shatter rare, Nuke epic, Milk legendary, the rest from crates", () => {
  const got = Object.fromEntries(BOMBS.map(([k]) => [k, ITEMS.get(`bomb:${k}`)]));
  assert.deepEqual(Object.fromEntries(Object.entries(got).map(([k, it]) => [k, [it.kind, it.name, it.rarity]])),
    { normal: ["bomb", "Normal", "free"], crack: ["bomb", "Shatter", "rare"], nuke: ["bomb", "Nuke", "epic"], milk: ["bomb", "Milk", "legendary"], coconut: ["bomb", "Coconut", "rare"] });
  assert.deepEqual(LOOT.filter((it) => it.kind === "bomb").map((it) => it.key).sort(), ["crack", "milk", "nuke"]);
  assert.deepEqual([...BOMB_FX].sort(), ["coconut", "crack", "milk", "nuke"], "every unlockable one has an animation");
  assert.equal(cleanBomb("nuke", new Set()), "normal", "not owned");
  assert.equal(cleanBomb("nuke", new Set(["bomb:nuke"])), "nuke");
  for (const bad of [null, 5, "flip", "__proto__", "constructor", ""]) assert.equal(cleanBomb(bad, new Set(["bomb:nuke"])), "normal", String(bad));
});

// catches: the pick not saved, surviving a restart wrong, an unowned one kept, or a field left out wiping it.
test("locker: the bomb animation worn is saved, replayed and checked against what you own", () => {
  const file = tmp(), A = "bomb-pid-aaaa1";
  writeFileSync(file, JSON.stringify({ type: "open", id: A, tier: "epic", items: ["bomb:nuke"] }) + "\n");
  let l = openLocker(file);
  assert.equal(l.get(A).bomb, "normal");
  l.setLook(A, null, null, null, "nuke");
  assert.equal(l.bombOf(A), "nuke");
  l.setLook(A, null, null, "patio"); // a field left out keeps what was worn
  assert.equal(l.bombOf(A), "nuke");
  l.setLook(A, null, null, null, "milk");
  assert.equal(l.bombOf(A), "normal", "milk isn't owned");
  l.setLook(A, null, null, null, "nuke");
  l = openLocker(file);
  assert.equal(l.get(A).bomb, "nuke", "after a restart");
  assert.equal(l.bombOf("nobody-pid-0000"), "normal");
});

// catches: seats not carrying their player's pick (so a bomb would play the wrong animation), a change not reaching the
// table, or a junk value accepted.
test("server: each seat carries its player's bomb animation, live", async () => {
  const lockerFile = tmp(), H = "bomb-host-0001", G = "bomb-guest-001";
  writeFileSync(lockerFile, JSON.stringify({ type: "open", id: H, tier: "epic", items: ["bomb:nuke", "bomb:crack"] }) + "\n");
  const s = await startServer({ botDelayMs: 0, models: [], gamesFile: null, resultsFile: tmp(), lockerFile });
  servers.push(s);
  const h = await client(s), g = await client(s);
  assert.equal((await h.ask({ type: "setLook", pid: H, bomb: "nuke" }, "locker")).bomb, "nuke");
  assert.equal((await g.ask({ type: "setLook", pid: G, bomb: "nuke" }, "locker")).bomb, "normal", "the guest doesn't own it");
  assert.equal((await h.ask({ type: "setLook", pid: H, bomb: 5 }, "locker")).message, "bad look");
  await h.ask({ type: "rename", pid: H, name: "BombHost" }, "profile");
  await g.ask({ type: "rename", pid: G, name: "BombGuest" }, "profile");
  const joined = await h.ask({ type: "create", name: "BombHost", pid: H, numPlayers: 3, target: 1 }, "joined");
  g.send({ type: "join", code: joined.code, name: "BombGuest", pid: G });
  const both = await g.until((m) => m.type === "lobby" && m.seats.filter((x) => x.kind === "human").length === 2);
  const seatOf = (pidName) => both.seats.findIndex((x) => x.name === pidName);
  assert.equal(both.seats[seatOf("BombHost")].bomb, "nuke");
  assert.equal(both.seats[seatOf("BombGuest")].bomb, "normal");
  const from = g.msgs.length;
  await h.ask({ type: "setLook", pid: H, bomb: "crack" }, "locker");
  const upd = await g.until((m) => m.type === "lobby" && m.seats.some((x) => x.name === "BombHost" && x.bomb === "crack"), from);
  assert.ok(upd);
  h.close(); g.close();
});

// catches: the table picking a random animation again, or Normal playing a full-screen one.
test("client: a bomb plays the bomber's own animation; Normal plays none", () => {
  const app = read("client/app.js");
  assert.match(app, /const own = S\.lobby\?\.seats\?\.\[seat\]\?\.bomb;/);
  assert.match(app, /if \(kind === "normal"\) return;/);
  assert.doesNotMatch(app, /Math\.random\(\) \* kinds\.length/);
  const locker = read("client/locker.js");
  assert.match(locker, /\["bombs", "Bombs", '/, "a Locker tab, with its icon");
  assert.match(locker, /bomb: L\.bomb \}/, "saved with the look");
});

// catches: every deck sharing one back, a deck's back not its faces' pattern, the classic back not a diamond grid, or
// the deal drawing classic backs at a deck table.
test("card backs follow the deck: classic diamonds, CMS rings, Places contours, Animals spots", () => {
  const classic = cardBackSvg(null), cms = cardBackSvg("cms"), places = cardBackSvg("places"), animals = cardBackSvg("animals");
  assert.match(classic, /class="back-pat"[^>]*><path d="M-80 4L-4 80/);
  assert.match(cms, /class="back-pat"[^>]*><circle cx="30" cy="42"/);
  assert.match(places, /href="#ca-topo"/);
  assert.match(animals, /href="#ca-spots"/);
  assert.equal(new Set([classic, cms, places, animals]).size, 4);
  assert.equal(cardBackSvg("nope"), classic, "unknown deck: classic");
  for (const b of [classic, cms, places, animals]) assert.doesNotMatch(b, /undefined|NaN/);
  // colours come from the background theme, not the deck: no fill or stroke colour in the pattern itself
  assert.doesNotMatch(cms.match(/class="back-pat".*<\/g>/)[0], /(fill|stroke)="#/);
  for (const k of ["beach", "alpine", "rooftop", "notebook", "light", "dark", "casino", "moon", "pool"]) assert.match(read("client/skins.css"), new RegExp(`\\[data-skin="${k}"\\] \\.card\\.back \\{ --back-ink: #`));
  const n = 4, seats = Array.from({ length: n }, (_, i) => ({ kind: "human", name: `P${i}`, connected: true, agent: null }));
  const lobby = { code: "ABCD", phase: "hand", host: 0, numPlayers: n, numDecks: 1, target: 6, moveSecs: 0, botWait: "1", rated: false, scores: Array(n).fill(0), deck: deckCards("animals"), seats };
  const st = { seat: 0, turn: 0, hand: [89, 17], hands: null, table: null, tableSeat: null, finishOrder: [], passed: Array(n).fill(false), cardsLeft: [2, 3, 3, 3], history: [], timeLeft: null, numDecks: 1 };
  const dealing = tableHtml({ lobby, st, selected: new Set(), canPlay: true, canPass: false, pile: [], dealt: 100 });
  const backs = dealing.split('<svg class="card back"').slice(1);
  assert.ok(backs.length >= 3);
  assert.ok(backs.every((b) => b.includes('href="#ca-spots"')), "the deal's backs are the table's deck");
  // the cards the others hold (the fans) and the cards-left chips show it too, at every point of the hand
  const playing = tableHtml({ lobby, st, selected: new Set(), canPlay: true, canPass: false, pile: [] });
  const fans = playing.match(/<span class="fan"[\s\S]*?<\/span>/g) ?? [];
  assert.equal(fans.length, 3, "one fan per other seat");
  for (const f of fans) assert.ok(f.split("<i ").slice(1).every((c) => c.includes('class="card back"') && c.includes('href="#ca-spots"')), "every held card is the deck's back");
  const chips = playing.match(/<span class="cnt[^"]*"[^>]*><i class="cb"[^>]*>[\s\S]*?<\/i>/g) ?? [];
  assert.equal(chips.length, 4);
  assert.ok(chips.every((c) => c.includes('href="#ca-spots"')));
  const plain = tableHtml({ lobby: { ...lobby, deck: null }, st, selected: new Set(), canPlay: true, canPass: false, pile: [] });
  assert.ok(plain.includes('<path d="M-80 4L-4 80') && !plain.includes("ca-spots"), "a classic table: diamond backs");
});

// catches: the drain going back to animating width/left (layout every frame: the stutter), or the clock's timer
// fighting the animation by setting --left.
test("move clock: the drain moves by transform only, and the timer only changes the seconds", () => {
  const css = read("client/mobile.css"), app = read("client/app.js");
  assert.match(css, /@keyframes drain \{ from \{ transform: translateX\(calc\(\(var\(--l0\) - 1\) \* 100%\)\); \} to \{ transform: translateX\(-100%\); \} \}/);
  assert.match(css, /@keyframes stripes \{ to \{ transform: translateX\(19\.8px\); \} \}/);
  assert.doesNotMatch(css, /--left|@property --left|background-position: 19\.8px/);
  assert.doesNotMatch(app, /setProperty\("--left"/);
  const n = 4, seats = Array.from({ length: n }, (_, i) => ({ kind: "human", name: `P${i}`, connected: true, agent: null }));
  const lobby = { code: "ABCD", phase: "hand", host: 0, numPlayers: n, numDecks: 1, target: 6, moveSecs: 30, botWait: "1", rated: false, scores: Array(n).fill(0), deck: null, seats };
  const st = { seat: 0, turn: 0, hand: [89, 17], hands: null, table: null, tableSeat: null, finishOrder: [], passed: Array(n).fill(false), cardsLeft: [2, 3, 3, 3], history: [], timeLeft: null, numDecks: 1 };
  const h = tableHtml({ lobby, st, selected: new Set(), canPlay: true, canPass: false, pile: [], clockLeft: 15000 });
  assert.match(h, /class="turnbar mine run" style="--l0:0\.5000;--rem:15000ms"[^>]*><i><u><\/u><\/i><span class="tk"><b>15<\/b><\/span><\/div>/);
});

// catches: a spill's canvas losing its key (a redraw would swap in a blank one), two bombs in a trick sharing one, or
// the carton, the cards' jump and the splat sound drifting apart.
test("milk bomb: each spill keeps its own canvas under the plays, and picture, jump and sound land together", () => {
  const n = 4, lobby = { code: "ABCD", phase: "hand", host: 0, numPlayers: n, numDecks: 1, target: 6, moveSecs: 0, botWait: "1", rated: false, scores: Array(n).fill(0), deck: null, seats: Array.from({ length: n }, (_, i) => ({ kind: "human", name: `P${i}`, connected: true, agent: null })) };
  const st = { seat: 0, turn: 0, hand: [89, 17], hands: null, table: null, tableSeat: null, finishOrder: [], passed: Array(n).fill(false), cardsLeft: [2, 3, 3, 3], history: [], timeLeft: null, numDecks: 1 };
  const draw = (milk) => tableHtml({ lobby, st, selected: new Set(), canPlay: true, canPass: false, pile: [{ seat: 1, cards: [0], fx: "milk" }], land: 100, milk });
  const keys = (h) => [...h.matchAll(/<div class="milk"[^>]*data-key="(m\d+)"[^>]*><canvas /g)].map((m) => m[1]);
  assert.deepEqual(keys(draw([{ id: 41 }, { id: 97 }])), ["m41", "m97"]);
  assert.deepEqual(keys(draw([])), []);
  const h = draw([{ id: 41 }]);
  assert.ok(h.indexOf('class="milk"') < h.indexOf("fx-milk"), "drawn before the plays, so under them");
  const hit = Number(read("client/milkfx.js").match(/HIT = (\d+)/)[1]) / 1000;
  assert.equal(Number(read("client/extras.css").match(/\.play\.fx-milk\.land \{.*calc\((\.\d+)s - var\(--el/)[1]), hit);
  assert.equal(Number(read("client/sfx.js").match(/milkSplat = [\s\S]*?const b = t \+ ([.\d]+)/)[1]), hit);
});
