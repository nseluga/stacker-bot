// QA edge cases for the premove queue: autoPass queue rules (client/app.js block, run on stubs + real engine) and
// tableHtml output (hand hides queued cards, numbered strip, buttons, status line).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";
import test from "node:test";

register("./qa-ui-hooks.mjs", import.meta.url);
const { legalPlays } = await import("../engine/moves.js");
const { classify } = await import("../engine/patterns.js");
const { card } = await import("../engine/cards.js");
const { tableHtml, HOWTO } = await import("../client/render.js");

const src = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
const block = src.slice(src.indexOf("// Legal plays for the selection"), src.indexOf("let shown = null;"));
const load = (S, sent) => new Function("S", "send", "render", "legalPlays", "classify", "setTimeout", `${block}; return {autoPass, premoveable, legality};`)(
  S, (m) => sent.push(m), () => {}, legalPlays, classify, () => {});
const c = (rank, suit = 0) => card(rank, suit);
const pair4 = [c(1, 0), c(1, 1)];
const hand = [c(2, 0), c(3, 1), c(6, 0), c(6, 1), c(10, 0), c(10, 1)];
const pair2 = [c(12, 2), c(12, 3)]; // nothing in that hand beats a pair of 2s: stuck, so a bad premove passes
const stuck = { table: { cards: pair2, pattern: classify(pair2, 1, true) } };
const mk = (over = {}, st = {}) => {
  const sent = [];
  const S = { joined: { code: "ABCD" }, lobby: { handNumber: 1 }, premoves: [], selected: new Set(), error: "", passAll: false, autoPass: false, autoKey: null, watch: null,
    st: { seat: 0, turn: 0, hand, numDecks: 1, openingCard: null, finishOrder: [], history: [{}], sweep: false, table: { cards: pair4, pattern: classify(pair4, 1, true) }, ...st }, ...over };
  return { S, sent, ...load(S, sent) };
};

test("three queued: only the head fires per turn, order kept across turns", () => {
  const A = [c(6, 0), c(6, 1)], B = [c(10, 0), c(10, 1)], C = [c(2, 0)];
  const q = mk({ premoves: [A, B, C] });
  q.autoPass();
  assert.deepEqual(q.sent, [{ type: "move", action: A }]);
  assert.deepEqual(q.S.premoves, [B, C]);
});

test("head fails (passes) with 3 queued: the other two keep their order", () => {
  const A = [c(2, 0)], B = [c(6, 0), c(6, 1)], C = [c(10, 0), c(10, 1)];
  const q = mk({ premoves: [A, B, C] }, stuck);
  q.autoPass();
  assert.deepEqual(q.sent, [{ type: "move", action: "pass" }]);
  assert.deepEqual(q.S.premoves, [B, C]);
  assert.deepEqual([...q.S.selected], [c(2, 0)]);
});

test("failed head with a later queued premove: cards of the failed head selected, but later queued cards are NOT in selection", () => {
  const A = [c(2, 0)], B = [c(6, 0), c(6, 1)];
  const q = mk({ premoves: [A, B] }, stuck);
  q.autoPass();
  for (const x of B) assert.ok(!q.S.selected.has(x));
});

test("lead, head cannot be played, no pass: ALL premoves cleared, error, head re-selected, nothing sent", () => {
  const q = mk({ premoves: [[c(6, 0), c(6, 1)], [c(10, 0)], [c(2, 0)]] }, { table: null, openingCard: c(0, 0), hand: [c(0, 0), ...hand] });
  q.autoPass();
  assert.deepEqual(q.sent, []);
  assert.deepEqual(q.S.premoves, []);
  assert.match(q.S.error, /premoves are back in your hand/);
});

test("lead: playable head plays, rest stay queued (no error)", () => {
  const q = mk({ premoves: [[c(2, 0)], [c(10, 0)]] }, { table: null });
  q.autoPass();
  assert.deepEqual(q.sent, [{ type: "move", action: [c(2, 0)] }]);
  assert.deepEqual(q.S.premoves, [[c(10, 0)]]);
  assert.equal(q.S.error, "");
});

test("premove cards whose hand cards are gone: head with a card missing from the hand is treated unplayable, passes", () => {
  const q = mk({ premoves: [[c(6, 0), c(12, 3)], [c(10, 0), c(10, 1)]] }, { ...stuck, table: { cards: [c(12, 0), c(12, 1)], pattern: classify([c(12, 0), c(12, 1)], 1, true) } });
  q.autoPass();
  assert.deepEqual(q.sent, [{ type: "move", action: "pass" }]);
  assert.equal(q.S.premoves.length, 1);
});

test("not my turn: queue untouched; not joined: queue untouched", () => {
  const q = mk({ premoves: [[c(2, 0)], [c(3, 1)]] }, { turn: 1 });
  q.autoPass();
  assert.deepEqual(q.sent, []);
  assert.equal(q.S.premoves.length, 2);
  const j = mk({ premoves: [[c(2, 0)]], joined: null });
  j.autoPass();
  assert.deepEqual(j.sent, []);
  assert.equal(j.S.premoves.length, 1);
});

test("premoveable: queue exposed off turn; hidden for a watcher; not offered on own turn or when out", () => {
  const off = mk({ premoves: [[c(2, 0)]], selected: new Set([c(6, 0), c(6, 1)]) }, { turn: 1 });
  const p = off.premoveable();
  assert.equal(p.canPremove, true);
  assert.deepEqual(p.premoves, [[c(2, 0)]]);
  const w = mk({ premoves: [[c(2, 0)]], watch: "ABCD", selected: new Set([c(6, 0)]) }, { turn: 1 });
  assert.deepEqual(w.premoveable().premoves, []);
  assert.equal(w.premoveable().canPremove, false);
  const out = mk({ selected: new Set([c(6, 0)]) }, { turn: 1, finishOrder: [0] });
  assert.equal(out.premoveable().canPremove, false);
  const non = mk({ selected: new Set([c(6, 0), c(3, 1)]) }, { turn: 1 }); // not a pattern
  assert.equal(non.premoveable().canPremove, false);
  const none = mk({ selected: new Set() }, { turn: 1 });
  assert.equal(none.premoveable().canPremove, false);
});

test("legality() on your turn still carries the queue (render hides queued cards)", () => {
  const q = mk({ premoves: [[c(2, 0)]] });
  assert.deepEqual(q.legality().premoves, [[c(2, 0)]]);
});

// ---- view ----
const lobby = { code: "ABCD", phase: "hand", host: 0, numPlayers: 4, numDecks: 1, target: 6, moveSecs: 30, botWait: "3-5", rated: false, scores: [0, 0, 0, 0],
  seats: [0, 1, 2, 3].map((i) => ({ kind: i === 0 ? "human" : "bot", name: i === 0 ? "Me" : `Bot${i}`, connected: true, agent: null })) };
const stateOf = (over = {}) => ({ seat: 0, turn: 1, hand, hands: null, table: { cards: pair4, pattern: classify(pair4, 1, true) }, tableSeat: 1, finishOrder: [], passed: [false, false, false, false],
  cardsLeft: [6, 6, 6, 6], history: [{ seat: 1, action: pair4 }], numDecks: 1, timeLeft: null, openingCard: null, ...over });
const view = (premoves, over = {}, st = {}) => tableHtml({ lobby, st: stateOf(st), selected: new Set(), canPlay: false, canPass: false, canPremove: true, premoves, ...over });
const dataCards = (h) => [...h.matchAll(/class="cbtn[^"]*"[^>]*data-card="(\d+)"/g)].map((m) => Number(m[1]));

test("view: no premoves -> all cards in hand, no strip, 'Premove' label, no cancel", () => {
  const h = view([]);
  assert.equal(dataCards(h).length, 6);
  assert.ok(!h.includes('class="premoves"'));
  assert.match(h, /data-act="premove"[^>]*>Premove</);
  assert.ok(!h.includes("unpremove"));
});

test("view: one premove -> its cards leave the hand, one numbered chip, 'Premove next', 'Cancel premove', status", () => {
  const h = view([[c(6, 0), c(6, 1)]]);
  assert.deepEqual(dataCards(h).sort((a, b) => a - b), [c(2, 0), c(3, 1), c(10, 0), c(10, 1)].sort((a, b) => a - b));
  assert.equal((h.match(/class="pm"/g) || []).length, 1);
  assert.match(h, /<small>1<\/small>/);
  assert.match(h, /data-act="premove"[^>]*>Premove next</);
  assert.match(h, /data-act="unpremove"[^>]*>Cancel premove</);
  assert.match(h, /Premove: pair of/i);
});

test("view: two premoves -> numbered 1,2 in order, 'Cancel premoves', status 'Premoves: X, then Y.'", () => {
  const h = view([[c(10, 0), c(10, 1)], [c(2, 0)]]);
  assert.deepEqual(dataCards(h), [c(3, 1), c(6, 0), c(6, 1)].sort((a, b) => a - b));
  const strip = h.slice(h.indexOf('class="premoves"'));
  assert.ok(strip.indexOf("<small>1</small>") < strip.indexOf("<small>2</small>"));
  assert.match(h, /data-act="unpremove"[^>]*>Cancel premoves</);
  assert.match(h, /Premoves: [^<]+, then [^<]+\./);
});

test("view: watcher never hides cards or shows strip even if stale premoves exist", () => {
  const st = stateOf({ hands: [hand, hand, hand, hand] });
  const h = tableHtml({ lobby, st, selected: new Set(), canPlay: false, canPass: false, premoves: [[c(6, 0)]], watch: { view: 0, you: null } });
  assert.ok(!h.includes('class="premoves"'));
});

test("view: all cards queued -> hand empty, strip still shown, no crash", () => {
  const h = view([[c(2, 0)], [c(3, 1)], [c(6, 0), c(6, 1)], [c(10, 0), c(10, 1)]]);
  assert.equal(dataCards(h).length, 0);
  assert.equal((h.match(/class="pm"/g) || []).length, 4);
});

test("view: on your turn with a queue left (turn===seat) still hides queued cards and offers Play + Cancel", () => {
  const h = view([[c(10, 0), c(10, 1)]], { canPlay: true, canPremove: false }, { turn: 0 });
  assert.equal(dataCards(h).length, 4);
  assert.match(h, /data-act="play"/);
  assert.match(h, /Cancel premove</);
});

test("howto text mentions queueing", () => {
  assert.match(HOWTO.find((x) => x[0] === "At the table")[1], /queue more/);
});

test("a repeated state of the same turn fires only one premove", () => {
  const A = [c(6, 0), c(6, 1)], B = [c(10, 0), c(10, 1)];
  const q = mk({ premoves: [A, B] }, stuck);
  q.autoPass(); q.autoPass();
  assert.equal(q.sent.length, 1);
});
