// QA edges for the "My deck" settings toggle (client-only): who sees it, that the deck handed to tableHtml
// decides the card art (host's, own, or classic), and that the preference is a localStorage-only flag.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { register } from "node:module";

register("./qa-ui-hooks.mjs", import.meta.url);
const { tableHtml } = await import("../client/render.js");
const { deckCards } = await import("../client/cosmetics.js");

const lobby = (deck) => ({ code: "ABCD", phase: "hand", numPlayers: 3, numDecks: 1, target: 6, host: 0, deck, seats: [{ kind: "human", name: "A" }, { kind: "human", name: "B" }, { kind: "human", name: "C" }], scores: [0, 0, 0], handNumber: 1, ready: [], readyNeeded: 0 });
const st = { seat: 1, hand: [75, 91, 103], numDecks: 1, table: { cards: [89], pattern: { kind: "single", groupSize: 1 } }, tableSeat: 0, passed: [], cardsLeft: [3, 3, 3], finishOrder: [], history: [], turn: 1 };
const view = (deck, extra = {}) => tableHtml({ lobby: lobby(deck), st, selected: new Set(), pile: [{ seat: 0, cards: [89] }], prefs: { skins: [["", "Patio"]], skin: "", sound: true }, ...extra });
const themed = (html) => (html.match(/class="card [^"]*themed/g) ?? []).length;
const back = (html) => (html.match(/<svg class="card back"[^]*?<\/svg>/) ?? [""])[0];

test("deck handed to tableHtml decides the art: host's, own, classic differ; classic draws no themed card", () => {
  const cms = view(deckCards("cms")), animals = view(deckCards("animals")), classic = view(null);
  assert.ok(themed(cms) > 0 && themed(animals) > 0, "full-art decks draw themed faces");
  assert.equal(themed(classic), 0);
  assert.notEqual(cms, animals);
  assert.notEqual(back(cms), back(classic), "card backs follow the deck");
  assert.notEqual(back(animals), back(cms));
});

test("My deck toggle: shown for a watcher (watch view, no seat of their own), hidden when prefs.myDeck is null or absent", () => {
  const w = { view: 0, you: null };
  const stW = { ...st, seat: null, hand: null, hands: [[75, 91], [103], [89]] };
  const html = (prefs) => tableHtml({ lobby: lobby(deckCards("cms")), st: stW, selected: new Set(), pile: [], watch: w, sheet: "settings", prefs: { skins: [], sound: true, ...prefs } });
  assert.match(html({ hostView: false, myDeck: false }), /id="mydeck"(?! checked)/);
  assert.match(html({ hostView: false, myDeck: true }), /id="mydeck" checked/);
  assert.doesNotMatch(html({ hostView: null, myDeck: null }), /id="mydeck"/);
  assert.doesNotMatch(html({}), /id="mydeck"/);
});

test("My deck is a local preference only: change handler writes localStorage `mydeck` and sends nothing", () => {
  const app = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
  const line = app.split("\n").find((l) => l.includes('e.target.id === "mydeck"'));
  assert.ok(line, "handler exists");
  assert.match(line, /pref\.set\("mydeck", S\.myDeck \? "1" : "0"\)/);
  assert.doesNotMatch(line, /net\.send|send\(/);
  assert.match(app, /myDeck: pref\.get\("mydeck"\) === "1"/);
  const lk = readFileSync(new URL("../client/locker.js", import.meta.url), "utf8");
  assert.match(lk, /export const myCards = \(\) => L\.cards \?\? null;/, "no locker yet: null (classic), never a throw");
});
