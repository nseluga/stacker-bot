// QA for: a round-ending play is held on the pile (tableHtml shows `pile` even when st.table is null).
import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

register("./qa-ui-hooks.mjs", import.meta.url);
const { tableHtml } = await import("../client/render.js");

const n = 4;
const lobby = { code: "ABCD", phase: "hand", host: 0, numPlayers: n, numDecks: 1, target: 6, moveSecs: 0, botWait: "1", rated: false, scores: Array(n).fill(0),
  seats: Array.from({ length: n }, (_, i) => ({ kind: i === 0 ? "human" : "bot", name: i === 0 ? "Host" : "", connected: true, agent: null })) };
const st = (table, tableSeat) => ({ seat: 0, turn: 0, hand: [17, 33], hands: null, table, tableSeat, finishOrder: [], passed: Array(n).fill(false), cardsLeft: [2, 3, 3, 3],
  history: [], timeLeft: null, numDecks: 1 });
const args = { lobby, selected: new Set(), canPlay: true, canPass: false };
const pileOf = (html) => html.match(/<div class="pile">([\s\S]*?)<\/div><div class="caption">/)[1];
const cards = (html) => [...pileOf(html).matchAll(/aria-label="([^"]+)"/g)].map((m) => m[1]);

test("held pile: table null + non-empty pile still draws the held plays", () => {
  const held = [{ seat: 3, cards: [9] }, { seat: 1, cards: [65] }];
  assert.deepEqual(cards(tableHtml({ ...args, st: st(null, null), pile: held })), ["4♠", "J♠"]);
});

test("empty pile + table null draws nothing (hold expired)", () => {
  assert.deepEqual(cards(tableHtml({ ...args, st: st(null, null), pile: [] })), []);
});

test("table set + empty pile falls back to the table play (old behavior)", () => {
  const table = { cards: [9], pattern: { kind: "single" } };
  assert.deepEqual(cards(tableHtml({ ...args, st: st(table, 3), pile: [] })), ["4♠"]);
});

test("a pile holding only the new trick shows just that play (held trick dropped)", () => {
  const table = { cards: [33], pattern: { kind: "single" } };
  assert.deepEqual(cards(tableHtml({ ...args, st: st(table, 0), pile: [{ seat: 0, cards: [33] }] })), ["7♠"]);
});
