// The end of a hand is about you: going out fills the empty hand with your place and hides the buttons without moving
// anything (their row stays), and the result page's headline is your place when somebody else won.
import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

register("./qa-ui-hooks.mjs", import.meta.url);
const { handOverHtml, tableHtml } = await import("../client/render.js");

const lobby = { code: "ABCD", host: 0, target: 6, numPlayers: 4, numDecks: 1, handNumber: 1, scores: [0, 0, 0, 0], watchers: [], seats: ["Ann", "Bo", "Cy", "Di"].map((name) => ({ kind: "human", name, connected: true })) };
const table = (finishOrder, o = {}, hands = null) => tableHtml({ lobby, selected: new Set(), canPlay: false, canPass: false, pile: [], ...o,
  st: { seat: 0, turn: 1, hand: finishOrder.includes(0) ? [] : [1, 9], numDecks: 1, table: { cards: [103], pattern: { type: "single" } }, tableSeat: 0, passed: [false, false, false, false], cardsLeft: [0, 3, 3, 3], finishOrder, hands, openingCard: null, history: [] } });

test("out of the hand: your place and its points show, and the buttons' row stays but can't be used", () => {
  const first = table([0], {}, [[], [3, 11, 19], [5, 13, 21], [7, 15, 23]]); // once out, the server sends the other hands
  assert.match(first, /<b>You're out 1st!<\/b><em>\+2 points<\/em><span>Tap a player/);
  assert.match(first, /<div class="actions gone" inert>/);
  assert.match(table([2, 0]), /<b>You're out 2nd!<\/b><em>\+1 point<\/em><span>Sit back/);
  // the hand's last second and a half: still there, still no live buttons
  assert.match(table([0, 2], { ending: 300 }), /class="youout".*That's the hand\..*<div class="actions gone" inert>/s);
  const still = table([]);
  assert.doesNotMatch(still, /youout|gone/);
});

test("result headline: your place when somebody else won, the winner under it; no place, no change", () => {
  const over = (o) => ({ points: [0, 2, 1, 0], scores: [0, 2, 1, 0], matchWinner: null, ...o });
  const head = (seat, o) => handOverHtml({ lobby, over: over(o), seat }).match(/<p class="winner">([^<]*)<\/p>(?:<p>([^<]*)<\/p>)?/).slice(1);
  assert.deepEqual(head(2), ["You came 2nd", "Bo takes the hand. Nobody has reached 6 yet."]);
  assert.equal(head(1)[0], "You take the hand");
  assert.equal(head(0)[0], "Bo takes the hand"); // still holding cards: no place to name
  assert.equal(head(null)[0], "Bo takes the hand");
  const won = { matchWinner: 1, scores: [3, 6, 4, 1] };
  assert.deepEqual(head(0, won), ["You came 3rd", "Bo wins the match."]);
  assert.equal(head(1, won)[0], "You win the match");
  assert.equal(head(null, won)[0], "Bo wins the match");
});
