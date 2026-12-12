// QA edge cases for two-deck 3-2-1 scoring, the hand-over text, the good-copy rim and the lobby/phone CSS.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { after, test } from "node:test";
import { register } from "node:module";
import WebSocket from "ws";
import { PASS, legalActions } from "../engine/game.js";
import { startServer } from "../server/index.js";

register("./qa-ui-hooks.mjs", import.meta.url);
const { handOverHtml, HOWTO } = await import("../client/render.js");
const { cardSvg, CARD_CSS } = await import("../client/cards-svg.js");

const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));

// One human + greedy bots, first-legal moves, resolves the first handOver (plus the final state's numDecks).
async function oneHand(numPlayers, numDecks) {
  const server = await startServer({ botDelayMs: 0 });
  servers.push(server);
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  await new Promise((r) => ws.once("open", r));
  const send = (m) => ws.send(JSON.stringify(m));
  const errors = [];
  const over = new Promise((resolve) => ws.on("message", (d) => {
    const m = JSON.parse(d);
    if (m.type === "error") errors.push(m);
    if (m.type === "joined") for (let i = 1; i < numPlayers; i++) send({ type: "setSeat", seat: i, agent: "greedy" });
    if (m.type === "state" && m.turn === m.seat && !m.sweep) {
      const hands = m.cardsLeft.map(() => []); hands[m.seat] = m.hand;
      const [first] = legalActions({ hands, numDecks: m.numDecks, table: m.table, turn: m.turn, openingCard: m.openingCard });
      send({ type: "move", action: first === PASS ? PASS : first.cards });
    }
    if (m.type === "handOver") resolve(m);
  }));
  send({ type: "create", name: "host", numPlayers, numDecks, target: 50 });
  await new Promise((r) => setTimeout(r, 300));
  send({ type: "start" });
  const m = await over;
  ws.close();
  assert.deepEqual(errors, []);
  return m;
}

for (const [n, d, want] of [[6, 2, [3, 2, 1]], [5, 2, [3, 2, 1]], [5, 1, [2, 1]], [8, 1, [2, 1]], [4, 1, [2, 1]]]) {
  test(`live server ${n}p ${d} deck: handOver points are ${want.join("-")} and nobody else scores`, async () => {
    const over = await oneHand(n, d);
    assert.equal(over.record.numDecks, d);
    assert.deepEqual([...over.points].filter((p) => p > 0).sort((a, b) => b - a), want);
    assert.equal(over.points.length, n);
    assert.equal(over.points.filter((p) => p === 0).length, n - want.length);
  });
}

const lobby = (numDecks) => ({ code: "ABCD", target: 50, numDecks, seats: ["A", "B", "C", "D", "E", "F"].map((name) => ({ kind: "human", name })), ready: [], readyNeeded: 1, scores: [0, 0, 0, 0, 0, 0] });
const text = (html) => html.replace(/<[^>]+>/g, "");

test("hand-over text: 2 decks names three finishers +3/+2/+1 and 'three'; 1 deck names two and 'two'", () => {
  const over2 = { record: { numDecks: 2 }, points: [0, 3, 0, 1, 2, 0], scores: [0, 3, 0, 1, 2, 0], matchWinner: null };
  const t2 = text(handOverHtml({ lobby: lobby(2), over: over2, seat: 0 }));
  assert.match(t2, /B went out first \(\+3\), E second \(\+2\), D third \(\+1\)\. Everyone else scores 0\. The hand ends as soon as three players are out\./);
  const over1 = { record: { numDecks: 1 }, points: [0, 2, 0, 1, 0, 0], scores: [0, 2, 0, 1, 0, 0], matchWinner: null };
  const t1 = text(handOverHtml({ lobby: lobby(1), over: over1, seat: 1 }));
  assert.match(t1, /You went out first \(\+2\), D second \(\+1\)\. Everyone else scores 0\. The hand ends as soon as two players are out\./);
  assert.doesNotMatch(t1, /third|\+3/);
});

test("hand-over text: record.numDecks wins over lobby.numDecks; missing both falls back to the 2-1 text; match over hides it", () => {
  const over = { record: { numDecks: 2 }, points: [3, 2, 1, 0], scores: [3, 2, 1, 0], matchWinner: null };
  const lb = { ...lobby(1), seats: lobby(1).seats.slice(0, 4) };
  assert.match(text(handOverHtml({ lobby: lb, over, seat: 0 })), /\(\+3\).*\(\+2\).*\(\+1\).*three players/);
  const none = { record: {}, points: [2, 1, 0, 0], scores: [2, 1, 0, 0], matchWinner: null };
  const lb2 = { ...lb }; delete lb2.numDecks;
  assert.match(text(handOverHtml({ lobby: lb2, over: none, seat: 0 })), /\(\+2\).*\(\+1\).*two players/);
  assert.doesNotMatch(text(handOverHtml({ lobby: lb, over: { ...over, matchWinner: 0 }, seat: 0 })), /went out first/);
});

test("learn tab: mentions 3-2-1 / +3 +2 +1 and the deck-colour border", () => {
  const all = text(HOWTO.map(([, body]) => body).join(" "));
  assert.match(all, /With 6\+ players \(two decks\) the hand runs until three are out: \+3, \+2, \+1/);
  assert.match(all, /card border shows the copy: black on the second, red on the first/);
});

test("phone CSS present: opaque gate panel, click-through notice, <=860px dropdown height, one focus ring, lobby 'open seat'", () => {
  const extras = readFileSync(new URL("../client/extras.css", import.meta.url), "utf8");
  const style = readFileSync(new URL("../client/style.css", import.meta.url), "utf8");
  assert.match(extras, /\.gate \.panel \{[^}]*background: linear-gradient\(var\(--panel\), var\(--panel\)\), var\(--bg\)/);
  assert.match(extras, /#notice \{[^}]*pointer-events: none/);
  assert.match(extras, /@media \(max-width: 860px\) \{ \.home \.panel \.dd-btn \{ min-height: 48px/);
  assert.match(style, /input:focus-visible \{ outline: none; \}/);
  assert.match(style, /\.panel > \.rankchip \{ margin: 14px 0 10px/);
  const render = readFileSync(new URL("../client/render.js", import.meta.url), "utf8");
  assert.doesNotMatch(render, /bots coming soon/);
});

// catches: the deck colour drifting back to an inset rim, the band covering it, the bad copy losing its border,
// one-deck games showing it, or a selected card losing its amber outline.
test("two decks: the rim is the card's own border, drawn last, red on the good copy and black on the bad", () => {
  const twin = 6 * 8 + 3 * 2; // 9 of hearts: +1 is the good copy, +0 the bad one
  for (const [id, cls, colour] of [[twin + 1, "good-copy", "#c8443a"], [twin, "bad-copy", "#1a1a1a"]]) {
    const svg = cardSvg(id);
    assert.match(svg, new RegExp(cls));
    assert.match(svg, new RegExp(`<rect class="rim" x=".6" y=".6" width="58.8" height="82.8" rx="5" stroke="${colour}" stroke-width="3.2"/></svg>$`));
    assert.equal(svg.match(/class="rim"/g).length, 1);
  }
  assert.match(CARD_CSS, /\.card \.rim \{[^}]*opacity: 0/);
  assert.match(CARD_CSS, /\.decks2 \.card \.rim \{ opacity: 1; \}/);
  assert.match(CARD_CSS, /\.decks2 \.card \.cf \{ stroke: none; \}/);
  assert.match(CARD_CSS, /\.card\.selected \.cf \{ stroke: #dca457; stroke-width: 3\.5; \}/);
  assert.match(CARD_CSS, /\.decks2 \.card\.selected \.rim \{ stroke: #dca457; \}/);
});
