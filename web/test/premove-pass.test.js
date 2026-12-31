// Premove that can't be played on your turn: pass if a pass is allowed and nothing in your hand can be played
// (cards stay selected, no error); if another move is legal, the turn is yours (error + re-select, no pass);
// keep the old error + re-select on a lead. autoPass() lives in client/app.js, which needs a browser, so the
// legality/premoveable/autoPass block is cut out of the source and run against stubs and the real engine.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";
import test from "node:test";

register("./qa-ui-hooks.mjs", import.meta.url);
const { legalPlays } = await import("../engine/moves.js");
const { classify } = await import("../engine/patterns.js");
const { card } = await import("../engine/cards.js");

const src = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
const block = src.slice(src.indexOf("// Legal plays for the selection"), src.indexOf("let shown = null;"));
assert.ok(block.includes("function autoPass()") && block.includes("function legality("), "block cut failed");
const load = (S, sent) => new Function("S", "send", "render", "legalPlays", "classify", "setTimeout", `const buzz = () => {}; ${block}; return autoPass;`)(
  S, (m) => sent.push(m), () => {}, legalPlays, classify, () => {});

const c = (rank, suit = 0) => card(rank, suit);
const pair4 = [c(1, 0), c(1, 1)];
// hand: 5s, 6c, 9s, 9c, Ks. Table pair of 4s -> 9-pair beats it, a single 5 does not.
const hand = [c(2, 0), c(3, 1), c(6, 0), c(6, 1), c(10, 0)];
// A pair of 2s: nothing in that hand beats it, so you are stuck and a bad premove may pass for you.
const pair2 = [c(12, 2), c(12, 3)];
const stuck = { table: { cards: pair2, pattern: classify(pair2, 1, true) } };
const mk = (over = {}, st = {}) => {
  const sent = [];
  const S = {
    joined: { code: "ABCD" }, lobby: { handNumber: 1 }, premoves: [], selected: new Set(), error: "", passAll: false, autoPass: false, autoKey: null,
    st: { seat: 0, turn: 0, hand, numDecks: 1, openingCard: null, finishOrder: [], history: [{}], sweep: false,
      table: { cards: pair4, pattern: classify(pair4, 1, true) }, ...st },
    ...over,
  };
  return { S, sent, run: load(S, sent) };
};

test("(1) unplayable premove on a table: sends one pass, cards stay selected, no error, premove cleared", () => {
  const { S, sent, run } = mk({ premoves: [[c(2, 0)]] }, stuck); // a single 5 cannot beat a pair
  run();
  assert.deepEqual(sent, [{ type: "move", action: "pass" }]);
  assert.deepEqual([...S.selected], [c(2, 0)]);
  assert.equal(S.error, "");
  assert.deepEqual(S.premoves, []);
});

test("(1) multi-card premove that can't beat the table: whole premove stays selected, pass sent", () => {
  const { S, sent, run } = mk({ premoves: [[c(6, 0), c(3, 1)]] }, stuck); // not even a pattern as a play
  run();
  assert.deepEqual(sent, [{ type: "move", action: "pass" }]);
  assert.deepEqual([...S.selected].sort((a, b) => a - b), [c(3, 1), c(6, 0)]);
});

test("(1) premove cards no longer in hand are dropped from the selection, pass still sent", () => {
  const { S, sent, run } = mk({ premoves: [[c(2, 0), c(12, 3)]] }, stuck); // 2h not in hand
  run();
  assert.deepEqual(sent, [{ type: "move", action: "pass" }]);
  assert.deepEqual([...S.selected], [c(2, 0)]);
  assert.equal(S.error, "");
});

test("(2) lead (table empty): unplayable premove keeps the old error, cards re-selected, nothing sent", () => {
  // first lead of a hand must hold the opening card (3 of spades); a pair of 9s does not
  const { S, sent, run } = mk({ premoves: [[c(6, 0), c(6, 1)]] }, { table: null, openingCard: c(0, 0), hand: [c(0, 0), ...hand] });
  run();
  assert.deepEqual(sent, []);
  assert.match(S.error, /^Your premove can't be played now/);
  assert.deepEqual([...S.selected].sort((a, b) => a - b), [c(6, 0), c(6, 1)]);
  assert.deepEqual(S.premoves, []);
});

test("(2) lead with premove cards gone from the hand: error, no move", () => {
  const { S, sent, run } = mk({ premoves: [[c(12, 3)]] }, { table: null });
  run();
  assert.deepEqual(sent, []);
  assert.match(S.error, /premove can't be played/);
  assert.equal(S.selected.size, 0);
});

test("(3) playable premove still plays itself (cards, not a pass); nothing selected or errored", () => {
  const { S, sent, run } = mk({ premoves: [[c(6, 0), c(6, 1)]] });
  run();
  assert.deepEqual(sent, [{ type: "move", action: [c(6, 0), c(6, 1)] }]);
  assert.equal(S.error, "");
  assert.deepEqual(S.premoves, []);
});

test("(3) playable premove on a lead plays", () => {
  const { sent, run } = mk({ premoves: [[c(2, 0)]] }, { table: null });
  run();
  assert.deepEqual(sent, [{ type: "move", action: [c(2, 0)] }]);
});

test("edge: not your turn -> premove untouched, nothing sent", () => {
  const { S, sent, run } = mk({ premoves: [[c(2, 0)]] }, { turn: 1 });
  run();
  assert.deepEqual(sent, []);
  assert.deepEqual(S.premoves, [[c(2, 0)]]);
});

test("edge: running autoPass again after the pass (state resend) does not send a second pass", () => {
  const { sent, run } = mk({ premoves: [[c(2, 0)]] }, stuck);
  run(); run();
  assert.equal(sent.length, 1);
});

test("edge: during a 2-heart sweep (your turn, st.sweep) the queue waits: nothing sent, no error, premove kept", () => {
  const { S, sent, run } = mk({ premoves: [[c(2, 0)]] }, { sweep: true });
  run();
  assert.deepEqual(sent, []);
  assert.equal(S.error, "");
  assert.deepEqual(S.premoves, [[c(2, 0)]]);
});

test("edge: no premove -> no move from the premove branch", () => {
  const { sent, run } = mk();
  run();
  assert.deepEqual(sent, []);
});

// catches: a queue that plays more than one premove a turn, or keeps later premoves after the first one fails (stuck, on
// a lead, or a queued pass on a lead), whose cards would then stay hidden from the hand.
test("queue: one premove per turn, in order; a failed one gives them all back, stuck or on a lead", () => {
  const nines = [c(6, 0), c(6, 1)];
  const q = mk({ premoves: [nines, [c(10, 0)]] });
  q.run();
  assert.deepEqual(q.sent, [{ type: "move", action: nines }]);
  assert.deepEqual(q.S.premoves, [[c(10, 0)]], "the next one waits for the next turn");

  const p = mk({ premoves: [[c(2, 0)], nines] }, stuck); // a single can't beat the pair, and nothing else can
  p.run();
  assert.deepEqual(p.sent, [{ type: "move", action: "pass" }]);
  assert.deepEqual(p.S.premoves, []);
  assert.deepEqual([...p.S.selected], [c(2, 0)]);

  const l = mk({ premoves: [[c(2, 0)], nines] }, { table: null, openingCard: c(0, 0), hand: [c(0, 0), ...hand] });
  l.run();
  assert.deepEqual(l.sent, []);
  assert.deepEqual(l.S.premoves, []);
  assert.match(l.S.error, /premoves are back in your hand/);
});

// catches: a bad premove passing you while another move in your hand could still beat the table.
test("unplayable premove but another move is legal: no pass, cards re-selected, error, queue cleared", () => {
  const { S, sent, run } = mk({ premoves: [[c(2, 0)], [c(10, 0)]] }); // a single 5 can't beat a pair of 4s; the 9-pair can
  run();
  assert.deepEqual(sent, []);
  assert.deepEqual([...S.selected], [c(2, 0)]);
  assert.deepEqual(S.premoves, []);
  assert.match(S.error, /premoves are back in your hand/);
});

test("queue: a queued pass on your lead gives every premove back and plays nothing", () => {
  const { S, sent, run } = mk({ premoves: ["pass", [c(2, 0)]] }, { table: null });
  run(); run();
  assert.deepEqual(sent, []);
  assert.deepEqual(S.premoves, []);
  assert.match(S.error, /can't pass/);
});

// catches: an illegal-move toast that stays up, or whose timer wipes a different error that replaced it.
test("moveError clears itself after the 2 s + fade, but not a newer error", () => {
  const S = {}, timers = [];
  let bars = 0;
  const moveError = new Function("S", "setTimeout", "clearTimeout", "bar", `const buzz = () => {}; ${block}; return moveError;`)(
    S, (fn, ms) => timers.push({ fn, ms }), () => {}, () => bars++);
  moveError("no");
  assert.equal(timers[0].ms, 2300);
  timers[0].fn();
  assert.equal(S.error, "");
  assert.equal(bars, 1);
  moveError("no");
  S.error = "Not connected";
  timers[1].fn();
  assert.equal(S.error, "Not connected");
});
