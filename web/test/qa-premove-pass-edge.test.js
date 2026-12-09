// QA edge cases for "an unplayable premove passes only when nothing in the hand can be played" (autoPass in client/app.js).
// Same harness as premove-pass.test.js: the legality/autoPass block is cut from the source and run on the real engine.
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
const load = (S, sent) => new Function("S", "send", "render", "legalPlays", "classify", "setTimeout", `${block}; return autoPass;`)(
  S, (m) => sent.push(m), () => {}, legalPlays, classify, () => {});

const c = (rank, suit = 0) => card(rank, suit);
const tableOf = (cards) => ({ cards, pattern: classify(cards, 1, true) });
const mk = (premoves, st) => {
  const sent = [];
  const S = { joined: { code: "ABCD" }, lobby: { handNumber: 1 }, premoves, selected: new Set(), error: "", passAll: false, autoPass: false, autoKey: null,
    st: { seat: 0, turn: 0, numDecks: 1, openingCard: null, finishOrder: [], history: [{}], sweep: false, ...st } };
  return { S, sent, run: load(S, sent) };
};
const plays = (st) => legalPlays(st.hand, 1, st.table.pattern, st.openingCard ?? null);

test("edge: only a bomb can beat the table: unplayable single premove must not pass", () => {
  const two = [c(12, 3)]; // single 2h, the top single: only a bomb (quad) beats it
  const hand = [c(2, 0), c(6, 0), c(6, 1), c(6, 2), c(6, 3)];
  const st = { hand, table: tableOf(two) };
  assert.ok(plays(st).length > 0, "precondition: the quad of 9s is legal");
  const { S, sent, run } = mk([[c(2, 0)]], st);
  run();
  assert.deepEqual(sent, []);
  assert.deepEqual([...S.selected], [c(2, 0)]);
  assert.match(S.error, /premoves are back in your hand/);
  assert.deepEqual(S.premoves, []);
});

test("edge: premove has a card no longer held and another move is legal: no pass, only held cards selected", () => {
  const four = [c(1, 0)];
  const st = { hand: [c(2, 0), c(10, 0)], table: tableOf(four) };
  assert.ok(plays(st).length > 0);
  const { S, sent, run } = mk([[c(2, 0), c(12, 3)], [c(10, 0)]], st);
  run();
  assert.deepEqual(sent, []);
  assert.deepEqual([...S.selected], [c(2, 0)]);
  assert.deepEqual(S.premoves, []);
});

test("edge: premove entirely gone from hand, another move legal: nothing sent, nothing selected, error", () => {
  const st = { hand: [c(10, 0)], table: tableOf([c(1, 0)]) };
  const { S, sent, run } = mk([[c(12, 3)]], st);
  run();
  assert.deepEqual(sent, []);
  assert.equal(S.selected.size, 0);
  assert.match(S.error, /premoves are back/);
});

test("edge: a single higher card than the table: premove of a lower single is not passed", () => {
  const st = { hand: [c(0, 0), c(9, 0)], table: tableOf([c(5, 0)]) }; // 3s can't beat 8s; Qs can
  const { sent, S, run } = mk([[c(0, 0)]], st);
  run();
  assert.deepEqual(sent, []);
  assert.deepEqual([...S.selected], [c(0, 0)]);
});

test("edge: stuck with three queued: pass takes the first only; next turn (new history) takes the next in order", () => {
  const pair2 = [c(12, 2), c(12, 3)];
  const st = { hand: [c(0, 0), c(1, 0), c(2, 0)], table: tableOf(pair2) };
  assert.equal(plays(st).length, 0);
  const a = [c(0, 0)], b = [c(1, 0)], d = [c(2, 0)];
  const { S, sent, run } = mk([a, b, d], st);
  run();
  assert.deepEqual(sent, [{ type: "move", action: "pass" }]);
  assert.deepEqual(S.premoves, [b, d]);
  assert.deepEqual([...S.selected], a);
  assert.equal(S.error, "");
  S.st = { ...S.st, history: [{}, {}, {}] }; // a full round later, still stuck
  run();
  assert.equal(sent.length, 2);
  assert.deepEqual(S.premoves, [d]);
  assert.deepEqual([...S.selected], b);
});

test("edge: after the not-passed case, a re-sent state does nothing more (no late pass)", () => {
  const st = { hand: [c(0, 0), c(10, 0)], table: tableOf([c(1, 0)]) }; // 3s can't beat 4s; Ks can
  const { sent, S, run } = mk([[c(0, 0)]], st);
  run(); run();
  assert.deepEqual(sent, []);
  assert.deepEqual(S.premoves, []);
});

test("edge: a hand that is stuck but a premove that is playable-looking only as a lead pattern is still passed, not errored", () => {
  // pair of 5s premove vs table pair of 2s: classify ok, beats no -> stuck -> pass
  const st = { hand: [c(2, 0), c(2, 1)], table: tableOf([c(12, 2), c(12, 3)]) };
  const { S, sent, run } = mk([[c(2, 0), c(2, 1)]], st);
  run();
  assert.deepEqual(sent, [{ type: "move", action: "pass" }]);
  assert.equal(S.error, "");
  assert.deepEqual([...S.selected].sort((x, y) => x - y), [c(2, 0), c(2, 1)]);
});

test("edge: on a lead with several legal plays, an unplayable premove never sends a pass", () => {
  const st = { hand: [c(0, 0), c(1, 0)], table: null, openingCard: c(0, 0) };
  const { S, sent, run } = mk([[c(1, 0)], [c(0, 0)]], st); // opening card rule: 4s can't open
  run();
  assert.deepEqual(sent, []);
  assert.deepEqual(S.premoves, []);
  assert.match(S.error, /premoves are back/);
});
