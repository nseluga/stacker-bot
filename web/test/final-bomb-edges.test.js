// Edges around a play that ends the hand. Runs app.js's own code slices on stand-ins, as final-bomb.test.js does.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const app = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
const cut = (from, to) => { const a = app.indexOf(from), b = app.indexOf(to, a); assert.ok(a >= 0 && b > a, from); return app.slice(a, b); };
const run = (code, env) => new Function(...Object.keys(env), code)(...Object.values(env));
const handOver = `const BOMB_HOLD = ${app.match(/const BOMB_HOLD = (.*?;)/)[1]}
const holdMs = ${app.match(/const holdMs = (.*?;)/)[1]}
${cut("function bombKind(", "\n// Emote picker")}
${cut("const fin = m.record", '} else if (m.type === "peek")')}`;

function end({ own = "milk", after = [], st = { history: [{}], table: {} }, reduced = false } = {}) {
  const log = [], say = (k) => () => log.push(k), last = { seat: 2, action: [40, 41] };
  const S = { st, lobby: { seats: [{}, {}, { bomb: own }] }, joined: { seat: 0 }, pile: [{ seat: 1, cards: [5] }], trick: [5], milk: [] };
  run(handOver, { S, m: { record: { history: [{}, last, ...after] } }, BOMB: "bomb", BOMB_FX: ["nuke", "crack", "milk"], FORCE_BOMB: null, HOLD_MS: 1600, MILK_MS: 3000,
    finalState: () => ({ table: { cards: last.action, pattern: { kind: "bomb" } }, tableSeat: 2 }),
    slap: say("slap"), boom: say("boom"), milkSplat: say("milkSplat"), spill: say("spill"), bombFx: say("fx"), out() {}, buzz() {}, landBuzz() {}, takeThrow: () => null, scoreMyHand() {}, render() {}, earned() {}, fanfare() {}, aww() {},
    AppReview: false, podOf() {}, document: { querySelector() {} }, requestAnimationFrame: (f) => f(), matchMedia: () => ({ matches: reduced }), setTimeout: (f, ms) => log.push(ms) });
  return { S, log };
}

test("reduced motion: no bomb of any kind holds the table longer", () => {
  for (const own of ["milk", "nuke", "crack", "normal"]) {
    const { S, log } = end({ own, reduced: true });
    assert.equal(S.final.hold, undefined, own);
    assert.equal(log.at(-1), 1620, own);
  }
});

test("passes recorded after the last play do not hide it", () => {
  assert.equal(end({ after: [{ seat: 3, action: "pass" }] }).log[0], "milkSplat");
});

test("handOver with no state seen yet: no sound, no table, no crash", () => {
  const { S, log } = end({ st: null });
  assert.equal(S.final, null);
  assert.deepEqual(log, []);
});

// A set-up position deals the same table card again on Play again, so the new match's first state has a table.
test("a new deal that already has a card on the table drops the finished hand's pile and puddle", () => {
  const { S } = end(); // S.st stays the pre-final state, as in app.js
  assert.equal(S.milk.length, 1);
  const m = { history: [], table: { cards: [3], pattern: { kind: "single" } }, tableSeat: 1, hand: [] };
  run(cut('if (m.phase === "hand" || m.phase === "lobby")', 'if (m.phase === "lobby") (S.st'), { S, m: { phase: "hand" } }); // the lobby message comes first
  run(cut("const key = (c) =>", "S.selected = new Set("), { S, m, prev: S.st, BOMB: "bomb", TOP_CARD: 999, HOLD_MS: 1600, rareFx: () => "", takeThrow: () => null, playBomb() {}, render() {}, setTimeout() {} });
  assert.deepEqual(S.pile.map((p) => p.cards), [[3]]);
  assert.deepEqual(S.milk, []);
});

// patch.js reads a clock as "ms since it began" and drops the sign. A redraw in the middle of a long hold must keep
// describing the same run, or every animation on the table (the bomb drop, the word, the cards landing) plays again.
test("a redraw during a long bomb hold does not read as a new run of the ending clock", () => {
  const ending = app.match(/ending: ending \? (.*?) : null, hold/)[1];
  const at = (sinceReveal) => run(`return ${ending}`, { sinceReveal, holdMs: () => 4200, HOLD_MS: 1600 });
  const began = (now) => now - Math.abs(at(now)); // patch.js starts()
  assert.ok(Math.abs(began(1000) - began(0)) < 250, `clock reads ${at(0)} then ${at(1000)}`);
});
