// The hand's last play reaches the browser only in handOver, never in a state message. Bombs were wired to state alone,
// so one that ended the hand had no animation, sound or puddle. Runs app.js's own handOver code on stand-ins.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const app = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
const cut = (from, to) => { const a = app.indexOf(from), b = app.indexOf(to, a); assert.ok(a >= 0 && b > a, from); return app.slice(a, b); };
const code = `const BOMB_HOLD = ${app.match(/const BOMB_HOLD = (.*?;)/)[1]}
const holdMs = ${app.match(/const holdMs = (.*?;)/)[1]}
${cut("function bombKind(", "\n// Emote picker")}
${cut("const fin = m.record", '} else if (m.type === "peek")')}`;

function end({ kind = "bomb", own = "milk", table = {}, reduced = false } = {}) {
  const log = [], say = (k) => () => log.push(k), last = { seat: 2, action: [40, 41] };
  const S = { st: { history: [{}], table }, lobby: { seats: [{}, {}, { bomb: own }] }, joined: { seat: 0 }, pile: [{ seat: 1, cards: [5] }], trick: [5], milk: [{ id: 1 }] };
  const env = { S, m: { record: { history: [{}, last] } }, BOMB: "bomb", BOMB_FX: ["nuke", "crack", "milk"], FORCE_BOMB: null, HOLD_MS: 1600, MILK_MS: 3000,
    finalState: () => ({ table: { cards: last.action, pattern: { kind } }, tableSeat: 2 }),
    slap: say("slap"), boom: say("boom"), milkSplat: say("milkSplat"), spill: say("spill"), bombFx: (k) => log.push(`fx ${k}`), out() {}, buzz() {}, landBuzz() {}, takeThrow: () => null, scoreMyHand() {}, render() {}, earned() {}, fanfare() {}, aww() {},
    AppReview: false, podOf() {}, document: { querySelector() {} }, requestAnimationFrame: (f) => f(), matchMedia: () => ({ matches: reduced }), setTimeout: (f, ms) => log.push(ms) };
  new Function(...Object.keys(env), code)(...Object.values(env));
  return { S, log };
}

test("a milk bomb that ends the hand splashes, sounds, and holds the table for the whole splash", () => {
  const { S, log } = end();
  assert.deepEqual(log, ["milkSplat", "spill", 3020]);
  assert.deepEqual(S.pile.map((p) => p.fx), [undefined, "milk"]);
  assert.equal(S.milk.length, 2, "an earlier spill this trick stays");
  assert.equal(S.final.hold, 3000);
  assert.match(app, /milk: ending \|\|/, "the ending table is handed the milk");
  assert.equal(end({ reduced: true }).S.final.hold, undefined, "a still puddle needs no longer hold");
});

test("other last plays: each bomb its own effect and the boom, held until it is over, anything else a slap", () => {
  assert.deepEqual(end({ own: "nuke" }).log, ["boom", "fx nuke", 4220]);
  assert.deepEqual(end({ own: "crack" }).log, ["boom", "fx crack", 3320]);
  const normal = end({ own: "normal" });
  assert.deepEqual(normal.log, ["boom", 1620]); assert.equal(normal.S.pile.at(-1).fx, "bomb");
  const pair = end({ kind: "pair" });
  assert.deepEqual(pair.log, ["slap", 1620]); assert.equal(pair.S.pile.at(-1).fx, "");
});

test("a last play that leads a new trick lands on a cleared table", () => {
  const { S } = end({ table: null });
  assert.equal(S.pile.length, 1); assert.equal(S.milk.length, 1);
});
