// Game sounds (client/sfx.js): the Sound toggle silences every one, a crate prize's arpeggio grows with rarity, and a
// browser with no audio or no storage never throws. Web Audio and localStorage are stubbed; nothing is heard.
import assert from "node:assert/strict";
import { afterEach, beforeEach, test } from "node:test";

const log = { made: 0, osc: [], bufs: 0, resumes: 0 };
const param = () => ({ value: 0, setValueAtTime() {}, exponentialRampToValueAtTime() {}, linearRampToValueAtTime() {} });
class FakeAudio {
  constructor() { log.made++; this.currentTime = 1; this.sampleRate = 8000; this.destination = {}; }
  resume() { log.resumes++; }
  createGain() { return { gain: param(), connect: (d) => d }; }
  createOscillator() { const o = { type: "", frequency: param(), detune: param(), connect: (d) => d, start() {}, stop() {} }; log.osc.push(o); return o; }
  createBuffer(_c, n) { return { getChannelData: () => new Float32Array(n) }; }
  createBufferSource() { log.bufs++; return { connect: (d) => d, start() {} }; }
  createBiquadFilter() { return { frequency: param(), Q: param(), connect: (d) => d }; }
  createStereoPanner() { return { pan: param(), connect: (d) => d }; }
  createDynamicsCompressor() { return { threshold: param(), ratio: param(), connect: (d) => d }; }
  createConvolver() { return { connect: (d) => d }; }
  createWaveShaper() { return { curve: null, connect: (d) => d }; }
}
let store, realStorage;
beforeEach(() => {
  Object.assign(log, { made: 0, osc: [], bufs: 0, resumes: 0 });
  store = new Map();
  realStorage = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  Object.defineProperty(globalThis, "localStorage", { configurable: true, value: { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, String(v)) } });
  globalThis.AudioContext = FakeAudio;
});
afterEach(() => {
  if (realStorage) Object.defineProperty(globalThis, "localStorage", realStorage); else delete globalThis.localStorage;
  delete globalThis.AudioContext;
});
const sfx = await import("../client/sfx.js");
let fresh = 0; // sfx.js keeps its AudioContext at module level: a new URL gives a module with none yet
const every = (m = sfx) => Object.entries(m).map(([name, fn]) => [name, () => (name === "win" ? fn("epic") : name === "out" ? fn(true) : fn())]);

// catches: a sound that forgets the toggle, or that builds an AudioContext at all while muted.
test("sound pref '0' silences every exported sound and makes no AudioContext", async () => {
  store.set("sound", "0");
  for (const [, play] of every(await import(`../client/sfx.js?muted${++fresh}`))) play();
  assert.equal(log.made, 0);
  assert.equal(log.osc.length, 0);
  assert.equal(log.bufs, 0);
});

test("every exported sound makes at least one node when sound is on", () => {
  for (const [name, play] of every()) {
    const before = log.osc.length + log.bufs;
    play();
    assert.ok(log.osc.length + log.bufs > before, `${name} made no sound`);
  }
});

// catches: the toggle being read once and cached: flipping it must take effect on the next sound, both ways.
test("flipping the pref mid-session mutes and unmutes the next sound", () => {
  sfx.press();
  const on = log.osc.length;
  assert.ok(on > 0);
  store.set("sound", "0"); sfx.press(); sfx.chime();
  assert.equal(log.osc.length, on);
  store.set("sound", "1"); sfx.press();
  assert.ok(log.osc.length > on);
});

// catches: the arpeggio ignoring rarity, or an unknown rarity throwing.
test("win: common 2 notes, rare 3, epic 4, legendary the (much bigger) jackpot; unknown rarity falls back to 2", () => {
  const notes = (r) => { const b = log.osc.length; sfx.win(r); return log.osc.length - b; };
  assert.deepEqual(["common", "rare", "epic", undefined, "mythic"].map(notes), [2, 3, 4, 2, 2]);
  assert.ok(notes("legendary") > 20);
});

test("out is brighter when it's you (pitches x1.5)", () => {
  sfx.out(false); const theirs = log.osc.map((o) => o.frequency.value);
  log.osc.length = 0; sfx.out(true);
  const mine = log.osc.map((o) => o.frequency.value);
  assert.equal(mine.length, theirs.length);
  mine.forEach((hz, i) => assert.ok(Math.abs(hz - theirs[i] * 1.5) < 1e-6, `note ${i}: ${hz} vs ${theirs[i] * 1.5}`));
});

// catches: a browser with no AudioContext (old webview), a constructor that throws (autoplay/privacy), no storage.
test("never throws without AudioContext, when it throws, or with unreadable storage", async () => {
  const load = () => import(`../client/sfx.js?bad${++fresh}`);
  delete globalThis.AudioContext;
  for (const [, play] of every(await load())) play();
  globalThis.AudioContext = class { constructor() { throw new Error("blocked"); } };
  for (const [, play] of every(await load())) play();
  Object.defineProperty(globalThis, "localStorage", { configurable: true, get() { throw new Error("denied"); } });
  globalThis.AudioContext = FakeAudio;
  for (const [, play] of every(await load())) play();
  assert.ok(log.osc.length > 0, "unreadable storage plays (default on)");
});

// catches: a drag sweep playing one repeated note, or unpicking sounding like picking.
test("flick: each card of a sweep pitches higher; an unpick sits lower than a pick", () => {
  const hz = (on, n) => { log.osc.length = 0; sfx.flick(on, n); return log.osc[0].frequency.value; };
  const sweep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11].map((n) => hz(true, n));
  sweep.slice(1, 10).forEach((f, i) => assert.ok(f > sweep[i], `card ${i + 1} not higher`));
  assert.equal(sweep[11], sweep[9]); // past the scale it holds the top note, no undefined pitch
  assert.ok(hz(false, 0) < hz(true, 0));
  assert.ok(Number.isFinite(hz(undefined, undefined)));
});
