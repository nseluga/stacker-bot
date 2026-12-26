// Game sounds from Web Audio (no files to load): button presses, cards, the your-turn chime, crates, match end.
// Each was picked by ear from built candidates. Off with the Sound toggle in settings (the "sound" pref app.js keeps).
// Browsers start the context only after a tap; before one, calls are silent.
let ctx = null;
function on() {
  try { if (localStorage.getItem("sound") === "0") return null; } catch { /* no storage: play */ }
  try { ctx ??= new AudioContext(); ctx.resume(); return ctx; } catch { return null; }
}
const play = (fn) => (...args) => { const a = on(); if (a) fn(a, a.currentTime, ...args); };
const rnd = (lo, hi) => lo + Math.random() * (hi - lo);
const N = (midi) => 440 * 2 ** ((midi - 69) / 12);

// ---------- the room: a gentle compressor and a short stereo reverb ----------
let dry = null, wet = null;
function room(a) {
  if (dry) return;
  const comp = a.createDynamicsCompressor();
  comp.threshold.value = -18; comp.ratio.value = 3;
  comp.connect(a.destination);
  dry = a.createGain(); dry.connect(comp);
  const conv = a.createConvolver(), len = Math.ceil(a.sampleRate * 1.4), ir = a.createBuffer(2, len, a.sampleRate);
  for (let c = 0; c < 2; c++) ir.getChannelData(c).forEach((_, i, d) => (d[i] = (Math.random() * 2 - 1) * (1 - i / len) ** 3));
  conv.buffer = ir;
  wet = a.createGain(); wet.gain.value = 0.22;
  wet.connect(conv).connect(comp);
}
// An envelope (attack, optional hold, exponential fall to len), panned, rev of it sent to the reverb.
function voice(a, t, { peak = 0.2, attack = 0.004, len = 0.5, pan = 0, rev = 0.6, hold = 0 } = {}) {
  room(a);
  const g = a.createGain();
  g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(peak, t + attack);
  if (hold) g.gain.setValueAtTime(peak, t + attack + hold);
  g.gain.exponentialRampToValueAtTime(0.0001, t + len);
  const p = a.createStereoPanner();
  p.pan.value = pan;
  g.connect(p).connect(dry);
  if (rev) { const r = a.createGain(); r.gain.value = rev; p.connect(r).connect(wet); }
  return g;
}
// The crate's tick and prize stay dry (no room): fast ticks stay crisp.
function dryEnv(a, t, peak, len) {
  const g = a.createGain();
  g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(peak, t + 0.004);
  g.gain.exponentialRampToValueAtTime(0.0001, t + len);
  g.connect(a.destination);
  return g;
}
function osc(a, type, hz, t, len, dest) {
  const o = a.createOscillator();
  o.type = type; o.frequency.value = hz;
  o.connect(dest); o.start(t); o.stop(t + len + 0.1);
  return o;
}
function filt(a, type, hz, q = 1) {
  const f = a.createBiquadFilter();
  f.type = type; f.frequency.value = hz; f.Q.value = q;
  return f;
}
// White noise for len seconds into node f; returns f, to chain on.
function noise(a, t, len, f) {
  const s = a.createBufferSource();
  s.buffer = a.createBuffer(1, Math.ceil(a.sampleRate * len), a.sampleRate);
  s.buffer.getChannelData(0).forEach((_, i, d) => (d[i] = Math.random() * 2 - 1));
  s.connect(f); s.start(t);
  return f;
}

// ---------- instruments ----------
// Kalimba: a sine frequency-modulated by a 7.1x partial that dies in 40 ms (the tine's bright attack).
function kalimba(a, hz, t, { peak = 0.16, len = 0.9 } = {}) {
  const c = osc(a, "sine", hz, t, len, voice(a, t, { peak, len, rev: 1 }));
  const m = a.createGain();
  m.gain.setValueAtTime(hz * 1.2, t);
  m.gain.exponentialRampToValueAtTime(0.01, t + 0.04);
  osc(a, "sine", hz * 7.1, t, len, m);
  m.connect(c.frequency);
}
// Water drop: a sine that leaps (up > 1) or sinks (up < 1) in pitch.
function drop(a, hz, t, { up = 2.2, len = 0.12, peak = 0.18, rev = 1 } = {}) {
  osc(a, "sine", hz, t, len, voice(a, t, { peak, len, rev })).frequency.exponentialRampToValueAtTime(hz * up, t + len * 0.6);
}
// Brass: three detuned saws through a lowpass that opens on the attack ("bwaa"), a pitch scoop, optional vibrato.
function brass(a, hz, t, { len = 0.5, peak = 0.12, bright = 6, muted = false, vib = 0 } = {}) {
  const f = filt(a, "lowpass", hz * 1.2, 2.5);
  f.frequency.setValueAtTime(hz * 1.2, t);
  f.frequency.exponentialRampToValueAtTime(hz * (muted ? 2.5 : bright), t + 0.06);
  f.frequency.exponentialRampToValueAtTime(hz * (muted ? 1.6 : bright * 0.55), t + len);
  f.connect(voice(a, t, { peak, attack: 0.03, len, rev: 0.7, hold: len * 0.4 }));
  const depth = a.createGain();
  if (vib) { depth.gain.setValueAtTime(0, t); depth.gain.linearRampToValueAtTime(hz * vib, t + 0.25); osc(a, "sine", 5.5, t, len, depth); }
  for (const cents of [-8, 0, 8]) {
    const o = osc(a, "sawtooth", hz * 0.94, t, len, f);
    o.detune.value = cents;
    o.frequency.exponentialRampToValueAtTime(hz, t + 0.05);
    if (vib) depth.connect(o.frequency);
  }
}
// Pizzicato: a Karplus-Strong pluck (a noise burst through a decaying delay line).
function pizz(a, hz, t, { peak = 0.4, len = 0.45, cut = 3500 } = {}) {
  const sr = a.sampleRate, n = Math.round(sr / hz), ring = new Float32Array(n).map(() => Math.random() * 2 - 1), s = a.createBufferSource();
  s.buffer = a.createBuffer(1, Math.ceil(sr * len), sr);
  s.buffer.getChannelData(0).forEach((_, i, d) => { const j = i % n; d[i] = ring[j]; ring[j] = 0.993 * 0.5 * (ring[j] + ring[(j + 1) % n]); });
  s.connect(filt(a, "lowpass", cut)).connect(voice(a, t, { peak, attack: 0.002, len, pan: rnd(-0.3, 0.3) }));
  s.start(t);
}
// Timpani: a tuned low drum with a soft mallet noise.
function timp(a, hz, t, { peak = 0.35, len = 1.2 } = {}) {
  osc(a, "sine", hz, t, len, voice(a, t, { peak, len, rev: 0.8 })).frequency.exponentialRampToValueAtTime(hz * 0.97, t + len);
  osc(a, "sine", hz * 1.5, t, len * 0.5, voice(a, t, { peak: peak * 0.3, len: len * 0.5, rev: 0.5 }));
  noise(a, t, 0.08, filt(a, "lowpass", 500)).connect(voice(a, t, { peak: peak * 0.5, len: 0.08, rev: 0.3 }));
}
// Glockenspiel: struck-bar partials 1, 2.76, 5.4.
function glock(a, hz, t, { peak = 0.12, len = 1.2, pan = rnd(-0.4, 0.4) } = {}) {
  osc(a, "sine", hz, t, len, voice(a, t, { peak, len, pan, rev: 0.9 }));
  osc(a, "sine", hz * 2.76, t, len * 0.35, voice(a, t, { peak: peak * 0.35, len: len * 0.35, pan, rev: 0.9 }));
  osc(a, "sine", hz * 5.4, t, 0.08, voice(a, t, { peak: peak * 0.2, len: 0.08, pan, rev: 0.5 }));
}
// Whoosh: noise through a bandpass that sweeps from → to.
function whoosh(a, t, { len = 0.18, from = 600, to = 3000, peak = 0.12 } = {}) {
  const f = filt(a, "bandpass", from, 1.6);
  f.frequency.setValueAtTime(from, t);
  f.frequency.exponentialRampToValueAtTime(to, t + len);
  noise(a, t, len, f).connect(voice(a, t, { peak, attack: len * 0.7, len, rev: 0.5 }));
}
// Sparkle: quick random glock notes from a major pentatonic, spread across the stereo field.
function sparkle(a, t, n, span) {
  const pent = [0, 2, 4, 7, 9, 12, 14, 16];
  for (let i = 0; i < n; i++) glock(a, N(84 + pent[Math.floor(Math.random() * pent.length)]), t + (span * i) / n + rnd(0, 0.02), { peak: 0.06, len: 0.7, pan: rnd(-0.8, 0.8) });
}

const C3 = 48, C4 = 60, E4 = 64, F4 = 65, Fs4 = 66, G4 = 67, C5 = 72, D5 = 74, E5 = 76, G5 = 79, C6 = 84;

// ---------- crate ----------
// The crate bursting open: a whoosh up into a drum hit, a brass note, sparkles over a high shimmer.
export const pop = play((a, t) => {
  whoosh(a, t, { len: 0.25, from: 300, to: 4000, peak: 0.14 });
  timp(a, N(C3), t + 0.24);
  brass(a, N(C5), t + 0.24, { len: 0.5, peak: 0.06 });
  sparkle(a, t + 0.26, 8, 0.5);
  noise(a, t + 0.2, 1, filt(a, "highpass", 6000)).connect(voice(a, t + 0.2, { peak: 0.05, attack: 0.6, len: 1, rev: 1 }));
});
// One click of the wheel's pointer: a short bright tick over a low knock.
export const tick = play((a, t) => {
  osc(a, "triangle", 1700 + Math.random() * 200, t, 0.03, dryEnv(a, t, 0.09, 0.03));
  osc(a, "sine", 320, t, 0.04, dryEnv(a, t, 0.06, 0.04));
});
// The prize: a rising arpeggio, a note longer per rarity step (common 2 notes, rare 3, epic 4). Legendary gets the
// jackpot instead: slot-machine glock runs over a drum roll, then a brass "ta-ta-DAAA", cymbal and sparkles.
const NOTES = [523, 659, 784, 1047, 1319];
export const win = play((a, t, rarity) => {
  if (rarity === "legendary") return jackpot(a, t);
  const n = 2 + Math.max(0, ["common", "rare", "epic"].indexOf(rarity));
  NOTES.slice(0, n).forEach((hz, i) => { const len = i === n - 1 ? 0.7 : 0.25; osc(a, "triangle", hz, t + i * 0.09, len, dryEnv(a, t + i * 0.09, 0.16, len)); });
});
function jackpot(a, t) {
  for (let i = 0; i < 12; i++) glock(a, N(C5 + [0, 4, 7, 12][i % 4] + Math.floor(i / 4) * 2), t + i * 0.055, { peak: 0.08, len: 0.4 });
  for (let x = 0; x < 0.5; x += 0.045) timp(a, N(C3), t + 0.2 + x, { peak: 0.08 * (0.4 + (0.6 * x) / 0.5), len: 0.3 });
  const c = t + 0.7;
  [[C5, 0, 0.12], [E5, 0.12, 0.12], [G5, 0.24, 1.8]].forEach(([m, at, len]) => brass(a, N(m), c + at, { len, peak: 0.09, vib: len > 1 ? 0.006 : 0 }));
  [C4, G4].forEach((m) => brass(a, N(m), c + 0.24, { len: 1.8, peak: 0.05 }));
  timp(a, N(C3), c + 0.24, { peak: 0.4 });
  noise(a, c + 0.24, 1.6, filt(a, "highpass", 5000)).connect(voice(a, c + 0.24, { peak: 0.08, attack: 0.002, len: 1.6, rev: 1 }));
  sparkle(a, c + 0.3, 16, 1.4);
}

// ---------- the game ----------
// The your-turn chime: kalimba, up a fourth.
export const chime = play((a, t) => { kalimba(a, N(G4), t); kalimba(a, N(C5), t + 0.12); });
// Any button: a water drop.
export const press = play((a, t) => drop(a, N(D5), t, { up: 1.8, len: 0.08, peak: 0.15, rev: 0.5 }));
// A card in your hand picked (on) or unpicked (a fourth lower): a soft bubble pop, a dry sine sliding up. The nth
// card of one drag sweep steps up a pentatonic, so a sweep rises instead of machine-gunning one note.
const PENT = [0, 2, 4, 7, 9, 12, 14, 16, 19, 21];
export const flick = play((a, t, on = true, n = 0) => {
  const hz = N(G4 + PENT[Math.min(n, PENT.length - 1)] - (on ? 0 : 5));
  osc(a, "sine", hz, t, 0.05, dryEnv(a, t, 0.07, 0.05)).frequency.exponentialRampToValueAtTime(hz * 1.6, t + 0.04);
});
// Cards landing on the pile: a whoosh in, then a soft thwump.
export const slap = play((a, t) => {
  whoosh(a, t, { len: 0.12, from: 800, to: 2600, peak: 0.08 });
  osc(a, "sine", 120, t + 0.11, 0.14, voice(a, t + 0.11, { peak: 0.3, len: 0.14, rev: 0.2 })).frequency.exponentialRampToValueAtTime(54, t + 0.25);
  noise(a, t + 0.11, 0.05, filt(a, "lowpass", 1500)).connect(voice(a, t + 0.11, { peak: 0.08, len: 0.05, rev: 0.2 }));
});
// A pass: two drops sinking.
export const passed = play((a, t) => { drop(a, N(C5), t, { up: 0.75, len: 0.09, peak: 0.1 }); drop(a, N(G4), t + 0.1, { up: 0.75, len: 0.1, peak: 0.08 }); });
// A bomb: a cartoon falling whistle, then a deep kaboom (a crack, a punch, a long sub rumble, a gritty blast that
// darkens as it fades, a low drum, debris crackling). The boom lands WHISTLE seconds after the call.
const WHISTLE = 0.45; // the pile's bomb drop (extras.css bombdrop) lands at .45 s: the boom hits with the shake
export const boom = play((a, t) => {
  const w = osc(a, "sine", 2400, t, WHISTLE, voice(a, t, { peak: 0.06, attack: 0.05, len: WHISTLE, hold: WHISTLE * 0.8, rev: 0.4 }));
  w.frequency.exponentialRampToValueAtTime(700, t + WHISTLE);
  const warble = a.createGain();
  warble.gain.value = 18;
  osc(a, "sine", 7, t, WHISTLE, warble);
  warble.connect(w.frequency);
  const b = t + WHISTLE;
  noise(a, b, 0.03, filt(a, "bandpass", 2200)).connect(voice(a, b, { peak: 0.5, attack: 0.001, len: 0.04, rev: 0.6 }));
  osc(a, "sine", 160, b, 0.25, voice(a, b, { peak: 0.5, len: 0.25, rev: 0.2 })).frequency.exponentialRampToValueAtTime(50, b + 0.25);
  osc(a, "sine", 90, b, 1.8, voice(a, b, { peak: 0.7, len: 1.8, rev: 0.3 })).frequency.exponentialRampToValueAtTime(22, b + 1.8);
  const f = filt(a, "lowpass", 3000, 0.8);
  f.frequency.setValueAtTime(3000, b);
  f.frequency.exponentialRampToValueAtTime(120, b + 1.8);
  const grit = a.createWaveShaper();
  grit.curve = new Float32Array(1024).map((_, i) => Math.tanh((i / 512 - 1) * 5));
  noise(a, b, 1.8, f).connect(grit).connect(voice(a, b, { peak: 0.5, len: 1.8, rev: 1.2 }));
  timp(a, N(C3) / 2, b, { peak: 0.4, len: 1.5 });
  for (let i = 0; i < 22; i++) {
    const at = b + 0.1 + Math.random() ** 1.6 * 1.5;
    noise(a, at, 0.015, filt(a, "bandpass", rnd(1500, 5000), 3)).connect(voice(a, at, { peak: 0.12 * rnd(0.3, 1), attack: 0.001, len: 0.02, pan: rnd(-0.9, 0.9) }));
  }
});
// Someone goes out: a kalimba run up (a fifth higher and louder when it's you).
export const out = play((a, t, mine) => [C5, E5, G5, C6].forEach((m, i) => kalimba(a, N(m) * (mine ? 1.5 : 1), t + i * 0.06, { peak: mine ? 0.12 : 0.06 })));
// An emote arriving: a cartoon boing (a triangle leaping an octave, with a fast wobble that settles).
export const bubble = play((a, t) => {
  const o = osc(a, "triangle", N(C4), t, 0.35, voice(a, t, { peak: 0.14, len: 0.35, rev: 0.4 }));
  o.frequency.exponentialRampToValueAtTime(N(C5), t + 0.12);
  const wobble = a.createGain();
  wobble.gain.setValueAtTime(60, t);
  wobble.gain.exponentialRampToValueAtTime(1, t + 0.35);
  osc(a, "sine", 18, t, 0.35, wobble);
  wobble.connect(o.frequency);
});
// Match over: a little kalimba tune when you won, a muted sad trombone when you didn't.
export const fanfare = play((a, t) => [[C5, 0], [E5, 0.12], [G5, 0.24], [E5, 0.36], [C6, 0.5]].forEach(([m, at], i) => kalimba(a, N(m), t + at, { len: i === 4 ? 1.6 : 0.7 })));
export const aww = play((a, t) => {
  [[G4, 0], [Fs4, 0.32], [F4, 0.64]].forEach(([m, at]) => brass(a, N(m), t + at, { len: 0.3, peak: 0.09, muted: true }));
  brass(a, N(E4), t + 0.96, { len: 1.1, peak: 0.09, muted: true, vib: 0.02 });
  pizz(a, N(C3), t + 0.96, { peak: 0.2, cut: 1000 });
});

// ---------- the chest (chest3d.js) ----------
// Dry and close, like the reel's tick: knock is filtered noise with no attack, note one bending oscillator.
const knock = (a, t, len, { type = "highpass", hz = 2000, q = 1, gain = 0.3 } = {}) => {
  const g = a.createGain();
  g.gain.setValueAtTime(gain, t);
  g.gain.exponentialRampToValueAtTime(0.0001, t + len);
  noise(a, t, len, filt(a, type, hz, q)).connect(g).connect(a.destination);
};
const note = (a, t, hz, len, { type = "sine", gain = 0.15, bend = hz } = {}) => osc(a, type, hz, t, len, dryEnv(a, t, gain, len)).frequency.exponentialRampToValueAtTime(bend, t + len);
// A tap on it (k of n): a wooden knock that climbs with each tap, and splintering that grows toward the break.
export const crateHit = play((a, t, k, n) => {
  const f = n > 1 ? (k - 1) / (n - 1) : 1, p = rnd(0.97, 1.03);
  knock(a, t, 0.09, { type: "lowpass", hz: 450 + 550 * f, gain: 0.55 });
  note(a, t, (150 + 140 * f) * p, 0.13, { type: "triangle", gain: 0.3, bend: (85 + 70 * f) * p });
  for (let i = 0, m = 2 + Math.round(5 * f); i < m; i++) knock(a, t + 0.008 + i * 0.013 + rnd(0, 0.01), 0.016, { type: "bandpass", hz: rnd(2400, 6000), q: 2, gain: 0.1 + 0.22 * f });
  if (k === n) knock(a, t + 0.03, 0.22, { hz: 1800, gain: 0.18 }); // the last one splits it
});
// It straining before it bursts: a rumble of deep noise and a buzzing growl (its harmonics are what phone and laptop
// speakers, which can't play the deep part, carry), a fast wobble, and wood knocking and rattling. set(level 0..1) each
// frame raises it; stop() fades it out. Null when sound is off.
export function crateRumble() {
  const a = on();
  if (!a) return null;
  const src = a.createBufferSource(), f = filt(a, "lowpass", 260, 2), g = a.createGain(), lfo = a.createOscillator(), lg = a.createGain();
  const growl = a.createOscillator(), gf = filt(a, "lowpass", 700, 3), gg = a.createGain();
  let b = 0;
  src.buffer = a.createBuffer(1, a.sampleRate * 2, a.sampleRate);
  src.buffer.getChannelData(0).forEach((_, i, d) => { b = (b + 0.02 * rnd(-1, 1)) / 1.02; d[i] = b * 3.5; }); // brown noise: deep
  src.loop = true;
  growl.type = "sawtooth"; growl.frequency.value = 52; lfo.frequency.value = 12;
  g.gain.value = gg.gain.value = lg.gain.value = 0;
  lfo.connect(lg).connect(g.gain);
  src.connect(f).connect(g);
  growl.connect(gf).connect(gg).connect(g);
  g.connect(a.destination);
  for (const n of [src, lfo, growl]) n.start();
  let rattle = 0, done = false;
  return {
    set(level) {
      if (done) return;
      const t = a.currentTime, to = (p, v, s) => p.setTargetAtTime(v, t, s);
      to(f.frequency, 260 + 700 * level, 0.05); to(g.gain, 0.32 + 0.4 * level, 0.04); to(gg.gain, 0.08 + 0.14 * level, 0.04);
      to(growl.frequency, 52 + 34 * level + rnd(0, 6), 0.03); to(gf.frequency, 700 + 900 * level, 0.05);
      to(lg.gain, 0.12 + 0.25 * level, 0.05); to(lfo.frequency, 12 + 12 * level, 0.1);
      if (t - rattle <= 0.04 || Math.random() >= 0.12 + 0.35 * level) return;
      rattle = t;
      knock(a, t, 0.025, { type: "bandpass", hz: rnd(900, 3300), q: 2.5, gain: 0.14 + 0.24 * level }); // a rattle
      if (Math.random() < 0.3) knock(a, t, 0.06, { type: "lowpass", hz: 600, gain: 0.25 + 0.3 * level }); // the box knocking
    },
    stop() {
      if (done) return;
      done = true;
      const t = a.currentTime;
      g.gain.cancelScheduledValues(t);
      g.gain.setTargetAtTime(0, t, 0.03); lg.gain.setTargetAtTime(0, t, 0.03);
      for (const n of [src, lfo, growl]) n.stop(t + 0.25);
    },
  };
}
// The lid thrown open: the latch, then the crate's burst; Epic and Legendary get a deeper boom under it.
export const crateFling = play((a, t, tier) => {
  knock(a, t, 0.12, { type: "lowpass", hz: 380, gain: 0.5 });
  knock(a, t + 0.05, 0.025, { hz: 3200, gain: 0.25 });
  pop();
  if (tier === "epic" || tier === "legendary") note(a, t, 70, 1.3, { gain: 0.3, bend: 32 });
});

// ---------- roulette (roulette.js) ----------
// A miss slides down two notes; a Bust is a crash and a long fall, so losing everything sounds like it.
export const rouletteLose = play((a, t) => {
  note(a, t, 330, 0.22, { type: "triangle", gain: 0.14, bend: 300 });
  note(a, t + 0.2, 262, 0.45, { type: "triangle", gain: 0.14, bend: 200 });
});
export const rouletteBust = play((a, t) => {
  knock(a, t, 0.7, { type: "lowpass", hz: 900, gain: 0.6 });
  knock(a, t, 0.25, { hz: 3000, gain: 0.25 });
  note(a, t, 180, 1.4, { type: "sawtooth", gain: 0.12, bend: 40 });
  note(a, t, 90, 1.2, { gain: 0.35, bend: 30 });
});

// The milk bomb: a falling whistle, then (.45s, as the carton lands: milkfx.js HIT) a fat wet splat and droplets pattering down.
export const milkSplat = play((a, t) => {
  osc(a, "sine", 1900, t, 0.45, voice(a, t, { peak: 0.05, attack: 0.05, len: 0.45, hold: 0.35, rev: 0.4 })).frequency.exponentialRampToValueAtTime(600, t + 0.45);
  const b = t + 0.45, f = filt(a, "lowpass", 5200, 0.9);
  f.frequency.setValueAtTime(5200, b); f.frequency.exponentialRampToValueAtTime(280, b + 0.5);
  noise(a, b, 0.6, f).connect(voice(a, b, { peak: 0.55, attack: 0.002, len: 0.55, rev: 0.5 }));
  osc(a, "sine", 150, b, 0.3, voice(a, b, { peak: 0.55, len: 0.3, rev: 0.2 })).frequency.exponentialRampToValueAtTime(45, b + 0.28);
  for (let i = 0; i < 15; i++) drop(a, rnd(500, 1500), b + 0.3 + Math.random() * 0.55, { up: 1.6, len: 0.06, peak: rnd(0.03, 0.09) });
});
