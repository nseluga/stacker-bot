// The milk bomb ("Splashdown"), top to bottom: a carton falls on the table like a bomb and bursts, a sheet of milk flies
// out and tears into drops, a few hit the screen and run down it, and a puddle wider than the cards is left under them
// until the trick clears.
//
// The milk is a pure function of ms since the bomb (paint(ms)), on two canvases: the spill's own in the pile, under the
// cards (render.js milkHtml), and one over the page while anything is in the air. app.js calls spill() when a bomb lands
// and refill() after every render: a redraw can bring a new, blank canvas, which gets the resting puddle back.
// Units are cqw (ring width / 100), origin the middle of the pile.
import { shake } from "./bombfx.js";

const INK = "#2e2c33", MILK = "#f6f3ea", TAU = Math.PI * 2;
export const MILK_PX = 1200; // the pile canvas: its pixels, and the cqw it covers (extras.css .milk canvas)
const SPAN = 90;
const HIT = 450; export const END = 3000; // ms: the carton lands (sfx.js milkSplat and extras.css milkjolt too), and all is still
const TABLE = [0, 2], RIM = 33.6; // the felt: its middle and radius (the pile sits 2 above the middle of the ring)
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const at = (ms, a, b) => clamp((ms - a) / (b - a)); // progress of ms through [a, b]
const lerp = (a, b, p) => a + (b - a) * p;
const outC = (p) => 1 - (1 - p) ** 3, inQ = (p) => p * p;
const spring = (s, k = 6, w = 11) => (s <= 0 ? 0 : 1 - Math.exp(-k * s) * Math.cos(w * s)); // s: seconds; overshoots, settles on 1
const rng = (seed) => { let t = seed >>> 0; return () => { t = (t + 0x6d2b79f5) >>> 0; let x = Math.imul(t ^ (t >>> 15), 1 | t); x ^= x + Math.imul(x ^ (x >>> 7), 61 | x); return ((x ^ (x >>> 14)) >>> 0) / 4294967296; }; };

// ---------- liquid ----------
function smooth(pts) { // a closed curve through the midpoints
  const p = new Path2D(), n = pts.length, mid = (i) => [(pts[i % n][0] + pts[(i + 1) % n][0]) / 2, (pts[i % n][1] + pts[(i + 1) % n][1]) / 2];
  p.moveTo(...mid(0));
  for (let i = 1; i <= n; i++) p.quadraticCurveTo(...pts[i % n], ...mid(i));
  p.closePath();
  return p;
}
// A puddle outline: soft lobes plus a few fingers, the same for the same seed.
function shape(seed, { lobe = 0.06, fingers = 5, reach = 0.22, wide = 0.2 } = {}) {
  const r = rng(seed), ph = [2, 3, 4, 5].map((j) => [j, r() * TAU, lobe * (0.6 + r() * 0.8) * (2.6 / j)]);
  const a0 = r() * TAU, fs = Array.from({ length: fingers }, (_, k) => [a0 + ((k + (r() - 0.5) * 0.6) * TAU) / fingers, reach * (0.5 + r()), wide * (0.8 + r() * 0.5)]);
  return (a) => {
    let f = 1;
    for (const [j, p, amp] of ph) f += amp * Math.cos(j * a + p);
    for (const [c, amp, w] of fs) { const d = Math.atan2(Math.sin(a - c), Math.cos(a - c)); f += amp * Math.exp(-(d * d) / (2 * w * w)); }
    return f;
  };
}
const blob = (cx, cy, radius, { ax = 1, ay = 1, n = 80 } = {}) => smooth(Array.from({ length: n }, (_, i) => { const a = (i / n) * TAU, r = Math.max(0.01, radius(a)); return [cx + Math.cos(a) * r * ax, cy + Math.sin(a) * r * ay]; }));
// Milk has thickness: a contact shadow, a cool shaded lower-right lip and a bright upper-left one, inked like the cards.
function pour(c, path, { rule = "nonzero", lift = 0.5, thick = 1 } = {}) {
  c.save();
  c.shadowColor = "rgba(20,16,24,.42)"; c.shadowBlur = 1.6 * lift * c.px * 2; c.shadowOffsetY = 0.9 * lift * c.px * 2;
  c.fillStyle = MILK; c.fill(path, rule);
  c.restore();
  c.save();
  c.clip(path, rule);
  c.lineJoin = "round";
  c.translate(-0.3 * thick, -0.45 * thick);
  for (const w of [4.2, 3, 1.9, 1]) { c.lineWidth = w * thick; c.strokeStyle = "rgba(132,150,186,.17)"; c.stroke(path); }
  c.translate(0.75 * thick, 1.1 * thick);
  for (const w of [1.5, 0.8]) { c.lineWidth = w * thick; c.strokeStyle = "rgba(255,255,255,.75)"; c.stroke(path); }
  c.restore();
  c.lineWidth = 0.22; c.strokeStyle = "rgba(46,44,51,.4)"; c.stroke(path);
}
function gloss(c, x, y, rx, ry, rot = -0.35, alpha = 0.95) {
  c.save(); c.globalAlpha *= alpha; c.fillStyle = "#fff"; c.beginPath(); c.ellipse(x, y, Math.max(0, rx), Math.max(0, ry), rot, 0, TAU); c.fill(); c.restore();
}
function ripple(c, x, y, r, alpha, squash = 0.8) {
  if (alpha <= 0 || r <= 0) return;
  c.lineWidth = 0.5; c.strokeStyle = `rgba(132,150,186,${alpha * 0.6})`; c.beginPath(); c.ellipse(x, y, r, r * squash, 0, 0, TAU); c.stroke();
  c.lineWidth = 0.35; c.strokeStyle = `rgba(255,255,255,${alpha})`; c.beginPath(); c.ellipse(x - 0.15, y - 0.4, r, r * squash, 0, 0, TAU); c.stroke();
}

// Droplets thrown from the middle at t0: straight out along the table, up and down in the air, then a splat where they land.
const G = 170;
function droplets(seed, n) {
  const r = rng(seed);
  return Array.from({ length: n }, (_, k) => {
    const v = lerp(20, 66, r());
    return { a: ((k + r()) / n) * TAU, reach: lerp(19, 58, r() ** 1.3), v, tf: (2 * v) / G, s: lerp(0.45, 1.75, r() ** 2), t0: HIT + r() * 40 };
  });
}
function flying(c, ds, ms) {
  for (const d of ds) {
    const s = (ms - d.t0) / 1000;
    if (s <= 0 || s >= d.tf) continue;
    const p = s / d.tf, z = d.v * s - (G / 2) * s * s, q = d.reach * outC(p) * 0.35 + d.reach * p * 0.65;
    const X = Math.cos(d.a) * q, gy = Math.sin(d.a) * q, Y = gy - z * 0.6, k = d.s * (1 + z / 26);
    c.fillStyle = "rgba(20,16,24,.22)"; c.beginPath(); c.ellipse(X, gy + 0.5, d.s, d.s * 0.7, 0, 0, TAU); c.fill();
    const ang = Math.atan2(Math.sin(d.a) * d.reach / d.tf - (d.v - G * s) * 0.6, Math.cos(d.a) * d.reach / d.tf);
    c.save(); c.translate(X, Y); c.rotate(ang);
    c.beginPath(); c.moveTo(-k * 2.1, 0); c.quadraticCurveTo(-k * 0.6, -k * 0.95, k * 0.3, -k * 0.85); c.arc(k * 0.3, 0, k * 0.85, -Math.PI / 2, Math.PI / 2); c.quadraticCurveTo(-k * 0.6, k * 0.95, -k * 2.1, 0); c.closePath();
    c.fillStyle = MILK; c.fill(); c.lineWidth = 0.16; c.strokeStyle = "rgba(46,44,51,.45)"; c.stroke();
    c.restore();
    gloss(c, X - k * 0.2, Y - k * 0.3, k * 0.28, k * 0.18);
  }
}
function landed(c, ds, ms) {
  ds.forEach((d, k) => {
    const s = (ms - d.t0) / 1000 - d.tf, x = Math.cos(d.a) * d.reach, y = Math.sin(d.a) * d.reach;
    if (s <= 0 || Math.hypot(x - TABLE[0], y - TABLE[1]) > RIM - 1.5) return;
    const g = spring(s, 14, 24), f = shape(k * 97 + 5, { lobe: 0.05, fingers: 0 });
    c.save(); c.translate(x, y); c.rotate(d.a);
    pour(c, blob(0, 0, (a) => d.s * 1.15 * g * f(a), { ax: 1.35, n: 26 }), { lift: 0.22, thick: Math.min(0.5, d.s * 0.35) });
    c.restore();
  });
}

// ---------- the carton ----------
// Gable-top, about 9 x 17, middle at the origin.
function carton(c, { x, y, rot, scale, sy }) {
  const poly = (pts, fill) => { c.beginPath(); pts.forEach(([a, b], i) => (i ? c.lineTo(a, b) : c.moveTo(a, b))); c.closePath(); c.fillStyle = fill; c.fill(); c.stroke(); };
  c.save(); c.translate(x, y); c.rotate(rot); c.scale(scale, scale * sy);
  c.lineWidth = 0.42; c.strokeStyle = INK; c.lineJoin = "round";
  poly([[4.2, -3], [6.4, -4.1], [6.4, 6.4], [4.2, 8]], "#c9d3e4"); // the side in shade
  poly([[4.2, -3], [3.4, -7.4], [6.4, -4.1]], "#b7c4da");
  poly([[-4.6, -3], [4.2, -3], [4.2, 8], [-4.6, 8]], "#fffdf6");
  poly([[-4.6, -3], [-3.8, -7.4], [3.4, -7.4], [4.2, -3]], "#4f8fd6"); // the roof
  poly([[-3.8, -9.2], [3.4, -9.2], [3.4, -7.4], [-3.8, -7.4]], "#3a74b8"); // the crimp
  c.save(); c.beginPath(); c.rect(-4.6, -3, 8.8, 11); c.clip(); // a wave of blue along the bottom
  c.beginPath(); c.moveTo(-5, 5.2); c.bezierCurveTo(-3, 3.6, -1.6, 6.6, 0.4, 5); c.bezierCurveTo(2, 3.8, 3, 5.4, 5, 4.6); c.lineTo(5, 9); c.lineTo(-5, 9); c.closePath(); c.fillStyle = "#4f8fd6"; c.fill(); c.stroke(); c.restore();
  c.strokeRect(-4.6, -3, 8.8, 11);
  c.save(); c.translate(-0.2, 1.4); c.fillStyle = INK; c.font = "900 3.5px 'Big Shoulders', Impact, sans-serif"; c.textAlign = "center"; c.textBaseline = "middle"; c.fillText("MILK", 0, 0); c.restore();
  c.restore();
}

// ---------- the show ----------
// u: the canvas under the cards, o: the one over the page (null once it's over).
// g: { seed, x: the bomber's avatar, across from the pile, top, w, h: the pile's distance from the top of the page, and the page's size }
function draw(u, o, ms, g) {
  const fall = at(ms, 0, HIT);
  if (ms < HIT) {
    const p = fall ** 2.1;
    u.fillStyle = `rgba(20,16,24,${0.42 * p})`; u.beginPath(); u.ellipse(0, 0, lerp(16, 8, p), lerp(12, 6, p), 0, 0, TAU); u.fill();
    carton(o, { x: lerp(g.x * 0.25, 0, p), y: lerp(-g.top - 16, -3, p), rot: lerp(-5.4, Math.PI * -1 + 0.16, fall), scale: lerp(2.1, 1.25, p), sy: 1 + 0.18 * p });
    return;
  }
  const s = (ms - HIT) / 1000, f = shape(g.seed + 3, { lobe: 0.035, fingers: 9, reach: 0.2, wide: 0.17 });
  pour(u, blob(0, 0.3, (a) => 18 * f(a) * spring(s - 0.02 * (1 + Math.sin(a * 5)), 7.5, 13), { ax: 1.12, ay: 0.9, n: 120 }), { lift: 0.6 });
  const settle = at(ms, 900, 1300);
  gloss(u, -10, -8.4, 3.6 * settle, 0.95 * settle, -0.5); gloss(u, 12.6, 7, 1.6 * settle, 0.5 * settle, -0.6);
  for (let k = 0; k < 3; k++) { const p = at(ms, HIT + 150 + k * 170, HIT + 900 + k * 170); if (p > 0 && p < 1) ripple(u, 0, 0, 3 + p * 15, 1 - p, 0.8); }
  const ds = droplets(g.seed + 4, 54);
  landed(u, ds, ms);
  if (!o) return;
  // the crown: a sheet flung out; a hole opens in its middle, overtakes the edge and tears it into drops
  const R = 27 * outC(at(ms, HIT, HIT + 260)), hole = 29.5 * at(ms, HIT + 60, HIT + 400) ** 0.8;
  if (s < 0.4) {
    const crown = shape(g.seed + 9, { lobe: 0.015, fingers: 17, reach: 0.42, wide: 0.075 }), lip = shape(g.seed + 11, { lobe: 0.07, fingers: 6, reach: -0.1 });
    const path = new Path2D(); path.addPath(blob(0, -1, (a) => R * (0.8 + 0.2 * crown(a) ** 2.2), { n: 150 }));
    // the hole is clipped against the outer edge so the ring thins to nothing instead of turning inside out
    if (hole > 0) path.addPath(blob(0, -1, (a) => Math.min(hole * lip(a), R * (0.8 + 0.2 * crown(a) ** 2.2) - 0.02), { n: 150 }));
    pour(o, path, { rule: "evenodd", lift: 1, thick: 0.9 });
  }
  flying(o, ds, ms);
  if (s < 0.1) { o.save(); o.globalAlpha = 0.75 * (1 - s / 0.1); o.fillStyle = "#fff"; o.beginPath(); o.arc(0, 0, 14 + s * 260, 0, TAU); o.fill(); o.restore(); }
  // milk on the lens: sticks, then runs down the glass and thins out. Kept off the cards and the hand.
  const r = rng(g.seed + 21);
  [[-0.40, 0.16], [0.36, 0.1], [-0.30, 0.46], [0.42, 0.42], [0.13, 0.07]].forEach(([fx, fy], k) => {
    const born = HIT + 110 + k * 45 + r() * 50, size = 3 + r() * 3.4, X = fx * Math.min(g.w, 118), Y = -g.top + fy * g.h, q = (ms - born) / 1000, sh = shape(g.seed + 30 + k, { lobe: 0.06, fingers: 3, reach: 0.16, wide: 0.32 });
    if (q <= 0) return;
    const gone = at(ms, born + 1250, born + 2000);
    if (gone === 1) return;
    const run = 13 * inQ(clamp((q - 0.25) / 1.7)) * (0.7 + size / 8), G2 = spring(q, 16, 26) * lerp(1, 0.82, clamp(q / 1.8));
    o.save(); o.globalAlpha = 1 - gone;
    const body = blob(X, Y, (a) => { const d = Math.sin(a); return size * G2 * sh(a) * (1 - 0.1 * d) + (d > 0 ? run * Math.exp(-((a - Math.PI / 2) ** 2) / 0.016) : 0); }, { n: 160 });
    pour(o, body, { lift: 0.7, thick: 0.8 });
    gloss(o, X - size * 0.35, Y - size * 0.42, size * 0.3 * G2, size * 0.12 * G2, -0.5);
    o.restore();
  });
}

const live = []; // spills in the air: { id, seat, at }
const filled = new WeakSet(); // pile canvases holding their resting puddle
let over = null;
const canvasOf = (id) => document.querySelector(`.milk[data-key="m${id}"]:not(.out) canvas`);

function paint(cv, ms, g, o) {
  const u = cv.getContext("2d"), s = MILK_PX / SPAN;
  u.setTransform(1, 0, 0, 1, 0, 0); u.clearRect(0, 0, MILK_PX, MILK_PX);
  u.setTransform(s, 0, 0, s, MILK_PX / 2, MILK_PX / 2); u.px = s;
  u.save(); u.beginPath(); u.arc(...TABLE, RIM, 0, TAU); u.clip(); // milk on the table stays on the table
  draw(u, o, ms, g);
  u.restore();
}

function tick() {
  const now = performance.now(), ring = document.querySelector(".ring"), pile = ring?.querySelector(".pile");
  for (let i = live.length - 1; i >= 0; i--) if (!pile || now - live[i].at >= END) live.splice(i, 1);
  refill();
  if (!live.length) { over?.remove(); over = null; return; }
  const k = Math.min(devicePixelRatio || 1, 2), w = Math.round(innerWidth * k), h = Math.round(innerHeight * k);
  if (over.width !== w || over.height !== h) Object.assign(over, { width: w, height: h });
  const o = over.getContext("2d"), unit = ring.clientWidth / 100, p = pile.getBoundingClientRect();
  o.setTransform(1, 0, 0, 1, 0, 0); o.clearRect(0, 0, w, h);
  o.setTransform(unit * k, 0, 0, unit * k, p.left * k, p.top * k); o.px = unit * k;
  for (const one of live) {
    const { id, seat, at } = one, av = ring.querySelector(`.pod[data-pod="${seat}"] .av`)?.getBoundingClientRect();
    one.cv = canvasOf(id) ?? one.cv; // the trick cleared mid-splash: what is in the air still comes down
    const g = { seed: id, x: av ? (av.left + av.width / 2 - p.left) / unit : 0, top: p.top / unit, w: innerWidth / unit, h: innerHeight / unit };
    if (!one.hit && now - at >= HIT) { one.hit = true; shake(9, 420); } // here, not in spill(): a reload cuts the show short
    if (one.cv) paint(one.cv, now - at, g, o);
  }
  requestAnimationFrame(tick);
}

// A bomb just landed. id: whole number, this spill's own (it seeds the shapes too); at: performance.now() of the bomb.
export function spill({ id, seat, at }) {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return; // refill() shows the puddle, already still
  live.push({ id, seat, at });
  if (over) return;
  over = Object.assign(document.createElement("canvas"), { className: "milkover" });
  over.setAttribute("aria-hidden", "true");
  document.body.append(over);
  requestAnimationFrame(tick); // after the render this message is about to do
}

// Puts the resting puddle on every spill canvas that is blank and not mid-animation.
export function refill() {
  for (const cv of document.querySelectorAll(".milk:not(.out) canvas")) {
    const id = Number(cv.parentNode.dataset.key.slice(1));
    if (filled.has(cv) || live.some((s) => s.id === id)) continue;
    filled.add(cv);
    paint(cv, END, { seed: id }, null);
  }
}
