// Full-art face-card themes: the art covers the whole face, not just the middle. card-art.js hands these themes here.
// Layout (every card of a full-art theme): the suit's soft tint; the theme's background from the card's centre, fading
// outward: a sunburst of rays, or rings (on a 2 the rays turn or the rings ripple, and a holo foil shifts over the
// face); a faint band down each side; the card's name up the left side and down the right, so it shows in a fanned
// hand; and a double-ended picture: the top half is drawn
// once and again turned round the centre (30,42), split by a diagonal. Pieces that cross the middle are drawn whole,
// once ("back" under the halves, "front" over them), and are symmetric about the centre, so the halves join like an
// ambigram. The corner indexes are cards-svg.js's own, in the classic places and colours. All in card units (60×84).
// Pure, except that the first full-art card drawn in a page adds one hidden <svg id="ca-defs"> to the body: the
// gradients, ray fade and card clip live there once (a gradient inside a hidden card would not paint).
import { themeOf } from "./cosmetics.js";

const r2 = (n) => Math.round(n * 100) / 100;
const pt = (cx, cy, R, deg) => [r2(cx + R * Math.cos(deg * Math.PI / 180)), r2(cy + R * Math.sin(deg * Math.PI / 180))];
const RED = (s) => s >= 2;

// Traditional court colours, plus the few natural tones the pictures need.
const COL = { Y: "#e9b93f", R: "#c8443a", B: "#2f5ea8", K: "#2e2c33", W: "#f6efe0", T: "#c98f4a", Tk: "#8a5530", Tl: "#e3b56f", G: "#5f9a4a", Gd: "#3d6b34", V: "#8a5cb8", Lb: "#9fc3e8",
  S: "#cdd1d8", Sd: "#9aa1ad", O: "#e8893a", Gl: "#94c35a", Br: "#6b4226", Pb: "#8ab8e8", Pd: "#4f7fb8", Ash: "#9a9590", N: "#24396b",
  Am: "#d0842a", Cr: "#d9b98a", Wt: "#a9d3ef", Bg: "#f1f5fa", Rl: "#e8857c", Mr: "#8a2a35", Md: "#5f1d27",
  Pk: "#ec9fb5", Dg: "#56545e", Tq: "#79b8a6", Mg: "#d9479a", Cy: "#36bcd8" };
const SW = .85, LW = .7; // outline and detail line widths: nothing thinner reads at hand size

// Shapes: P filled path, L line, C circle, E ellipse, grp a group with a class. o: { at: "back" | "front", bare
// (no outline), w (line width), dash, tf (transform), st (a group's style), clip (a group's clip-path id, from DEFS) }.
// Inside an animated fx2 group every shape turns and scales about its own box (card-art.js), so a tf there goes on the
// fx2 group itself, never on its shapes.
const P = (d, k, o) => ({ t: "p", d, k, ...o }), L = (d, k, o) => ({ t: "l", d, k, ...o });
const C = (cx, cy, r, k, o) => ({ t: "c", cx, cy, r, k, ...o }), E = (cx, cy, rx, ry, k, o) => ({ t: "e", cx, cy, rx, ry, k, ...o });
const grp = (cls, items, o) => ({ t: "g", cls, items, ...o });
const BACK = { at: "back" }, FRONT = { at: "front" };
const star = (x, y, r, k) => P(`M${x} ${y - r}L${r2(x + r * .28)} ${r2(y - r * .28)}L${x + r} ${y}L${r2(x + r * .28)} ${r2(y + r * .28)}L${x} ${y + r}L${r2(x - r * .28)} ${r2(y + r * .28)}L${x - r} ${y}L${r2(x - r * .28)} ${r2(y - r * .28)}Z`, k);
const hexPath = (cx, cy, R, rot = 0) => "M" + Array.from({ length: 6 }, (_, i) => pt(cx, cy, R, rot + i * 60).join(" ")).join("L") + "Z";
// A leaf from its base to its tip, w wide each side; and its midrib with two pairs of side veins.
function leaf(x0, y0, x1, y1, w) {
  const dx = x1 - x0, dy = y1 - y0, len = Math.hypot(dx, dy), nx = -dy / len * w, ny = dx / len * w;
  const p = (t, s) => `${r2(x0 + dx * t + nx * s)} ${r2(y0 + dy * t + ny * s)}`;
  return `M${x0} ${y0}C${p(.25, 1.25)} ${p(.7, 1.1)} ${x1} ${y1}C${p(.7, -1.1)} ${p(.25, -1.25)} ${x0} ${y0}Z`;
}
function veins(x0, y0, x1, y1, w) {
  const dx = x1 - x0, dy = y1 - y0, len = Math.hypot(dx, dy), nx = -dy / len * w, ny = dx / len * w;
  const p = (t, s = 0) => `${r2(x0 + dx * t + nx * s)} ${r2(y0 + dy * t + ny * s)}`;
  return `M${p(.12)}L${p(.86)}` + [.35, .6].map((t) => `M${p(t)}L${p(t + .16, .62)}M${p(t)}L${p(t + .16, -.62)}`).join("");
}


// ---- drawing helpers shared by the decks ----
// A w×h rect centred on (cx,cy), turned deg; a band from (x0,y0) to (x1,y1), w0 wide at its start and w1 at its end.
function rr(cx, cy, w, h, deg = 0) {
  const c = Math.cos(deg * Math.PI / 180), s = Math.sin(deg * Math.PI / 180);
  return "M" + [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => { const x = a * w / 2, y = b * h / 2; return `${r2(cx + x * c - y * s)} ${r2(cy + x * s + y * c)}`; }).join("L") + "Z";
}
function seg(x0, y0, x1, y1, w0, w1 = w0) {
  const dx = x1 - x0, dy = y1 - y0, len = Math.hypot(dx, dy), nx = -dy / len, ny = dx / len;
  const q = (x, y, w) => [`${r2(x + nx * w / 2)} ${r2(y + ny * w / 2)}`, `${r2(x - nx * w / 2)} ${r2(y - ny * w / 2)}`];
  const [a, b] = q(x0, y0, w0), [c, d] = q(x1, y1, w1);
  return `M${a}L${c}L${d}L${b}Z`;
}
// A straight line l long through (cx,cy) at deg; a line with an ink edge (the ink w + 1.5 wide under the colour).
const LN = (cx, cy, l, deg) => { const [x0, y0] = pt(cx, cy, l / 2, deg + 180), [x1, y1] = pt(cx, cy, l / 2, deg); return `M${x0} ${y0}L${x1} ${y1}`; };
const ol = (d, k, w, o = {}) => [L(d, "K", { ...o, w: w + 1.5 }), L(d, k, { ...o, w })];
// Shapes drawn in their own coordinates, then moved into place by tf.
const place = (shapes, tf, o = {}) => shapes.map((sh) => ({ ...sh, ...o, tf: sh.tf ? `${tf} ${sh.tf}` : tf }));
// A polyline through f(t) for t from a to b.
const curve = (f, a = -1, b = 1, n = 32) => "M" + Array.from({ length: n + 1 }, (_, i) => f(a + (b - a) * i / n).map(r2).join(" ")).join("L");
// A star of n points (R out, r in); with n even it looks the same turned round.
const starN = (cx, cy, R, r, n, rot = -90) => "M" + Array.from({ length: n * 2 }, (_, i) => pt(cx, cy, i % 2 ? r : R, rot + i * 180 / n).join(" ")).join("L") + "Z";
// A pair of shapes: one, and the same turned round the centre (for pieces in the middle).
const twin = (mk, list, ...extra) => list.flatMap(([x, y, ...rest]) => [mk(x, y, ...rest, ...extra), mk(r2(60 - x), r2(84 - y), ...rest, ...extra)]);
const dot = (x, y, r, k, o) => C(x, y, r, k, o);

// A bass in its own coordinates, nose to the right.
const FISH = [
  P("M-4.2 0L-6.6-2.4L-6.2 0L-6.6 2.4Z", "Gl"), P("M-1.6-2.3L.4-3.6L1.4-2.4Z", "Gd"),
  P("M-4.4 0C-2.6-2.8 1.6-3 3.9-.7C4.5-.1 4.5.4 3.9.9C1.6 2.9-2.6 2.7-4.4 0Z", "Gl"),
  P("M-3.8.5C-1.6 1.9 1.8 2 3.6 1C1.6 2.6-2.2 2.6-3.8.5Z", "W", { bare: true }),
  L("M1.3-1.5Q.6 0 1.3 1.5", "Gd"), C(2.6, -.5, .45, "K", { bare: true }),
];
// ---- Sports: maroon and gold, players drawn as sports pictograms, on rings instead of rays ----
// A path through points; a circle as a path (for rings drawn as lines); a stadium (a running track's shape), a straights
// long, r the bends' radius; and a band of a ring from angle a to b.
const path = (...ps) => "M" + ps.map((p) => p.join(" ")).join("L");
const circ = (cx, cy, r) => `M${r2(cx - r)} ${cy}a${r} ${r} 0 1 0 ${r2(2 * r)} 0a${r} ${r} 0 1 0 ${r2(-2 * r)} 0`;
const stadium = (cx, cy, a, r) => `M${r2(cx - a)} ${r2(cy - r)}H${r2(cx + a)}A${r} ${r} 0 0 1 ${r2(cx + a)} ${r2(cy + r)}H${r2(cx - a)}A${r} ${r} 0 0 1 ${r2(cx - a)} ${r2(cy - r)}Z`;
const annSeg = (cx, cy, r0, r1, a, b) => { const [ax, ay] = pt(cx, cy, r1, a), [bx, by] = pt(cx, cy, r1, b), [cx2, cy2] = pt(cx, cy, r0, b), [dx, dy] = pt(cx, cy, r0, a);
  return `M${ax} ${ay}A${r1} ${r1} 0 0 1 ${bx} ${by}L${cx2} ${cy2}A${r0} ${r0} 0 0 0 ${dx} ${dy}Z`; };
// A player: a thick torso and limbs, round-ended, with an ink edge, and a round head; far limbs (behind the body) a
// darker tone (kd). The body is one colour, like a stadium sign.
const fig = ([hx, hy], torso, limbs, far = [], { k = "Mr", kd = "Md", hr = 2.3, w = 2.2 } = {}) => {
  const t = path(...torso), l = limbs.map((ps) => path(...ps)).join(""), f = far.map((ps) => path(...ps)).join("");
  return [...(f ? [L(f, "K", { w: w + 1.5 }), L(f, kd, { w })] : []),
    L(t, "K", { w: 4.8 }), L(l, "K", { w: w + 1.5 }), L(t, k, { w: 3.3 }), L(l, k, { w }), C(hx, hy, hr, k)];
};
// A baseball: white, its two red seams bowed toward each other, stitched (each tick has its twin turned round the ball).
const baseball = (cx, cy, r, o = {}) => { const a = r2(r * .62), b = r2(r * .78), c = r2(r * .28), s = (n) => r2(n);
  const seam = `M${s(cx - a)} ${s(cy - b)}Q${s(cx - c)} ${cy} ${s(cx - a)} ${s(cy + b)}M${s(cx + a)} ${s(cy - b)}Q${s(cx + c)} ${cy} ${s(cx + a)} ${s(cy + b)}`;
  const ticks = [-.5, 0, .5].flatMap((f) => { const y = s(cy + f * r * .82), x = cx - (r * .41 + Math.abs(f) * r * .16);
    return [`M${s(x - r * .16)} ${s(y - r * .1)}l${s(r * .32)} ${s(r * .2)}`, `M${s(2 * cx - x + r * .16)} ${s(2 * cy - y + r * .1)}l${s(-r * .32)} ${s(-r * .2)}`]; }).join("");
  return [C(cx, cy, r, "W", o), L(seam, "R", { ...o, w: .8 }), L(ticks, "R", { ...o, w: .6 })];
};
// The diagonal's angle, for pieces laid along it.
const DIAG = -9.46;
const along = (t) => [r2(30 + t * Math.cos(DIAG * Math.PI / 180)), r2(42 + t * Math.sin(DIAG * Math.PI / 180))];
const dots = (d, k = "Mr") => L(d, k, { w: 1.1, dash: "0 2.3" });
const speed = (d) => L(d, "Mr", { w: .9 });

// ♣ Track & Field
const HURDLER = [
  // A hurdler clearing the hurdle, whose striped board is the diagonal.
  speed("M14.6 24.4H18.6M14 28.4H17.4M15.2 32.4H18.6"),
  ...fig([34.6, 18.6], [[32.2, 22.4], [27.4, 30.2]],
    [[[27.4, 30.2], [33.4, 32.6], [39.4, 32.8]], [[32.2, 22.4], [36.4, 25], [40.4, 26.2]]],
    [[[27.4, 30.2], [22.6, 29.4], [20.6, 34]], [[32.2, 22.4], [28, 25.4], [24.4, 23.4]]]),
  P(rr(30, 42, 25, 3.2, DIAG), "W", FRONT), ...[-9.6, 0, 9.6].map((t) => P(rr(...along(t), 4.8, 2.4, DIAG), "Mr", { at: "front", bare: true })),
  star(41.6, 12, 1.7, "Y"), star(20, 12.6, 1.4, "Mr"),
];
const RELAY = [
  // A runner, baton in the back hand, over a running track laid along the diagonal (four laps of the relay).
  speed("M14.4 13.8H18.6M13.8 17.8H17.2M15 21.8H18.4"),
  ...fig([34, 9.8], [[32.6, 13.6], [29.6, 21.8]],
    [[[29.6, 21.8], [35, 23.2], [34.4, 29]], [[32.6, 13.6], [36.6, 16.2], [37.8, 12.6]]],
    [[[29.6, 21.8], [27.2, 27.2], [22.2, 28]], [[32.6, 13.6], [28.4, 16.6], [25.6, 20]]]),
  P(rr(25.2, 21.2, 1.9, 6.4, 34), "Y"), L(LN(25.2, 21.2, 1.4, -56), "Mr", { w: .8 }),
  P(stadium(30, 42, 6.4, 6.6), "Mr", { at: "front", tf: `rotate(${DIAG} 30 42)` }),
  L(stadium(30, 42, 6.4, 4.9), "W", { at: "front", tf: `rotate(${DIAG} 30 42)` }),
  P(stadium(30, 42, 6.4, 3.3), "G", { at: "front", tf: `rotate(${DIAG} 30 42)` }),
  star(41.4, 27, 1.6, "Y"), star(40.4, 6.4, 1.3, "Mr"),
];
const SHOTPUT = [
  // A thrower in the circle, the shot tucked at the neck; the circle's stop board, and the sector lines fanning out.
  L(path(pt(30, 42, 9.4, -107.5), pt(30, 42, 31, -107.5)) + path(pt(30, 42, 9.4, -72.5), pt(30, 42, 31, -72.5)), "W", { w: 1 }),
  ...ol(`M${pt(30, 42, 7.9, -126).join(" ")}A7.9 7.9 0 0 1 ${pt(30, 42, 7.9, -54).join(" ")}`, "W", 1.6),
  ...fig([29.2, 10], [[29.8, 13.8], [28.4, 21.8]],
    [[[28.4, 21.8], [32.8, 25.4], [35.4, 29.4]], [[29.8, 13.8], [25.6, 12.2], [21.6, 10.4]]],
    [[[28.4, 21.8], [24.2, 25.2], [23.4, 29.8]], [[29.8, 13.8], [33.6, 15.4], [32, 12.2]]]),
  C(32.6, 10.8, 2.4, "Sd"), C(31.8, 10, .7, "S", { bare: true }),
  C(30, 42, 6.8, "S", BACK), L(circ(30, 42, 5.6), "W", { at: "back", w: 1 }),
  star(41.2, 10, 1.7, "Y"), star(18.8, 24, 1.4, "Mr"),
];
const LONGJUMP = [
  // A long jumper in the sail, legs out for the sand, over a raked pit along the diagonal.
  dots("M15.4 31.6Q16.6 20 23.6 14.2"),
  ...fig([26.8, 12.4], [[28.2, 16], [30.6, 24]],
    [[[30.6, 24], [35.6, 25.2], [41, 23.6]], [[28.2, 16], [32.6, 18], [37.2, 18.2]]],
    [[[30.6, 24], [35.2, 27.2], [40.6, 27.4]], [[28.2, 16], [32, 15.6], [36.6, 14.4]]]),
  P(rr(30, 42, 27, 9.4, DIAG), "Tl", FRONT),
  L([-2.4, 0, 2.4].map((n) => path(...[-11.3, 11.3].map((t) => { const [x, y] = along(t); return [r2(x - n * Math.sin(DIAG * Math.PI / 180)), r2(y + n * Math.cos(DIAG * Math.PI / 180))]; }))).join(""), "T", { at: "front", w: .7, dash: "2.6 1.4" }),
  ...twin(dot, [[44, 36.6, .9], [45.6, 39.4, .7], [42.4, 34.6, .6]], "Tl", FRONT),
  star(42, 9.6, 1.8, "Y"), star(18.4, 8.6, 1.4, "Mr"),
];
// A javelin from its tail (x0,y0) to its tip (x1,y1): a spindle with a cord grip at its balance and a steel tip.
const javelin = (x0, y0, x1, y1) => { const at = (t) => [x0 + (x1 - x0) * t, y0 + (y1 - y0) * t], a = Math.atan2(y1 - y0, x1 - x0) * 180 / Math.PI;
  const prof = [[0, 0], [.06, .45], [.45, .75], [.9, .55], [1, 0]], side = (k) => prof.map(([t, w]) => pt(...at(t), w, a + 90 * k).join(" "));
  return [P(`M${side(1).join("L")}L${side(-1).reverse().join("L")}Z`, "W"), P(seg(...at(.42), ...at(.56), 1.7), "Mr"), P(seg(...at(.88), ...at(1), 1.1, .1), "S", { bare: true })]; };
const JAVELIN = [
  // A thrower's follow-through, the javelin's flight dotted, and the javelin stuck in the ground (the diagonal, on top).
  // On the landing the thrower winds up with the javelin back, lets go, and it arcs over and sticks in, quivering.
  grp("fx2 fx2-full", [grp("cock", fig([21.6, 11.4], [[22.2, 15.2], [22.8, 23]],
    [[[22.8, 23], [26.4, 26.6], [28.4, 31.6]], [[22.2, 15.2], [25.4, 13.8], [28.4, 12.2]]],
    [[[22.8, 23], [20, 27.2], [17.4, 30.8]], [[22.2, 15.2], [18.6, 14.6], [15.6, 13.4]]])),
    grp("throw", fig([24.6, 11], [[24.2, 14.8], [22.4, 23]],
    [[[22.4, 23], [25.6, 27.2], [27.6, 31.8]], [[24.2, 14.8], [28.4, 12.6], [32.2, 10.2]]],
    [[[22.4, 23], [19.4, 27.2], [16.4, 30.6]], [[24.2, 14.8], [20.6, 17.4], [17.6, 19.6]]]))]),
  dots("M32.6 9.2Q36.4 -.6 37.6 21.6"),
  grp("fx2 fx2-full", [grp("show", [speed("M34.6 8.4L37.4 6.6M35.4 11.8L38.6 10.8")])], { st: "--at:390ms" }),
  grp("fx2 fx2-full", [grp("lob", javelin(33.4, 26, 37, 40.8))]),
  grp("fx2 fx2-full", [[33.6, 38.6], [40.2, 38.2], [35, 36.4]].map(([x, y], i) => grp("spill", [C(x, y, .6, "Tk", { bare: true })], { st: `--dx:${r2(37 - x)}px;--dy:${r2(40.6 - y)}px;--d:${i * 40}ms` })), { st: "--at:924ms" }),
  star(41, 28.4, 1.6, "Y"), star(42.6, 17.6, 1.3, "Mr"),
];

// ♦ Baseball
const CATCHER = [
  // The catcher in the crouch, masked, mitt up; the strike zone with the pitch in it.
  ...fig([31.2, 13.8], [[29.8, 17.6], [25.4, 24.2]],
    [[[25.4, 24.2], [31.2, 25.6], [29.2, 31.6]], [[29.8, 17.6], [33.4, 20.4], [36, 19]]],
    [[[25.4, 24.2], [29.6, 27.8], [26.6, 32.2]], [[29.8, 17.6], [27, 21.6], [29.4, 24.2]]]),
  L("M31 12.2H34M31 14H34.2M31.4 15.8H33.4M32.6 11.6V16.4", "K", { w: .7 }),
  E(37.8, 18.2, 2.8, 2.5, "Br"), E(38, 18.2, 1.5, 1.3, "T", { bare: true }),
  L("M23.8 35.6H36.2V48.4H23.8Z", "W", { at: "front", w: .9, dash: "1.6 1.2" }), ...baseball(30, 42, 4, FRONT),
  star(41.6, 10.4, 1.7, "Y"), star(19.6, 14.6, 1.4, "Mr"),
];
const PITCHER = [
  // The pitcher's leg kick on top of the mound; the rubber across the mound in the middle.
  ...fig([27.4, 11.8], [[28.2, 15.6], [29.4, 24.2]],
    [[[29.4, 24.2], [29.8, 29.8], [29.4, 35.2]], [[28.2, 15.6], [32.4, 17.2], [35.2, 16.2]]],
    [[[29.4, 24.2], [34.2, 21.8], [33, 27.4]], [[28.2, 15.6], [24.2, 17.4], [22.4, 13.6]]]),
  E(36.2, 16, 2.4, 2, "Br"), ...baseball(22, 12.4, 1.7),
  E(30, 42, 11.6, 6.4, "T", BACK), E(30, 42, 7, 3.4, "Tl", { at: "back", bare: true }),
  P(rr(30, 42, 7, 1.8, DIAG), "W", FRONT),
  star(41.8, 26.4, 1.7, "Y"), star(19, 26, 1.4, "Mr"),
];
const SLUGGER = [
  // The slugger at contact, the bat coming through; the ball in the middle with the crack of the hit.
  ...fig([24.4, 11.4], [[25, 15.2], [23.4, 23.6]],
    [[[23.4, 23.6], [27.4, 27.2], [29.4, 32.2]], [[25, 15.2], [28.2, 18.6], [30.6, 21.2]]],
    [[[23.4, 23.6], [20.4, 27.8], [18.4, 32.6]], [[25, 15.2], [27.4, 19.4], [30.4, 21.8]]]),
  P("M22 11.2A2.6 2.6 0 0 1 27 10.4L28.8 11H26.8Z", "N"),
  P(seg(30.4, 21.4, 35.8, 35.4, 1.6, 3.6), "Tl"), C(30.1, 20.7, 1.2, "Tl"),
  P(starN(30, 42, 9, 5, 8, -90 + DIAG), "Y", FRONT), ...baseball(30, 42, 4, FRONT),
  star(41.4, 10.4, 1.7, "Y"), star(18.8, 26.4, 1.4, "Mr"),
];
const GRANDSLAM = [
  // The infield diamond, bases loaded; the ball flies out over the fence, which rings the field.
  ...ol(`M${pt(30, 42, 20.4, -146).join(" ")}A20.4 20.4 0 0 1 ${pt(30, 42, 20.4, -34).join(" ")}`, "G", 2.4),
  L(`M${pt(30, 42, 20.4, -146).join(" ")}A20.4 20.4 0 0 1 ${pt(30, 42, 20.4, -34).join(" ")}`, "W", { w: .7 }),
  dots("M30 30.6Q31 18 37.4 13.6"), ...baseball(39.2, 11.6, 2.8),
  P("M30 30L42 42L30 54L18 42Z", "T", FRONT), P("M30 33.8L38.2 42L30 50.2L21.8 42Z", "G", FRONT),
  ...[[30, 31.6], [40.4, 42], [30, 52.4], [19.6, 42]].map(([x, y]) => P(rr(x, y, 2.6, 2.6, 45), "W", FRONT)), C(30, 42, 1.8, "Tl", FRONT),
  star(19.6, 11.6, 2, "Y"), star(25.4, 16.4, 1.3, "Mr"),
];
const HOMERUN = [
  // The bat meets the ball in the middle, with the crack, and the ball rockets off it toward the corner. On the landing
  // the bat is cocked up, loads, swings through as the pitch arrives, and the ball leaves the bat at contact.
  grp("fx2 fx2-full", [grp("show", [speed("M36.6 20.2L33.4 25.2M39.6 21L37.2 25M33.4 18.4L30.2 22.4")])], { st: "--at:820ms" }),
  grp("fx2 fx2-full", [grp("swing", [P(seg(15.2, 28.4, 28.6, 38.6, 1.6, 3.8), "Tl"), C(15.2, 28.4, 1.3, "Tl")])]),
  grp("fx2 fx2-full", [grp("hit", baseball(39.6, 14.2, 3.6))]),
  grp("fx2 fx2-full", [grp("pop", [P(starN(30, 42, 9.6, 5.2, 12, -90 + DIAG), "W"), P(starN(30, 42, 6.2, 3.4, 12, -75 + DIAG), "Y", { bare: true })])], { at: "front", st: "--at:560ms" }),
  star(19, 12, 2, "Y"), star(42, 28.4, 1.5, "Mr"), star(24.6, 18.6, 1.3, "Y"),
];

// ♠ Swim & Dive
const WAVE = (y, x0 = 14.6, x1 = 45.4) => { let d = `M${x0} ${y}`; for (let x = x0; x < x1 - .1; x += 4) d += `Q${r2(x + 1)} ${r2(y - 1.3)} ${r2(x + 2)} ${y}T${r2(x + 4)} ${y}`; return d; };
const FREESTYLE = [
  // A freestyler mid-stroke in a gold cap, breathing to the side; the lane rope runs along the diagonal.
  ...fig([37, 26], [[33.6, 27.8], [25.2, 29.4]],
    [[[25.2, 29.4], [21, 28.6], [16.8, 27.4]], [[33.6, 27.8], [31.2, 22.2], [36, 20.6]]],
    [[[25.2, 29.4], [20.8, 30.8], [16.6, 31.6]], [[33.6, 27.8], [38, 30], [41.8, 29.4]]]),
  P("M34.7 25.6A2.3 2.3 0 0 1 39.3 25.6Z", "Y"), L("M36.2 26.2H38.6", "K", { w: .9 }),
  L(WAVE(31.6, 22.6, 46), "Pd", { w: 1 }), L(WAVE(35, 14.6, 34.6), "Pb", { w: 1 }),
  ...twin(dot, [[15.6, 25.4, .8], [14.4, 30.6, .7]], "W"),
  L(path(along(-14), along(14)), "K", { at: "front", w: .9 }),
  ...[-12, -8, -4, 0, 4, 8, 12].map((t, i) => E(...along(t), 1.7, 2.1, [3, 0, 3].includes(i) ? "Mr" : i % 2 ? "Y" : "W", { at: "front", tf: `rotate(${DIAG} ${along(t).join(" ")})` })),
  star(18.6, 13.4, 1.7, "Y"), star(42, 13, 1.4, "Mr"),
];
const BUTTERFLY = [
  // A butterflyer's arms sweeping over the water; in the middle, a butterfly (the stroke's namesake).
  ...fig([32.2, 17.8], [[30.6, 21.4], [24.8, 27.8]],
    [[[24.8, 27.8], [20, 27], [16.4, 23.6]], [[30.6, 21.4], [35.6, 18.2], [40.8, 20.4]]],
    [[[24.8, 27.8], [20.4, 28.8], [16.6, 25.8]], [[30.6, 21.4], [35.4, 23.4], [40.6, 26.2]]]),
  L(WAVE(30.4, 18, 46), "Pd", { w: 1 }), ...twin(dot, [[42.6, 23.4, .8], [15.4, 21.4, .7]], "W"),
  ...[[-130, "Mr"], [-50, "Mr"], [50, "Mr"], [130, "Mr"]].flatMap(([a, k]) => { const [x, y] = pt(30, 42, 5.2, a);
    return [E(x, y, 5, 3.4, k, { at: "front", tf: `rotate(${a} ${x} ${y})` }), E(...pt(30, 42, 6.4, a), 1.5, 1.1, "Y", { at: "front", tf: `rotate(${a} ${pt(30, 42, 6.4, a).join(" ")})` })]; }),
  E(30, 42, 1.3, 6.2, "K", FRONT),
  star(18.6, 10.6, 1.7, "Y"), star(41.8, 12, 1.4, "Mr"),
];
const LIFEGUARD = [
  // The lifeguard on watch, whistle on, rescue tube in hand; a life ring in the middle.
  ...fig([30, 11.2], [[30, 15.2], [30, 23.4]],
    [[[30, 23.4], [32.4, 28.4], [33.4, 33.4]], [[30, 15.6], [34.4, 13.4], [36.8, 9.2]]],
    [[[30, 23.4], [27.6, 28.4], [26.6, 33.4]], [[30, 15.6], [25.8, 18.4], [24.6, 22.6]]], { hr: 2.5 }),
  L("M28.2 15.2Q30 19.4 31.8 15.2", "Y", { w: .7 }), P(rr(30.4, 18.6, 2.4, 1.3, 0), "Y"),
  P(rr(22.4, 25.4, 3.4, 10.4, 8), "R"), L(LN(22.4, 25.4, 2.4, 98) + LN(22.4, 25.4, 2.4, 8), "W", { w: 1 }),
  C(30, 42, 9, "W", FRONT), ...[-112.5, -22.5, 67.5, 157.5].map((a) => P(annSeg(30, 42, 4.8, 9, a, a + 45), "R", { at: "front", bare: true })),
  L(circ(30, 42, 9), "K", { at: "front", w: SW }), C(30, 42, 4.8, "Wt", FRONT),
  star(41.6, 22.6, 1.7, "Y"), star(19.4, 10.4, 1.4, "Mr"),
];
const ANCHOR = [
  // An anchor (the relay's last leg), roped in gold, over a gold medal.
  ...ol(circ(30, 8.6, 2.1), "Mr", 1.3), ...ol("M30 10.8V31.6", "Mr", 2.3), ...ol("M24.6 14.6H35.4", "Mr", 2),
  C(24.2, 14.6, 1.2, "Mr"), C(35.8, 14.6, 1.2, "Mr"),
  ...ol("M21.8 25.2Q22.6 32.8 30 32.8Q37.4 32.8 38.2 25.2", "Mr", 2.3),
  P("M19.4 27.4L21.6 22.2L24 26.6Z", "Mr"), P("M40.6 27.4L38.4 22.2L36 26.6Z", "Mr"),
  ...ol("M30 17.2C34.4 19.4 25.6 21.6 30 24.2C34.2 26.6 26 28.2 30 30.6", "Y", .9),
  C(30, 42, 7.6, "Y", FRONT), L(circ(30, 42, 5.8), "Am", { at: "front", w: .8 }), P(starN(30, 42, 4, 1.8, 8, -90 + DIAG), "Mr", FRONT),
  star(18.6, 9.6, 1.8, "Y"), star(41.4, 9.6, 1.8, "Y"),
];
// A diver head first with the hips at (x,y), legs up, drawn at s: arms out like wings (swan), or past the head (entry).
const diver = (x, y, swan, s = .82) => { const q = (dx, dy) => [r2(x + dx * s), r2(y + dy * s)];
  const arm = (k) => swan ? [q(0, 6.6), q(3 * k, 6), q(6.2 * k, 4.4)] : [q(0, 7), q(.6 * k, 11), q(.1 * k, 14.6)];
  return fig(q(0, 9.6), [q(0, 0), q(0, 7)], [[q(0, 0), q(.4, -4.3), q(.6, -8.6)], arm(1)], [[q(0, 0), q(-.4, -4.3), q(-.6, -8.4)], arm(-1)], { hr: 2.1 * s / .82, w: 1.9 }); };
// A splash's crown rising round (cx,cy) on the water.
const crown = (cx, cy) => { const q = (x, y) => `${r2(cx + x)} ${r2(cy + y)}`;
  return `M${q(-7.4, 0)}C${q(-5.8, -.6)} ${q(-5.2, -1.8)} ${q(-5.8, -4)}C${q(-4.2, -3.2)} ${q(-3.4, -1.8)} ${q(-3.2, -.8)}C${q(-2.8, -3)} ${q(-3.2, -5.2)} ${q(-4, -7)}` +
    `C${q(-2, -5.8)} ${q(-1.2, -3.6)} ${q(-1.4, -1.4)}L${q(0, -2.2)}L${q(1.4, -1.4)}C${q(1.2, -3.6)} ${q(2, -5.8)} ${q(4, -7)}C${q(3.2, -5.2)} ${q(2.8, -3)} ${q(3.2, -.8)}` +
    `C${q(3.4, -1.8)} ${q(4.2, -3.2)} ${q(5.8, -4)}C${q(5.2, -1.8)} ${q(5.8, -.6)} ${q(7.4, 0)}Z`; };
const HIGHDIVE = [
  // A diver off the tower. On the landing the diver crouches on the board, springs, arcs over in a swan, closes the
  // arms and goes in head first; the splash crowns up as the hands hit the water. At rest the legs stand up out of the
  // splash, the dive's path dotted behind. Each half's diver goes in right of the middle, so the two don't meet.
  P("M13 21H22.6V22.8H13Z", "W"), P("M13 22.8H16.4V30.6H13Z", "Sd"), L("M13.6 25.4H15.8M13.6 28H15.8", "Ash", { w: .7 }),
  dots("M21.6 17.4Q28.4 -4.4 34.6 28.6", "Mr"),
  E(30, 42, 16, 5.2, "Wt", BACK), L("M17.6 42.6Q30 47.8 42.4 41.4", "Pb", { at: "back", w: .9 }),
  grp("fx2 fx2-full", [grp("dive", [grp("swan", diver(35, 38.4, true)), grp("entry", diver(35, 38.4, false))])], { clip: "ca-above" }),
  grp("fx2 fx2-full", [grp("puff", [P(crown(35, 41), "W"), L("M30.4 40.4Q35 39.4 39.6 40.4", "Pb", { w: .8 })]),
    ...[[28.6, 33.4, .9], [41.6, 32.8, .9], [31.4, 31, .7], [38.8, 30.4, .7], [25.8, 37.6, .6], [44.2, 37, .6]].map(([x, y, r], i) =>
      grp("spill", [C(x, y, r, "W")], { st: `--dx:${r2(35 - x)}px;--dy:${r2(40 - y)}px;--d:${40 + i * 30}ms` }))], { st: "--at:960ms" }),
  star(41.6, 9.6, 1.8, "Y"), star(43.4, 21.6, 1.3, "Mr"),
];

// ♥ Intramurals
const DODGEBALL = [
  // A player bending back under a ball whizzing past; a dodgeball in the middle.
  ...fig([19.6, 19], [[22.6, 20.8], [30.4, 25.4]],
    [[[30.4, 25.4], [34.4, 28.4], [32.6, 33.6]], [[22.6, 20.8], [21.6, 15.6], [24.2, 11.6]]],
    [[[30.4, 25.4], [30.6, 29], [27.6, 33.8]], [[22.6, 20.8], [19.6, 24.6], [16, 25.6]]]),
  speed("M38.4 12.6H43.4M38.8 15.6H42.6M37.6 18.4H41.4"), C(34, 15.4, 3, "R"), L("M32.6 13.6Q33.4 12.8 34.6 12.8", "W", { w: .9 }),
  C(30, 42, 7, "R", FRONT), ...twin((x, y) => L(`M${x} ${y}Q${r2(x + 1.4)} ${r2(y - 1.6)} ${r2(x + 3.4)} ${r2(y - 1.4)}`, "W", { at: "front", w: 1.1 }), [[25.6, 40.6]]),
  ...twin(dot, [[33.4, 39.6, .5], [27.6, 44.6, .5], [34, 44.8, .5]], "Rl", { at: "front", bare: true }),
  star(41.6, 27.4, 1.7, "Y"), star(40.6, 6.6, 1.3, "Mr"),
];
const CORNHOLE = [
  // A cornhole board with a bag sailing at the hole; a bean bag in the middle.
  P("M22.6 16.8H37.4L41.4 33.2H18.6Z", "Mr"), L("M23.4 18H36.6M20 31.8H40", "Y", { w: .9 }),
  E(30, 21.2, 2.8, 1.3, "K"),
  dots("M26.4 33.8Q22.4 18 31.8 10.8"), P(rr(35.2, 9.4, 4.4, 3.8, 18), "Y"), L(rr(35.2, 9.4, 3, 2.4, 18), "Tk", { w: .6, dash: ".7 .6" }),
  P(rr(30, 42, 9, 9, 45 + DIAG), "Y", FRONT), L(rr(30, 42, 7, 7, 45 + DIAG), "Tk", { at: "front", w: .7, dash: "1 .8" }),
  star(18.4, 13.4, 1.7, "Y"), star(42, 14.4, 1.4, "Mr"),
];
const TRIVIA = [
  // Trivia night: a big question, a pencil for the answer sheet; the buzzer in the middle.
  ...ol("M24.8 15.4C24.8 10.2 35.2 10 35.2 15.4C35.2 19.4 30 19.6 30 24.2V25.6", "Y", 2.8), C(30, 30.2, 1.9, "Y"),
  P(seg(16.4, 30.8, 20.6, 19.6, 2.6), "Y"), P(`M${pt(16.4, 30.8, 1.3, 159.4).join(" ")}L${pt(16.4, 30.8, 1.3, -20.6).join(" ")}L${pt(16.4, 30.8, 3.2, 110).join(" ")}Z`, "Cr"),
  P(seg(20.6, 19.6, 21.2, 18, 2.6), "Rl"),
  C(30, 42, 7.8, "Sd", FRONT), C(30, 42, 5.6, "R", FRONT), ...twin((x, y) => L(`M${x} ${y}Q${r2(x + 1)} ${r2(y - 1.6)} ${r2(x + 3)} ${r2(y - 1.8)}`, "W", { at: "front", w: 1 }), [[26.2, 41.6]]),
  star(41.6, 22.4, 1.7, "Mr"), star(40.6, 10.6, 1.4, "Y"), star(19.4, 10.4, 1.4, "Y"),
];
const pin = (x, y0, h, deg = 0) => { const p = (dx, dy) => `${r2(x + dx * h)} ${r2(y0 + dy * h)}`, o = { tf: `rotate(${deg} ${x} ${r2(y0 + h)})` };
  return [P(`M${p(0, 0)}C${p(.2, 0)} ${p(.22, .28)} ${p(.1, .36)}C${p(.3, .5)} ${p(.32, .8)} ${p(.17, 1)}L${p(-.17, 1)}C${p(-.32, .8)} ${p(-.3, .5)} ${p(-.1, .36)}C${p(-.22, .28)} ${p(-.2, 0)} ${p(0, 0)}Z`, "W", o),
    L(`M${p(-.115, .31)}L${p(.115, .31)}M${p(-.13, .4)}L${p(.13, .4)}`, "Mr", { ...o, w: .9 })]; };
const BOWLING = [
  // A strike: the pins scattering; a bowling ball in the middle.
  ...pin(23, 13.4, 15.6, -20), ...pin(37, 13.4, 15.6, 20), ...pin(30, 10.6, 18),
  L("M17.4 18.6L15 17.4M42.6 18.6L45 17.4M19.6 12L18 9.8M40.4 12L42 9.8", "Mr", { w: .9 }),
  C(30, 42, 7.4, "N", FRONT), ...twin((x, y) => C(x, y, .95, "K", { at: "front", bare: true }), [[28.3, 39.4]]), C(30, 42, 1.1, "K", { at: "front", bare: true }),
  ...twin((x, y) => L(`M${x} ${y}Q${r2(x + .8)} ${r2(y - 1.4)} ${r2(x + 2.6)} ${r2(y - 1.8)}`, "Lb", { at: "front", w: .9 }), [[24.6, 41]]),
  star(18.2, 26.4, 1.7, "Y"), star(41.8, 26.4, 1.7, "Y"),
];
const INNERTUBE = [
  // A player afloat in an inner tube, arm through the throw; the ball in the middle, splashed down. On the landing the
  // ball leaves the hand, follows the dotted lob and splashes down, bobbing.
  L(WAVE(33.8, 15.4, 44.6), "Pd", { w: 1 }),
  E(30, 28, 11.8, 4.8, "O"), E(30, 27.2, 6.6, 1.9, "Pd", { bare: true }),
  ...fig([28.8, 14.6], [[29.4, 18.4], [30, 27.4]],
    [[[29.4, 18.4], [33.4, 14.8], [35.4, 10.6]], [[29.4, 18.4], [25.4, 20.4], [21.8, 19]]]),
  P("M26.5 14.4A2.3 2.3 0 0 1 31.1 14.4Z", "W"), C(27.8, 15.2, .7, "W"),
  P("M18.2 28A11.8 4.8 0 0 0 41.8 28L36.6 27.2A6.6 1.9 0 0 1 23.4 27.2Z", "O"),
  L("M20.4 29.6Q22.6 31.6 26.4 32.2", "W", { w: .9 }), dots("M36.4 9.6Q43.4 17 34.8 35.2"),
  E(30, 42, 16, 5.4, "Wt", BACK),
  grp("fx2 fx2-full", [grp("pop", [P(starN(30, 42, 10.4, 6.6, 12, -90 + DIAG), "W")])], { at: "back", st: "--at:858ms" }),
  grp("fx2 fx2-full", [grp("toss", [C(30, 42, 5.8, "Y"), L("M24.6 40.6Q30 43.6 35.4 40.6M24.6 43.4Q30 40.4 35.4 43.4M30 36.2V47.8", "B", { w: .8 })])]),
  star(41.4, 9.4, 1.8, "Y"), star(18.6, 9.4, 1.4, "Mr"),
];

// ---- shared helpers for Animals and Places ----
// A tube along f(t) for t from 0 to 1, wf(t) wide (trunks, tails, necks, tentacles); a cubic Bézier as such an f.
const tube = (f, wf, n = 24) => { const ps = Array.from({ length: n + 1 }, (_, i) => f(i / n));
  const side = (s) => ps.map(([x, y], i) => { const [ax, ay] = ps[Math.max(i - 1, 0)], [bx, by] = ps[Math.min(i + 1, n)], dx = bx - ax, dy = by - ay, l = Math.hypot(dx, dy) || 1, w = wf(i / n) / 2 * s;
    return `${r2(x - dy / l * w)} ${r2(y + dx / l * w)}`; });
  return `M${side(1).join("L")}L${side(-1).reverse().join("L")}Z`; };
const bez = (p0, p1, p2, p3) => (t) => { const u = 1 - t; return [0, 1].map((j) => u * u * u * p0[j] + 3 * u * u * t * p1[j] + 3 * u * t * t * p2[j] + t * t * t * p3[j]); };
const ellD = (cx, cy, rx, ry) => `M${r2(cx - rx)} ${cy}a${rx} ${ry} 0 1 0 ${r2(2 * rx)} 0a${rx} ${ry} 0 1 0 ${r2(-2 * rx)} 0`;
// A silhouette: several paths merged into one shape with a single ink edge round the outside.
const sil = (ds, k, o = {}) => [...ds.map((d) => L(d, "K", { ...o, w: SW * 2 })), ...ds.map((d) => P(d, k, { ...o, bare: true }))];
// A shape with a shaded part inside it (sd, in sk), outlined once over both.
const shade = (d, k, sd, sk, o = {}) => [P(d, k, o), P(sd, sk, { ...o, bare: true }), L(d, "K", { ...o, w: SW })];
const mirror = (shapes) => place(shapes, "translate(60 0) scale(-1 1)");
const cloud = (cx, cy, s, k = "W", o = {}) => sil([[-2.6, .5, 1.7], [-.9, -.9, 2.3], [1.5, -.3, 1.9], [2.9, .7, 1.3]].map(([x, y, r]) => circ(r2(cx + x * s), r2(cy + y * s), r2(r * s))).concat(`M${r2(cx - 2.6 * s)} ${r2(cy + 2.2 * s)}H${r2(cx + 2.9 * s)}V${r2(cy + .7 * s)}H${r2(cx - 2.6 * s)}Z`), k, o);
// Along the diagonal, offset s across it; a band whose middle wanders f(t) off the diagonal (f odd, so the band looks
// the same turned round), w wide; and a line through such offsets.
const off = (t, s) => { const [x, y] = along(t), a = DIAG * Math.PI / 180; return [r2(x - s * Math.sin(a)), r2(y + s * Math.cos(a))]; };
const ts = (t0, t1, n) => Array.from({ length: n + 1 }, (_, i) => t0 + (t1 - t0) * i / n);
const band = (f, w, t0 = -17, t1 = 17, n = 40) => { const q = ts(t0, t1, n); return path(...q.map((t) => off(t, f(t) - w / 2)), ...q.reverse().map((t) => off(t, f(t) + w / 2))) + "Z"; };
const offLine = (f, s, t0, t1, n = 16) => path(...ts(t0, t1, n).map((t) => off(t, f(t) + s)));
const wavy = (t) => 1.3 * Math.sin(t * Math.PI / 5), meander = (t) => 3 * Math.sin(t * Math.PI / 13);
// The sea or a river through the middle, its ripples paired round the centre.
const SEA = (k = "Pb") => [P(band(wavy, 7.6), k, FRONT), ...[[-9, -1.4], [1.6, 1.6], [9.4, -.6]].flatMap(([t, s]) => [L(offLine(wavy, s, t - 2.6, t + 2.6, 6), "W", { at: "front", w: .9 }), L(offLine(wavy, -s, -t - 2.6, -t + 2.6, 6), "W", { at: "front", w: .9 })])];
const RIVER = (k = "Pb", w = 6.4) => [P(band(meander, w), k, FRONT), ...[[-10, -1], [-2, .9], [7, -.8]].flatMap(([t, s]) => [L(offLine(meander, s, t - 2.4, t + 2.4, 6), "W", { at: "front", w: .9 }), L(offLine(meander, -s, -t - 2.4, -t + 2.4, 6), "W", { at: "front", w: .9 })])];
const flower = (n, r, rx, ry, k, c, o = FRONT) => [...Array.from({ length: n }, (_, i) => { const a = DIAG + i * 360 / n, [x, y] = pt(30, 42, r, a); return E(x, y, rx, ry, k, { ...o, tf: `rotate(${r2(a)} ${x} ${y})` }); }), C(30, 42, r2(r * .55), c, o)];
const branch = () => [P(seg(...along(-17), ...along(17), 2.2), "Br", BACK), P(leaf(...along(12.6), 45.4, 34.6, 1.5), "G", BACK), P(leaf(...along(-12.6), 14.6, 49.4, 1.5), "G", BACK),
  P(leaf(...along(5), 37.4, 47.6, 1.3), "G", BACK), P(leaf(...along(-5), 22.6, 36.4, 1.3), "G", BACK)];

// ==== Animals ====
// ♠ Birds
const TOUCAN = [
  // A toucan on a branch, its huge orange bill out front.
  ...branch(),
  P("M22.8 33.2L19.4 39.6L22.6 40.6L25.6 35Z", "K"),
  P("M21.4 26C21.4 19.6 24 15.4 28 15.4C31.4 15.4 33 18.4 32.6 22.4C32.2 28 30 34.4 26.2 36.6C22.8 36.4 21.4 31.4 21.4 26Z", "K"),
  P("M28.4 18.8C30.8 18.6 32.4 20 32.2 22.6C31.8 25.6 30.2 27.6 28.2 27.8C27 25.4 26.8 20.8 28.4 18.8Z", "Y"),
  P("M30.8 15.8C35.4 13.4 41.6 14 44.8 17.6C45.2 18.4 44.6 18.9 43.8 18.5C40 17.2 36 18.4 32.2 20.6Z", "O"),
  P("M42.4 15.4C43.6 16 44.4 16.8 44.8 17.6C45.2 18.4 44.6 18.9 43.8 18.5L41.8 17.8Z", "K", { bare: true }),
  L("M32.4 15.4C35.8 14.2 39.4 14.4 42 15.2", "Y", { w: .9 }), L("M32.2 19.6C35.8 17.8 39.4 17.2 42.6 17.8", "K", { w: .7 }),
  C(28.6, 17.6, 1.6, "Lb"), C(28.8, 17.6, .7, "K", { bare: true }),
  L("M25.2 36.4L25 41.4M27.2 36L27.4 41", "Sd", { w: 1.1 }),
  star(18.8, 9.6, 1.6, "R"), star(40.6, 27.6, 1.4, "B"),
];
const PEACOCK = [
  // A peacock, its tail fanned in a full wheel of eyes behind the middle.
  ...Array.from({ length: 16 }, (_, i) => { const a = i * 22.5 + 11.25; return P(leaf(...pt(30, 42, 3, a), ...pt(30, 42, 17.6, a), 2.3), "G", BACK); }),
  ...Array.from({ length: 16 }, (_, i) => { const a = i * 22.5 + 11.25, [x, y] = pt(30, 42, 14, a); return E(x, y, 2.4, 1.8, "Y", { at: "back", tf: `rotate(${a} ${x} ${y})` }); }),
  ...Array.from({ length: 16 }, (_, i) => C(...pt(30, 42, 14.2, i * 22.5 + 11.25), 1.1, "B", { at: "back", bare: true })),
  P("M28 30.6L28.4 19.6Q30 17.8 31.6 19.6L32 30.6Z", "B"), E(30, 34, 4.4, 5.6, "B"), E(30, 35.4, 2.8, 3.6, "Tl"),
  L("M30 15V10.8M28.4 15.2L26.8 11.4M31.6 15.2L33.2 11.4", "B", { w: .7 }), C(30, 10.4, .9, "Y"), C(26.6, 11, .8, "Y"), C(33.4, 11, .8, "Y"),
  C(30, 17.4, 2.6, "B"), E(31.1, 17, .9, .6, "W", { bare: true }), C(31, 17, .4, "K", { bare: true }), P("M32.4 17.4L35 18.4L32.4 19Z", "Sd"),
  star(18.6, 9.6, 1.6, "R"), star(41.4, 9.6, 1.6, "R"),
];
const EAGLE_WING = [
  P("M27 23C23 21 18.2 17 14.6 12.4C14.4 15.6 15 18 16.2 19.6L15 21.4L17.6 22.6L16.8 25L19.8 25.8L19.6 28.4L22.8 28.4L23.4 30.6L27.4 30Z", "Br"),
  L("M17.4 17.4L20.6 21.4M19.6 22.6L22.2 25.4M22.4 26.6L24.4 28.4", "Tk", { w: .8 }),
];
const EAGLE = [
  // An eagle, wings spread, white head turned, its tail fanning into the other eagle's.
  ...EAGLE_WING, ...mirror(EAGLE_WING),
  P("M26.4 22C26.4 19.6 33.6 19.6 33.6 22L34.4 32Q30 34.6 25.6 32Z", "Br"),
  P("M26 32.2L34 32.2L35.6 38.4Q30 40.2 24.4 38.4Z", "W"), L("M28 33.8L27.4 38.8M30 34V39.4M32 33.8L32.6 38.8", "Sd", { w: .7 }),
  P("M27 20C26.4 15.8 27.6 12.2 30.6 12C33.6 11.8 35.4 14 35 16.6L33.2 20.6Z", "W"),
  P("M33.8 14.2L37.6 15.2C38.6 15.6 38.6 17.2 37.6 17.8L36.8 17L34.6 17.6Z", "Y"),
  C(32.4, 14.6, .75, "K", { bare: true }), L("M31.2 13.6L33.6 13.8", "K", { w: .7 }),
  C(30, 42, 3, "Y", FRONT), P(starN(30, 42, 2.2, 1, 8, -90 + DIAG), "R", FRONT),
  star(18.6, 33.4, 1.4, "R"), star(41.4, 33.4, 1.4, "B"),
];
const OWL = [
  // An owl perched on a full moon, staring.
  C(30, 42, 10, "Cr", BACK), ...twin(dot, [[25.6, 39.4, 1.7], [33.4, 37.8, 1], [27.6, 46, .9]], "Tl", { at: "back", bare: true }),
  P("M23.4 15.4L21.8 8.4L27.6 12.4Z", "T"), P("M36.6 15.4L38.2 8.4L32.4 12.4Z", "T"),
  E(30, 27.2, 7.2, 7.8, "T"), E(30, 18.4, 8.2, 6.6, "T"), E(30, 28.6, 4.6, 5.4, "Cr"),
  L("M27.6 25.2L28.5 26.2L29.4 25.2M30.6 25.2L31.5 26.2L32.4 25.2M28.6 28.4L29.5 29.4L30.4 28.4M29.6 31.4L30.5 32.4L31.4 31.4", "Tk", { w: .7 }),
  P("M22.6 21.6C21 26 22 31 25.4 33.6C24.6 29.6 24.6 25.6 26 22Z", "Tk"), ...mirror([P("M22.6 21.6C21 26 22 31 25.4 33.6C24.6 29.6 24.6 25.6 26 22Z", "Tk")]),
  ...sil([circ(26.8, 17.6, 3.6), circ(33.2, 17.6, 3.6)], "Cr"),
  C(26.8, 17.6, 2.4, "Y"), C(33.2, 17.6, 2.4, "Y"), C(26.8, 17.8, 1.2, "K", { bare: true }), C(33.2, 17.8, 1.2, "K", { bare: true }),
  C(27.3, 17.2, .4, "W", { bare: true }), C(33.7, 17.2, .4, "W", { bare: true }), P("M29 19.8H31L30 22.4Z", "Am"),
  L("M27.4 33.4V35.2M28.8 33.6V35.4M31.2 33.6V35.4M32.6 33.4V35.2", "Am", { w: .9 }),
  star(18.4, 10, 1.6, "Y"), star(41.6, 10, 1.6, "Y"), star(19.4, 26, 1.1, "B"), star(40.6, 26, 1.1, "B"),
];
const HUMMINGBIRD = [
  // A hummingbird darts in to sip from a flower (it flies in when the 2 lands).
  P(leaf(...along(9), 46, 34.6, 1.5), "G", BACK), P(leaf(...along(-9), 14, 49.4, 1.5), "G", BACK),
  ...flower(6, 4.4, 3.6, 2.2, "Pk", "Y"),
  grp("fx2 fx2-full", [grp("fly", [
    P(leaf(36.2, 23, 31.2, 13.6, 2.2), "Lb"), P(leaf(36.8, 22.6, 43.4, 15, 1.9), "Lb"),
    P("M39 18.8L43 13.6L41.4 19L44.4 17L40.6 20.6Z", "Gd"),
    P(leaf(33.4, 28.2, 40.6, 17.4, 2.6), "G"), C(33.4, 27.8, 2.6, "G"),
    P("M31.4 28.6C32 30.6 34 31.2 35.4 29.8C34.6 29.2 33 28.8 31.4 28.6Z", "R"),
    C(33, 27, .6, "K", { bare: true }), L("M31.6 29.4L29.6 36.4", "K", { w: .8 }),
  ], { st: "--dx:12px;--dy:-14px" })], { tf: "translate(28.6 36.4) scale(1.2) translate(-29.6 -36.4)" }),
  L("M41.6 28L44.4 28.6M40.8 31.4L43.4 32.4", "K", { w: .7 }),
  star(18.6, 12.6, 1.7, "R"), star(21, 26, 1.3, "B"),
];

// ♣ Mammals
// A bushy tail curving 165° round the centre from angle a, white for its last fifth.
const TAIL_W = (t) => 1.6 + 4.4 * Math.sin(Math.PI * (.15 + .85 * t)) ** .8;
const FOX_TAIL = (a) => { const f = (t) => pt(30, 42, 7.4, a + 165 * t);
  return [P(tube(f, TAIL_W), "O", FRONT), P(tube((t) => f(.8 + .2 * t), (t) => TAIL_W(.8 + .2 * t), 8), "W", FRONT)]; };
const FOX = [
  // A fox's face; the two foxes' white-tipped tails chase each other round the middle.
  ...[DIAG - 82, DIAG + 98].flatMap(FOX_TAIL),
  P("M21.4 8.4L23.4 19.4L28.2 15Z", "O"), P("M38.6 8.4L36.6 19.4L31.8 15Z", "O"), P("M22.6 11.6L23.8 17.4L26.4 15.4Z", "Br", { bare: true }), P("M37.4 11.6L36.2 17.4L33.6 15.4Z", "Br", { bare: true }),
  P("M20.2 17.2C22.2 14.4 26 13.4 30 13.4C34 13.4 37.8 14.4 39.8 17.2C39.8 21 37 23.4 34.4 25.2L30 30.4L25.6 25.2C23 23.4 20.2 21 20.2 17.2Z", "O"),
  P("M20.2 17.2C20.4 21 23 23.4 25.6 25.2L30 30.4L28.8 25C27 22.6 24.4 21 20.2 17.2Z", "W", { bare: true }),
  P("M39.8 17.2C39.6 21 37 23.4 34.4 25.2L30 30.4L31.2 25C33 22.6 35.6 21 39.8 17.2Z", "W", { bare: true }),
  L("M20.2 17.2C20.2 21 23 23.4 25.6 25.2L30 30.4L34.4 25.2C37 23.4 39.8 21 39.8 17.2", "K", { w: SW }),
  P(leaf(24.4, 19.8, 28, 19, .9), "K"), P(leaf(35.6, 19.8, 32, 19, .9), "K"),
  E(30, 29.4, 1.5, 1.1, "K"), L("M30 25.6V28.4", "Tk", { w: .7 }),
  star(18.6, 30.6, 1.6, "R"), star(41.4, 30.6, 1.6, "B"),
];
const PANDA = [
  // A panda hugging a bamboo stalk that runs along the diagonal.
  P(seg(...along(-17), ...along(17), 2.8), "Gl", BACK), L([-10.5, -3.5, 3.5, 10.5].map((t) => LN(...along(t), 3, DIAG + 90)).join(""), "Gd", { at: "back", w: .9 }),
  P(leaf(...along(15), 45.6, 34.4, 1.5), "G", BACK), P(leaf(...along(-15), 14.4, 49.6, 1.5), "G", BACK),
  C(22.2, 12.4, 2.8, "K"), C(37.8, 12.4, 2.8, "K"),
  P("M20.8 38.6C20.4 31.6 24 27.4 30 27.4C36 27.4 39.6 31.6 39.2 38.6Z", "W"),
  ...ol("M22.8 30.4Q22.4 36.4 24.6 40.6M37.2 30.4Q37.6 35.4 35.4 39.4", "K", 2.6), C(24.6, 41, 2, "K"), C(35.4, 39.6, 2, "K"),
  E(30, 19.6, 9.2, 7.8, "W"),
  E(26, 19.8, 2.2, 2.9, "K", { tf: "rotate(35 26 19.8)" }), E(34, 19.8, 2.2, 2.9, "K", { tf: "rotate(-35 34 19.8)" }),
  C(26.3, 19.4, .7, "W", { bare: true }), C(33.7, 19.4, .7, "W", { bare: true }),
  E(30, 23.6, 1.5, 1, "K"), L("M28.6 25.4Q30 26.4 31.4 25.4M30 24.4V25.8", "K", { w: .7 }),
  E(24.2, 23.6, 1.2, .7, "Pk", { bare: true }), E(35.8, 23.6, 1.2, .7, "Pk", { bare: true }),
  star(41.6, 27, 1.6, "R"), star(18.4, 27, 1.6, "B"),
];
const LION = [
  // A lion with a full mane and a crown.
  ...sil([...Array.from({ length: 14 }, (_, i) => circ(...pt(30, 21, 10.8, i * 360 / 14 - 90), 3.6)), circ(30, 21, 11)], "Am"),
  C(30, 21, 9.2, "Tk"),
  C(23.6, 13.8, 2.2, "T"), C(36.4, 13.8, 2.2, "T"), C(23.6, 13.8, 1, "Tk", { bare: true }), C(36.4, 13.8, 1, "Tk", { bare: true }),
  P("M22.4 19.4C22.4 14.6 25.8 12.2 30 12.2C34.2 12.2 37.6 14.6 37.6 19.4C37.6 24.6 34.4 29.4 30 29.4C25.6 29.4 22.4 24.6 22.4 19.4Z", "T"),
  E(27.6, 25, 2.8, 2.2, "Cr"), E(32.4, 25, 2.8, 2.2, "Cr"), E(30, 27.8, 2, 1.2, "Cr"),
  P("M27.8 22.2H32.2L30 24.8Z", "Br"), L("M28.4 27Q30 28.2 31.6 27", "Br", { w: .7 }),
  C(26.6, 19.2, 1.3, "Y"), C(33.4, 19.2, 1.3, "Y"), C(26.6, 19.3, .6, "K", { bare: true }), C(33.4, 19.3, .6, "K", { bare: true }),
  L("M24.8 17.2L27.8 17.6M35.2 17.2L32.2 17.6", "Tk", { w: .8 }),
  P("M24.4 9.4L25.6 4.2L28 7.2L30 3.4L32 7.2L34.4 4.2L35.6 9.4Z", "Y"), C(30, 7.8, .8, "R"),
  C(30, 42, 3, "Y", FRONT), P(starN(30, 42, 2.2, 1, 8, -90 + DIAG), "Tk", FRONT),
  star(18.4, 34, 1.5, "R"), star(41.6, 34, 1.5, "B"),
];
const EAR = "M25.4 13.4C19 9.4 13.8 12.4 14.2 19.4C14.6 25.4 18.6 29.4 24.4 27Z";
const ELEPHANT = [
  // An elephant, ears out, its trunk curling down to meet the other elephant's.
  P(EAR, "Sd"), ...mirror([P(EAR, "Sd")]), P("M23.6 15.4C19.4 13 16.4 15 16.8 19.4C17.2 23 19.6 25.2 23.6 24Z", "Pk", { bare: true }),
  ...mirror([P("M23.6 15.4C19.4 13 16.4 15 16.8 19.4C17.2 23 19.6 25.2 23.6 24Z", "Pk", { bare: true })]),
  P("M23.4 16C23.4 11.6 26.6 9 30 9C33.4 9 36.6 11.6 36.6 16C36.6 20.4 34.6 23 33 25.6H27C25.4 23 23.4 20.4 23.4 16Z", "Sd"),
  P("M27.4 24.4C26.4 27.4 26.8 30 28.4 31.4C28 29 28.2 26.8 28.8 25Z", "W"), P("M32.6 24.4C33.6 27.4 33.2 30 31.6 31.4C32 29 31.8 26.8 31.2 25Z", "W"),
  P(tube(bez([30, 23], [30.4, 30], [26.4, 35.6], [31.6, 41.6]), (t) => 5 - 2.8 * t), "Sd"),
  L([.3, .45, .6, .75].map((t) => { const [x, y] = bez([30, 23], [30.4, 30], [26.4, 35.6], [31.6, 41.6])(t); return LN(r2(x), r2(y), 2.2 - t, 0); }).join(""), "Ash", { w: .7 }),
  C(26.8, 17.2, .9, "K"), C(33.2, 17.2, .9, "K"), L("M25.6 15.4L27.8 15.6M34.4 15.4L32.2 15.6", "Ash", { w: .7 }),
  star(18.4, 33.6, 1.5, "R"), star(41.6, 33.6, 1.5, "B"),
];
// A wolf sitting, howling, in its own coordinates: its feet on y 0, facing right.
const WOLF_SIL = sil(["M-6.6-.4C-8.6-1.2-10.6-.6-11.8.4C-10.4 1.2-8.2 1-6.4.6Z",
  "M-7.2 0C-8-4.4-6.6-9.6-3.4-12.6C-2-14-1-16.4-.4-19L.4-23.4L1.8-26.2L2.8-22.8L7.8-27.4L8.8-26.4L4.6-22.2L8-23.4L7.8-22.4L4.4-19.6C4.8-16.6 4.8-12.4 4.4-9L4.8 0H2.6L2.4-5.6C1-5.4-.4-4.6-1-3C-1.4-1.6-1-.6 0 0Z"], "Dg");
const WOLF = [
  // A wolf howling on a ridge, the full moon rising between the ridges (it swells, and the howl ripples out, when the
  // 2 lands).
  grp("fx2 fx2-full", [grp("pop", [C(30, 42, 8.6, "W"), ...twin(dot, [[26.4, 40, 1.4], [33, 38.6, .9], [28.6, 45.6, .8]], "Cr", { bare: true })])], BACK),
  P("M14.6 37.4C15.2 35.2 16.6 34.2 18.6 34L38.6 33.8C41 34.2 43.4 35.6 45.4 37.4Z", "Dg"),
  ...place(WOLF_SIL, "translate(28.4 34)"), C(31.8, 12, .45, "W", { bare: true }),
  grp("fx2 fx2-full", [0, 1, 2].map((i) => grp("wisp", ol(["M39 8.6Q40 7.4 39.4 5.8", "M40.6 9.6Q42.4 7.4 41.2 4.4", "M42.2 10.6Q44.8 7.4 43 3.2"][i], "W", .8), { st: `--d:${i * 220}ms` }))),
  ...[[17.6, 12, 1.6], [42.6, 22, 1.3], [20.4, 22.4, 1.1], [41, 29.4, 1.1]].map(([x, y, r]) => star(x, y, r, "Y")),
];

// ♦ Sea Life
const TENTACLES = [[[24.6, 23.6], [18, 28], [15.6, 36], [21.6, 37.6]], [[27.8, 24.6], [25, 31], [24.6, 38], [28.6, 38.8]], [[32.2, 24.6], [35, 31], [35.4, 37.4], [31.8, 38.4]], [[35.4, 23.6], [42, 28], [44.4, 36], [38.4, 37.6]]];
const OCTOPUS = [
  // An octopus; its curling arms reach for the other one's round a pearl.
  ...TENTACLES.map(([a, b, c, d]) => P(tube(bez(a, b, c, d), (t) => 3.2 - 2.4 * t), "Rl")),
  ...TENTACLES.flatMap(([a, b, c, d]) => [.3, .5, .7].map((t) => C(...bez(a, b, c, d)(t).map(r2), .55, "Cr", { bare: true }))),
  P("M22.4 19.6C22.4 11.8 25.8 7.2 30 7.2C34.2 7.2 37.6 11.8 37.6 19.6C37.6 23.2 35 25.4 30 25.4C25 25.4 22.4 23.2 22.4 19.6Z", "Rl"),
  C(26.4, 12.6, 1, "R", { bare: true }), C(33.4, 11.4, .8, "R", { bare: true }), C(30.4, 9.6, .7, "R", { bare: true }),
  C(26.6, 20.2, 2, "W"), C(33.4, 20.2, 2, "W"), E(26.6, 20.4, 1.1, .6, "K", { bare: true }), E(33.4, 20.4, 1.1, .6, "K", { bare: true }),
  C(30, 42, 2.4, "W", FRONT), C(29.3, 41.3, .6, "Lb", { at: "front", bare: true }),
  ...twin(dot, [[40.8, 10.6, 1], [42.6, 14.4, .7], [19.4, 14, .8]], "W"),
];
const JELLY_ARMS = [27.2, 30, 32.8].map((x0, i) => L(curve((t) => [x0 + 1.4 * Math.sin(t * Math.PI * 2 + i), 20.4 + 15 * (t + 1) / 2], -1, 1, 24), "V", { w: 1.6 }));
const JELLYFISH = [
  // A jellyfish, frilled arms and long tentacles trailing down to tangle with the other's.
  ...[20.8, 23.6, 36.4, 39.2].map((x0, i) => L(curve((t) => [r2(x0 + 1.2 * Math.sin(t * Math.PI * 2.5 + i)), r2(19.6 + 20 * (t + 1) / 2)], -1, 1, 24), "Lb", { w: .8 })),
  ...JELLY_ARMS.map((sh) => L(sh.d, "K", { w: 3.1 })), ...JELLY_ARMS,
  P("M20.4 19.4C20.4 11.6 24.6 7.4 30 7.4C35.4 7.4 39.6 11.6 39.6 19.4C38 20.8 36.6 19.4 35 20.6C33.4 19.4 31.6 20.8 30 19.8C28.4 20.8 26.6 19.4 25 20.6C23.4 19.4 22 20.8 20.4 19.4Z", "Pk"),
  L("M25.4 15.6Q27.6 12.2 30 15.6Q32.4 12.2 34.6 15.6", "V", { w: .9 }), L("M23.4 11.4Q25.6 9.2 28.2 9", "W", { w: .9 }),
  ...twin(dot, [[26.4, 39.8, .9], [34.2, 40.4, .7], [30.6, 37.4, .6]], "W", FRONT),
  star(18.6, 28, 1.5, "R"), star(41.4, 28, 1.5, "B"),
];
const SCHOOL = FISH.map((sh) => ({ ...sh, k: sh.k === "Gl" ? "Y" : sh.k === "Gd" ? "Am" : sh.k }));
const SHARK = [
  // A shark cruising; a school of fish circles in the middle.
  P("M27.2 17L30.4 9.6L34.6 17.2Z", "Sd"),
  P("M14.6 23.4C17.6 19 23.4 16.6 30.4 16.6C35.6 16.6 39.6 18.4 42.2 20.6L45.4 15.6L44.8 22.4L45.8 29L41.8 24.6C38.8 27.2 34.6 28.8 29.6 28.6C23 28.4 17.6 26.8 14.6 23.4Z", "Sd"),
  P("M15.6 24C18.8 26.4 23.4 27.6 29.6 27.8C33.6 27.8 37.2 26.8 39.8 25.2C35 25.4 28 25 22.4 24.4C19.6 24.2 17.4 24.2 15.6 24Z", "W", { bare: true }),
  P("M25.6 25.8L24 31.6L29.6 27.2Z", "Sd"),
  C(19.6, 21.4, .8, "K"), L("M23.4 20Q22.6 22 23.4 23.8M25 19.8Q24.2 21.8 25 23.6M26.6 19.6Q25.8 21.6 26.6 23.4", "Dg", { w: .7 }),
  L("M15.6 24.2Q18 25.4 21 24.6", "K", { w: .8 }),
  ...[0, 90, 180, 270].flatMap((a) => { const [x, y] = pt(30, 42, 6.4, a + DIAG); return place(SCHOOL, `translate(${x} ${y}) rotate(${r2(a + DIAG + 90)}) scale(.62)`, FRONT); }),
  ...twin(dot, [[18.6, 31.4, .9], [20.6, 34, .6], [40.6, 11.6, .8]], "W"),
];
const TURTLE = [
  // A sea turtle from above, its shell in the middle: head and flippers out the top, and the same turned round.
  P(leaf(25.4, 33.4, 15.4, 22.8, 2.6), "Gl"), P(leaf(34.6, 33.4, 44.6, 22.8, 2.6), "Gl"),
  L("M19.6 26.4L21.6 28.2M40.4 26.4L38.4 28.2", "G", { w: .8 }),
  E(30, 25.2, 3.4, 4.4, "Gl"), C(28.4, 24.2, .7, "K", { bare: true }), C(31.6, 24.2, .7, "K", { bare: true }), L("M29 27.6Q30 28.4 31 27.6", "G", { w: .7 }),
  E(30, 42, 10.4, 13, "T", FRONT),
  ...[[30, 42], [30, 35.4], [30, 48.6]].map(([x, y]) => P(hexPath(x, y, 3.3), "Tl", FRONT)),
  L([[30, 42], [30, 35.4], [30, 48.6]].flatMap(([x, y]) => [0, 180].map((a) => path(pt(x, y, 3.3, a), pt(x, y, 7.6, a)))).join(""), "Tk", { at: "front", w: .8 }),
  ...twin(dot, [[38.6, 8.6, 1], [40.6, 12.4, .7], [21, 10.6, .8], [37, 14.8, .6]], "W"),
  star(18.4, 30, 1.4, "R"),
];
const WHALE = [
  // A whale breaching over the waves; its spout blows when the 2 lands, then its drops fall.
  P(band(wavy, 6.4), "Pb", FRONT), L(offLine(wavy, -3.2, -17, 17, 40), "W", { at: "front", w: 1.1 }), L(offLine(wavy, 3.2, -17, 17, 40), "W", { at: "front", w: 1.1 }),
  P("M42.8 20.4L40.6 15.4C42.4 15.6 43.4 16.6 44 18L45.4 14.2C46 16.6 45.4 19.4 43.8 21.2Z", "Pd"),
  P("M15.2 27.2C15.2 21.6 20.4 18.4 27.4 18.8C33.4 19.2 37.4 22.8 41.4 21.4L43.6 20.2L44 22.6C40.2 28.4 35.2 31.6 26.6 31.8C19.4 32 15.2 30.6 15.2 27.2Z", "Pd"),
  P("M15.6 28.6C18.6 30.8 23.4 31.6 28.4 31.2C24.4 30.6 19.6 29.8 15.6 28.6Z", "W", { bare: true }), L("M18 29.6L18.6 30.8M21 30.2L21.4 31.2M24 30.6L24.2 31.4", "Lb", { w: .7 }),
  P(leaf(25, 28.6, 21.4, 35.4, 1.6), "Pd"), C(19.4, 26.4, .7, "K"), L("M15.6 27.6Q20 28.8 24.6 27.6", "K", { w: .7 }),
  grp("fx2 fx2-full", [grp("steam", [P("M20.4 18.6C18.8 15.6 18.2 12.4 19.8 10.2C20.4 11.8 21.4 13 22.2 13.4C22.8 11.6 24.2 10.4 25.6 10.6C24.2 12.8 23.8 15.4 23.6 18.6Z", "W")]),
    ...[[17.2, 10.6], [26.8, 8.4], [21.4, 7.2]].map(([x, y], i) => grp("wisp", [C(x, y, .8, "W")], { st: `--d:${750 + i * 120}ms` }))]),
  star(41.6, 8.8, 1.6, "R"), star(35.6, 12.6, 1.2, "B"),
];

// ♥ Reptiles
const GECKO_LEG = [...ol("M26.6 15.4L22.8 14.2L21.8 10.8M26.4 23.6L22.6 25.6L21.6 29.4", "Y", 1.4), ...[[21.8, 10.4], [20.8, 11.2], [22.8, 10.2], [21, 29.8], [22.2, 30.2], [20.4, 28.8]].map(([x, y]) => C(x, y, .7, "Y"))];
const GECKO_TAIL = bez([30.2, 26.6], [36.4, 32], [24.2, 37.4], [30, 42]);
const GECKO = [
  // A leopard gecko from above; its tail curves into the other one's through the middle.
  P(tube(GECKO_TAIL, (t) => 4.6 - 3 * t), "Y"), ...[.25, .5, .75].map((t) => C(...GECKO_TAIL(t).map(r2), 1 - t * .6, "Br", { bare: true })),
  ...GECKO_LEG, ...mirror(GECKO_LEG),
  E(30, 20, 4.4, 7.6, "Y"),
  P("M26.8 10.4C26.8 6.8 28.2 5.4 30 5.4C31.8 5.4 33.2 6.8 33.2 10.4C33.2 12.6 32 13.8 30 13.8C28 13.8 26.8 12.6 26.8 10.4Z", "Y"),
  C(27.2, 9.4, 1.1, "K"), C(32.8, 9.4, 1.1, "K"),
  ...[[28.4, 16.6, .8], [31.8, 18.4, .7], [28.6, 21.6, .9], [31.4, 23.4, .7], [30, 8.4, .6], [29.4, 19.4, .5]].map(([x, y, r]) => C(x, y, r, "Br", { bare: true })),
  star(18.6, 33.6, 1.5, "R"), star(41.4, 30, 1.5, "B"),
];
const TORTOISE = [
  // A giant tortoise stretching its neck for the prickly pear in the middle.
  E(30, 42, 7.2, 4.6, "G", { at: "front", tf: `rotate(${DIAG} 30 42)` }), ...twin(dot, [[26.4, 41.6, .4], [30.6, 40.4, .4], [34.2, 41, .4], [28.2, 43.6, .4]], "Y", { at: "front", bare: true }),
  ...[20.6, 25.2, 31.6, 36.2].map((x) => P(rr(x, 32.6, 3.4, 5), "Ash")), L("M19.4 35H21.8M24 35H26.4M30.4 35H32.8M35 35H37.4", "Dg", { w: .8 }),
  P(tube(bez([35.6, 27], [38.6, 26], [40.6, 27.2], [41.6, 30]), (t) => 4 - t), "Ash"),
  E(42, 31.2, 3.2, 2.4, "Ash"), C(42.8, 30.4, .55, "K", { bare: true }), L("M42.8 32.4L44.8 31.8", "Dg", { w: .7 }),
  P("M16.6 29.6L18.4 28.6L18 30.4Z", "Ash"),
  P("M17.4 30.4C17.4 20.4 22.4 14.6 29.2 14.6C36 14.6 40.8 20.4 40.8 30.4Z", "T"),
  L("M24.8 30.4L23.4 23.6L29.2 19.4L35 23.6L33.6 30.4M23.4 23.6L18.6 25M35 23.6L39.6 25M29.2 19.4V15", "Tk", { w: .8 }),
  P("M16.4 30.4H42V32.4H16.4Z", "Tl"),
  star(18.6, 9.4, 1.6, "R"), star(41.4, 11.6, 1.4, "B"),
];
const CROC = [
  // A crocodile at the water's edge, jaws open; the river runs through the middle.
  ...SEA("Pd"),
  P("M20.6 33L19.4 36.4H22.4L23.2 33.4Z", "G"), P("M27.6 33.4L27.2 36.6H29.8L30 33.4Z", "G"),
  P("M31 28.8L43.6 25.2L43.4 31.2L31 29.8Z", "Pk"),
  P("M14.6 31.4C18 27.4 24 26.2 31 26.8L31.4 33.2C25 34.4 18.6 34.4 14.6 31.4Z", "G"),
  P("M30 26.6L44.4 23.8C45.6 23.6 46 25 45 25.6L33 29.2Z", "G"), P("M31 29.8L43.6 31.4C44.6 31.6 44.4 33 43.4 33L30.4 32.6Z", "G"),
  L("M35 27.8L35.4 28.8M37.6 27.2L38 28.2M40.2 26.6L40.6 27.6M35.4 30.6L35.6 29.8M38 31L38.2 30.2M40.6 31.4L40.8 30.6", "W", { w: .8 }),
  P("M26 26.6C26.8 23.4 29.6 22.6 31.4 24.4L31.8 27.4Z", "G"), C(29.2, 24.8, 1, "Y"), L("M29.2 24.2V25.4", "K", { w: .7 }),
  L("M17.6 29L18.6 27.6L19.6 29M21 28.2L22 26.8L23 28.2M24.6 27.6L25.6 26.2L26.6 27.6", "Gd", { w: .8 }),
  star(18.6, 11.4, 1.6, "R"), star(41.4, 13.4, 1.4, "B"),
];
const COBRA = [
  // A cobra reared up, hood spread, its body coiled in the middle with the other's.
  ...ol(ellD(30, 42, 9, 5), "Am", 2.6, { at: "front", tf: `rotate(${DIAG} 30 42)` }), ...ol(ellD(30, 42, 5.2, 2.6), "Am", 2.4, { at: "front", tf: `rotate(${DIAG} 30 42)` }),
  P(tube(bez([30, 27], [31.4, 31], [32.4, 34], [30.4, 37.4]), (t) => 3.6), "Am"),
  P("M30 7.6C35 8.4 38.6 13.4 38.2 19.4C37.8 24.2 34.8 27.6 31.8 28.6H28.2C25.2 27.6 22.2 24.2 21.8 19.4C21.4 13.4 25 8.4 30 7.6Z", "Am"),
  P("M30 11C32.6 11.6 34.4 14.6 34.2 19C34 22.8 32.4 25.6 30.8 26.8H29.2C27.6 25.6 26 22.8 25.8 19C25.6 14.6 27.4 11.6 30 11Z", "Tl", { bare: true }),
  L("M26.6 16.6H33.4M26.2 19.6H33.8M26.6 22.6H33.4", "Br", { w: .8 }),
  P("M27.2 9C27.2 6.2 28.4 4.8 30 4.8C31.6 4.8 32.8 6.2 32.8 9C32.8 10.8 31.6 11.8 30 11.8C28.4 11.8 27.2 10.8 27.2 9Z", "Am"),
  C(28.5, 8.2, .6, "K", { bare: true }), C(31.5, 8.2, .6, "K", { bare: true }), L("M30 11.6V13.8L29.2 14.8M30 13.8L30.8 14.8", "R", { w: .8 }),
  star(18.6, 10, 1.6, "R"), star(41.4, 10, 1.6, "B"),
];
const spiral = (cx, cy, r0, turns, ph = 0) => curve((t) => { const a = ph + t * turns * 2 * Math.PI; return [cx + r0 * (1 - t * .85) * Math.cos(a), cy + r0 * (1 - t * .85) * Math.sin(a)]; }, 0, 1, 48);
// An ellipse turned deg about its centre, as a path (for pieces inside an fx2 group, which take no tf).
const ellR = (cx, cy, rx, ry, deg) => { const [ax, ay] = pt(cx, cy, rx, deg), [bx, by] = pt(cx, cy, rx, deg + 180);
  return `M${ax} ${ay}A${rx} ${ry} ${deg} 1 0 ${bx} ${by}A${rx} ${ry} ${deg} 1 0 ${ax} ${ay}Z`; };
const CHAMELEON = [
  // A chameleon gripping a branch, tail curled, its tongue on the fly. On the landing the fly buzzes about, then the
  // tongue shoots out and catches it.
  ...branch(),
  ...ol(spiral(18.2, 34.4, 3.4, 1.3), "G", 2),
  ...ol("M35.4 34.4L36 40.6M24.8 35.4L24.2 42.6", "G", 1.8), ...[[35.2, 41.2], [36.8, 40.8], [23.4, 43], [25, 42.8]].map(([x, y]) => C(x, y, .8, "G")),
  P("M20.8 33.6C20.6 27.4 24.6 22.6 30.4 22.2C34.8 21.9 38 24.2 39 27.6L38.6 32.4C36.4 35.4 32.4 36.8 27.6 36.8C24.4 36.8 22 35.6 20.8 33.6Z", "G"),
  L("M23.6 26.2L24.6 24.6L25.8 25.4L26.8 23.6L28 24.6L29.2 22.8L30.4 23.8L31.6 22.6L32.8 23.6L34 22.8L35 24", "Gd", { w: .8 }),
  L("M23.8 31.6Q30 28.6 37.6 30", "Y", { w: 1.1 }),
  P("M37.2 24.8C38.4 21 41.6 19.6 44 21.4L45.2 27.4C45.4 30 43.8 31.8 41.6 32C39.6 32.2 38 31 37.4 29.4Z", "G"),
  C(41.2, 26.2, 2.2, "Gl"), C(41.8, 26, .8, "K", { bare: true }), L("M41.6 30.4L45 29.6", "Gd", { w: .7 }),
  grp("fx2 fx2-full", [grp("shoot", [...ol("M44.8 29.8C44.8 24 43 18.6 41.8 14", "Pk", 1.2), C(41.8, 13.8, 1.5, "Pk")])]),
  grp("fx2 fx2-full", [grp("buzz", [E(41.6, 11.2, 1.1, .8, "K"), P(ellR(40.4, 10.2, 1, .6, -30), "Lb"), P(ellR(42.8, 10.2, 1, .6, 30), "Lb")])]),
  star(18.4, 12, 1.6, "R"), star(30, 10.4, 1.3, "B"),
];

// ==== Places ====
// ♠ Mountains
const MATTERHORN = [
  // The Matterhorn's crooked horn over green foothills; the Swiss flag in the middle.
  ...shade("M17.6 31.4L25.4 18.4L28.6 10L31.8 6.6L33.4 10.4L36 17.6L43.6 30.8Z", "Sd", "M31.8 6.6L33.4 10.4L36 17.6L43.6 30.8H35.4L32.4 18.4Z", "Ash"),
  P("M28.6 10L31.8 6.6L33.4 10.4L34.4 13.2L32.6 12.2L31 14.4L29.6 12.4L27.6 13.6Z", "W"), L("M26 17.4L27.2 19.6M29.6 16.4L29.4 19.2", "W", { w: .8 }),
  P("M14.4 34.6L18.4 30.4L22 32L26.4 29.2L30 31.4L34.4 28.4L38.6 31L42.2 29.4L45.6 34.6Z", "G"),
  ...cloud(19.6, 13.4, .9),
  P(rr(30, 42, 9.4, 9.4, DIAG), "R", FRONT), P(rr(30, 42, 6, 1.9, DIAG), "W", { at: "front", bare: true }), P(rr(30, 42, 1.9, 6, DIAG), "W", { at: "front", bare: true }),
  star(41.4, 9.4, 1.5, "Y"),
];
const FUJI = [
  // Mount Fuji's snowy cone, cherry blossom in the corner; the rising sun in the middle.
  ...shade("M14.4 34.4C19.6 30.6 23.6 22.6 26.6 13.6Q30 12.6 33.4 13.6C36.4 22.6 40.4 30.6 45.6 34.4Z", "Pd", "M33.4 13.6C36.4 22.6 40.4 30.6 45.6 34.4H36.6C35.4 28 33.8 21 31.6 13.2Z", "N"),
  P("M26.6 13.6Q30 12.6 33.4 13.6L35.4 19.2L33.8 18.2L32.4 20.6L30.8 18.4L29.2 20.8L27.6 18.4L26 19.6L24.6 18.8Z", "W"),
  L("M14.6 7.4Q19 9 21.4 13.4M18.4 8.6L19.6 5.8", "Br", { w: 1 }), ...[[16.4, 8.6], [19.6, 5.4], [21.4, 12.6], [19.4, 11.2]].map(([x, y]) => C(x, y, 1.2, "Pk")),
  C(30, 42, 7.4, "R", FRONT), L(circ(30, 42, 5.6), "W", { at: "front", w: .8 }),
  star(41.4, 9.4, 1.5, "Y"), star(38.6, 26.6, 1.1, "W"),
];
const EVEREST = [
  // Everest's snowy summit with a climber's flag; prayer flags strung along the diagonal.
  ...shade("M14.4 34L19 25.4L22.6 27.6L28.4 14.6L31 9L33.6 13.6L36.4 12L40.6 20L42.4 19L45.6 34Z", "Sd", "M31 9L33.6 13.6L36.4 12L40.6 20L42.4 19L45.6 34H34.6L32.4 20Z", "Ash"),
  P("M26.6 18.6L28.4 14.6L31 9L33.6 13.6L36.4 12L38.6 16.2L37 15.4L35.4 17.6L33.6 15.8L32 18.4L30.4 16.4L28.6 19Z", "W"),
  L("M31 9V4.4", "K", { w: .8 }), P("M31 4.4L34.6 5.6L31 6.8Z", "R"), L("M34 10.4L39.6 9.4M35.4 12.4L41.4 12.2", "W", { w: .8 }),
  L(path(along(-16), along(16)), "Tk", { at: "front", w: .7 }),
  ...[-14, -10.5, -7, -3.5, 0, 3.5, 7, 10.5, 14].map((t, i) => P(rr(...along(t), 2.6, 2.6, DIAG), ["B", "W", "R", "G", "Y", "G", "R", "W", "B"][i], FRONT)),
  star(19.4, 12, 1.5, "Y"),
];
const KILI = [
  // Kilimanjaro's flat snowy top over acacia trees; a ring of cloud round its foot in the middle.
  C(40.4, 10.2, 3, "Y"),
  ...shade("M14.4 33.6L22.4 19L25.4 15.6H34.6L37.6 19L45.6 33.6Z", "T", "M34.6 15.6L37.6 19L45.6 33.6H38L33.6 19Z", "Tk"),
  P("M25.4 15.6H34.6L37.2 18.6L35.2 18L33.4 19.6L31.4 18.2L29.6 19.8L27.6 18.2L25.6 19.4L22.8 18.6Z", "W"),
  ...[[18.6, 31.8, 1], [41.4, 32.4, .8]].flatMap(([x, y, s]) => [L(`M${x} ${y}V${r2(y - 5 * s)}M${x} ${r2(y - 3 * s)}L${r2(x - 1.6 * s)} ${r2(y - 5.2 * s)}M${x} ${r2(y - 3.4 * s)}L${r2(x + 1.6 * s)} ${r2(y - 5.4 * s)}`, "Br", { w: .9 }), E(x, r2(y - 5.6 * s), r2(3.8 * s), r2(1.3 * s), "Gd")]),
  ...sil(Array.from({ length: 12 }, (_, i) => { const a = i * 30, x = 30 + 12.4 * Math.cos(a * Math.PI / 180), y = 42 + 4.4 * Math.sin(a * Math.PI / 180); return circ(r2(x), r2(y), 2.6); }), "W", { at: "front", tf: `rotate(${DIAG} 30 42)` }),
  star(19.4, 10, 1.4, "R"),
];
const VESUVIUS = [
  // Vesuvius erupting, lava flowing along the diagonal. On the landing the mountain rumbles, then smoke billows out of
  // the crater and lava bombs fly.
  P(band(wavy, 5), "R", FRONT), L(offLine(wavy, 0, -15, 15, 40), "O", { at: "front", w: 1.6 }), L(offLine(wavy, 0, -12, 12, 30), "Y", { at: "front", w: .7 }),
  grp("fx2 fx2-full", [grp("rumble", [...shade("M14.4 34.4L24.2 18.4C25.4 17.2 26.6 16.6 27.6 17.4L29 18.6L31.2 17.2C32.6 16.4 34.2 16.8 35.2 18L45.6 34.4Z", "Br", "M35.2 18L45.6 34.4H37.4L32.8 19.4Z", "Md"),
    L("M28.6 18.8L27.4 24.4L28.4 28M31.8 18.4L33.4 23.6", "O", { w: 1.2 })])]),
  grp("fx2 fx2-full", [grp("puff", [...cloud(30, 11.6, 1.5, "S"), ...cloud(26.6, 7.4, 1, "S"), ...cloud(34, 6.4, .9, "S")]),
    ...[[22.6, 10.6, 1.1], [38.6, 12.4, 1], [20.4, 17.4, .8], [40.6, 18.6, .8]].map(([x, y, r], i) => grp("spill", [C(x, y, r, "O")], { st: `--dx:${r2(30 - x)}px;--dy:${r2(17.4 - y)}px;--d:${i * 110}ms` }))], { st: "--at:320ms" }),
  star(18.4, 26.6, 1.4, "Y"),
];

// ♣ Rivers
const MISSISSIPPI = [
  // A paddle steamer puffing down the Mississippi.
  ...RIVER(),
  ...cloud(23.4, 8.8, 1, "S"), ...cloud(33.4, 7.4, 1.1, "S"),
  P("M22.4 12.6H24.4V23.6H22.4Z", "K"), P("M32.4 11.6H34.4V23.6H32.4Z", "K"), P("M21.6 12.6L22.4 13.8H24.4L25.2 12.6Z", "Y"), P("M31.6 11.6L32.4 12.8H34.4L35.2 11.6Z", "Y"),
  C(17.2, 28.6, 4.4, "R"), L(LN(17.2, 28.6, 7.4, 0) + LN(17.2, 28.6, 7.4, 60) + LN(17.2, 28.6, 7.4, 120), "W", { w: .8 }),
  P("M19 31.6H42.4L40.2 34.6H21Z", "W"), L("M20.6 33.2H41", "R", { w: .9 }),
  P("M20 27.2H40V31.6H20Z", "W"), L("M22 28V31M24.6 28V31M27.2 28V31M29.8 28V31M32.4 28V31M35 28V31M37.6 28V31", "K", { w: .7 }),
  P("M21.6 23.6H36.4V27.2H21.6Z", "W"), L("M21.6 24.8H36.4", "R", { w: .9 }),
  P("M27 20.4H31V23.6H27Z", "W"), P("M26.4 20.4H31.6L31 19.4H27Z", "R"),
  star(41.6, 15.6, 1.5, "Y"),
];
const NILE = [
  // The pyramids and a palm by the Nile, under the sun.
  ...RIVER(),
  C(40.6, 9.4, 3, "Y"),
  ...shade("M32.4 31.4L38.4 21.8L44.4 31.4Z", "Tl", "M38.4 21.8L44.4 31.4H39.6Z", "T"),
  ...shade("M18 31.4L28.4 13.6L38.8 31.4Z", "Tl", "M28.4 13.6L38.8 31.4H31Z", "T"),
  L("M22.2 24.2H31.6M20 28H32.8M24.6 20.4H30", "T", { w: .7 }),
  P("M14.6 31.4H45.4V33.6H14.6Z", "Cr"),
  P(tube(bez([17.2, 31.6], [17.6, 26], [16.4, 22], [18.4, 18.2]), (t) => 1.8 - .6 * t), "Br"),
  ...[[13.6, 19.4], [15.4, 15], [21.6, 15.2], [23, 19.6]].map(([x, y]) => P(leaf(18.4, 18.2, x, y, 1.3), "G")),
  star(23.4, 8.6, 1.4, "R"),
];
// A leaping dolphin's spine, tail to beak.
const DOLPHIN = bez([19.4, 33.6], [22.4, 21.4], [35.4, 17.6], [42.6, 29.6]);
const AMAZON = [
  // A pink river dolphin leaps from the Amazon under the jungle canopy.
  ...RIVER("Tl"),
  ...[[14.4, 4.6, 24.4, 12.6, 3], [46, 6, 36.4, 14, 3], [22.4, 3, 30.6, 10.4, 2.4], [16, 14.6, 21.4, 21.6, 1.8], [44.6, 17, 39.6, 22.4, 1.6]].flatMap(([x0, y0, x1, y1, w]) => [P(leaf(x0, y0, x1, y1, w), "G"), L(veins(x0, y0, x1, y1, w), "Gd")]),
  ...[[19.4, 33.6, 15.6, 31.4], [19.4, 33.6, 17.6, 36.8]].map(([x0, y0, x1, y1]) => P(leaf(x0, y0, x1, y1, 1.3), "Pk")),
  P(tube(DOLPHIN, (t) => 1.1 + 4.6 * Math.sin(Math.PI * t) ** .6), "Pk"),
  P(leaf(...DOLPHIN(.42).map(r2), 27.4, 17.2, 1.2), "Pk"), P(leaf(...DOLPHIN(.66).map(r2), 37.2, 29.4, 1), "Pk"),
  C(...DOLPHIN(.84).map(r2), .5, "K", { bare: true }),
  ...[[18.2, 37.4, .8], [16.6, 35, .6], [21.4, 38.4, .6]].map(([x, y, r]) => C(x, y, r, "W")),
  star(41.6, 34.4, 1.3, "Y"),
];
const STRATA = [["M14.4 14.6H45.6V19.4L41.4 19.8L39.6 21.4H20.4L18.6 19.8L14.4 19.4Z", "Rl"], ["M14.4 19.4L18.6 19.8L20.4 21.4H39.6L41.4 19.8L45.6 19.4V25L41.6 25.6L40 27.4H20L18.4 25.6L14.4 25Z", "O"],
  ["M14.4 25L18.4 25.6L20 27.4H40L41.6 25.6L45.6 25V30.6L40.6 31.4L38.4 33.2H21.6L19.4 31.4L14.4 30.6Z", "Am"], ["M14.4 30.6L19.4 31.4L21.6 33.2H38.4L40.6 31.4L45.6 30.6V36.4H14.4Z", "Tk"]];
const COLORADO = [
  // The Grand Canyon's layered walls stepping down on both sides to the Colorado River.
  C(40.6, 8.4, 2.6, "Y"), ...cloud(21.4, 9.4, .9),
  ...STRATA.map(([d, k]) => P(d, k)),
  L("M17.4 17H22.4M36 16.6H42M17.2 23H23M38 22.6H43.4M18.6 28.4H24.6M35.4 28.6H41.6", "Tk", { w: .7 }),
  ...RIVER("Pb", 4.6),
  star(30, 9.6, 1.3, "R"),
];
const NIAGARA = [
  // Niagara Falls pouring toward the middle; the mist billows and a rainbow shines when the 2 lands.
  P("M14.4 9.4H45.6V15H14.4Z", "Pb"), L("M17 11.6H22M27.4 12.6H33M38 11.4H43", "W", { w: .8 }),
  P("M14.4 14.6H45.6V20.4C40 18.8 35 18.4 30 18.4C25 18.4 20 18.8 14.4 20.4Z", "G"),
  P("M14.4 20.4C20 18.8 25 18.4 30 18.4C35 18.4 40 18.8 45.6 20.4V34.4C40 35.6 35 36 30 36C25 36 20 35.6 14.4 34.4Z", "Pb"),
  L("M17.6 21.4V33M21.4 20.6V34M25.4 20V34.6M29.4 19.8V35M33.4 20V34.8M37.4 20.4V34.4M41.4 20.8V33.6", "W", { w: .9 }),
  grp("fx2 fx2-full", [grp("pop", [-120, -100, -80, -60].map((_, i) => L(`M${r2(30 - 12 + i * 1.4)} 33A${r2(12 - i * 1.4)} ${r2(12 - i * 1.4)} 0 0 1 ${r2(30 + 12 - i * 1.4)} 33`, ["R", "Y", "G", "B"][i], { w: 1.2 })))]),
  grp("fx2 fx2-full", [grp("puff", sil(Array.from({ length: 9 }, (_, i) => circ(...off(-16 + i * 4, r2(1.4 * Math.sin((-16 + i * 4) * Math.PI / 8))), 3.2)), "W"))], FRONT),
  star(41.6, 6.6, 1.2, "Y"),
];

// ♦ Islands
const MOAI = [P("M-3 0V-9.6C-3-12.4-2-13.6 0-13.6C2-13.6 3-12.4 3-9.6V0Z", "Ash"), P("M-2.6-9.6H2.6V-8.2H-2.6Z", "Dg", { bare: true }),
  P("M-.7-8.2L-1.3-4.2H1.3L.7-8.2Z", "Sd"), L("M-1.4-2.6H1.4M-3-9V-4.4M3-9V-4.4", "Dg", { w: .7 })];
const EASTER = [
  // Moai standing on Easter Island's grass, the sea round it.
  ...SEA(),
  P("M14.6 34.6C17.6 30.4 23.6 28.8 30 28.8C36.4 28.8 42.4 30.4 45.4 34.6Z", "G"),
  ...place(MOAI, "translate(22.2 31.4) scale(.92)"), ...place(MOAI, "translate(37.8 31.4) scale(.92)"), ...place(MOAI, "translate(30 30.2) scale(1.2)"),
  E(30, 13.2, 3, 1.4, "Rl"), ...cloud(20.4, 10.4, .9), star(41.4, 10.4, 1.5, "Y"),
];
const SANTORINI = [
  // Santorini's white houses and blue domes on the cliff over the sea.
  ...SEA("Pd"),
  P("M14.4 35L16 24.6L20.4 21.6L26 22.4L30.4 19.4L36 20.6L41.4 18L45.6 21V35Z", "T"), L("M17.4 28.6L21 27.4M36.4 27.6L41 26.4M24 31.4L27.4 30.6", "Tk", { w: .8 }),
  ...[[18.6, 21.4, 3.8, 3.6], [22.8, 22.2, 3.4, 4], [36.4, 18.8, 3.6, 3.4], [40.4, 17.8, 3.4, 3.6], [26.4, 21, 3, 3.2]].flatMap(([x, y, w, h]) => [P(rr(x, y, w, h), "W"), P(rr(x, r2(y + .4), .9, 1.4), "B", { bare: true })]),
  P(rr(30.8, 18.2, 4.6, 4.4), "W"), P("M28.4 16A2.4 2.4 0 0 1 33.2 16Z", "B"), L("M30.8 13.6V11.4M30 12.2H31.6", "K", { w: .7 }),
  C(40.6, 9.4, 2.6, "Y"), star(19.4, 11.4, 1.4, "R"),
];
const HAWAII = [
  // A surfer riding the curl of a big Hawaiian wave; a hibiscus in the middle.
  P("M14.4 34.6C14.4 22 22 13.4 32 13.4C38.4 13.4 42.4 17.4 42.4 21.8C42.4 25 40.2 26.8 37.6 26.8C35.8 26.8 34.6 25.6 34.8 24C35 22.6 36.4 22 37.4 22.8C37 19.6 34.6 17.6 31.4 17.8C25 18.2 21 25 21 34.6Z", "Pd"),
  L("M17.6 30.4C17.6 22.6 23 16.4 31 15.8", "Pb", { w: 1.2 }), L("M24.6 14.8C28 13.4 33.6 13 37.6 15.4", "W", { w: 1.2 }),
  P(rr(30.4, 30.2, 10, 1.8, -14), "Y"),
  ...fig([31.6, 19.4], [[31.2, 22.8], [30.4, 26.6]], [[[30.4, 26.6], [33.4, 27.4], [33.4, 29.4]], [[31.2, 22.8], [35, 21.8], [37.6, 23]]], [[[30.4, 26.6], [27.4, 27.4], [27.2, 30.6]], [[31.2, 22.8], [27.4, 21.4], [24.8, 22.6]]], { hr: 2, w: 1.8 }),
  ...flower(6, 4.4, 3.6, 2.3, "R", "Y"),
  star(41.4, 9.4, 1.6, "Y"), star(19.6, 11.6, 1.3, "R"),
];
const BAOBAB = [P("M-2.6 0C-3.2-5-2.6-10-1.6-13H1.6C2.6-10 3.2-5 2.6 0Z", "T"), L("M-1.4-12.8L-3.4-15.6M0-12.8V-16.4M1.4-12.8L3.4-15.4", "Tk", { w: 1 }),
  E(-3.6, -16.2, 2, 1, "Gd"), E(0, -17, 2.2, 1.1, "Gd"), E(3.6, -16, 2, 1, "Gd")];
const MADAGASCAR = [
  // Baobabs on Madagascar at sunset; the setting sun in the middle.
  C(30, 42, 8.2, "O", FRONT), ...[-3.8, 3.8].map((s) => P(rr(...off(0, s), 15, 1.3, DIAG), "Rl", { at: "front", bare: true })), L(circ(30, 42, 8.2), "K", { at: "front", w: SW }),
  P("M14.4 33.4C20 31.8 40 31.8 45.6 33.4V35.4H14.4Z", "Tk"),
  ...place(BAOBAB, "translate(21.6 33.4)"), ...place(BAOBAB, "translate(38.6 33.4) scale(.95)"), ...place(BAOBAB, "translate(30 32.8) scale(1.3)"),
  star(19, 10.6, 1.5, "Y"), star(41, 10.6, 1.5, "Y"),
];
const BERMUDA = [
  // A ship and a plane inside the Bermuda Triangle; the whirlpool in the middle spins when the 2 lands.
  L("M14.8 35.6H45.2L30 9.4Z", "Mr", { w: 1, dash: "2 1.6" }),
  P("M19.4 30.6H27L25.6 33H20.8Z", "Br", { tf: "rotate(-14 23 31)" }), P("M23 30.4V24.4L26.6 29.8Z", "W", { tf: "rotate(-14 23 31)" }),
  P("M34.4 17.6L41.6 15.8L42 16.6L35 19Z", "W"), P("M38 16.8L36.4 13.6H37.6L40.2 16.4ZM37.4 18L37.4 20.6H38.4L39.6 17.4Z", "W"),
  grp("fx2 fx2-full", [grp("whirl", [C(30, 42, 9, "Pd"), L(spiral(30, 42, 8.2, 1.4), "W", { w: 1.1 }), L(spiral(30, 42, 8.2, 1.4, Math.PI), "W", { w: 1.1 }), C(30, 42, 1.2, "N")])], FRONT),
  star(18.4, 12.6, 1.5, "Y"),
];

// ♥ Cities
const NEWYORK = [
  // The Statue of Liberty against the skyline; a taxi's checker stripe along the diagonal.
  ...[[16.6, 26, 3.6, 18], [20.2, 22, 3, 26], [40.2, 24, 3.6, 22], [43.4, 28, 3, 14]].map(([x, y, w, h]) => P(rr(x, r2(y + h / 2 - 1), w, h), "Pb")),
  P("M38.4 14.6H42V35H38.4Z", "Pb"), P("M39.4 14.6L40.2 9H40.6L41.2 14.6Z", "Pb"), L("M40.4 9V6", "K", { w: .7 }),
  P("M24.6 35H35.4L34.4 30.4H25.6Z", "Cr"),
  P("M25.8 30.4L27 20.4C27.4 18.8 32.6 18.8 33 20.4L34.2 30.4Z", "Tq"),
  ...ol("M28 15.4L26.8 13.6M30 14.6V12.4M32 15.4L33.2 13.6M27.4 16.6L25.6 16M32.6 16.6L34.4 16", "Tq", .8),
  C(30, 17.2, 2.2, "Tq"), ...ol("M32.4 20.2L35.4 11.4", "Tq", 1.8), P(rr(35.6, 10.6, 1.4, 1.8, 18), "Y"),
  P("M35.8 9.6C34.8 8.2 35.2 6.6 36 5.4C37 6.8 37.4 8.4 35.8 9.6Z", "O"),
  P(rr(26.4, 23.4, 2.4, 3.8, -10), "Tq"),
  P(rr(30, 42, 21, 5.6, DIAG), "Y", FRONT),
  ...Array.from({ length: 8 }, (_, i) => [0, 1].filter((j) => (i + j) % 2 === 0).map((j) => P(rr(...off(-7.35 + i * 2.1, j ? 1.2 : -1.2), 2.1, 2.4, DIAG), "K", { at: "front", bare: true }))).flat(),
];
const LONDON = [
  // Big Ben and Parliament; a Union Jack roundel in the middle.
  P("M14.8 35V25.6H26.6V35Z", "Tl"), L("M17 27.4V33.4M19.6 27.4V33.4M22.2 27.4V33.4M24.6 27.4V33.4", "Am", { w: .8 }), P("M14.8 25.6L15.8 23.4L16.8 25.6M21.2 25.6L22.2 23.4L23.2 25.6Z", "Tl"),
  P("M26.6 35V16.4H33.4V35Z", "Tl"), L("M28.4 18V33.4M31.6 18V33.4", "Am", { w: .8 }),
  P("M25.8 16.4V10.6H34.2V16.4Z", "Tl"), C(30, 13.5, 2.4, "W"), L("M30 13.5V11.8M30 13.5L31.2 14.2", "K", { w: .7 }),
  P("M26.6 10.6L27.4 8H32.6L33.4 10.6Z", "Tl"), P("M27.4 8L30 1.8L32.6 8Z", "Dg"),
  ...cloud(40.4, 13.4, 1.1), ...cloud(19.4, 11.4, .8),
  C(30, 42, 6.8, "N", FRONT), L(LN(30, 42, 10.4, 45) + LN(30, 42, 10.4, 135), "W", { at: "front", w: 2.2 }), L(LN(30, 42, 11.4, 45) + LN(30, 42, 11.4, 135), "R", { at: "front", w: .8 }),
  L("M24.8 42H35.2M30 36.8V47.2", "W", { at: "front", w: 3.2 }), L("M25.4 42H34.6M30 37.4V46.6", "R", { at: "front", w: 1.6 }), L(circ(30, 42, 6.8), "K", { at: "front", w: SW }),
];
// An arch h tall standing on (x,yb); the Colosseum's tier lines bow down toward its sides (it is an oval seen from
// the side).
const ARCH = (x, yb, h, r = .95) => `M${r2(x - r)} ${r2(yb)}V${r2(yb - h + r)}A${r} ${r} 0 0 1 ${r2(x + r)} ${r2(yb - h + r)}V${r2(yb)}Z`;
const bow = (x, y0, dy) => y0 + ((x - 30) / 15.4) ** 2 * dy;
const ROME = [
  // The Colosseum, its broken top tier; a golden laurel wreath in the middle.
  P("M14.6 34.4V20.6C20 18 25 16.8 30 16.8C35 16.8 38 17.4 40.6 18.2L41.4 21.4L43.6 21.2L45.4 24V34.4Z", "Cr"),
  L("M14.6 24.2C20 22 25 21 30 21C35 21 40 22 45.4 24.4M14.6 29.2C20 27.6 25 26.8 30 26.8C35 26.8 40 27.6 45.4 29.4", "Tl", { w: .9 }),
  P(Array.from({ length: 9 }, (_, i) => { const x = 17 + i * 3.25; return ARCH(x, bow(x, 26.8, 2.4) - .6, 3.6) + ARCH(x, 33.8, 4.2); }).join(""), "Tk", { bare: true }),
  P(Array.from({ length: 7 }, (_, i) => { const x = 17 + i * 3.25; return rr(x, r2(bow(x, 21, 3.2) - 1.7), 1.3, 1.3); }).join(""), "Tk", { bare: true }),
  ...Array.from({ length: 14 }, (_, i) => { const a = i * 360 / 14, [x, y] = pt(30, 42, 6.4, a); return P(leaf(x, y, ...pt(30, 42, 6.4, a + 30), 1.1), "Y", FRONT); }),
  star(19.4, 10.6, 1.5, "R"), star(40.6, 10.6, 1.5, "R"),
];
const shell = (x, y, h, flip = 1) => P(`M${x} ${y}C${r2(x + flip * h * .1)} ${r2(y - h * .7)} ${r2(x + flip * h * .45)} ${r2(y - h)} ${r2(x + flip * h * .95)} ${r2(y - h)}C${r2(x + flip * h * .65)} ${r2(y - h * .6)} ${r2(x + flip * h * .72)} ${r2(y - h * .25)} ${r2(x + flip * h * .85)} ${y}Z`, "W");
const SYDNEY = [
  // The Sydney Opera House's sails by the harbour bridge; the harbour runs through the middle.
  ...SEA(),
  L("M14.6 22.4C17.6 15.6 22.6 13 26.6 13", "Sd", { w: 1.6 }), L("M14.6 25.4H25", "Sd", { w: 1.2 }), L("M17 20.8V25.4M19.6 17.6V25.4M22.2 15.4V25.4", "Sd", { w: .7 }),
  P("M18.6 35.2H44.4V32H18.6Z", "Cr"),
  shell(21, 32, 10.4), shell(26.4, 32, 12.4), shell(32.4, 32, 9.4), shell(36.6, 32, 7.4),
  L("M23.6 29.4Q25 25.4 28.4 23.6M29.6 29.6Q31 24.6 35 22M34.6 29.8Q35.8 26.6 38.6 25", "Sd", { w: .7 }),
  C(40.6, 11, 2.6, "Y"), star(30.6, 8.4, 1.3, "R"),
];
const PARIS = [
  // The Eiffel Tower over a tricolour cockade; it sparkles when the 2 lands.
  C(30, 42, 6.4, "B", FRONT), C(30, 42, 4.3, "W", FRONT), C(30, 42, 2.2, "R", FRONT),
  P("M21.6 35.4C25.2 30 27.4 22 28.4 12.4H31.6C32.6 22 34.8 30 38.4 35.4H34.6C33 32.2 31.4 30.6 30 30.6C28.6 30.6 27 32.2 25.4 35.4Z", "Tk"),
  L("M24.6 32L27.2 27.8M35.4 32L32.8 27.8M27.6 26.4L28.8 22.4M32.4 26.4L31.2 22.4M28.8 20.4L29.4 15.6M31.2 20.4L30.6 15.6", "Am", { w: .7 }),
  P(rr(30, 27.4, 11.6, 1.6), "Tk"), P(rr(30, 19.6, 6.6, 1.4), "Tk"), P("M28.6 12.4L29.4 5.4H30.6L31.4 12.4Z", "Tk"), L("M30 5.4V2.4", "K", { w: .7 }),
  grp("fx2 fx2-full", [[18.6, 14.6, 1.8], [40.6, 12.4, 1.6], [21.4, 24.4, 1.3], [39.4, 24, 1.4], [36.4, 6.4, 1.2], [23.6, 6.6, 1.2]].map(([x, y, r], i) => grp("twinkle", [P(starN(x, y, r * 1.6, r * .45, 4), "Y")], { st: `--d:${i * 120}ms` }))),
];

// ---- Seed 0: Mudd (Nate's own deck: ♠ baseball, ♣ books, ♦ hanging, ♥ people) ----
const X = (x, y, s, txt, k, o) => ({ t: "x", x, y, s, txt, k, ...o });
const fx = (cls, items, st) => grp("fx2 fx2-full", [grp(cls, items, st ? { st } : undefined)]);
const tw = (pts, k = "Y") => grp("fx2 fx2-full", pts.map(([x, y, r], i) => grp("twinkle", [P(starN(x, y, r * 1.6, r * .45, 4), k)], { st: `--d:${i * 120}ms` })));
const card2 = (map) => Object.fromEntries(Object.entries(map).map(([k, art]) => [k, { k: k.endsWith(":2") ? .9 : .94, art }]));
const book = (x, y, w, h, k, deg = 0) => [P(rr(x, y, w, h, deg), k), P(rr(x, y, w * .7, h * .18, deg), "W", { bare: true })];
const bolt = (x, y, s = 1) => place([P("M1.6 -6L-2.4 .6H.4L-1.6 6L3 -1.2H.2Z", "Y")], `translate(${x} ${y}) scale(${s})`);
const capB = (x, y, k) => [P(starN(x, y, 2, 1.55, 12), k), C(x, y, 1.1, "W", { bare: true })];
const dieB = (x, y, deg) => [P(rr(x, y, 3.2, 3.2, deg), "W"), C(x - .7, y - .7, .4, "K", { bare: true }), C(x + .7, y + .7, .4, "K", { bare: true })];
const PATIO_FLY = [ // the first four land on the ground; the rest fly about and leave
  [17, 38.4, "c", "R", "--x1:35px;--y1:-29px;--x2:-34px;--y2:2px;--x3:-27px;--y3:-12px;--r:-287deg;--at:291ms", true],
  [24.6, 39, "b", "O", "--x1:0px;--y1:33px;--x2:31px;--y2:13px;--x3:-13px;--y3:-21px;--r:565deg;--at:230ms", true],
  [36.4, 38.6, "d", 48, "--x1:6px;--y1:35px;--x2:17px;--y2:42px;--x3:36px;--y3:-7px;--r:-62deg;--at:244ms", true],
  [43, 38.2, "c", "O", "--x1:-23px;--y1:-21px;--x2:11px;--y2:-26px;--x3:-36px;--y3:28px;--r:96deg;--at:185ms", true],
  [28.6, 14.4, "b", "W", "--x1:-37px;--y1:27px;--x2:0px;--y2:8px;--x3:-3px;--y3:-25px;--r:299deg;--at:236ms", false],
  [33.8, 21.7, "d", 16, "--x1:-3px;--y1:44px;--x2:33px;--y2:-35px;--x3:-8px;--y3:33px;--r:-395deg;--at:11ms", false],
  [20.0, 31.4, "c", "Ash", "--x1:40px;--y1:-12px;--x2:-19px;--y2:11px;--x3:21px;--y3:-1px;--r:-230deg;--at:307ms", false],
  [24.9, 12.5, "b", "O", "--x1:38px;--y1:-19px;--x2:-31px;--y2:21px;--x3:-40px;--y3:-2px;--r:330deg;--at:345ms", false],
  [31.2, 17.8, "d", 39, "--x1:19px;--y1:0px;--x2:-16px;--y2:-38px;--x3:-23px;--y3:0px;--r:637deg;--at:173ms", false],
  [44.1, 32.2, "c", "Y", "--x1:35px;--y1:30px;--x2:-18px;--y2:-9px;--x3:-5px;--y3:31px;--r:-74deg;--at:147ms", false],
  [39.6, 20.8, "b", "W", "--x1:25px;--y1:5px;--x2:22px;--y2:21px;--x3:-39px;--y3:-9px;--r:176deg;--at:79ms", false],
  [20.4, 12.2, "d", 57, "--x1:5px;--y1:-14px;--x2:25px;--y2:9px;--x3:-28px;--y3:-24px;--r:-116deg;--at:302ms", false],
  [44.9, 30.2, "c", "R", "--x1:25px;--y1:-8px;--x2:26px;--y2:11px;--x3:-24px;--y3:-9px;--r:-193deg;--at:348ms", false],
  [39.5, 16.5, "b", "O", "--x1:-5px;--y1:15px;--x2:22px;--y2:18px;--x3:22px;--y3:-1px;--r:189deg;--at:116ms", false],
  [28.3, 18.3, "d", 50, "--x1:29px;--y1:-35px;--x2:-33px;--y2:-13px;--x3:18px;--y3:-14px;--r:653deg;--at:254ms", false],
  [42.8, 30.9, "c", "O", "--x1:27px;--y1:22px;--x2:34px;--y2:40px;--x3:8px;--y3:4px;--r:-579deg;--at:351ms", false]];
const pen = (tx, ty, a) => { const e = pt(tx, ty, 13, a), b = pt(tx, ty, 3, a), sp = pt(0, 0, 1.3, a + 90);
  return [P(seg(b[0], b[1], e[0], e[1], 2.6, 2.6), "Y"), P(`M${tx} ${ty}L${r2(b[0] + sp[0])} ${r2(b[1] + sp[1])}L${r2(b[0] - sp[0])} ${r2(b[1] - sp[1])}Z`, "Tl"), P(seg(e[0], e[1], ...pt(tx, ty, 15.4, a), 2.6, 2.6), "Pk")]; };
const M = card2({
  "0:J": [P("M20 30C17 22 19 12 24 10C25 6 29 6 30 9C31 6 35 6 36 9C39 9 41 13 40 18L42 22C43 28 38 34 30 34C25 34 21 33 20 30Z", "Tk"), L("M24 12V22M30 10V21M36 11V21", "Br", { w: .7 }), ...baseball(34, 25, 4.4)],
  "0:Q": [P(seg(20, 34, 40, 8, 2.2, 5), "Tl"), L("M20 34L18 36.4", "K", { w: 1.8 }), ...baseball(23, 14, 4)],
  "0:K": [P("M18 26Q18 12 30 12Q42 12 42 26Z", "Mr"), P("M30 26H45Q45 29 41 29H30Z", "Mr"), X(30, 24, 7, "CMS", "Y"), C(30, 12, 1.2, "Md")],
  "0:A": [grp("fx2 fx2-full", [
      grp("rip", [P("M22 8L16 12L14 19L19 21L21 18V37H30.6V11Q26 11 22 8Z", "W"), L("M22 8Q26 11 30 11M16 18.4L14.6 18", "Mr", { w: 1.2 }), X(25.4, 33, 11, "1", "Mr")], { st: "--dx:-6px;--r:-16deg" }),
      grp("rip", [P("M38 8L44 12L46 19L41 21L39 18V37H29.4V11Q34 11 38 8Z", "W"), L("M38 8Q34 11 30 11M44 18.4L45.4 18M30.6 11V37", "Mr", { w: .8 }), X(35, 33, 11, "7", "Mr")], { st: "--dx:6px;--r:16deg" }),
      ...[[13, -9, -7], [17, 8, -10], [21, -11, 2], [25, 10, 4], [29, -6, 9], [33, 7, 11]].map(([y, dx, dy], i) => grp("popoff", [C(30, y, 1, "Mr"), C(30, y, .35, "W", { bare: true })], { st: `--dx:${dx}px;--dy:${dy}px;--at:${i * 30}ms` }))]),
    tw([[30, 20, 1.6], [22, 6, 1.2], [38, 6, 1.2]])],
  "0:2": [P("M16 15Q30 3 44 15L30 36Z", "Gl"), L("M16 15Q30 3 44 15", "Gd", { w: 1.2 }), P("M30 16L40 26L30 36L20 26Z", "G"), P("M30 20.4L35.6 26L30 31.6L24.4 26Z", "Tl"),
    ...[[30, 16], [40, 26], [20, 26], [30, 36]].map(([x, y]) => P(rr(x, y, 2.6, 2.6, 45), "W")), C(30, 26, 1.4, "W"),
    grp("fx2 fx2-full", [grp("batswing", [P(seg(32, 37, 20, 33.6, 1.1, 2.4), "Tl"), C(32, 37, .9, "K")]), grp("homer", baseball(21, 31.4, 1.9)),
      grp("boom", [P(starN(21, 31, 6, 3, 10), "Y"), X(21, 32.4, 3.4, "BOOM", "R")], { st: "--at:600ms" })])],
  "1:J": [P(rr(30, 21, 20, 26, -6), "W"), L("M23 12H36M23 16H33", "Pd", { w: .7 }), X(30, 27, 10, "∫dx", "N", { tf: "rotate(-6 30 21)" })],
  "1:Q": [...book(30, 32, 24, 5, "B"), ...book(29, 26.6, 22, 5, "R"), ...book(31, 21.2, 23, 5, "Gd"), ...book(30, 15.8, 20, 5, "Y"), X(30, 10.6, 5, "CORE", "K")],
  "1:K": [P("M40 5A4 4 0 1 0 43.6 11.4A3.2 3.2 0 1 1 40 5Z", "Y"), P(rr(32, 20, 18, 13), "K"), P(rr(32, 20, 15.6, 10.4), "N"), L("M26.4 17H32M26.4 20H36M26.4 23H30", "Gl", { w: .7 }),
    P("M21 27H43L45 30.6H19Z", "Sd"), P(rr(16.6, 27, 4, 5), "W"), L("M18.6 25.6Q20.4 27 18.6 28.4", "K", { w: .7 }), L("M15.6 22.6Q16.6 21 15.6 19.4M17.6 22.6Q18.6 21 17.6 19.4", "Ash", { w: .6 })],
  "1:A": [grp("fx2 fx2-full", [grp("closed", [P(rr(30, 22, 19, 25), "Pd"), P(rr(30, 29.4, 13, 5.4), "W"), X(30, 30.9, 3.8, "EXAMS", "K")]),
      grp("opened", [P("M15 14H45V35H15Z", "Pd"), P("M30 16C26 14 20 14 17 15V33C20 32 26 32 30 34Z", "W"), P("M30 16C34 14 40 14 43 15V33C40 32 34 32 30 34Z", "W"),
        ...[0, 1, 2, 3, 4, 5, 6, 7].map((i) => grp("show", [L(i < 4 ? `M19.4 ${19 + i * 3.4}H${27.6 - (i % 2) * 2}` : `M32.4 ${19 + (i - 4) * 3.4}H${40.6 - (i % 2) * 3}`, "N", { w: .6 })], { st: `--at:${400 + i * 120}ms` }))])]),
    grp("fx2 fx2-full", [grp("scribble", pen(27.6, 22, -50)), grp("scribble", pen(40, 26, -50), { st: "--at:80ms" })])],
  "1:2": [fx("buzz", [P(rr(30, 25, 18, 24), "K"), ...[0, 1, 2].flatMap((i) => [P(rr(30, 17.4 + i * 7, 15, 5.4), "Dg"), C(24.4, 17.4 + i * 7, .8, "Gl"), C(26.6, 17.4 + i * 7, .8, "Cy"), L(`M30 ${16.4 + i * 7}H35.6M30 ${18.4 + i * 7}H35.6`, "K", { w: .5 })]),
      E(30, 9.6, 4.2, 3, "W"), P("M26 9L22.6 6.4L23.4 8.6Z", "W"), L("M34 8Q37.4 9 34 11.4", "K", { w: .8 }), P(rr(30, 6.4, 3.6, 1.4), "W"), C(30, 5.2, .7, "K")]),
    grp("fx2 fx2-full", [[17, 14, 1], [43, 18, .9], [18, 30, .8], [42, 31, 1]].map(([x, y, s], i) => grp("zap", bolt(x, y, s), { st: `--d:${i * 90}ms` }))), tw([[22, 6, 1.2], [39, 5, 1.2]], "Cy")],
  "2:J": [P(rr(30, 25, 26, 34), "Tl"), L("M17 8H43M17 8V42M43 8V42", "Tk", { w: 1.2 }), L("M23.4 9V41.6M30 9V41.6M36.6 9V41.6", "T", { w: .5 }), L("M17 41.6H43", "W", { w: 1 }),
    ...[[20.6, 11.6], [39.4, 11.6]].flatMap(([x, y]) => [C(x, y, 2.4, "R"), C(x, y, 1.6, "Rl", { bare: true })]), ...dieB(33, 30, 18)],
  "2:Q": [P("M15 6L20 10V22L15 31Z", "Cr"), P("M45 6L40 10V22L45 31Z", "Cr"), P(rr(30, 16, 20, 12), "Cr"), L("M19.6 10H40.4", "Ash", { w: 1 }),
    ...[22, 25.4, 34.6, 38].flatMap((x) => [P(rr(x, 13, 1.6, 1.6), "Ash", { bare: true }), P(rr(x, 17, 1.6, 1.6), "Ash", { bare: true })]),
    ...[[16.4, 12], [18.4, 14.6], [16.4, 20], [18.4, 22], [43.6, 12], [41.6, 14.6], [43.6, 20], [41.6, 22]].map(([x, y]) => P(rr(x, y, 1.2, 1.6), "Ash", { bare: true })),
    P(rr(30, 18, 4.4, 8), "Br"), P("M20 22H40L45 31H15Z", "G"), P("M28.6 22H31.4L33.6 31H26.4Z", "Cr", { bare: true }), C(21, 24.4, 3.4, "Gd"), E(37, 27, 2, .8, "R")],
  "2:K": [P("M19 6H41L39 24H21Z", "Pd"), P("M18 24H42L40 29H20Z", "Pd"), L("M20 29L17 38M40 29L43 38M20.6 29L40.4 37.4M39.4 29L19.6 37.4", "Ash", { w: .9 }),
    P(rr(30, 17, 12, 15), "K"), C(30, 13, 2.6, "Ash"), C(30, 13, 1, "K"), C(30, 20.4, 3.4, "Ash"), C(30, 20.4, 1.3, "K"),
    E(43.4, 12, 1.4, 1, "K"), L("M44.6 12V6.4L46 7.4", "K", { w: .7 }), E(16.6, 22, 1.2, .9, "K"), L("M17.6 22V17.4", "K", { w: .6 })],
  "2:A": [fx("glow", [P("M15 36L24 14L28.6 20L36 10L45 36Z", "Pd"), P("M24 14L21 21L23.4 19.8L25.2 22L27 19.4Z", "W"), P("M36 10L32.4 17.6L34.8 16.4L36.8 18.6L39 16.6Z", "W"),
    P("M15 36L25 27L30 31L36 25L45 36Z", "B")])],
  "2:2": [P("M17 17Q17 12 21 12H39Q43 12 43 17V25H17Z", "Br"), P(rr(25, 26, 10, 5), "Tk"), P(rr(35, 26, 10, 5), "Tk"), P(rr(15.6, 25, 4, 10), "Br"), P(rr(44.4, 25, 4, 10), "Br"),
    P(rr(30, 30.4, 32, 3), "Md"), L("M16 32V35M44 32V35", "K", { w: 1 }),
    grp("fx2 fx2-full", PATIO_FLY.map(([x, y, kind, v, st, stays]) => grp(stays ? "chaos" : "chaos gone", kind === "c" ? capB(x, y, v) : kind === "d" ? dieB(x, y, v) : [C(x, y, 1.5, v)], { st })))],
  "3:J": [P(rr(30, 22, 16, 26), "Tk"), P(rr(30, 22, 12, 22), "T"), C(34, 23, 1.2, "Y"), P(rr(30, 13, 9, 4), "W"), X(30, 14.6, 3.6, "NORTH", "K")],
  "3:Q": [P("M18 22Q30 8 42 22Z", "Tl"), P(rr(30, 24.4, 25, 2.6), "Gd"), P(rr(30, 27.2, 25, 3), "Tk"), P(rr(30, 29.8, 24, 2), "Y"), P("M18 31Q30 37 42 31Z", "Tl"), ...[[25, 15], [30, 13], [35, 16]].map(([x, y]) => E(x, y, .8, .4, "W", { bare: true }))],
  "3:K": [C(38, 12, 3, "O"), P("M14 36L27 12L34 23L38 18L46 36Z", "Ash"), P("M27 12L24.4 17L26.6 16.4L28.6 18.4L30 16Z", "W"), L("M27 12V7.6", "K", { w: .6 }), P("M27 7.6H31L30 8.8L31 10H27Z", "R"),
    L("M24 36Q30 30 26 26Q23 22 27 16", "W", { w: .8, dash: "1.2 1.2" }), ...[[18, 36], [21.4, 36], [36, 36]].map(([x, y]) => P(`M${x} ${y - 7}L${x + 2.6} ${y}H${x - 2.6}Z`, "Gd"))],
  "3:A": [C(39, 10, 4, "Y"), P("M17 20Q26 8 35 20Z", "R"), P("M23 20Q26 10 29 20Z", "W"), L("M26 14L29 34", "K", { w: .8 }),
    grp("fx2 fx2-full", [grp("wave", [P("M10 27Q14 23 18 27T26 27T34 27T42 27T50 27V33H10Z", "Pd")]), grp("wave", [P("M10 29.4Q14 25.4 18 29.4T26 29.4T34 29.4T42 29.4T50 29.4V34H10Z", "Pb"), L("M10 29.4Q14 25.4 18 29.4T26 29.4T34 29.4T42 29.4T50 29.4", "W", { w: .9 })], { st: "--at:250ms" }), ...[[19, 25], [27, 24], [35, 25], [43, 24]].map(([x, y], i) => grp("spray", [C(x, y, .9, "W"), C(x + 1.6, y - 1.4, .6, "W"), C(x - 1.4, y - 1, .5, "W")], { st: `--at:${200 + i * 160}ms` }))]),
    P("M15 32Q30 29 45 32V37H15Z", "Tl")],
  "3:2": [grp("fx2 fx2-full", [18, 24, 30, 36, 42].map((x, i) => { const h = 30 - (i % 2) * 2.4;
    return grp("pop", [P(`M${x - 3.4} 37Q${x - 3.4} ${h} ${x} ${h}Q${x + 3.4} ${h} ${x + 3.4} 37Z`, ["B", "R", "G", "Y", "V"][i]), C(x, h - 4, 2.8, ["Tl", "T", "Tk", "Tl", "Br"][i]),
      P(["M15.2 23Q18 19.4 20.8 23Q18 21.6 15.2 23Z", "M21 21.4Q24 17.4 27 21.4V23Q24 21 21 23Z", "", "M33.2 23.4Q36 19.4 38.8 23.4L38 25Q36 22 34 25Z", "M39.4 25Q42 21.6 44.6 25"][i] || "M0 0", "K")], { st: `--at:${i * 110}ms` }); }))],
});
["0:A", "0:2", "1:A", "2:J", "2:Q", "2:A", "2:2", "3:K", "3:A", "3:2"].forEach((k) => { M[k].diag = "none"; });

const FULL = {
  mudd: { bg: "rings", back: "myco", suits: [{ tint: "#e6e9d6", mid: "#d0d6b4" }, { tint: "#efe6d2", mid: "#e0d0ae" }, { tint: "#e8dcf0", mid: "#d4c0e6" }, { tint: "#f4dedb", mid: "#e8c2bc" }], cards: M },
  cms: {
    bg: "rings",
    suits: [{ tint: "#d3e5ef", mid: "#b6d4e5" }, { tint: "#edd6c6", mid: "#e0bca6" }, { tint: "#d8e4c6", mid: "#bfd3a6" }, { tint: "#ecd5d8", mid: "#dcb8bd" }],
    cards: {
      "0:J": { k: .94, art: FREESTYLE, diag: "none" }, "0:Q": { k: .94, art: BUTTERFLY }, "0:K": { k: .92, art: LIFEGUARD }, "0:A": { k: .92, art: ANCHOR }, "0:2": { k: .9, art: HIGHDIVE, diag: "none" },
      "1:J": { k: .94, art: HURDLER, diag: "none" }, "1:Q": { k: .94, art: RELAY, diag: "none" }, "1:K": { k: .94, art: SHOTPUT }, "1:A": { k: .92, art: LONGJUMP, diag: "none" }, "1:2": { k: .9, art: JAVELIN, diag: "top" },
      "2:J": { k: .94, art: CATCHER }, "2:Q": { k: .94, art: PITCHER, diag: "none" }, "2:K": { k: .94, art: SLUGGER }, "2:A": { k: .92, art: GRANDSLAM, diag: "none" }, "2:2": { k: .9, art: HOMERUN },
      "3:J": { k: .94, art: DODGEBALL }, "3:Q": { k: .94, art: CORNHOLE }, "3:K": { k: .94, art: TRIVIA }, "3:A": { k: .92, art: BOWLING }, "3:2": { k: .9, art: INNERTUBE, diag: "none" } },
  },
  animals: {
    bg: "spots",
    suits: [{ tint: "#d6e3ee", mid: "#bccfe2" }, { tint: "#eedfc4", mid: "#dcc39a" }, { tint: "#cfe8e4", mid: "#a9d4cd" }, { tint: "#dde6c8", mid: "#c3d2a2" }],
    cards: {
      "0:J": { k: .94, art: TOUCAN, diag: "none" }, "0:Q": { k: .94, art: PEACOCK, diag: "none" }, "0:K": { k: .94, art: EAGLE }, "0:A": { k: .92, art: OWL }, "0:2": { k: .9, art: HUMMINGBIRD },
      "1:J": { k: .94, art: FOX }, "1:Q": { k: .94, art: PANDA, diag: "none" }, "1:K": { k: .94, art: LION }, "1:A": { k: .92, art: ELEPHANT }, "1:2": { k: .9, art: WOLF },
      "2:J": { k: .94, art: OCTOPUS }, "2:Q": { k: .94, art: JELLYFISH }, "2:K": { k: .94, art: SHARK }, "2:A": { k: .92, art: TURTLE }, "2:2": { k: .9, art: WHALE, diag: "none" },
      "3:J": { k: .94, art: GECKO }, "3:Q": { k: .94, art: TORTOISE }, "3:K": { k: .94, art: CROC, diag: "none" }, "3:A": { k: .92, art: COBRA }, "3:2": { k: .9, art: CHAMELEON, diag: "none" } },
  },
  places: {
    bg: "contours",
    suits: [{ tint: "#dfe1e8", mid: "#c7cbd8" }, { tint: "#d2e6e0", mid: "#b2d3c9" }, { tint: "#f0e4c8", mid: "#e2cd9e" }, { tint: "#ecd8d0", mid: "#dbbcb0" }],
    cards: {
      "0:J": { k: .94, art: MATTERHORN }, "0:Q": { k: .94, art: FUJI }, "0:K": { k: .94, art: EVEREST, diag: "none" }, "0:A": { k: .92, art: KILI, diag: "none" }, "0:2": { k: .9, art: VESUVIUS, diag: "none" },
      "1:J": { k: .94, art: MISSISSIPPI, diag: "none" }, "1:Q": { k: .94, art: NILE, diag: "none" }, "1:K": { k: .94, art: AMAZON, diag: "none" }, "1:A": { k: .92, art: COLORADO, diag: "none" }, "1:2": { k: .9, art: NIAGARA, diag: "none" },
      "2:J": { k: .94, art: EASTER, diag: "none" }, "2:Q": { k: .94, art: SANTORINI, diag: "none" }, "2:K": { k: .94, art: HAWAII }, "2:A": { k: .92, art: MADAGASCAR }, "2:2": { k: .9, art: BERMUDA },
      "3:J": { k: .94, art: NEWYORK, diag: "none" }, "3:Q": { k: .94, art: LONDON }, "3:K": { k: .94, art: ROME }, "3:A": { k: .92, art: SYDNEY, diag: "none" }, "3:2": { k: .9, art: PARIS } },
  },
};
export const isFullArt = (theme) => Object.hasOwn(FULL, theme);

function shape(sh) {
  if (sh.t === "x") return `<text x="${sh.x}" y="${sh.y}" font-size="${sh.s}" text-anchor="middle" font-family="Big Shoulders Display, Impact, sans-serif" font-weight="800" fill="${COL[sh.k]}"${sh.tf ? ` transform="${sh.tf}"` : ""}>${sh.txt.replace(/</g, "&lt;")}</text>`;
  if (sh.t === "g") return `<g class="${sh.cls}"${sh.st ? ` style="${sh.st}"` : ""}${sh.tf ? ` transform="${sh.tf}"` : ""}${sh.clip ? ` clip-path="url(#${sh.clip})"` : ""}>${sh.items.map(shape).join("")}</g>`;
  const col = COL[sh.k], tf = sh.tf ? ` transform="${sh.tf}"` : "";
  if (sh.t === "l") return `<path d="${sh.d}" fill="none" stroke="${col}" stroke-width="${sh.w ?? LW}" stroke-linecap="round" stroke-linejoin="round"${sh.dash ? ` stroke-dasharray="${sh.dash}"` : ""}${tf}/>`;
  const geo = sh.t === "p" ? `<path d="${sh.d}"` : sh.t === "c" ? `<circle cx="${sh.cx}" cy="${sh.cy}" r="${sh.r}"` : `<ellipse cx="${sh.cx}" cy="${sh.cy}" rx="${sh.rx}" ry="${sh.ry}"`;
  return `${geo} fill="${col}"${sh.bare ? "" : ` stroke="${COL.K}" stroke-width="${SW}" stroke-linejoin="round"`}${tf}/>`;
}

// 16 rays from the centre, so the sunburst looks the same turned round.
const RAYS = Array.from({ length: 16 }, (_, i) => { const [x0, y0] = pt(30, 42, 60, i * 22.5), [x1, y1] = pt(30, 42, 60, i * 22.5 + 11.25); return `<path d="M30 42L${x0} ${y0}L${x1} ${y1}Z"/>`; }).join("");
// Contour lines: one wobbly loop (the same turned round) at radii growing by 1.32^½, each line as thick as its loop
// is big, so scaling them by 1.32² lands each on the fourth one out: on a 2 they ripple outward without a seam.
const topo = (R) => "M" + Array.from({ length: 64 }, (_, i) => { const a = i * Math.PI / 32, r = R * (1 + .1 * Math.sin(2 * a + .6) + .05 * Math.sin(4 * a + 2.1) + .03 * Math.sin(6 * a + 1));
  return `${r2(30 + r * Math.cos(a))} ${r2(42 + r * Math.sin(a))}`; }).join("L") + "Z";
const TOPO = Array.from({ length: 36 }, (_, i) => { const R = 2.4 * 1.32 ** ((26 - i) / 2); return `<path d="${topo(R)}" stroke-width="${r2(R * .04)}"/>`; }).join("");
// Leopard rosettes: broken rings on a jittered lattice round the centre, each with its twin turned round it.
const rnd = (n) => { const x = Math.sin(n * 12.9898 + 4.1) * 43758.5453; return x - Math.floor(x); };
const ROSETTES = (() => { let d = "", dots = "";
  for (let j = 0; j <= 6; j++) for (let i = -6; i <= 6; i++) { if (j === 0 && i <= 0) continue;
    const n = j * 13 + i, x = i * 9.6 + j * 4.8 + (rnd(n) - .5) * 3.6, y = j * 8.3 + (rnd(n + 99) - .5) * 3.6;
    if (Math.hypot(x, y) > 56) continue;
    for (const s of [1, -1]) { const cx = 30 + s * x, cy = 42 + s * y, r = 1.5 + rnd(n + 7) * .7, a0 = rnd(n + 3) * 360 + (s < 0 ? 180 : 0);
      for (let k = 0; k < 3; k++) { const [ax, ay] = pt(cx, cy, r, a0 + k * 120), [bx, by] = pt(cx, cy, r, a0 + k * 120 + 82); d += `M${ax} ${ay}A${r2(r)} ${r2(r)} 0 0 1 ${bx} ${by}`; }
      const [qx, qy] = pt(cx, cy, 4.6, a0 + 60); dots += `M${qx} ${qy}h0`; } }
  return `<path d="${d}" stroke-width="1.15"/><path d="${dots}" stroke-width="1.5"/>`; })();
const HOLO = ["#ff9ec7", "#ffe58a", "#9ff5c8", "#9fd2ff", "#d6a8ff"];
// ca-above: everything above the middle line of a half (y < 42), for a piece that goes under the water there.
const DEFS = `<defs><clipPath id="ca-card"><rect x=".6" y=".6" width="58.8" height="82.8" rx="5"/></clipPath>` +
  `<clipPath id="ca-above"><rect x="-20" y="-30" width="100" height="72"/></clipPath>` +
  `<radialGradient id="ca-fadeg" cx="30" cy="42" r="52" gradientUnits="userSpaceOnUse"><stop offset="0" stop-color="#fff"/><stop offset=".45" stop-color="#fff" stop-opacity=".8"/><stop offset="1" stop-color="#fff" stop-opacity=".3"/></radialGradient>` +
  `<mask id="ca-fade" maskUnits="userSpaceOnUse" x="0" y="0" width="60" height="84"><rect width="60" height="84" fill="url(#ca-fadeg)"/></mask>` +
  `<linearGradient id="ca-holo" x1="0" y1="0" x2="1" y2="1">${[...HOLO, ...HOLO, HOLO[0]].map((c, i) => `<stop offset="${r2(i / 10)}" stop-color="${c}"/>`).join("")}</linearGradient>` +
  `<linearGradient id="ca-sheen" x1="0" y1="0" x2="1" y2="1"><stop offset=".38" stop-color="#fff" stop-opacity="0"/><stop offset=".5" stop-color="#fff" stop-opacity=".9"/><stop offset=".62" stop-color="#fff" stop-opacity="0"/></linearGradient>` +
  `<g id="ca-topo" fill="none">${TOPO}</g><g id="ca-spots" fill="none" stroke-linecap="round">${ROSETTES}</g></defs>`;
// One hidden <svg> on the page holding definitions that many pictures share by id. A copy inside each picture breaks
// when the first one sits in something hidden: every other picture then points at definitions that are not drawn.
export function ensureDefs(id = "ca-defs", html = DEFS) {
  if (typeof document === "undefined" || document.getElementById(id)) return;
  const el = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  el.id = id;
  el.setAttribute("aria-hidden", "true");
  el.setAttribute("style", "position:absolute;width:0;height:0;overflow:hidden");
  el.innerHTML = html;
  (document.body ?? document.documentElement).append(el);
}

// Rings: discs growing by 1.32 each step, the suit's two tones in turn, from far past the card's corners down to a
// speck. Scaling them by 1.32² lands each ring on the next ring but one, so on a 2 they ripple outward without a seam.
const rings = (S) => Array.from({ length: 20 }, (_, i) => { const k = 13 - i; return `<circle cx="30" cy="42" r="${r2(2.4 * 1.32 ** k)}" fill="${k % 2 ? S.mid : S.tint}"/>`; }).join("");
// The theme's background, under the fade: rays turn on a 2; rings and contours ripple outward; spots turn.
const BG = {
  rays: (S, two) => `<g class="ca-rays${two ? " spin" : ""}" fill="${S.mid}">${RAYS}</g>`,
  rings: (S, two) => `<g class="ca-rings${two ? " ripple" : ""}">${rings(S)}</g>`,
  contours: (S, two) => `<g class="ca-rings${two ? " ripple" : ""}"><use href="#ca-topo" stroke="${S.mid}"/></g>`,
  spots: (S, two) => `<g class="ca-rays${two ? " spin" : ""}"><use href="#ca-spots" stroke="${S.mid}"/></g>`,
};
// A deck's back: its faces' background as line work, centred on the card (the rings, the contour lines, the spots);
// "" for a deck that isn't full-art. No colours of its own: the strokes come from cards-svg.js .back-pat, so the
// background theme you wear colours it. A deck with a `back` key draws that instead (Seed 0's myco, in its own colours).
const BACKS = {
  rings: () => Array.from({ length: 12 }, (_, i) => `<circle cx="30" cy="42" r="${r2(2.4 * 1.32 ** i)}"/>`).join(""),
  contours: () => `<use href="#ca-topo"/>`,
  spots: () => `<use href="#ca-spots"/>`,
  rays: () => `<g stroke="none" fill="currentColor" opacity=".5">${RAYS}</g>`,
  // Seed 0's own back, in its own colours (not the skin's ink): Myco's glowing mycelium net running into a gold 0.
  myco: () => {
    const nodes = [[12, 12], [24, 18], [44, 10], [48, 26], [14, 34], [36, 30], [10, 56], [22, 66], [46, 54], [40, 72], [52, 74], [16, 76], [30, 56]];
    const edges = [[0, 1], [1, 2], [2, 3], [1, 5], [3, 5], [1, 4], [4, 6], [6, 7], [7, 11], [7, 12], [12, 8], [8, 9], [9, 10], [8, 3], [12, 5], [4, 12]];
    const curve = ([ax, ay], [bx, by]) => `M${ax} ${ay}Q${(ax + bx) / 2 + 3} ${(ay + by) / 2 - 2} ${bx} ${by}`;
    return `<g class="back-own" stroke="none"><rect x="4" y="4" width="52" height="76" fill="#15211b"/>` +
      `<path d="${edges.map(([a, b]) => curve(nodes[a], nodes[b])).join("")}${nodes.map(([x, y]) => `M${x} ${y}L30 42`).join("")}" fill="none" stroke="#5ff0ff" stroke-width=".55" opacity=".75"/>` +
      nodes.map(([x, y]) => `<circle cx="${x}" cy="${y}" r="2.8" fill="#5ff0ff" opacity=".2"/><circle cx="${x}" cy="${y}" r="1.4" fill="#5ff0ff"/>`).join("") +
      `<circle cx="30" cy="42" r="13" fill="#5ff0ff" opacity=".12"/><circle cx="30" cy="42" r="8.6" fill="#f2c94c" stroke="#5a3a08" stroke-width="1.2"/>` +
      `<text x="30" y="46.7" font-size="13.8" fill="#5a3a08" font-family="Big Shoulders Display, Impact, sans-serif" font-weight="900" text-anchor="middle">0</text>` +
      `<rect x="6.4" y="6.4" width="47.2" height="71.2" rx="2" fill="none" stroke="#5ff0ff" stroke-opacity=".33" stroke-width=".6"/></g>`;
  },
};
export function fullBack(theme) {
  const t = FULL[theme];
  if (!t) return "";
  ensureDefs();
  return BACKS[t.back ?? t.bg ?? "rays"]();
}
const RANKS = ["J", "Q", "K", "A", "2"];
// The diagonal between the halves runs under the art, and shows either side of a piece in the middle. A card's diag
// changes that: "none" where the art already covers it (a river, the sea, a branch, a rope along it), so it never
// peeks out from behind; "top" where it is part of the picture, drawn over the art (the javelin's ground).
const DIAG_AT = { top: { front: true }, none: { d: "" } };
const esc = (s) => s.replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);
const FLIP = `transform="rotate(180 30 42)"`;

// The whole face (under the corner indexes) of a full-art card: rank 8-12 (J Q K A 2), suit 0-3. "" when not drawn yet.
export function fullFace(theme, rank, suit) {
  const t = FULL[theme], ck = `${suit}:${RANKS[rank - 8]}`, e = t?.cards[ck], art = Array.isArray(e) ? e : e?.art;
  if (!art) return "";
  ensureDefs();
  const S = t.suits[suit], ink = RED(suit) ? "#a63a30" : "#262833", two = rank === 12;
  const part = (at) => art.filter((sh) => sh.at === at).map(shape).join("");
  const half = part(undefined);
  const name = (themeOf(theme)?.cards?.[ck] ?? "").toUpperCase();
  // The diagonal that splits the halves: under the art unless the card moves it (DIAG_AT).
  const dg = DIAG_AT[e.diag] ?? e.diag ?? {}, line = dg.d === "" ? "" : `<path class="dg" d="${dg.d ?? "M16 44.33L44 39.67"}" stroke="${ink}" stroke-width="${dg.w ?? 1.3}" stroke-linecap="round" fill="none"/>`;
  const long = name.length * 3.9 > 42 ? ` textLength="42" lengthAdjust="spacingAndGlyphs"` : "";
  const title = name ? `<text class="ttl" transform="translate(10.4 79) rotate(-90)" font-size="6.8" letter-spacing=".5" fill="${ink}"${long}>${esc(name)}</text>` : "";
  return `<g class="art art-${theme} full">` +
    `<rect x=".6" y=".6" width="58.8" height="82.8" rx="5" fill="${S.tint}"/>` +
    `<g clip-path="url(#ca-card)"><g mask="url(#ca-fade)">${BG[t.bg ?? "rays"](S, two)}</g>` +
    `<rect x=".6" y=".6" width="15" height="82.8" fill="${ink}" opacity=".08"/><rect x="44.4" y=".6" width="15" height="82.8" fill="${ink}" opacity=".08"/></g>` +
    (dg.front ? "" : line) +
    (e.k ? `<g transform="translate(30 42) scale(${e.k}) translate(-30 -42)">` : "<g>") + `${part("back")}${half}<g ${FLIP}>${half}</g>${part("front")}</g>` + (dg.front ? line : "") +
    (two ? `<g class="ca-holo" clip-path="url(#ca-card)"><rect class="ca-rb" x="-30" y="-42" width="120" height="168" fill="url(#ca-holo)"/><rect class="ca-sh" width="60" height="84" fill="url(#ca-sheen)"/></g>` : "") +
    `${title}<g ${FLIP}>${title}</g><rect class="edge" x=".6" y=".6" width="58.8" height="82.8" rx="5"/></g>`;
}

// Full-art styles: the card's outline on top of the art (it carries the selected highlight), the side titles' font,
// the 2s' turning rays and holo, and the 2's clouds puffing out when it lands on the pile (card-art.js runs the
// same --el clock for every theme's 2).
export const FULL_CSS = `
.card .edge { fill: none; stroke: #3a352e; stroke-width: 1; pointer-events: none; }
.card.selected .edge { stroke: #dca457; stroke-width: 3.5; } .decks2 .card .edge { stroke: none; }
.card .ttl { font-family: "Big Shoulders Display", Impact, sans-serif; font-weight: 800; }
.card .ca-rays.spin { transform-origin: 30px 42px; animation: ca-spin 30s linear infinite; }
.card .ca-rings.ripple { transform-origin: 30px 42px; animation: ca-ripple 5s linear infinite; }
.card .ca-rb { mix-blend-mode: multiply; opacity: .38; animation: ca-rb 7s ease-in-out infinite alternate; }
.card .ca-sh { mix-blend-mode: soft-light; opacity: .6; animation: ca-sh 3.6s ease-in-out infinite; }
:is(.play.land, .play2) .card .fx2-full .puff { transform-origin: 50% 100%; animation: ca-puff 1.1s cubic-bezier(.3,1.5,.5,1) calc(450ms + var(--at, 0ms) - var(--el, 0ms)) both; }
:is(.play.land, .play2) .card .fx2-full .pop { transform-origin: 50% 50%; animation: ca-puff .9s cubic-bezier(.3,1.5,.5,1) calc(450ms + var(--at, 0ms) - var(--el, 0ms)) both; }
:is(.play.land, .play2) .card .fx2-full .spill { transform-origin: 50% 50%; animation: ca-spill .6s cubic-bezier(.25,1.3,.5,1) calc(450ms + var(--at, 0ms) + var(--d, 0ms) - var(--el, 0ms)) both; }
.card .fx2-full .wisp { opacity: 0; }
:is(.play.land, .play2) .card .fx2-full .wisp { animation: ca-wisp 1.1s ease-out calc(450ms + var(--at, 0ms) + var(--d, 0ms) - var(--el, 0ms)) both; }
:is(.play.land, .play2) .card .fx2-full .steam { transform-origin: 50% 100%; animation: ca-steam 1.2s ease-out calc(950ms + var(--at, 0ms) - var(--el, 0ms)) both; }
:is(.play.land, .play2) .card .fx2-full .fly { transform-origin: 50% 50%; animation: ca-fly 1.3s ease-out calc(450ms + var(--at, 0ms) - var(--el, 0ms)) both; }
:is(.play.land, .play2) .card .fx2-full .shoot { transform-origin: 100% 100%; animation: ca-lash .6s linear calc(990ms + var(--at, 0ms) - var(--el, 0ms)) both; }
:is(.play.land, .play2) .card .fx2-full .whirl { transform-origin: 50% 50%; animation: ca-whirl 1.6s cubic-bezier(.2,.7,.4,1) calc(450ms + var(--at, 0ms) - var(--el, 0ms)) both; }
:is(.play.land, .play2) .card .fx2-full .twinkle { transform-origin: 50% 50%; animation: ca-twinkle .8s ease-out calc(450ms + var(--at, 0ms) + var(--d, 0ms) - var(--el, 0ms)) both; }
.card .fx2-full :is(.dive, .swing) { transform-box: view-box; } .card .fx2-full .dive { transform-origin: 35px 38.4px; } .card .fx2-full .dive .swan { opacity: 0; }
.card .fx2-full .swing { transform-origin: 15.2px 28.4px; }
:is(.play.land, .play2) .card .fx2-full .toss { transform-origin: 50% 50%; animation: ca-toss 1.3s linear calc(450ms + var(--at, 0ms) - var(--el, 0ms)) both; }
:is(.play.land, .play2) .card .fx2-full .buzz { transform-origin: 50% 50%; animation: ca-buzz .18s linear calc(450ms + var(--at, 0ms) - var(--el, 0ms)) 3 both; }
:is(.play.land, .play2) .card .fx2-full .rumble { animation: ca-rumble .08s linear calc(450ms + var(--at, 0ms) - var(--el, 0ms)) 4 both; }
.card .fx2-full .lob { transform-box: view-box; transform-origin: 37px 40.8px; } .card .fx2-full .cock { opacity: 0; }
:is(.play.land, .play2) .card .fx2-full .lob { animation: ca-lob 1.4s linear calc(450ms + var(--at, 0ms) - var(--el, 0ms)) both; }
:is(.play.land, .play2) .card .fx2-full :is(.cock, .throw) { animation: ca-swap 1.4s step-end calc(450ms - 308ms + var(--at, 0ms) - var(--el, 0ms)) both; }
:is(.play.land, .play2) .card .fx2-full .cock { animation-direction: reverse; }
:is(.play.land, .play2) .card .fx2-full .dive { animation: ca-dive 1.5s linear calc(450ms + var(--at, 0ms) - var(--el, 0ms)) both; }
:is(.play.land, .play2) .card .fx2-full .dive > * { animation: ca-swap 1.5s step-end calc(450ms + var(--at, 0ms) - var(--el, 0ms)) both; }
:is(.play.land, .play2) .card .fx2-full .dive > .swan { animation-direction: reverse; }
:is(.play.land, .play2) .card .fx2-full .swing { animation: ca-swing 1.4s linear calc(450ms + var(--at, 0ms) - var(--el, 0ms)) both; }
:is(.play.land, .play2) .card .fx2-full .hit { transform-origin: 50% 50%; animation: ca-hit 1.4s linear calc(450ms + var(--at, 0ms) - var(--el, 0ms)) both; }
:is(.play.land, .play2) .card .fx2-full .show { animation: ca-show .35s ease-out calc(450ms + var(--at, 0ms) - var(--el, 0ms)) both; }
.card .fx2-full .zap { opacity: 0; }
:is(.play.land, .play2) .card .fx2-full .zap { animation: ca-zap 1.3s step-end calc(450ms + var(--at, 0ms) + var(--d, 0ms) - var(--el, 0ms)) both; }
:is(.play.land, .play2) .card .fx2-full .glow { animation: ca-glow 1.8s ease-in-out calc(450ms + var(--at, 0ms) - var(--el, 0ms)) both; }
.card .fx2-full :is(.batswing) { transform-box: view-box; transform-origin: 32px 37px; } .card .fx2-full :is(.boom, .opened) { opacity: 0; }
:is(.play.land, .play2) .card .fx2-full .rip { animation: ca-rip 1.7s ease-in-out calc(450ms + var(--at, 0ms) - var(--el, 0ms)) both; }
:is(.play.land, .play2) .card .fx2-full .batswing { animation: ca-bat 1.2s ease-in-out calc(450ms + var(--at, 0ms) - var(--el, 0ms)) both; }
:is(.play.land, .play2) .card .fx2-full .homer { animation: ca-homer 1.2s linear calc(450ms + var(--at, 0ms) - var(--el, 0ms)) both; }
:is(.play.land, .play2) .card .fx2-full .boom { animation: ca-boom .6s ease-out calc(450ms + var(--at, 0ms) - var(--el, 0ms)) both; }
:is(.play.land, .play2) .card .fx2-full .closed { animation: ca-off 2.4s linear calc(600ms - var(--el, 0ms)) both; }
:is(.play.land, .play2) .card .fx2-full .opened { animation: ca-on 2.4s linear calc(600ms - var(--el, 0ms)) both; }
:is(.play.land, .play2) .card .fx2-full .popoff { animation: ca-popoff 1.7s ease-out calc(450ms + var(--at, 0ms) - var(--el, 0ms)) both; }
:is(.play.land, .play2) .card .fx2-full .chaos { animation: ca-chaos 1.6s cubic-bezier(.3,.6,.4,1) calc(450ms + var(--at, 0ms) - var(--el, 0ms)) both; }
.card .fx2-full .spray, .card .fx2-full .chaos.gone { opacity: 0; }
:is(.play.land, .play2) .card .fx2-full .chaos.gone { animation-name: ca-gone; }
:is(.play.land, .play2) .card .fx2-full .spray { animation: ca-spray .7s ease-out calc(450ms + var(--at, 0ms) - var(--el, 0ms)) 3 both; }
:is(.play.land, .play2) .card .fx2-full .scribble { animation: ca-scrib .2s linear calc(800ms + var(--at, 0ms) - var(--el, 0ms)) 8 both; }
:is(.play.land, .play2) .card .fx2-full .wave { animation: ca-wave .55s ease-in-out calc(450ms + var(--at, 0ms) - var(--el, 0ms)) 5 both; }
@keyframes ca-rip { 0%, 100% { transform: none; } 8%, 22% { transform: translateY(-.6px); } 15% { transform: translateY(.4px); } 40%, 72% { transform: translate(var(--dx), -3px) rotate(var(--r)); } }
@keyframes ca-bat { 0% { transform: rotate(80deg) scale(0); opacity: 0; } 15% { transform: rotate(80deg); opacity: 1; } 38% { transform: rotate(95deg); } 50% { transform: none; } 62%, 100% { transform: rotate(-35deg); } }
@keyframes ca-homer { 0% { transform: translate(9px, -5.4px) scale(.7); opacity: 0; } 10% { opacity: 1; } 50% { transform: none; } 90% { opacity: 1; } 100% { transform: translate(12px, -36px) scale(.3); opacity: 0; } }
@keyframes ca-boom { 0% { transform: scale(.2); opacity: 1; } 40% { transform: scale(1.25); opacity: 1; } 100% { transform: scale(1.1); opacity: 0; } }
@keyframes ca-on { 0%, 8% { opacity: 0; } 9%, 82% { opacity: 1; } 83%, 100% { opacity: 0; } }
@keyframes ca-off { 0%, 8% { opacity: 1; } 9%, 82% { opacity: 0; } 83%, 100% { opacity: 1; } }
@keyframes ca-popoff { 0%, 30% { transform: none; opacity: 1; } 60% { transform: translate(var(--dx), var(--dy)) rotate(200deg); opacity: 1; } 75% { opacity: 0; } 99% { transform: translate(var(--dx), var(--dy)); opacity: 0; } 100% { transform: none; opacity: 1; } }
@keyframes ca-chaos { 0% { transform: translate(var(--x1), var(--y1)) rotate(var(--r)); opacity: 0; } 6% { opacity: 1; } 30% { transform: translate(var(--x2), var(--y2)) rotate(calc(var(--r) * -.6)); } 60% { transform: translate(var(--x3), var(--y3)) rotate(calc(var(--r) * .3)); } 85% { transform: translate(1px, -1px) rotate(-12deg); } 100% { transform: none; } }
@keyframes ca-gone { 0% { transform: translate(var(--x1), var(--y1)) rotate(var(--r)); opacity: 0; } 6% { opacity: 1; } 30% { transform: translate(var(--x2), var(--y2)) rotate(calc(var(--r) * -.6)); } 60% { transform: translate(var(--x3), var(--y3)) rotate(calc(var(--r) * .3)); opacity: 1; } 100% { transform: translate(calc(var(--x1) * 1.6), calc(var(--y1) * 1.6)) rotate(var(--r)); opacity: 0; } }
@keyframes ca-spray { 0% { transform: translateY(2px) scale(.3); opacity: 0; } 30% { opacity: 1; } 100% { transform: translateY(-4px) scale(1.2); opacity: 0; } }
@keyframes ca-scrib { 0%, 100% { transform: none; } 25% { transform: translate(1px, -.6px) rotate(5deg); } 50% { transform: translate(2px, .4px); } 75% { transform: translate(1px, -.3px) rotate(-4deg); } }
@keyframes ca-wave { 0%, 100% { transform: none; } 50% { transform: translate(-4.5px, -1.6px) scaleY(1.25); } }
@keyframes ca-zap { 0% { opacity: 0; } 8% { opacity: 1; } 16% { opacity: 0; } 26% { opacity: 1; } 40% { opacity: 0; } 50% { opacity: 1; } 78% { opacity: 1; } 100% { opacity: 0; } }
@keyframes ca-glow { 0%, 100% { filter: none; } 35%, 65% { filter: brightness(1.3) saturate(1.8) drop-shadow(0 0 2.5px #5cc8ff) drop-shadow(0 0 1px #bfe9ff); } }
@keyframes ca-spin { to { transform: rotate(360deg); } }
@keyframes ca-rb { from { transform: translate(-28px, -40px); } to { transform: none; } }
@keyframes ca-sh { 0% { transform: translate(-60px, -84px); } 60%, 100% { transform: translate(60px, 84px); } }
@keyframes ca-puff { 0% { transform: scale(.2); opacity: 0; } 55% { transform: scale(1.18); opacity: 1; } 100% { transform: none; } }
@keyframes ca-spill { 0% { transform: translate(var(--dx), var(--dy)) scale(.3) rotate(-120deg); opacity: 0; } 20% { opacity: 1; } 100% { transform: none; } }
@keyframes ca-wisp { 0% { transform: translateY(4px); opacity: 0; } 30% { opacity: 1; } 100% { transform: translateY(-7px); opacity: 0; } }
@keyframes ca-steam { 0% { transform: translateY(6px) scale(.2); opacity: 0; } 40% { opacity: 1; } 100% { transform: none; } }
@keyframes ca-ripple { to { transform: scale(1.7424); } }
@keyframes ca-whirl { from { transform: rotate(-540deg) scale(.4); } to { transform: none; } }
@keyframes ca-twinkle { 0% { transform: scale(0) rotate(-90deg); opacity: 0; } 60% { transform: scale(1.5); opacity: 1; } 100% { transform: none; } }
@keyframes ca-fly { 0% { transform: translate(var(--dx), var(--dy)); opacity: 0; } 10% { opacity: 1; } 35% { transform: none; } 45% { transform: rotate(4deg); } 55% { transform: rotate(-3deg); } 65% { transform: rotate(2deg); } 78% { transform: rotate(-1deg); } 100% { transform: none; } }
/* The diver: standing on the board (hips at 20.4,13.9), a crouch, the spring, over the top turning, hands into the
   water at 64% (the splash's --at), then on in to the hips (rest). The hips move by translate, the body turns about
   them. The swan pose (arms out) flies until 50%, then the entry pose (arms together) takes over: ca-swap, and the
   same reversed for the swan. */
@keyframes ca-dive { 0% { transform: translate(-14.6px, -24.5px) rotate(-180deg); animation-timing-function: ease-in-out; }
  12% { transform: translate(-14.6px, -23.3px) rotate(-174deg); animation-timing-function: cubic-bezier(.2,.8,.4,1); }
  22% { transform: translate(-12px, -29.4px) rotate(-164deg); animation-timing-function: ease-out; }
  32% { transform: translate(-7.6px, -32px) rotate(-125deg); animation-timing-function: ease-in; }
  44% { transform: translate(-3.6px, -28.4px) rotate(-60deg); }
  54% { transform: translate(-.8px, -20.4px) rotate(-14deg); }
  64% { transform: translate(0, -9.4px); animation-timing-function: cubic-bezier(.2,.7,.3,1); } 100% { transform: none; } }
@keyframes ca-swap { 0% { opacity: 0; } 50%, 100% { opacity: 1; } }
/* The bat about the hands: cocked up, loaded a little further back, the swing to contact at 40% (the ball's), a
   follow-through past it, and back to the contact pose it rests in. */
@keyframes ca-swing { 0% { transform: rotate(-120deg); animation-timing-function: ease-in-out; } 26% { transform: rotate(-132deg); animation-timing-function: cubic-bezier(.55,0,1,.7); }
  40% { transform: none; animation-timing-function: ease-out; } 50% { transform: rotate(24deg); animation-timing-function: ease-in-out; } 78%, 100% { transform: none; } }
/* The ball: pitched in from the right, met by the bat at 40%, then off it toward the corner, spinning. */
@keyframes ca-hit { 0% { transform: translate(7.4px, 23.8px) scale(.7); opacity: 0; } 8% { opacity: 1; }
  40% { transform: translate(-9px, 27px) rotate(-200deg) scale(.9); animation-timing-function: cubic-bezier(.15,.75,.35,1); } 64%, 100% { transform: none; opacity: 1; } }
@keyframes ca-show { from { opacity: 0; } }
/* The inner-tube ball: in the hand (pulled back a little), along the dotted lob, growing as it nears, into the water
   at 66% (the splash's --at), then a bob. */
@keyframes ca-toss { 0% { transform: translate(6px, -32.4px) scale(.35); } 15% { transform: translate(5.4px, -33.4px) scale(.35); animation-timing-function: ease-out; }
  30% { transform: translate(8.9px, -28px) scale(.45); } 42% { transform: translate(9.5px, -22.3px) scale(.55); animation-timing-function: ease-in; }
  52% { transform: translate(8.1px, -15.2px) scale(.7); } 60% { transform: translate(4.8px, -6.8px) scale(.85); }
  66% { transform: none; animation-timing-function: ease-out; } 76% { transform: translate(0, 1.2px) scale(1.04, .94); animation-timing-function: ease-in-out; } 88% { transform: translate(0, -.6px); } 100% { transform: none; } }
/* The chameleon's fly darts about until the tongue gets there; the tongue lashes out from the mouth, reaching the fly
   at 40%, and settles. */
@keyframes ca-buzz { 25% { transform: translate(1.2px, -.8px) rotate(8deg); } 50% { transform: translate(-.6px, .6px); } 75% { transform: translate(.8px, .9px) rotate(-6deg); } }
@keyframes ca-lash { 0% { transform: scale(.05); opacity: 0; } 8% { opacity: 1; animation-timing-function: cubic-bezier(.3,.9,.5,1); } 40% { transform: none; } 55% { transform: scale(1.04); } 75% { transform: scale(.98); } 100% { transform: none; } }
/* The volcano shakes before it blows. */
@keyframes ca-rumble { 25% { transform: translate(.5px, 0); } 75% { transform: translate(-.5px, .2px); } }
/* The javelin, about its tip: held back over the shoulder (0-22%, pulled further back), let go at 28% (the thrower's
   pose changes then: ca-swap, shifted so its 50% falls there), over the top, stuck in at 66% (the dust's --at),
   then it quivers. */
@keyframes ca-lob { 0% { transform: translate(-9.7px, -32.4px) rotate(-101.3deg); animation-timing-function: ease-in-out; }
  22% { transform: translate(-11.2px, -32.45px) rotate(-103.3deg); animation-timing-function: cubic-bezier(.5,0,.9,.5); }
  28% { transform: translate(-.15px, -36.2px) rotate(-108.3deg); animation-timing-function: ease-out; }
  40% { transform: translate(3.9px, -34.5px) rotate(-66.3deg); animation-timing-function: ease-in; }
  56% { transform: translate(1.96px, -18.6px) rotate(-21.3deg); animation-timing-function: ease-in; }
  66% { transform: none; } 72% { transform: rotate(6deg); } 78% { transform: rotate(-4deg); } 84% { transform: rotate(2.5deg); } 90% { transform: rotate(-1deg); } 100% { transform: none; } }
@media (prefers-reduced-motion: reduce) { .card .ca-rays, .card .ca-rings, .card .ca-holo * { animation: none !important; } }
`;
