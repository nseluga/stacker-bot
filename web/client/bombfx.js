// Full-screen bomb animations, in every view. "nuke": a bomb drops onto the table, flash, shockwave,
// mushroom cloud. "flip": whoever was winning the trick flips the table away and its cards rain onto the ground.
// "crack": the bomb slams down, the table cracks from the middle (and the BOMB! over it splits along a crack of its own),
// hangs there a beat, then falls apart out of frame.
// "coconut": a coconut drops onto the pile, cracks round the middle and falls open: dry, no splash.
// "milk" is milkfx.js: it leaves a puddle on the table itself.
// They run in an overlay outside #screen with the Web Animations API, so a re-render of the table mid-way can't cut
// them short; the real table is only hidden (html.fx-table-gone) while its stand-in is in the air.
import { C, F, FE, P, g, line } from "./avatars.js";
import { cardSvg } from "./cards-svg.js";
import { RANK_NAMES, rankOf } from "/engine/cards.js";

// The ones a bomb can play: Locker items (cosmetics.js BOMBS, "bomb:<kind>"), the bomber's pick. "flip" is benched,
// not deleted: bombFx("flip", …) still works (?bombfx=flip).
export const BOMB_FX = ["nuke", "crack", "milk", "coconut"];
const INK = "#2e2c33";
const NUKE = `<svg viewBox="0 0 40 80" aria-hidden="true"><g stroke="${INK}" stroke-width="2" stroke-linejoin="round">
  <path d="M8 52L1 70L11 64ZM32 52L39 70L29 64ZM16 64L20 78L24 64Z" fill="#c9392f"/>
  <path d="M20 4C30 4 32 20 32 40C32 56 27 66 20 66C13 66 8 56 8 40C8 20 10 4 20 4Z" fill="#6b7a45"/></g>
  <circle cx="20" cy="36" r="8.5" fill="#ffd23f"/><g fill="${INK}"><path d="M20 36L15.5 28.2A9 9 0 0 1 24.5 28.2Z"/>
  <path d="M20 36L15.5 28.2A9 9 0 0 1 24.5 28.2Z" transform="rotate(120 20 36)"/><path d="M20 36L15.5 28.2A9 9 0 0 1 24.5 28.2Z" transform="rotate(240 20 36)"/></g>
  <circle cx="20" cy="36" r="2.2" fill="#ffd23f" stroke="${INK}" stroke-width="1"/></svg>`;
// The mushroom cloud: stacked puffs, dark at the back and lit orange from inside, roughened by a noise filter so it
// reads as thick smoke. rank: the bomb's rank ("4", "J", ...), burning in the cap.
const puffs = (list, fill) => list.map(([x, y, r]) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}"/>`).join("");
const cloudSvg = (rank) => `<svg viewBox="0 0 220 250" aria-hidden="true"><defs>
  <filter id="nk-smoke" x="-15%" y="-15%" width="130%" height="130%"><feTurbulence type="fractalNoise" baseFrequency=".045" numOctaves="3" seed="4"/>
    <feDisplacementMap in="SourceGraphic" scale="16" xChannelSelector="R" yChannelSelector="G"/></filter>
  <filter id="nk-ember" x="-30%" y="-30%" width="160%" height="160%"><feTurbulence type="fractalNoise" baseFrequency=".09" numOctaves="2" seed="9"/>
    <feDisplacementMap in="SourceGraphic" scale="5" xChannelSelector="R" yChannelSelector="G" result="d"/>
    <feGaussianBlur in="d" stdDeviation="3" result="glow"/><feMerge><feMergeNode in="glow"/><feMergeNode in="d"/></feMerge></filter>
  <radialGradient id="nk-fire" cx="50%" cy="70%" r="55%"><stop offset="0" stop-color="#ffe08a"/><stop offset=".4" stop-color="#ff8a3d"/><stop offset="1" stop-color="#b8442a" stop-opacity="0"/></radialGradient></defs>
  <g class="base" filter="url(#nk-smoke)">${puffs([[40, 232, 26], [75, 238, 24], [110, 240, 26], [145, 238, 24], [180, 232, 26], [60, 222, 20], [160, 222, 20]], "#6e5f58")}</g>
  <g class="stem" filter="url(#nk-smoke)">${puffs([[102, 205, 15], [118, 200, 15], [104, 180, 14], [116, 172, 14], [106, 154, 13], [114, 146, 13], [108, 128, 13], [112, 118, 13]], "#7d6b62")}</g>
  <g class="collar" filter="url(#nk-smoke)">${puffs([[80, 150, 13], [140, 150, 13], [95, 146, 12], [125, 146, 12], [110, 152, 12]], "#8f7c72")}</g>
  <g class="cap"><g filter="url(#nk-smoke)">
    ${puffs([[110, 70, 56], [60, 88, 36], [160, 88, 36], [78, 52, 34], [142, 50, 34], [110, 30, 30], [44, 104, 22], [176, 104, 22]], "#5d4f4a")}
    <ellipse cx="110" cy="92" rx="70" ry="30" fill="url(#nk-fire)"/>
    ${puffs([[86, 40, 20], [130, 36, 22], [110, 22, 18], [64, 66, 18], [156, 64, 18]], "#9c8a80")}
    ${puffs([[70, 110, 20], [150, 110, 20], [110, 116, 22], [90, 118, 16], [130, 118, 16]], "#4c403c")}</g>
  <text x="110" y="${rank.length > 1 ? 96 : 100}" text-anchor="middle" font-family="Impact, 'Arial Black', sans-serif" font-weight="900"
    font-size="${rank.length > 1 ? 58 : 72}" fill="#ffcf6b" stroke="#7a2a12" stroke-width="2.5" paint-order="stroke" filter="url(#nk-ember)">${rank}</text></g></svg>`;

// Coconut: the whole shell in two halves (cl, cr), the crack (ck), the two opened halves (bl, br) and flying bits (mb);
// camera.css "coconut bomb" moves them.
const svg = (vb, inner, attr = "") => `<svg viewBox="${vb}" ${attr}>${inner}</svg>`;
const SHELL = "#7b4a2a", EDGE = "M4 30L9 34L14 30L20 35L26 29L32 35L38 30L44 35L50 29L55 34L60 30";
const half = (s) => P("M4 30A28 28 0 0 1 60 30L55 34L50 29L44 35L38 30L32 35L26 29L20 35L14 30L9 34Z", SHELL, 2.4) + line("M14 22q4-8 12-11M34 9q8 1 13 7M20 26l3-4M42 25l4 1", 1.8, "#b57a48", 0.8) + (s ? [[25, 17], [33, 15], [29, 22]].map(([x, y]) => FE(x, y, 2, 2.4, "#2f1809")).join("") : "");
// an opened half, facing us: husk, a thin rim of flesh, and a dry tan hollow
const bowl = C(32, 32, 27, SHELL, 2.4) + line("M9 25q1-6 6-11M55 40q-2 7-8 11", 1.8, "#b57a48", 0.8) + P("M32 11L37 13.4L43 12.6L46 17.6L51 20.6L50.4 26.6L53 32L50.4 37.4L51 43.4L46 46.4L43 51.4L37 50.6L32 53L27 50.6L21 51.4L18 46.4L13 43.4L13.6 37.4L11 32L13.6 26.6L13 20.6L18 17.6L21 12.6L27 13.4Z", "#f0dcb0", 1.4, "#4a2813") + C(32, 32, 15.6, "#c39a68", 1.2, "#8f6a3e") + F("M17.6 27A15 15 0 0 1 46.4 27A17 13 0 0 0 17.6 27Z", "#8f6a3e", 0.75);
export const cocoIcon = svg("0 0 64 64", g(half(1), "translate(-5 -3) rotate(-18 32 30) scale(.84)") + g(bowl, "translate(21 23) scale(.62)") + [[8, 44, 20], [15, 53, 70], [57, 17, 40]].map(([x, y, r]) => g(F("M0 -3L3 2L-3 2.6Z", SHELL), `translate(${x} ${y}) rotate(${r})`)).join(""), `aria-hidden="true"`);
const COCO = `<span class="cl">${svg("0 0 64 64", g(half(1), "translate(3.4 0) rotate(-90 32 32)"))}</span><span class="cr">${svg("0 0 64 64", g(half(0), "translate(-3.4 0) rotate(90 32 32)"))}</span><span class="ck">${svg("0 0 64 64", g(line(EDGE, 2.6, "#1f0f06"), "rotate(90 32 32)"))}</span><span class="bl">${svg("0 0 64 64", bowl)}</span><span class="br">${svg("0 0 64 64", bowl)}</span>${Array.from({ length: 14 }, (_, k) => `<i class="mb" style="--a:${k * 25.7}deg;--r:${80 + (k % 4) * 24}px;--z:${8 + (k % 3) * 5}px"></i>`).join("")}`;

// The cloud grows from the table: the base rolls out along the felt and stays there, the stem builds upward puff by
// puff, the collar rings out, and the cap starts low and small, rises up the stem and spreads, its puffs churning
// (up the middle, down the sides, like a real one). T: the cloud's life, ms; it holds solid, then thins out at the end.
function billow(cloud, T) {
  const svg = cloud.querySelector("svg"), at = (e) => [+e.getAttribute("cx"), +e.getAttribute("cy")];
  const go = (e, frames, opts = {}) => e.animate(frames, { duration: T, fill: "both", ...opts });
  svg.querySelectorAll(".base circle").forEach((c) => {
    const dx = (at(c)[0] - 110) * 0.4;
    go(c, [{ transform: `translate(${-dx}px, 0) scale(.2)`, easing: "cubic-bezier(.2, .8, .3, 1)" }, { transform: "none", offset: 0.15 }, { transform: `translate(${dx * 0.7}px, 0) scale(1.2, 1.1)` }]);
  });
  svg.querySelectorAll(".stem circle").forEach((c, k) => {
    const t = 0.04 + k * 0.03, drop = 232 - at(c)[1];
    go(c, [{ transform: `translate(0, ${drop}px) scale(.4)`, opacity: 0 }, { transform: `translate(0, ${drop}px) scale(.4)`, opacity: 0, offset: t, easing: "ease-out" },
      { transform: "none", opacity: 1, offset: t + 0.12 }, { transform: `translate(${k % 2 ? 2 : -2}px, -2px) scale(1.06)`, opacity: 1 }]);
  });
  go(svg.querySelector(".collar"), [{ transform: "scale(0)", opacity: 0 }, { transform: "scale(0)", opacity: 0, offset: 0.2, easing: "ease-out" },
    { transform: "scale(.9)", opacity: 1, offset: 0.36 }, { transform: "scale(1.3, 1.12)", opacity: 1 }]);
  go(svg.querySelector(".cap"), [
    { transform: "translate(0, 150px) scale(.2)", easing: "ease-out" },
    { transform: "translate(0, 60px) scale(.6)", offset: 0.22, easing: "ease-in-out" },
    { transform: "translate(0, 10px) scale(.92)", offset: 0.5 },
    { transform: "none", offset: 0.75 },
    { transform: "translate(0, -4px) scale(1.06)" }]);
  svg.querySelectorAll(".cap circle").forEach((c) => {
    const side = at(c)[0] < 110 ? -1 : 1, R = 4 + Math.random() * 3;
    const loop = [0, 1, 2, 3, 4].map((q) => { const a = (q / 4) * 2 * Math.PI; return { transform: `translate(${side * R * Math.sin(a)}px, ${-R * Math.cos(a)}px)` }; });
    c.animate(loop, { duration: 1100 + Math.random() * 500, iterations: Infinity, delay: -Math.random() * 1500 });
  });
  cloud.animate([{ opacity: 1 }, { opacity: 1, offset: 0.82 }, { opacity: 0 }], { duration: T, fill: "forwards" });
}

const make = (parent, cls, html = "", style = {}) => {
  const e = document.createElement("div");
  e.className = cls;
  e.innerHTML = html;
  Object.assign(e.style, style);
  parent.append(e);
  return e;
};
export const shake = (strength, ms) => document.getElementById("screen")?.animate(
  [0, 1, 2, 3, 4, 5, 6].map((k) => ({ translate: k === 6 ? "0 0" : `${(k % 2 ? -1 : 1) * strength * (1 - k / 7)}px ${(k % 3 - 1) * strength * 0.6}px` })),
  { duration: ms, easing: "linear" });

// The shatter's BOMB!: it pops in, a jagged crack runs through it (with a couple of short branches), its two halves
// pull apart along the crack, then the bottom half drops with the table and the top half fades.
function crackedBang(layer, top) { // top: px, the word's top edge (on the table, above the slammed bomb)
  const n = 7, line = Array.from({ length: n + 1 }, (_, k) => [-2 + (104 * k) / n, 44 + Math.random() * 16]);
  const pts = (ps) => ps.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
  const pct = (ps) => ps.map(([x, y]) => `${x.toFixed(1)}% ${y.toFixed(1)}%`).join(", ");
  const upper = `polygon(-5% -50%, 105% -50%, ${pct([...line].reverse())})`, bot = `polygon(${pct(line)}, 105% 150%, -5% 150%)`;
  const branches = [2, 5].map((k) => {
    const [x, y] = line[k], up = Math.random() < 0.5 ? -1 : 1;
    return [[x, y], [x + 3 + Math.random() * 4, y + up * (10 + Math.random() * 6)], [x + 1 + Math.random() * 8, y + up * (22 + Math.random() * 8)]];
  });
  const word = make(layer, "bang cracked", `<span class="bw"><span class="half" style="clip-path:${upper}">BOMB!</span>` +
    `<span class="half" style="clip-path:${bot}">BOMB!</span><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">` +
    [line, ...branches].map((l) => `<polyline points="${pts(l)}" pathLength="1"/>`).join("") + "</svg></span>", { top: `${top}px` });
  word.animate([{ transform: "scale(.3) rotate(6deg)", opacity: 0 }, { transform: "scale(1.1) rotate(3deg)", opacity: 1, offset: 0.08 },
    { transform: "scale(1) rotate(3deg)", opacity: 1, offset: 0.85 }, { transform: "scale(1) rotate(3deg)", opacity: 0 }], { duration: 2200, fill: "forwards" });
  word.querySelectorAll("polyline").forEach((l, k) => l.animate([{ strokeDashoffset: 1 }, { strokeDashoffset: 0 }],
    { duration: k ? 160 : 260, delay: k ? 330 : 160, easing: "ease-out", fill: "both" }));
  const [a, b] = word.querySelectorAll(".half"), svg = word.querySelector("svg");
  const apart = { duration: 220, delay: 420, easing: "cubic-bezier(.2, .9, .3, 1.3)", fill: "forwards" };
  a.animate([{ transform: "none" }, { transform: "translate(-4px, -5px) rotate(-2.5deg)" }], apart);
  b.animate([{ transform: "none" }, { transform: "translate(4px, 5px) rotate(2deg)" }], apart);
  svg.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 200, delay: 640, fill: "forwards" }); // the gap shows the crack from here
  b.animate([{ transform: "translate(4px, 5px) rotate(2deg)" }, { transform: "translate(26px, 220px) rotate(16deg)", opacity: 0 }],
    { duration: 800, delay: 1150, easing: "cubic-bezier(.55, 0, 1, .45)", fill: "forwards" });
}

// kind: "nuke", "flip" or "crack". ring: the table's .ring. nuke and crack: cards, the bomb (its rank goes in the cloud;
// it's what slams down). flip: seatEl, the .pod of whoever was winning the trick (they throw the table away from them),
// and cards, every card played this trick.
export function bombFx(kind, { ring, seatEl = null, cards = [] }) {
  const disc = ring?.querySelector(".disc");
  if (!disc || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const r = disc.getBoundingClientRect(), cx = r.left + r.width / 2, cy = r.top + r.height / 2;
  const layer = make(document.body, `bombfx ${kind}`, "", { perspectiveOrigin: `${cx}px ${cy}px` });
  const later = (ms, f) => setTimeout(f, ms);
  if (kind === "nuke") {
    const bomb = make(layer, "nuke", NUKE, { left: `${cx}px`, top: `${cy}px` });
    bomb.animate([{ transform: `translate(-50%, ${-cy - 160}px) rotate(172deg)` }, { transform: "translate(-50%, -60%) rotate(184deg)" }],
      { duration: 700, easing: "cubic-bezier(.55, 0, 1, .9)", fill: "forwards" });
    later(700, () => {
      bomb.remove();
      make(layer, "flash", "", { "--x": `${cx}px`, "--y": `${cy}px` }).animate([{ opacity: 0 }, { opacity: 1, offset: 0.12 }, { opacity: 0 }], { duration: 650, fill: "forwards" });
      const wave = make(layer, "wave", "", { left: `${cx}px`, top: `${cy}px` });
      wave.animate([{ transform: "scale(.2)", opacity: 1 }, { transform: "scale(16)", opacity: 0 }], { duration: 900, easing: "cubic-bezier(.2, .7, .3, 1)", fill: "forwards" });
      const rank = cards.length ? RANK_NAMES[rankOf(cards[0])] : "";
      // Sized to the room above the table, so the cap (and the rank in it) stays on screen at its biggest. Its bottom
      // sits on the table and stays there.
      const base = cy + r.height * 0.12, h = Math.max(150, (base - 30) / 1.06);
      const w = Math.min(440, innerWidth * 0.62, (h * 220) / 250);
      billow(make(layer, "cloud", cloudSvg(rank), { left: `${cx}px`, top: `${base}px`, width: `${w}px` }), 3400);
      make(layer, "bang low", "BOMB!").animate([{ transform: "scale(.2) rotate(-10deg)", opacity: 0 }, { transform: "scale(1.15) rotate(-4deg)", opacity: 1, offset: 0.15 },
        { transform: "scale(1) rotate(-4deg)", opacity: 1, offset: 0.75 }, { transform: "scale(1.05) rotate(-4deg)", opacity: 0 }], { duration: 1500, fill: "forwards" });
      shake(14, 650);
    });
    later(4200, () => layer.remove());
    return;
  }
  if (kind === "coconut") { // it lands at .52 s and falls open at 1.14 s; all in camera.css
    make(layer, "coco", COCO, { left: `${cx}px`, top: `${cy}px`, scale: Math.max(0.9, Math.min(1.8, r.width / 300)).toFixed(2) });
    later(520, () => shake(8, 300));
    later(1140, () => shake(4, 200));
    later(2700, () => layer.remove());
    return;
  }
  const cs = getComputedStyle(disc);
  const tableStyle = { background: cs.background, borderColor: cs.borderTopColor, borderStyle: "solid", borderWidth: `${Math.max(4, parseFloat(cs.borderTopWidth) * 0.8)}px` };
  const box = { left: `${r.left}px`, top: `${r.top}px`, width: `${r.width}px`, height: `${r.height}px` };
  if (kind === "crack") {
    // Cracks run from near the middle out past the rim, each with two kinks; neighbouring cracks bound a piece. All in
    // % of the table's box, so they follow its (tilted) oval.
    const N = 7, P = (a, rho) => [50 + rho * Math.cos(a), 50 + rho * Math.sin(a)], jit = () => (Math.random() - 0.5) * 0.3;
    const mid = [50 + (Math.random() - 0.5) * 8, 50 + (Math.random() - 0.5) * 8], a0 = Math.random() * 2 * Math.PI;
    const angles = Array.from({ length: N }, (_, k) => a0 + (k + (Math.random() - 0.5) * 0.5) * ((2 * Math.PI) / N));
    const cracks = angles.map((a) => [mid, P(a + jit(), 15 + Math.random() * 6), P(a + jit(), 32 + Math.random() * 7), P(a, 62)]);
    const pct = (pts) => pts.map(([x, y]) => `${x.toFixed(1)}% ${y.toFixed(1)}%`).join(", ");
    const pieces = angles.map((a, k) => {
      const b = (k + 1) % N, a1 = angles[b] + (b === 0 ? 2 * Math.PI : 0), am = (a + a1) / 2;
      const rim = [1, 2, 3].map((j) => P(a + ((a1 - a) * j) / 4, 75));
      const [ox, oy] = P(am, 26); // about the piece's middle: it tumbles around that
      const pc = make(layer, "pc", "", { ...box, transformOrigin: `${ox}% ${oy}%` });
      make(pc, "piece", "", { ...tableStyle, clipPath: `polygon(${pct([...cracks[k], ...rim, ...[...cracks[b]].reverse()])})` });
      return { pc, dir: Math.cos(am), down: Math.sin(am) };
    });
    document.documentElement.classList.add("fx-table-gone");
    const lines = make(layer, "cracks", `<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">${cracks.map((c) =>
      `<polyline points="${c.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ")}" pathLength="1"/>`).join("")}</svg>`, box);
    const slam = make(layer, "slam", cards.map((id) => cardSvg(id)).join(""), { left: `${cx}px`, top: `${cy}px` });
    slam.animate([{ transform: "translate(-50%, -50%) translateY(-90px) scale(1.7)", opacity: 0 }, { transform: "translate(-50%, -50%) scale(1)", opacity: 1 }],
      { duration: 200, easing: "cubic-bezier(.6, 0, 1, .8)", fill: "both" });
    later(200, () => {
      shake(10, 450);
      lines.querySelectorAll("polyline").forEach((l, k) => l.animate([{ strokeDashoffset: 1 }, { strokeDashoffset: 0 }], { duration: 320, delay: k * 30, easing: "ease-out", fill: "both" }));
      crackedBang(layer, r.top + r.height * 0.1);
    });
    // the beat: everything hangs there, trembling... then drops, piece by piece, cards last
    const drop = innerHeight - r.top + 220;
    pieces.forEach(({ pc, dir, down }, k) => {
      const delay = 1050 + k * 70 + Math.random() * 60, spin = (Math.random() - 0.5) * 80, dx = dir * (30 + Math.random() * 50);
      pc.animate([{ transform: "none" }, { transform: "translate(1.5px, 0)" }, { transform: "translate(-1.5px, 0)" }, { transform: "none" }], { duration: 120, delay: 800, iterations: 2 });
      pc.animate([
        { transform: "none", easing: "ease-out" },
        { transform: `translate(${dx * 0.15}px, ${-6 - down * 4}px) rotate(${spin * 0.08}deg)`, offset: 0.12, easing: "cubic-bezier(.55, 0, 1, .45)" },
        { transform: `translate(${dx}px, ${drop}px) rotate(${spin}deg)` },
      ], { duration: 950, delay, fill: "forwards" });
    });
    later(1000, () => lines.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 150, fill: "forwards" }));
    slam.animate([{ transform: "translate(-50%, -50%)" }, { transform: `translate(-50%, -50%) translateY(${drop}px) rotate(${(Math.random() - 0.5) * 60}deg)` }],
      { duration: 900, delay: 1350, easing: "cubic-bezier(.55, 0, 1, .45)", fill: "forwards" });
    later(2700, () => document.documentElement.classList.replace("fx-table-gone", "fx-table-back")); // a new table
    later(3300, () => { layer.remove(); document.documentElement.classList.remove("fx-table-back"); });
    return;
  }
  // flip: away from whoever was winning the trick (straight up if we can't find them)
  const s = seatEl?.getBoundingClientRect();
  let vx = s ? cx - (s.left + s.width / 2) : 0, vy = s ? cy - (s.top + s.height / 2) : -1;
  const len = Math.hypot(vx, vy) || 1;
  vx /= len; vy /= len;
  const table = make(layer, "fliptable", "", { ...box, ...tableStyle });
  document.documentElement.classList.add("fx-table-gone");
  seatEl?.querySelector(".face")?.animate([{ transform: "none" }, { transform: `translate(${vx * 10}px, -16px) scale(1.25) rotate(${vx > 0 ? 10 : -10}deg)`, offset: 0.3 }, { transform: "none" }],
    { duration: 800, easing: "ease-out" });
  const axis = `${-vy}, ${vx}, 0`;
  table.animate([
    { transform: "none" },
    { transform: `translate(${vx * 20}px, ${vy * 20 - 50}px) rotate3d(${axis}, 75deg)`, offset: 0.25 },
    { transform: `translate(${vx * innerWidth * 1.2}px, ${vy * innerHeight * 1.3 - 120}px) rotate3d(${axis}, 280deg) rotate(${vx * 120}deg)` }, // off screen
  ], { duration: 1150, delay: 180, easing: "cubic-bezier(.4, 0, .9, .7)", fill: "forwards" });
  make(layer, "bang flipsays", "(╯°□°)╯︵ ┻━┻").animate([{ transform: "scale(.4)", opacity: 0 }, { transform: "scale(1.08)", opacity: 1, offset: 0.15 },
    { transform: "scale(1)", opacity: 1, offset: 0.75 }, { transform: "scale(1)", opacity: 0 }], { duration: 1800, fill: "forwards" });
  shake(7, 400);
  // the cards played this trick, up off the table and down onto the floor
  const flyers = cards.map((id, k) => {
    const c = make(layer, "fxcard", cardSvg(id), { left: `${cx + (Math.random() - 0.5) * r.width * 0.5}px`, top: `${cy + (Math.random() - 0.5) * r.height * 0.4}px` });
    const dx = (Math.random() - 0.5) * innerWidth * 0.95 + vx * 140, h = 120 + Math.random() * 240;
    const ground = innerHeight - 40 - Math.random() * 120 - cy, rot = (Math.random() - 0.5) * 1000;
    const at = (x, y, a) => `translate(-50%, -50%) translate(${x}px, ${y}px) rotate(${a}deg)`;
    c.animate([
      { transform: at(0, 0, 0), easing: "cubic-bezier(.2, .8, .4, 1)" },
      { transform: at(dx * 0.45, -h, rot * 0.5), offset: 0.36, easing: "cubic-bezier(.55, 0, .95, .55)" },
      { transform: at(dx, ground, rot), offset: 0.86, easing: "ease-out" },
      { transform: at(dx * 1.05, ground, rot + 10) },
    ], { duration: 1300 + Math.random() * 450, delay: 150 + k * 12 + Math.random() * 120, fill: "both" });
    return c;
  });
  later(2900, () => {
    flyers.forEach((c) => c.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 450, fill: "forwards" }));
    document.documentElement.classList.replace("fx-table-gone", "fx-table-back"); // the table is set back up
  });
  later(3500, () => { layer.remove(); document.documentElement.classList.remove("fx-table-back"); });
}
