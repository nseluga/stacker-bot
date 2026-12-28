// Avatars (camera views, profile, locker): busts on a 64×64 grid. A seat shows its player's look (sent by the server,
// see cosmetics.js); with none, the plain default; bots are the robot. Pure and shared, like render.js.
//
// A look's base is either "custom" (built from parts: skin, eyes, mouth, face, hair, outfit, hat, glasses, all drawn
// for the standard head, a circle at 32,29 r14) or a premade skin from AVATARS, which still takes a hat and glasses:
// those are moved and scaled onto the skin's own head (ANCHOR).
//
// Style: round friendly shapes, outlines in a dark shade of each fill (never black), a soft highlight and a shadow
// crescent on head and body, glossy eyes. No gradients or ids: many busts share a page (and card art embeds them), so
// shading is drawn as plain overlapping shapes.
import { DEFAULT_LOOK, hatAllowed } from "./cosmetics.js";

const INK = "#2e2c33"; // soft charcoal for the few neutral lines
const EYEC = "#2a1d18", MC = "#7a3f33", BR = "#5a3a2a"; // eye, mouth and brow ink: warm dark brown
// Colour math, so outlines and shades follow their fill. Colours are #rrggbb or #rgb.
const rgb = (c) => [1, 3, 5].map((i) => parseInt(c.length === 4 ? c[(i + 1) / 2].repeat(2) : c.slice(i, i + 2), 16));
export const mix = (a, b, t) => { const p = rgb(a), q = rgb(b); return "#" + p.map((v, i) => Math.round(v + (q[i] - v) * t).toString(16).padStart(2, "0")).join(""); };
const lite = (c, t = 0.45) => mix(c, "#ffffff", t);
export const dark = (c, t = 0.25) => mix(mix(c, "#000000", t * 0.75), "#8a2e4a", t * 0.35);
const ol = (c) => mix(c, "#1c0e1e", 0.6);
// Shapes: P path, C circle, E ellipse, R rect (filled + outlined); F, FE plain fills with optional opacity; line a stroke.
export const P = (d, f, w = 2, s = ol(f)) => `<path d="${d}" fill="${f}" stroke="${s}" stroke-width="${w}" stroke-linejoin="round" stroke-linecap="round"/>`;
export const C = (x, y, r, f, w = 2, s = ol(f)) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${f}" stroke="${s}" stroke-width="${w}"/>`;
export const E = (x, y, rx, ry, f, w = 2, s = ol(f), rot = 0) => `<ellipse cx="${x}" cy="${y}" rx="${rx}" ry="${ry}" fill="${f}" stroke="${s}" stroke-width="${w}"${rot ? ` transform="rotate(${rot} ${x} ${y})"` : ""}/>`;
export const R = (x, y, w, h, rx, f, sw = 2, s = ol(f)) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="${f}" stroke="${s}" stroke-width="${sw}" stroke-linejoin="round"/>`;
export const F = (d, f, o = 1) => `<path d="${d}" fill="${f}"${o < 1 ? ` opacity="${o}"` : ""}/>`;
export const FE = (x, y, rx, ry, f, o = 1, rot = 0) => `<ellipse cx="${x}" cy="${y}" rx="${rx}" ry="${ry}" fill="${f}"${o < 1 ? ` opacity="${o}"` : ""}${rot ? ` transform="rotate(${rot} ${x} ${y})"` : ""}/>`;
export const line = (d, w = 1.6, c = INK, o = 1) => `<path d="${d}" fill="none" stroke="${c}" stroke-width="${w}" stroke-linecap="round" stroke-linejoin="round"${o < 1 ? ` opacity="${o}"` : ""}/>`;
const outline = (d, s, w = 2) => `<path d="${d}" fill="none" stroke="${s}" stroke-width="${w}" stroke-linejoin="round"/>`;
const star = (x, y, r, fill, s = "") => {
  const p = Array.from({ length: 10 }, (_, i) => { const a = -Math.PI / 2 + (i * Math.PI) / 5, d = i % 2 ? r * 0.45 : r; return `${(x + d * Math.cos(a)).toFixed(2)} ${(y + d * Math.sin(a)).toFixed(2)}`; });
  return `<path d="M${p.join("L")}Z" fill="${fill}"${s ? ` stroke="${s}" stroke-width=".8" stroke-linejoin="round"` : ""}/>`;
};
const heart = (x, y, s, fill) => `<path d="M${x} ${y + s * 0.9}C${x - s * 1.6} ${y - s * 0.1} ${x - s * 0.9} ${y - s * 1.3} ${x} ${y - s * 0.4}C${x + s * 0.9} ${y - s * 1.3} ${x + s * 1.6} ${y - s * 0.1} ${x} ${y + s * 0.9}Z" fill="${fill}" stroke="#9a2a30" stroke-width=".6" stroke-linejoin="round"/>`;
const sparkle = (x, y, s, c = "#fff", o = 1) => F(`M${x} ${y - s}l${s * 0.28} ${s * 0.72} ${s * 0.72} ${s * 0.28}-${s * 0.72} ${s * 0.28}-${s * 0.28} ${s * 0.72}-${s * 0.28}-${s * 0.72}-${s * 0.72}-${s * 0.28} ${s * 0.72}-${s * 0.28}z`, c, o);
// A shadow crescent on the lower right of an ellipse (shade fill f), and the soft cheeks.
const crescent = (cx, cy, rx, ry, f, o = 1) => { const p = (a) => `${(cx + rx * Math.cos(a)).toFixed(1)} ${(cy + ry * Math.sin(a)).toFixed(1)}`; return F(`M${p(-0.1)}A${rx} ${ry} 0 0 1 ${p(2.2)}A${(rx * 1.45).toFixed(1)} ${(ry * 1.45).toFixed(1)} 0 0 0 ${p(-0.1)}Z`, f, o); };
const cheeks = (y, l = 18, r = 46, c = "#f28b9b") => [l, r].map((x) => FE(x, y, 3.2, 2, c, 0.5) + FE(x, y, 4.6, 3, c, 0.18)).join("");

// The shoulders. Fill, soft shadow on the right, a highlight on the left, then the outline on top.
// Flowers and leaves (season 2 items, the bloom aura): centre x y, radius r, turned rot degrees.
export const g = (inner, t) => `<g transform="${t}">${inner}</g>`;
const petals = (x, y, r, n, w, f, s, sw, off = 0) => Array.from({ length: n }, (_, k) => `<ellipse cx="${x}" cy="${(y - r * 0.56).toFixed(2)}" rx="${(r * w).toFixed(2)}" ry="${(r * 0.46).toFixed(2)}" fill="${f}" stroke="${s}" stroke-width="${sw}" transform="rotate(${off + (k * 360) / n} ${x} ${y})"/>`).join("");
export const hibiscus = (x, y, r, f = "#ff4f6d", rot = 0) => g(petals(x, y, r, 5, 0.38, f, ol(f), r * 0.11) + FE(x, y, r * 0.26, r * 0.26, dark(f, 0.8)) + line(`M${x} ${y}L${x + r * 0.5} ${y - r * 0.62}`, r * 0.15, "#ffd23f") + FE(x + r * 0.5, y - r * 0.62, r * 0.16, r * 0.16, "#fff1a8"), `rotate(${rot} ${x} ${y})`);
export const plumeria = (x, y, r, rot = 0, f = "#fff8ea") => petals(x, y, r, 5, 0.33, f, "#c99a86", r * 0.09, rot) + petals(x, y, r * 0.55, 5, 0.3, "#ffc531", "none", 0, rot);
const sunflower = (x, y, r, rot = 0) => petals(x, y, r, 9, 0.2, "#f0a81c", "#8a5208", r * 0.07, rot + 20) + petals(x, y, r, 9, 0.21, "#ffd23f", "#a8660c", r * 0.07, rot) +
  C(x, y, r * 0.4, "#5a3218", r * 0.1, "#2c1609") + FE(x - r * 0.1, y - r * 0.12, r * 0.17, r * 0.12, "#a06a35", 0.9);
export const leaf = (x, y, l, rot, f = "#2f9e58") => g(P(`M${x} ${y}Q${x - l * 0.36} ${y - l * 0.5} ${x} ${y - l}Q${x + l * 0.36} ${y - l * 0.5} ${x} ${y}Z`, f, Math.max(0.5, l * 0.07)) + line(`M${x} ${y - l * 0.12}V${y - l * 0.82}`, l * 0.05, "#c8f2b0", 0.7), `rotate(${rot} ${x} ${y})`);

const BODY = "M8 64C8 51 18 45 32 45S56 51 56 64Z";
const body = (f, extra = "") => F(BODY, f) + F("M45.4 47.6C51.6 50 55.4 56 55.8 64H49C48.8 57 47 51.6 42.4 47Z", dark(f), 0.8) + line("M12.6 57.5C13.4 52.4 17.6 48.6 23.6 46.8", 1.6, "#fff", 0.45) + outline(BODY, ol(f)) + extra;
// A round or ellipse head with shadow crescent, highlight, soft cheeks and ears (s: skin colour).
const head = (s, cy = 29, r = 14) => E(32 - r - 0.4, cy + 1, 2.6, 3.4, dark(s, 0.1), 1.6) + E(32 + r + 0.4, cy + 1, 2.6, 3.4, dark(s, 0.1), 1.6) +
  `<circle cx="32" cy="${cy}" r="${r}" fill="${s}"/>` + crescent(32, cy, r, r, dark(s, 0.22)) + FE(25.8, cy - 7.2, 4.2, 2.4, "#fff", 0.42, -32) +
  FE(21.5, cy + 5.4, 3, 1.8, "#ee7f86", 0.2) + FE(42.5, cy + 5.4, 3, 1.8, "#ee7f86", 0.2) + `<circle cx="32" cy="${cy}" r="${r}" fill="none" stroke="${ol(s)}" stroke-width="2"/>` + line(`M31 ${cy + 4.4}q1.1 1.3 2.2 0`, 1.1, dark(s, 0.4), 0.8);
const neck = (s) => P("M27.6 38v8.6q4.4 3.2 8.8 0V38z", dark(s, 0.1), 1.6) + FE(32, 44.4, 7.6, 2.6, dark(s, 0.35), 0.55);

// ---------- parts (custom base) ----------
export const SKIN = { porcelain: "#fbfbfa", light: "#f6d7bf", tan: "#e8b48a", golden: "#d9a066", brown: "#a86b43", deep: "#6e4429", lime: "#9ad46e", sky: "#8ccbf0", lilac: "#c7aaf0", undead: "#9fb58f", gilded: "#f2c94c" };
export const HAIR = { black: "#3a2e2a", brown: "#6b4226", blonde: "#e6bd57", ginger: "#c8642d", grey: "#b9b6b0", pink: "#ff8fc2", blue: "#4f8ff0", green: "#4fbf6a", violet: "#8a5cf0", sunset: "#ff5f5c" };
const L = 26.5, R_ = 37.5, EY = 30; // eye centres

const brows = (dy = 0) => line(`M23.6 ${26.6 + dy}q2.8-1.8 5.6-.3M34.8 ${26.3 + dy}q2.8-1.5 5.6.3`, 1.4, BR, 0.75);
const eye = (x, y = EY) => `<ellipse cx="${x}" cy="${y}" rx="2.1" ry="2.5" fill="${EYEC}"/><circle cx="${x + 0.8}" cy="${y - 1}" r=".85" fill="#fff"/><circle cx="${x - 0.7}" cy="${y + 1}" r=".4" fill="#fff" opacity=".7"/>`;
const wideEye = (x) => `<ellipse cx="${x}" cy="30" rx="3.4" ry="3.7" fill="#fff" stroke="#8a6a58" stroke-width=".9"/><circle cx="${x + 0.3}" cy="30.4" r="2.3" fill="#7a4e2c"/><circle cx="${x + 0.3}" cy="30.4" r="1.3" fill="${EYEC}"/><circle cx="${x + 1.2}" cy="29.2" r=".9" fill="#fff"/><circle cx="${x - 0.7}" cy="31.4" r=".4" fill="#fff" opacity=".8"/>`;
const EYES = {
  none: () => "",
  dots: () => eye(L) + eye(R_) + brows(),
  happy: () => line(`M24.3 31.2q2.2-3.2 4.4 0M35.3 31.2q2.2-3.2 4.4 0`, 1.9, EYEC) + brows(-0.4),
  wide: () => wideEye(L) + wideEye(R_) + brows(-0.8),
  sleepy: () => [24.2, 35.2].map((x) => `<path d="M${x} 29.8h4.6a2.3 2.3 0 0 1-4.6 0z" fill="${EYEC}"/>` + line(`M${x - 0.6} 29.8h5.8`, 1.7, EYEC) + `<circle cx="${x + 3.2}" cy="30.8" r=".5" fill="#fff"/>`).join("") + brows(0.4),
  wink: () => eye(L) + line(`M35.3 31.2q2.2-3.2 4.4 0`, 1.9, EYEC) + brows(),
  angry: () => eye(L, EY + 0.6) + eye(R_, EY + 0.6) + line(`M23.2 26.2l5.8 2.4M40.8 26.2l-5.8 2.4`, 2, "#6a2a22"),
  dizzy: () => line(`M24.5 28l4 4M28.5 28l-4 4M35.5 28l4 4M39.5 28l-4 4`, 1.7, EYEC),
  hearts: () => heart(L, EY, 2.6, "#e8504a") + heart(R_, EY, 2.6, "#e8504a") + FE(L - 0.9, EY - 0.8, 0.6, 0.6, "#fff", 0.9) + FE(R_ - 0.9, EY - 0.8, 0.6, 0.6, "#fff", 0.9),
  stars: () => star(L, EY, 3.4, "#ffc531", "#c98a00") + star(R_, EY, 3.4, "#ffc531", "#c98a00") + sparkle(L + 3.6, EY - 3.2, 1.3) + sparkle(R_ + 3.6, EY - 3.2, 1.3),
  // Half-shut, bloodshot, heavy purple bags, drooping brows and a couple of z's drifting off.
  tired: () => [L, R_].map((x) => `<path d="M${x - 3.2} 29.6a3.2 2.6 0 0 0 6.4 0z" fill="#fff" stroke="#8a6a58" stroke-width=".8"/>` +
    line(`M${x - 2.6} 30.4l1.1.5M${x + 2.6} 30.4l-1.1.5`, 0.45, "#e05a5a") + `<path d="M${x - 1.5} 29.6a1.5 1.5 0 0 0 3 0z" fill="${EYEC}"/>` +
    line(`M${x - 3.7} 29.4q3.7-1.3 7.4 0`, 1.9, EYEC) + line(`M${x - 2.9} 33.2q2.9 1.7 5.8 0`, 1.1, "#7d5ba6", 0.6) + line(`M${x - 2.2} 34.8q2.2 1.1 4.4 0`, 0.9, "#7d5ba6", 0.3)).join("") +
    brows(1.2) + line(`M42.6 20.6h2.4l-2.4 2.6h2.4M46.4 16.4h1.8l-1.8 2h1.8`, 0.9, "#7d8fbf"),
  laser: () => [L, R_].map((x) => `<circle cx="${x}" cy="${EY}" r="5.4" fill="#ff3b3b" opacity=".18"/><circle cx="${x}" cy="${EY}" r="4" fill="#ff3b3b" opacity=".35"/><circle cx="${x}" cy="${EY}" r="2.3" fill="#ff3b3b" stroke="#a01818" stroke-width=".7"/><circle cx="${x}" cy="${EY}" r=".9" fill="#fff"/>`).join(""),
};
const MOUTH = {
  none: () => "",
  smile: () => line(`M28 36q4 3.6 8 0`, 1.7, MC),
  flat: () => line(`M28.6 37.2h6.8`, 1.7, MC),
  grin: () => `<path d="M27.3 35.2h9.4q-.6 5.6-4.7 5.6t-4.7-5.6z" fill="#5a2230" stroke="${MC}" stroke-width="1.4" stroke-linejoin="round"/><path d="M28.2 35.8h7.6q-.1 1.2-.4 1.6h-6.8q-.3-.4-.4-1.6z" fill="#fff"/><path d="M29.6 39.5q2.4-1.9 4.8 0q-1 1.4-2.4 1.4t-2.4-1.4z" fill="#ee7080"/>`,
  o: () => `<ellipse cx="32" cy="37.4" rx="1.9" ry="2.4" fill="#5a2230" stroke="${MC}" stroke-width="1"/><ellipse cx="32" cy="38.4" rx="1" ry=".7" fill="#ee7080"/>`,
  smirk: () => line(`M28.8 37.6q4 1.2 7.2-2.2`, 1.7, MC),
  frown: () => line(`M28 38.8q4-3.2 8 0`, 1.7, MC),
  tongue: () => `<path d="M30.4 37.6q1.6 4 3.2 0z" fill="#ee7f8e" stroke="#a9475a" stroke-width="1" stroke-linejoin="round"/>` + line(`M32 38v1.6`, 0.7, "#a9475a") + line(`M28 36q4 3 8 0`, 1.7, MC),
  teeth: () => `<path d="M26.8 35.2h10.4q-.8 5-5.2 5t-5.2-5z" fill="#fff" stroke="${MC}" stroke-width="1.3" stroke-linejoin="round"/>` + line(`M27.4 37.4h9.2M30 35.4v4.4M32 35.4v4.8M34 35.4v4.4`, 0.8, "#a89890"),
  fangs: () => line(`M27.6 35.6q4.4 3 8.8 0`, 1.7, MC) + `<path d="M29 36.6l1 2.8 1-2.3zM35 36.6l-1 2.8-1-2.3z" fill="#fff" stroke="#8a5a50" stroke-width=".9" stroke-linejoin="round"/>`,
};
// Face extras sit under the eyes; beard and mustache use the hair color.
const FACE = {
  none: () => "",
  blush: () => cheeks(34, 21.5, 42.5),
  freckles: () => [[21, 32.5], [23, 34], [20.6, 35], [43, 32.5], [41, 34], [43.4, 35]].map(([x, y]) => `<circle cx="${x}" cy="${y}" r=".8" fill="#b06a3e" opacity=".75"/>`).join(""),
  bandaid: () => `<g transform="rotate(-25 41 34.5)">${R(37, 32.6, 8, 3.8, 1.6, "#f2c897", 1.2, "#b88a58")}<rect x="39.2" y="33.2" width="3.6" height="2.6" fill="#e2b078"/><circle cx="40.2" cy="34.5" r=".25" fill="#b88a58"/><circle cx="41.8" cy="34.5" r=".25" fill="#b88a58"/></g>`,
  mustache: (h) => P("M25.6 35.3q3.2-3 6.4-.4q3.2-2.6 6.4.4q-3.4 2.6-6.4.6q-3 2-6.4-.6z", h, 1.3) + line("M27.6 34.4q2-1.2 3.6-.3", 0.8, lite(h, 0.5), 0.8),
  beard: (h) => P("M18.2 30.5Q19 43.6 32 43.8Q45 43.6 45.8 30.5Q44 37 40 38Q37 34.6 32 34.6T24 38Q20 37 18.2 30.5Z", h, 1.4) + line("M22 38q3.4 4.4 9 5.2", 1.2, lite(h, 0.5), 0.7) + line("M42.6 34.6q-.4 3.4-2.6 5", 2, dark(h, 0.25), 0.5),
  scar: () => line(`M22.5 24.5l7 10`, 1.5, "#c0584a") + line(`M24 27.5l2-1.3M25.5 29.7l2-1.3M27 31.9l2-1.3`, 1, "#f0d8cc"),
  paint: () => `<path d="M21.5 33.5h7.5M35 33.5h7.5" stroke="#3f7fd6" stroke-width="2.2" stroke-linecap="round"/><path d="M22.5 36.2h5.5M36 36.2h5.5" stroke="#e0483f" stroke-width="1.7" stroke-linecap="round"/>`,
  hibiscus: () => "", // worn behind the ear, over the hair: customSvg draws it last (EAR)
  sunscreen: () => P("M24.4 33.2Q28 31.4 30.4 32Q32 30.4 33.6 32Q36 31.4 39.6 33.2Q40.4 35 38.4 35.2Q35.4 34.6 33.8 35.6Q32 36.4 30.2 35.6Q28.6 34.6 25.6 35.2Q23.6 35 24.4 33.2Z", "#ffffff", 0.9, "#9fb6c6") + line("M27 33.6q2-.7 3.4-.3M35 33.4q1.6-.1 2.8.4", 0.7, "#cfe0ea"),
};
// Hair: [behind the head, in front of it]. The shine and shade strokes are shared.
const SHORT = "M17.4 30C15.6 17 23 11.4 32 11.4S48.4 17 46.6 30C45.2 25.4 42.6 21.8 39.4 20.2C34.6 23.4 27 22.8 23.6 19.8C20.8 22 18.6 25.4 17.4 30Z";
const shine = (h, d = "M22.6 16.6q4.4-3.8 10.6-4M37.4 12.8q5 .8 7 5.4") => line("M44.4 18.2q2.4 4.8 1.8 10.6", 2.2, dark(h, 0.25), 0.55) + line(d, 1.4, lite(h, 0.5), 0.75);
const cap = (h) => P(SHORT, h) + shine(h);
const blob = (cs, h) => cs.map(([x, y, r]) => `<circle cx="${x}" cy="${y}" r="${r + 1}" fill="${ol(h)}"/>`).join("") + cs.map(([x, y, r]) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${h}"/>`).join("");
const HAIRS = {
  none: () => ["", ""],
  short: (h) => ["", cap(h)],
  part: (h) => ["", P("M17.2 30C15.6 16.4 23.4 11 32 11S48.6 16.6 46.8 30C45.6 25 43 21.6 38.6 19.8C33 19.4 24.4 21.8 17.2 30Z", h) + shine(h, "M22 17q4-4 10-4.6M30 13.4q6 .2 11.4 4.6")],
  long: (h) => [P("M16 31C13.8 15 24 10.6 32 10.6S50.2 15 48 31C48.6 38 50.4 45 51 51Q32 55 13 51C13.6 45 15.4 38 16 31Z", h) + line("M47.4 33q.8 8 2.2 15", 2.4, dark(h, 0.25), 0.5), cap(h)],
  buzz: (h) => ["", P("M18.4 27C19.4 17.4 26 14.8 32 14.8S44.6 17.4 45.6 27C41.4 21.8 37 20 32 20S22.6 21.8 18.4 27Z", mix(h, SKIN.light, 0.28), 1.2, mix(h, "#000000", 0.2)) + line("M24 17.6q4-2 8-2", 1.2, lite(h, 0.5), 0.6)],
  bun: (h) => ["", C(32, 9.6, 5.6, h) + line("M28.6 7.4q2.4-2.2 5.2-1.4", 1.3, lite(h, 0.5), 0.8) + R(27.6, 13, 8.8, 2.4, 1.2, "#ff7ab8", 1.2) + cap(h)],
  mohawk: (h) => ["", F("M17.8 28C18.6 20 24 16 27.4 16.6V22.4C24 22.6 20.4 24.4 17.8 28ZM46.2 28C45.4 20 40 16 36.6 16.6V22.4C40 22.6 43.6 24.4 46.2 28Z", h, 0.3) + P("M27 22L26.6 9.6L30 14.2L32 3.6L34 14.2L37.4 9.6L37 22Q32 19.8 27 22Z", h) + line("M31 6.6l-.8 6.4M28 12l-.6 5", 1.2, lite(h, 0.5), 0.75)],
  afro: (h) => [blob([[32, 24, 17.5], [19.5, 25, 7], [44.5, 25, 7], [22.5, 14.5, 8], [41.5, 14.5, 8], [32, 9.4, 8.4]], h) + line("M20 11q2-3 5-3.4M35 5.4q4 .4 6.4 3M13.6 22q.2-3 2.4-5", 1.4, lite(h, 0.5), 0.7),
    F("M18.6 27C19 18 25 15.4 32 15.4S45 18 45.4 27C42 22.6 37 21.4 32 21.4S22 22.6 18.6 27Z", h) + line("M21 21.4q4-3 8-3.4M36 18.4q3.4.4 6 2.6", 1.3, lite(h, 0.5), 0.6)],
  pigtails: (h) => [C(14.6, 33, 5.4, h) + C(49.4, 33, 5.4, h) + line("M12.4 31q1.2-1.6 3-1.8M47.4 31q1.2-1.6 3-1.8", 1.3, lite(h, 0.5), 0.8), cap(h) + C(17.6, 27.4, 2, "#ff7ab8", 1.2) + C(46.4, 27.4, 2, "#ff7ab8", 1.2)],
  spiky: (h) => ["", P("M17.4 28.4L14.4 17.6L20.6 19.2L21.4 10L27 15L32 6.4L36.6 15L42.6 10L43.4 19.2L49.6 17.6L46.6 28.4C42.4 22.4 37 20.4 32 21.2C27 20.4 21.6 22.4 17.4 28.4Z", h) + line("M18 18.4l2.4.6M23 13l2.6 2.6M31.6 9.6l-.4 3.4M40 13.4l-1.4 1.6", 1.4, lite(h, 0.5), 0.75)],
  flame: () => ["", P("M18 28C13.6 18 19.4 14 21 6C24 12 25.6 10 27 3.6C30 9 31.4 6 33 1C36 7 38.6 6 40.4 3C42 9 46.4 11 44.4 17C48 18 47.4 24 46 28C42 22 37 20 32 21C27 20 22 22 18 28Z", "#ff7a1a", 2, "#a8340c") + P("M22.6 20.6C22 15.4 24.6 14 25.6 10.4C27.2 13.4 28.6 12.2 29.6 8.6C31.4 12.4 33.4 11 34.4 8C35.6 12 38.2 12.4 37.6 15.6C40.4 16.2 41 18.6 40.6 20.4C37.4 18.6 34.6 18.2 32 18.6C28.6 18 25.4 18.8 22.6 20.6Z", "#ffd23f", 1, "#f09a1a") + F("M30 17q1-3 2.4-4 .6 2 1.6 4z", "#fff6c2", 0.9)],
};
// Outfits. Tees share one neckline.
const tee = (f, c = lite(f, 0.35)) => body(f, line("M26 45.8q6 4.6 12 0", 2, dark(f, 0.35)) + line("M14.8 59.4q.4-3.2 2.8-5.4", 1.2, c, 0.5));
const OUTFIT = {
  plain: () => tee("#74869f"),
  redtee: () => tee("#e0524a"),
  bluetee: () => tee("#4a78c8"),
  hoodie: () => body("#8d939b", P("M19.4 47.6Q32 57.8 44.6 47.6Q39 54 32 54.2T19.4 47.6Z", "#6f757d", 1.6) + line("M28.5 52v7M35.5 52v7", 1.3, "#e8e6e1") + `<rect x="27.6" y="58" width="1.8" height="3.2" rx=".8" fill="#c9c6bd"/><rect x="34.6" y="58" width="1.8" height="3.2" rx=".8" fill="#c9c6bd"/>`),
  stripes: () => body("#f7f6f2", line("M14 51.4h36M12 56h40M10.6 61h42.8", 2.2, "#2f4a86") + P("M25.4 45.6L32 52.4L38.6 45.6Z", "#2f4a86", 1.2)),
  overalls: () => body("#f0d34a", P("M20 64V53.4Q20 52 21.6 52h20.8q1.6 0 1.6 1.4V64Z", "#4c6fa8", 1.6) + line("M21.6 52L18.6 46.6M42.4 52L45.4 46.6", 2.4, "#4c6fa8") + C(22.6, 54.6, 1.3, "#f0d34a", 0.8) + C(41.4, 54.6, 1.3, "#f0d34a", 0.8) + R(28, 56, 8, 5, 1.4, "#5a80bc", 1.1) + line("M24 62.4h16", 0.8, "#2f4a86", 0.5)),
  hawaiian: () => body("#2fb5a5", [[16, 55], [27, 59], [40, 54], [48, 60], [33, 51.5], [21, 62]].map(([x, y], i) => `<circle cx="${x}" cy="${y}" r="2.2" fill="${i % 2 ? "#ffd23f" : "#ff7ab8"}"/><circle cx="${x}" cy="${y}" r=".8" fill="#fff"/>`).join("") + P("M25.8 45.4L32 52.4L38.2 45.4Z", "#e7fbf6", 1.3)),
  jersey: () => body("#d6453d", line("M25 45.8q7 6 14 0", 2.4, "#fbfbfa") + line("M8.8 60h46.4", 1.2, "#fbfbfa", 0.7) + `<text x="32" y="62" text-anchor="middle" font-family="Big Shoulders Display, Impact, sans-serif" font-weight="900" font-size="10" fill="#fbfbfa" stroke="#7a1e1a" stroke-width=".5">7</text>`),
  suit: () => body("#34416a", P("M25 45.4L32 57.4L39 45.4Z", "#fbfbfa", 1.3) + F("M32 48l-1.7 2.2 1.7 8 1.7-8z", "#d6453d") + line("M25 45.4L29 57M39 45.4L35 57", 1.4, "#232d4d") + F("M30.6 49.8h2.8l-.4-1.8h-2z", "#a8302a")),
  labcoat: () => body("#f7f8fa", P("M24 46L32 56.4L40 46Z", "#4fb3a6", 1.3) + line("M24 46L29 64M40 46L35 64", 1.6, "#b9c2cc") + R(42, 53, 7, 6, 1, "#fff", 1.2, "#b9c2cc") + line("M45.5 54.3v3.4M43.8 56h3.4", 1.4, "#e0483f")),
  tux: () => body("#33333d", P("M25 45.4L32 58.4L39 45.4Z", "#fbfbfa", 1.3) + P("M28.4 48.4l3.6 1.6 3.6-1.6v3.6l-3.6-1.6-3.6 1.6z", "#d6453d", 1) + C(32, 54.4, 0.8, INK, 0.4) + C(32, 57, 0.8, INK, 0.4) + line("M25 45.4L28.6 56M39 45.4L35.4 56", 1.4, "#1f1f26")),
  armor: () => body("#a7b0bb", line("M14 54q18 6 36 0M10.6 60q21.4 6 42.8 0", 1.6, "#7d8792") + line("M32 46.6V64", 1.2, "#7d8792", 0.6) + F("M10.4 55.6C9 52 11 49.4 14 48C16 50.4 16.6 53 16.4 56Z", "#fff", 0.28) + line("M24 45.8q8 5 16 0", 2.4, "#e2b443") + C(32, 55, 2.8, "#e2b443", 1.2) + FE(31.2, 54.2, 0.9, 0.9, "#fff6c2")),
  floatie: () => body("#2f9be0", line("M20 52q3-2 6 0t6 0 6 0 6 0", 1.2, "#bfe6ff", 0.8) +
    // pool noodle draped over the shoulders, foam holes at the ends
    line("M9.8 55.6Q13.4 46.2 32 46.6Q50.6 46.2 54.2 55.6", 6.2, "#3d8a1e") + line("M9.8 55.6Q13.4 46.2 32 46.6Q50.6 46.2 54.2 55.6", 4.4, "#8fe04a") + line("M14 50.4Q20 47.4 30 47.4", 1.1, "#e2ffc6", 0.85) +
    E(9.8, 55.6, 2.4, 2.2, "#8fe04a", 1, "#3d8a1e") + FE(9.8, 55.6, 0.9, 0.8, "#3d8a1e") + E(54.2, 55.6, 2.4, 2.2, "#8fe04a", 1, "#3d8a1e") + FE(54.2, 55.6, 0.9, 0.8, "#3d8a1e") +
    // striped swim ring round the middle
    line("M8.4 58.6C14 66.4 50 66.4 55.6 58.6", 8, "#9a2230") + line("M8.4 58.6C14 66.4 50 66.4 55.6 58.6", 6.2, "#ff5a5f") + `<path d="M8.4 58.6C14 66.4 50 66.4 55.6 58.6" fill="none" stroke="#fff" stroke-width="6.2" stroke-dasharray="6 6"/>` +
    line("M13 60.6Q22 64.4 30 64.6", 1.2, "#fff", 0.7) +
    // a rubber duck riding the ring
    E(44.6, 59.2, 3.6, 2.4, "#ffd23f", 1, "#b8860b") + C(46.4, 56, 2.1, "#ffd23f", 1, "#b8860b") + F("M48.2 55.6l2 .5-2 .7z", "#ff8a1a") + FE(46.8, 55.6, 0.45, 0.45, EYEC) +
    sparkle(50.6, 49.4, 1.6) + sparkle(13.6, 61, 1.2, "#fff", 0.9)),
  robe: () => body("#6a3fb0", P("M17 48.4Q32 58.4 47 48.4Q47.4 53.4 32 58Q16.6 53.4 17 48.4Z", "#fbfbfa", 1.4) + [20.4, 25, 30, 35, 40, 44].map((x, i) => `<circle cx="${x}" cy="${51.6 + (i % 2) * 2.2}" r=".75" fill="#4a4550"/>`).join("") + C(32, 61, 1.8, "#e2b443", 1) + line("M32 62.4V64", 1, "#e2b443")),
  lei: () => body("#3aa7b8") + Array.from({ length: 11 }, (_, i) => { const t = i / 10, x = 19.4 + 25.2 * t, y = 47.4 + 13 * Math.sin(Math.PI * t); return i % 2 ? plumeria(+x.toFixed(1), +y.toFixed(1), 3.7) : hibiscus(+x.toFixed(1), +y.toFixed(1), 3.7, i % 8 === 2 ? "#ffb02e" : "#ff5f8a", i * 30); }).join(""),
};
// Hats and glasses are drawn for the standard head; premade skins move them (accessories()).
// marsz's own cap (PERSONAL), from a photo of hers. The shark is traced in the photo's pixels, then scaled onto the crown.
const SHARK = "M510 455C560 466 598 494 622 526C652 548 676 574 701 598C706 612 690 624 664 628L650 590L612 570L640 628C606 624 574 606 540 594C508 584 478 596 466 620C460 640 466 652 474 656C484 654 494 658 497 666C488 664 482 668 480 676C510 686 552 704 588 720C552 726 518 726 498 738C474 748 450 770 437 797C428 770 440 732 456 704L438 712C430 670 430 610 446 572L432 556L400 542C424 526 452 520 474 526C492 516 512 514 524 512C532 498 526 478 510 455ZM506 597C526 592 544 598 546 610C542 630 530 642 517 650C516 630 514 612 506 597Z";
const SHARK_ART = `<g transform="translate(32.2 11.2) scale(.043) translate(-552 -626)">` + P(SHARK, "#26262c", 13, "#f3cdb4") + F(SHARK, "#26262c") +
  line("M452 690C446 640 448 590 486 556C510 536 560 530 600 540", 8, "#f3cdb4") + line("M476 610C500 574 560 566 610 592M538 482C560 484 574 500 570 512M474 690C486 706 500 716 530 716", 7, "#f3cdb4") +
  line("M616 572L626 584L630 576L640 594L645 586L652 606", 6, "#fff") + C(634, 556, 7, "#f3cdb4", 0) + `</g>`;
// Sunflower bucket hat: crown and brim, each with its flowers.
const BUCKET = "M20.4 19.4L22.6 9.2Q23.2 6.6 26 6.2Q32 5.4 38 6.2Q40.8 6.6 41.4 9.2L43.6 19.4Z", BUCKET_BRIM = "M20.2 17.2Q32 20.4 43.8 17.2L50.2 23.6Q32 29.2 13.8 23.6Z";
const bucket = (crown, brim) => P(BUCKET, "#2a2a31", 1.8, "#0e0e13") + line("M24.6 9.8Q25 8.4 27 8.1", 1.3, "#ffffff", 0.4) + crown + P(BUCKET_BRIM, "#33333c", 1.8, "#0e0e13") + brim +
  line("M17.4 22.8Q32 26.8 46.6 22.8", 0.6, "#8b8b98", 0.75) + line("M20.8 17.6Q32 20.6 43.2 17.6", 0.9, "#0e0e13");
const COCO = "#7b4a2a"; // coconut shell
const HAT = {
  none: () => "",
  beanie: () => P("M17.6 24C17.6 12.6 25 9.6 32 9.6S46.4 12.6 46.4 24Z", "#d6453d") + line("M25.8 12.6v9M32 10.8v11M38.2 12.6v9", 1.1, "#a8302a", 0.55) + line("M21.4 17.6q2.2-4 6.4-5.4", 1.6, "#fff", 0.45) + R(16.4, 21, 31.2, 5.6, 2.6, "#b8352e") + line("M21.4 22.4v3M26.6 22.4v3M32 22.4v3M37.4 22.4v3M42.6 22.4v3", 1, "#8a2620", 0.55) + C(32, 8.2, 3.4, "#fbfbfa", 1.8) + FE(31, 7.2, 1.2, 0.9, "#fff", 0.9),
  cap: () => P("M18 24C18 12.6 25 10.4 32 10.4S46 12.6 46 24Z", "#3f7fd6") + line("M32 11v12.6", 1, "#2f63ad", 0.7) + line("M22.4 17q2.6-4 7-5", 1.6, "#fff", 0.45) + E(32, 24.2, 17.8, 3.6, "#2f63ad") + FE(32, 23.6, 14, 1.2, "#fff", 0.25) + C(32, 10.6, 1.8, "#2f63ad", 1.2),
  backcap: () => P("M18 24C18 12.6 25 10.4 32 10.4S46 12.6 46 24Z", "#4fae5c") + F("M24.6 23.6h14.8v-3.6h-14.8z", "#fbfbfa", 0.9) + line("M22.4 16q2.6-3.6 7-4.6", 1.6, "#fff", 0.4) + P("M19.4 15.6L10.4 11.2l2.6 7z", "#3c8f48", 1.8) + C(32, 10.6, 1.6, "#3c8f48", 1.1) + E(32, 24.2, 14, 2.4, "#3c8f48", 1.6),
  party: () => P("M23.4 19L32 1.4L40.6 19Z", "#ff7ab8") + line("M26.4 12.6l8.4 3M28.6 7.6l6.4 2.4", 2, "#ffd23f") + F("M29 8l3-6 .6 8-4.8 4z", "#fff", 0.28) + C(32, 1.8, 2.8, "#5ff0ff", 1.4) + FE(31.2, 1, 0.9, 0.7, "#fff") + C(26.4, 16.6, 0.9, "#5ff0ff", 0) + C(37.4, 14, 0.9, "#ffd23f", 0),
  chef: () => P("M20 19.6C14 14 19.6 5.4 25.6 8.6C27.6 2.6 36.4 2.6 38.4 8.6C44.4 5.4 50 14 44 19.6Z", "#fbfbfa") + line("M25 8.8q-1 4-4.6 6.2M32 4.4q.4 4-.2 8M38.6 8.8q1.6 3.4 4 5.2", 1.1, "#c9ccd2", 0.9) + R(20, 17.6, 24, 6.4, 1.8, "#f1f2f4") + line("M26 19.4v3M32 19.4v3M38 19.4v3", 0.9, "#c9ccd2"),
  cowboy: () => P("M10 20.6C9 18 13 18.6 14 20.6C20 24.4 44 24.4 50 20.6C51 18.6 55 18 54 20.6C52 25 44 26.4 32 26.4S12 25 10 20.6Z", "#8a5a2b") + P("M21 21.4C20.6 9.4 25 7.4 32 10.4C39 7.4 43.4 9.4 43 21.4C38 23 26 23 21 21.4Z", "#a06a35") + line("M21.2 18.2q10.8 2.6 21.6 0", 3, "#5a3818") + line("M24 12.4q3-2 6.6-1.2", 1.4, "#fff", 0.35) + C(32, 19.6, 1.3, "#e2b443", 0.8),
  tophat: () => R(22.6, 1.6, 18.8, 18, 2, "#33333d") + line("M22.6 15.4h18.8", 3.2, "#d6453d") + line("M25.6 4.4v8", 1.5, "#fff", 0.3) + E(32, 20, 15, 3.2, "#33333d") + FE(32, 19.4, 11, 1, "#fff", 0.2),
  propeller: () => P("M18.4 22.6C18.4 12.6 25 10.4 32 10.4S45.6 12.6 45.6 22.6Z", "#ffd23f") + F("M32 10.4C25 10.4 18.4 12.6 18.4 22.6H32Z", "#d6453d") + line("M32 10.4V22.6", 2.6, "#3f7fd6") + outline("M18.4 22.6C18.4 12.6 25 10.4 32 10.4S45.6 12.6 45.6 22.6Z", ol("#ffd23f")) + line("M22.4 16q2-3.4 5.6-4.6", 1.4, "#fff", 0.5) + line("M32 10.4V6", 1.8, INK) + E(25.6, 5.6, 6, 1.9, "#4fae5c", 1.3) + E(38.4, 5.6, 6, 1.9, "#3f7fd6", 1.3) + C(32, 5.8, 1.5, "#d6453d", 1),
  tricorn: () => P("M12.6 22.6C17.6 11.6 25 7.4 32 7.4S46.4 11.6 51.4 22.6C44.6 18.4 38.6 19.6 32 21.6C25.4 19.6 19.4 18.4 12.6 22.6Z", "#4a3228") + line("M15.6 20.6C22 16.8 27 17.8 32 19.6C37 17.8 42 16.8 48.4 20.6", 1.5, "#e2b443") + line("M22 11.6q4-2.4 8-2.4", 1.4, "#fff", 0.3) + C(32, 13.4, 2.6, "#fbfbfa", 1.2) + line("M30.4 16.4l3.2-2.2M33.6 16.4l-3.2-2.2", 1, "#4a4550"),
  horns: () => P("M22 19C17.6 15.6 16.6 10 19 5.6C20.4 10.4 23.6 12.6 26.4 14.4Z", "#d6453d") + P("M42 19C46.4 15.6 47.4 10 45 5.6C43.6 10.4 40.4 12.6 37.6 14.4Z", "#d6453d") + line("M19.6 9q1.4 3 3.6 4.4M44.4 9q-1.4 3-3.6 4.4", 1, "#fff", 0.45),
  halo: () => FE(32, 8, 12.4, 4.4, "#ffe9a0", 0.28) + `<ellipse cx="32" cy="8" rx="11" ry="3.2" fill="none" stroke="#c98a00" stroke-width="4"/><ellipse cx="32" cy="8" rx="11" ry="3.2" fill="none" stroke="#ffd23f" stroke-width="2.4"/><ellipse cx="32" cy="7.6" rx="9" ry="2.2" fill="none" stroke="#fff6c2" stroke-width=".9" opacity=".85"/>`,
  crown: () => P("M19.6 21L18.8 8.4L25.6 14L32 4.6L38.4 14L45.2 8.4L44.4 21Z", "#f2c94c") + R(19.6, 17.2, 24.8, 4.4, 1.6, "#e0aa2c", 1.6) + [[18.8, 8.2, 1.8], [32, 4.4, 2.1], [45.2, 8.2, 1.8]].map(([x, y, r]) => C(x, y, r, "#fff6d6", 1.2, "#a97a10")).join("") + E(32, 19.4, 2.4, 1.9, "#e0384a", 1.1, "#7a1420") + C(25, 19.4, 1.4, "#3f7fe0", 0.9, "#173a7a") + C(39, 19.4, 1.4, "#4fbf6a", 0.9, "#1d6a35") + line("M22 12.6l2 2.6M30 9l1 3.4M36 10.4l1 2", 1.2, "#fffbe0", 0.8),
  frostcrown: () => P("M19.4 20L18 9L22.4 14L25 5.4L28.4 13.6L32 2.2L35.6 13.6L39 5.4L41.6 14L46 9L44.6 20Z", "#bfe8fb", 1.8, "#3f78a8") +
    F("M32 2.2L35.6 13.6L39 5.4L41.6 14L46 9L44.6 20H32Z", "#8ccbee", 0.8) + F("M18 9L22.4 14L25 5.4L28.4 13.6L26 20H19.4Z", "#e8f8ff", 0.55) + outline("M19.4 20L18 9L22.4 14L25 5.4L28.4 13.6L32 2.2L35.6 13.6L39 5.4L41.6 14L46 9L44.6 20Z", "#3f78a8", 1.8) +
    R(19, 17.6, 26, 4.4, 2, "#7cc4e8", 1.6, "#3f78a8") + P("M32 15.2l2 2.6-2 2.6-2-2.6z", "#f2fbff", 0.9, "#2f6aa0") + C(24.4, 19.8, 0.9, "#fff", 0) + C(39.6, 19.8, 0.9, "#fff", 0) + line("M32 4.6l-.8 6.4M25.4 8.4l-.4 3.6", 1.2, "#fff", 0.9) + sparkle(22.4, 3.2, 2.4) + sparkle(41.6, 6, 1.7),
  sharkcap: () => P("M17.4 21C15.8 7.6 23 1.6 32 1.6S48.2 7.6 46.6 21Q32 24.6 17.4 21Z", "#c65a50", 1.8, "#5a1f22") + F("M41 4.4C46.6 8 47 14.6 45.8 20.8Q43 21.8 40 22.2C43 15 43.4 9 41 4.4Z", "#9c3f39", 0.7) + line("M32 2.4V20", 0.7, "#9c3f39") + line("M21 11q1.4-4 4.6-6", 1.3, "#fff", 0.35) +
    C(24.6, 6.4, 0.9, "#33465a", 0.7, "#5f7f9f") + C(39.4, 6.4, 0.9, "#33465a", 0.7, "#5f7f9f") + E(32, 1.7, 2.3, 1.3, "#466482", 1, "#24364a") + SHARK_ART +
    P("M17 18.6Q32 23 47 18.6C50 21.4 49.8 24.8 46.2 25.2Q32 27.6 17.8 25.2C14.2 24.8 14 21.4 17 18.6Z", "#5f7f9f", 1.8, "#24364a") + line("M18.6 23.1Q32 26.2 45.4 23.1M19 21.5Q32 24.8 45 21.5", 0.5, "#a9c6de", 0.9),
  straw: () => E(32, 21.6, 20, 4.6, "#e9c46a") + line("M14 22q18 5.4 36 0M17 20.6q15 3.6 30 0", 0.7, "#b98a34", 0.8) + P("M21.6 20.6C21.2 10 25 7 32 7S42.8 10 42.4 20.6Q32 23.4 21.6 20.6Z", "#f2d27e") + line("M23 13q9 2.6 18 0M25 9.8q7 2 14 0", 0.7, "#b98a34", 0.8) + line("M21.8 18.4q10.2 3 20.4 0", 3, "#ff5f7a") + hibiscus(39.4, 18.2, 3.6, "#ffb02e"),
  visor: () => P("M17.6 21.4Q32 15 46.4 21.4L46 16.6Q32 10.6 18 16.6Z", "#fff3dc", 1.6, "#a86a3c") + line("M18.4 18.8Q32 12.8 45.6 18.8", 1.4, "#ff7a4a") + P("M16.6 21.6Q32 14.6 47.4 21.6Q50.6 25.6 49 27.4Q32 19.6 15 27.4Q13.4 25.6 16.6 21.6Z", "#ff5f8a", 1.8) + line("M19 22.4Q31 17.6 40 19.6", 1.3, "#ffffff", 0.6) + plumeria(41.6, 16.4, 3.4, 10),
  palm: () => P("M22.4 17.6Q32 9.6 41.6 17.6Q32 21.4 22.4 17.6Z", "#f0d08a", 1.5) + P("M30 15.4Q30.4 7 34.6 0.6L37 1.8Q34 8 34.4 15.6Z", "#a87442", 1.5) + line("M30.8 12h3.4M31.4 8.4l3.2.8M33 4.8l2.8 1.2", 0.8, "#5a3a1c", 0.8) + [[-96, 13], [-58, 13.4], [-20, 11], [28, 11.6], [66, 13.4], [104, 12.6]].map(([r, l], i) => leaf(35.8, 1.4, l, r, i % 2 ? "#3fae5c" : "#2f8f4a")).join("") + C(34.2, 3, 1.7, COCO, 0.8) + C(37.6, 3.4, 1.7, COCO, 0.8),
  sunflower: () => bucket(sunflower(26.6, 12.6, 4.6) + sunflower(37.6, 11.8, 4.4, 14), sunflower(20.8, 22, 3) + sunflower(32.4, 23.2, 3.3, 10) + sunflower(43.8, 21.8, 3, 5)),
};
const GLASSES = {
  none: () => "",
  round: () => `<circle cx="${L}" cy="${EY}" r="4.6" fill="#cfe6f5" fill-opacity=".4" stroke="#4a4150" stroke-width="1.5"/><circle cx="${R_}" cy="${EY}" r="4.6" fill="#cfe6f5" fill-opacity=".4" stroke="#4a4150" stroke-width="1.5"/>` + line("M31.1 29.6q.9-1 1.8 0M21.9 29.2l-3.6-1M42.1 29.2l3.6-1", 1.4, "#4a4150") + line("M23.4 28.6q1.4-1.8 3.2-1.8M34.4 28.6q1.4-1.8 3.2-1.8", 1, "#fff", 0.85),
  shades: () => P("M20.4 27h11.2v3.6q-.6 4.4-5.6 4.4t-5.6-4.4Z", "#2d2f48", 1.5, "#111118") + P("M32.4 27h11.2v3.6q-.6 4.4-5.6 4.4t-5.6-4.4Z", "#2d2f48", 1.5, "#111118") + line("M31.6 28.2h.8M20.4 27.6l-2-1M43.6 27.6l2-1", 1.4, "#111118") + line("M22.2 32l3-4M34.2 32l3-4", 1.5, "#fff", 0.38),
  eyepatch: () => line("M18.6 24.4L45.6 33.6", 1.2, "#2a2a32") + E(R_, EY, 4.4, 4, "#33333d", 1.3, "#15151a") + FE(R_ - 1.4, EY - 1.4, 1.5, 0.8, "#fff", 0.28, -30),
  goggles: () => `<path d="M18 30h28" stroke="#6a4420" stroke-width="3.2"/><path d="M18 29.4h28" stroke="#a06a35" stroke-width="1" opacity=".8"/>` + [L, R_].map((x) => C(x, EY, 5, "#8ccbf0", 2.2, "#b27c2a") + C(x, EY, 5.2, "none", 0.7, "#6a4420") + FE(x - 1.6, EY - 1.8, 1.8, 1, "#fff", 0.85, -35)).join(""),
  "3d": () => R(19.8, 26.6, 25, 7.2, 1.8, "#fbfbfa", 1.4, "#8d8790") + `<rect x="21.4" y="27.8" width="9.4" height="4.8" rx=".8" fill="#e0483f" opacity=".9"/><rect x="33.6" y="27.8" width="9.4" height="4.8" rx=".8" fill="#38c6d9" opacity=".9"/>` + line("M22.4 31.6l2.6-3M35 31.6l2.6-3", 1.3, "#fff", 0.55),
  starry: () => star(L, EY, 5.4, "#ff7ab8", "#9a2a66") + star(R_, EY, 5.4, "#ff7ab8", "#9a2a66") + line("M30.6 29.6h2.8", 1.4, "#9a2a66") + sparkle(L - 1.4, EY - 1.8, 1.4) + sparkle(R_ - 1.4, EY - 1.8, 1.4),
  monocle: () => `<circle cx="${R_}" cy="${EY}" r="4.6" fill="#cfe6f5" fill-opacity=".32" stroke="#e2b443" stroke-width="1.7"/><circle cx="${R_}" cy="${EY}" r="5.5" fill="none" stroke="#8a6410" stroke-width=".6"/>` + line("M40.8 34.2Q43 40 41 46", 0.9, "#e2b443") + line("M35.6 28.4q1.6-1.4 3.2-1", 1, "#fff", 0.85),
  pixel: () => `<path d="M18.6 26.6h27v2.2h-1.8v2.2h-2v2.2h-5.4v-2.2h-2v-2.2h-2.8v2.2h-2v2.2h-5.4v-2.2h-2v-2.2h-1.6z" fill="#2e2c33" stroke="#111118" stroke-width=".6" stroke-linejoin="round"/><path d="M22.2 28.8h1.6v1.6h-1.6zM35.4 28.8h1.6v1.6h-1.6z" fill="#fbfbfa"/><path d="M20.4 26.6h8v.8h-8z" fill="#fff" opacity=".28"/>`,
  snorkel: () => line("M18.4 27.4L21 28M45.6 27.4L43 28", 2.6, "#1d7f8c") + `<rect x="20.4" y="23.6" width="23.2" height="12" rx="5.4" fill="#aef0f4" fill-opacity=".38" stroke="#ff7a3c" stroke-width="2.6"/><rect x="20.4" y="23.6" width="23.2" height="12" rx="5.4" fill="none" stroke="#a83d12" stroke-width=".7"/>` + line("M24 27.4l2.6-2M35.4 27.4l2.6-2", 1.2, "#ffffff", 0.9) + line("M36.4 39.6Q48.6 42.6 48.8 33V11.4", 4.6, "#a83d12") + line("M36.4 39.6Q48.6 42.6 48.8 33V11.4", 2.8, "#ff7a3c") + line("M48.8 15.6V11.4", 2.8, "#ffe14d"),
  plumeria: () => line("M30 30h4M21 29l-3.4-1M43 29l3.4-1", 1.5, "#c99a86") + [26.2, 37.8].map((x) => petals(x, 30, 7.4, 5, 0.36, "#fff8ea", "#c0866e", 0.8) + petals(x, 30, 4.8, 5, 0.34, "#ffc531", "none", 0) + C(x, 30, 3, "#5a2a4a", 0.9, "#35152b") + line(`M${x - 1.5} 30.6l1.8-2`, 0.9, "#ffffff", 0.75)).join(""),
};
// Outfits only a premade skin wears.
const coco = (x, y, r) => C(x, y, r, COCO, r * 0.24) + line(`M${x - r * 0.55} ${y - r * 0.3}Q${x - r * 0.2} ${y - r * 0.75} ${x + r * 0.3} ${y - r * 0.65}`, r * 0.2, "#d79a66", 0.8) + line(`M${x - r * 0.3} ${y + r * 0.5}l${r * 0.2} ${r * 0.18}M${x + r * 0.2} ${y + r * 0.35}l${r * 0.25} ${r * 0.14}`, r * 0.13, "#4a2813", 0.8);
const COSTUME = {
  luau: () => body(SKIN.tan, line("M23.8 47.4L23.6 54M40.2 47.4L40.4 54M29.6 54h4.8", 1.3, "#e8dcc0") + coco(23.8, 53.4, 5.6) + coco(40.2, 53.4, 5.6) +
  F("M8.4 60H55.6L56 64H8Z", "#5f9e3a") + Array.from({ length: 24 }, (_, i) => line(`M${9.4 + i * 1.96} 60.6V63.6`, 1.3, ["#d9c25a", "#8cc152", "#b8d066"][i % 3])).join("") + line("M8.8 60Q32 58.6 55.2 60", 2, "#8a5a2b") + [12, 22, 32, 42, 52].map((x, i) => (i % 2 ? plumeria : hibiscus)(x, 59.8, 2.7)).join("")),
  wetsuit: () => body("#22405e", P("M24.4 46.2Q32 52 39.6 46.2L41 48.4Q32 55 23 48.4Z", "#ff7a4a", 1.2) + line("M32 52v12", 1.3, "#0e2033") + line("M13.6 60q.6-5 3.6-7.6M50.4 60q-.6-5-3.6-7.6", 2, "#5ad0d8")),
};
export const PART_DRAW = { eyes: EYES, mouth: MOUTH, face: FACE, hair: HAIRS, outfit: OUTFIT, hat: HAT, glasses: GLASSES };

// Hair in its color. Sunset runs from coral at the roots to orange at the tips: the same hair drawn in twelve steps, each
// copy cut lower than the last (a nested svg clips to its own box, so no ids).
function hairOf(l) {
  const draw = HAIRS[l.hair] ?? HAIRS.none, h = HAIR[l.hairColor] ?? HAIR.brown, out = draw(h);
  if (l.hairColor === "sunset") for (let b = 1; b <= 12; b++) {
    const y = +(6 + b * 2.2).toFixed(1), H = +(73 - y).toFixed(1);
    draw(mix(HAIR.sunset, "#ffb93a", b / 12)).forEach((art, q) => { if (art) out[q] += `<svg class="cut" x="-9" y="${y}" width="82" height="${H}" viewBox="-9 ${y} 82 ${H}">${art}</svg>`; });
  }
  return out;
}
const EAR = leaf(47, 26, 7, 60) + leaf(46, 26, 6.4, 130) + hibiscus(46.2, 22.6, 6.2, "#ff4f6d", 10); // the Hibiscus face item
function customSvg(l) {
  const skin = SKIN[l.skin] ?? SKIN.light, h = HAIR[l.hairColor] ?? HAIR.brown;
  const [back, front] = hairOf(l);
  const sheen = l.skin === "gilded" ? line("M23 21q4-4 9-4.4", 2.2, "#fff6c2", 0.9) + sparkle(41, 21, 1.8, "#fff6c2") : "";
  return back + neck(skin) + (OUTFIT[l.outfit] ?? COSTUME[l.outfit] ?? OUTFIT.plain)() + head(skin) + sheen +
    (FACE[l.face] ?? FACE.none)(h) + (EYES[l.eyes] ?? EYES.none)() + (MOUTH[l.mouth] ?? MOUTH.none)() + front +
    (GLASSES[l.glasses] ?? GLASSES.none)() + (l.face === "hibiscus" ? EAR : "") + (hatAllowed(l) ? (HAT[l.hat] ?? HAT.none)() : "");
}

// ---------- premade skins ----------
// [key, name, svg body]. Doctor, cowboy and wizard are a custom bust with extras drawn over it; the default is the calm one.
const person = (l) => customSvg({ face: "none", hair: "short", hairColor: "brown", ...l });
// A gold 0 badge (Seed 0, Nate's own items).
const zero = (x, y, r, fill = "#f2c94c", ink = "#5a3a08") => C(x, y, r, fill, 1.4) + `<text x="${x}" y="${(y + r * 0.62).toFixed(1)}" font-size="${(r * 1.7).toFixed(1)}" text-anchor="middle" font-family="Big Shoulders Display, Impact, sans-serif" font-weight="900" fill="${ink}">0</text>`;
// The Cinnamon Roll's colours and pieces. swirl: a spiral from radius r0 out to r1, squashed by sy.
const DOUGH = "#e9b06c", CRUST = "#c67f3d", ICING = "#fff7ea", ICE_LN = "#c9a27c", ROLL_LN = "#6e3614";
const swirl = (cx, cy, r0, r1, turns, w, sy) => { const n = Math.ceil(turns * 20); return line("M" + Array.from({ length: n + 1 }, (_, i) => {
  const a = (i / n) * turns * 2 * Math.PI, r = r0 + (r1 - r0) * (i / n); return `${(cx + r * Math.cos(a)).toFixed(1)} ${(cy + r * Math.sin(a) * sy).toFixed(1)}`; }).join("L"), w, "#8a4520"); };
const steam = (x, y) => line(`M${x} ${y}q-2.4-1.5 0-3t0-3`, 1.5, "#fff", 0.75);
const bigEye = (x, y, r = 2.6) => FE(x, y, r, r * 1.2, EYEC) + FE(x + r * 0.35, y - r * 0.45, r * 0.4, r * 0.4, "#fff") + FE(x - r * 0.35, y + r * 0.45, r * 0.2, r * 0.2, "#fff", 0.7);
// Season 2 skins.
const LAVA = "#ff6a1f", ROCK = "#5a4048";
const volcano = body("#3c2c36", line("M20 64l3-6-3.4-5 4-5M43 64l-2-5 4-4-3-6M31.6 64l1.6-7-2.4-4", 2.6, LAVA) + line("M20 64l3-6-3.4-5 4-5M43 64l-2-5 4-4-3-6M31.6 64l1.6-7-2.4-4", 1, "#ffd84a")) +
  g([[24, -1, 5], [31, -5, 6.4], [39, -2.4, 5.4]].map(([x, y, r]) => C(x, y, r, "#b9aeb8", 1.6)).join("") + F("M20 1Q32 6 44 0V4H20Z", "#b9aeb8") +
  line("M31 8Q27 1 22.6 4M33.6 8Q36 0 41.8 3.4M32 9V-1", 3.4, "#b52a12") + line("M31 8Q27 1 22.6 4M33.6 8Q36 0 41.8 3.4M32 9V-1", 1.8, "#ffb02e") +
  P("M23 9.6Q32 6.4 41 9.6C42.6 19 46 28 50.6 38Q53 45.6 44 46.6Q32 48.6 20 46.6Q11 45.6 13.4 38C18 28 21.4 19 23 9.6Z", ROCK, 2, "#24161e") + F("M41 9.6C42.6 19 46 28 50.6 38Q53 45.6 44 46.6L38.6 47C44 38 40 20 37 8.6Z", "#38252e", 0.6) + line("M18.6 33Q21.6 26 23.4 18.6", 1.7, "#ffffff", 0.3) +
  P("M23 9.6Q32 6.4 41 9.6L42 15.4Q41 20.4 39 17Q37.6 14.6 36.2 18.6Q35.4 23.6 33.2 21Q32 15.4 30.2 17.4Q29 24.6 26.6 21.6Q26 15.6 24 17.8Q22 18.4 23 9.6Z", LAVA, 1.4, "#8f1f0c") + E(32, 9.4, 8.6, 1.9, "#ffd84a", 1.2, "#b52a12") + line("M26.8 13v5M36.6 13.4v3", 1.2, "#ffd84a", 0.9) +
  line("M16.6 41l4-2-1-4M47.6 41l-4-1.6.8-4", 1.8, LAVA) + [26.5, 37.5].map((x) => `<ellipse cx="${x}" cy="30" rx="3.3" ry="3.5" fill="#ffd84a" stroke="#8f1f0c" stroke-width="1"/><ellipse cx="${x}" cy="30.4" rx="1.5" ry="2" fill="#2a1018"/>`).join("") + line("M22.8 25l6 2M41.2 25l-6 2", 2, "#24161e") +
  P("M25.6 37Q32 39.4 38.4 37Q37.6 43 32 43T25.6 37Z", "#8f1f0c", 1.3, "#24161e") + F("M28 41Q32 38.8 36 41Q34.4 42.6 32 42.6T28 41Z", "#ffb02e") + [[13, 8], [51, 6], [9, 20], [55, 19]].map(([x, y], i) => FE(x, y, 1.5, 1.5, i % 2 ? "#ffd84a" : LAVA)).join(""), "translate(5.1 7.5) scale(.84)");
const surfer = g(E(50, 30, 8.6, 31, "#fff3d6", 1.8, "#8a5a2b", 0) + line("M50 1.6V60", 1, "#c98a4a") + F("M41.8 22Q50 26 58.2 22L58.6 30Q50 34 41.4 30Z", "#ff7a4a") + F("M41.4 32Q50 36 58.6 32L58.4 37Q50 41 41.6 37Z", "#38b6c4") + hibiscus(50, 13, 5, "#ff4f6d"), "rotate(12 50 34)") +
  person({ skin: "golden", eyes: "happy", mouth: "grin", face: "sunscreen", hair: "long", hairColor: "blonde", outfit: "wetsuit" });
const pineapple = body("#22a7a0", [[15, 57], [22, 51.4], [44, 52], [50.4, 58.4]].map(([x, y], i) => (i % 2 ? plumeria : hibiscus)(x, y, 3.2, i % 2 ? 20 : "#ff5f8a")).join("") + P("M24 46.4L32 57L40 46.4", "#ffc83a", 1.4) + line("M23 47L29.6 57.6L32 55M41 47L34.4 57.6L32 55", 2.2, "#157b77")) + [[-52, 13], [52, 13], [-30, 17], [30, 17], [0, 19], [-14, 15], [14, 15]].map(([r, l], i) => leaf(32, 17, l, r, i % 2 ? "#3fae5c" : "#2f8f4a")).join("") +
  E(32, 31, 15, 16.4, "#ffc83a") + line("M20 22L40 46M26 16.6L45.6 39M18 32L31 47M44 22L24 46M38 16.6L18.4 39M46 32L33 47", 1, "#d08a14", 0.75) + FE(25, 21.6, 4.2, 2.4, "#ffffff", 0.45, -32) +
  [26.5, 37.5].map((x) => `<ellipse cx="${x}" cy="30" rx="2.3" ry="2.8" fill="#2a1d18"/><circle cx="${x + 0.9}" cy="28.9" r=".9" fill="#fff"/>`).join("") + line("M27.6 36.4q4.4 4 8.8 0", 1.8, "#7a3f33") + FE(22.4, 35, 2.8, 1.7, "#ff7a5a", 0.5) + FE(41.6, 35, 2.8, 1.7, "#ff7a5a", 0.5) + leaf(44, 19, 6, 70) + hibiscus(43.4, 18, 5.2);
const LEI_CROWN = [[17.4, 22.6, 3.4], [21.4, 17.6, 3.7], [26.6, 14.6, 3.9], [32.2, 13.4, 4.4], [37.8, 14.6, 3.9], [42.8, 17.6, 3.7], [46.6, 22.6, 3.4]];
const crownArt = LEI_CROWN.map(([x, y], i) => leaf(x, y + 1, 6.4, -66 + i * 22)).join("") + LEI_CROWN.map(([x, y, r], i) => (i % 2 ? plumeria(x, y, r, i * 20) : hibiscus(x, y, r, i === 3 ? "#ff4f6d" : "#ff7a4a", i * 15))).join("");
export const AVATARS = [
  ["plain", "Default", person({ skin: "light", eyes: "dots", mouth: "smile", outfit: "plain" })],
  ["plainlong", "Default (long hair)", person({ skin: "light", eyes: "dots", mouth: "smile", face: "blush", hair: "long", outfit: "redtee" })],
  ["doctor", "Doctor", person({ skin: "tan", eyes: "dots", mouth: "smile", hair: "part", outfit: "labcoat" }) +
    line("M25.4 47Q21.4 56 28.2 59.6M38.6 47Q42.6 55 36.4 59", 1.8, "#3a3f48") + C(33, 60, 2.6, "#c8ced6", 1.5, "#3a3f48") + FE(32.2, 59.2, 0.8, 0.8, "#fff") +
    line("M20.4 23Q32 15.6 43.6 23", 1.6, "#3a3f48") + C(32, 19.4, 4.6, "#dfe6ee", 1.6, "#5a6470") + C(32, 19.4, 1.8, "#9fb3c8", 0.8, "#5a6470") + FE(30.4, 17.8, 1.3, 0.8, "#fff", 0.8, -30)],
  ["frog", "Frog", `${body("#f2c443", P("M19 48.4L28.4 58.4L32 49.6L35.6 58.4L45 48.4", "#ffdb66", 1.6) + line("M32 52v12", 1.5, "#b5841c") + C(36.4, 57.6, 1.4, "#b5841c", 0.5) + C(36.4, 62, 1.4, "#b5841c", 0.5))}
    <ellipse cx="32" cy="33" rx="20" ry="14" fill="#62b95c"/>${crescent(32, 33, 20, 14, "#3f8a47", 0.7)}<ellipse cx="32" cy="42" rx="12.5" ry="3.8" fill="#c8eaa0" opacity=".6"/>${FE(24, 29.6, 2.2, 1.6, "#4f9a4f", 0.7)}${FE(40.4, 30.4, 1.8, 1.4, "#4f9a4f", 0.7)}${FE(34, 28.6, 1.2, 1, "#4f9a4f", 0.7)}
    <ellipse cx="32" cy="33" rx="20" ry="14" fill="none" stroke="#2d5a33" stroke-width="2"/>
    ${[22, 42].map((x) => C(x, 20, 7.2, "#62b95c", 2, "#2d5a33") + C(x, 20.4, 4.8, "#fff", 1.2, "#2d5a33") + C(x + 0.6, 21, 3, "#e9b04a", 0) + FE(x + 0.6, 21, 2, 1.5, "#1b1210") + FE(x + 1.8, 19.4, 1.1, 1.1, "#fff") + FE(x - 0.6, 22.6, 0.5, 0.5, "#fff") + FE(x - 2, 14.8, 3, 1.4, "#fff", 0.38, -20)).join("")}
    ${FE(30, 29, 0.8, 0.8, "#2d5a33")}${FE(34, 29, 0.8, 0.8, "#2d5a33")}${line("M16 36Q32 46.4 48 36", 2, "#2d5a33")}${FE(15.8, 39, 3.2, 2, "#f59aa8", 0.5)}${FE(48.2, 39, 3.2, 2, "#f59aa8", 0.5)}`],
  ["cat", "Cat", `${body("#e58a2e", P("M24.6 49Q32 56 39.4 49", "#fff3e0", 1.4))}${P("M14 13L18.6 32L29 22Z", "#f4a24a")}${P("M50 13L45.4 32L35 22Z", "#f4a24a")}${F("M17 19L20 28L25.6 23.6Z", "#f08aa0")}${F("M47 19L44 28L38.4 23.6Z", "#f08aa0")}
    <circle cx="32" cy="31" r="16" fill="#f4a24a"/>${crescent(32, 31, 16, 16, "#d4802a", 0.75)}${FE(24.4, 21.4, 5, 2.6, "#fff", 0.35, -32)}<circle cx="32" cy="31" r="16" fill="none" stroke="${ol("#e58a2e")}" stroke-width="2"/>
    ${line("M32 16.4v5.2M27 17.2l1 4M37 17.2l-1 4", 2, "#c96f1f")}${FE(32, 37.4, 7.4, 4.8, "#fff3e0")}${FE(21.6, 35.6, 3, 1.8, "#f28b9b", 0.55)}${FE(42.4, 35.6, 3, 1.8, "#f28b9b", 0.55)}
    ${[26, 38].map((x) => `<ellipse cx="${x}" cy="29" rx="2.4" ry="3.1" fill="${EYEC}"/><circle cx="${x + 0.8}" cy="27.8" r="1" fill="#fff"/><circle cx="${x - 0.7}" cy="30.6" r=".45" fill="#fff" opacity=".7"/>`).join("")}
    ${P("M30 34.2h4l-2 2.6z", "#e0607e", 1)}${line("M32 36.8q-2 3-5 1.6M32 36.8q2 3 5 1.6", 1.5, MC)}${line("M22 36.4h-9M22 38.6l-8 2M42 36.4h9M42 38.6l8 2", 1.1, "#8a5a3a", 0.8)}`],
  ["cowboy", "Cowboy", person({ skin: "tan", eyes: "dots", mouth: "smirk", face: "mustache", outfit: "bluetee" }) + P("M22 46.4L32 58L42 46.4Q32 51 22 46.4Z", "#d6453d", 1.6) + line("M26 49.6l1.6 1.6M30 52.6l1.6 1.6M36 51.4l1.6-1.6", 1, "#fff", 0.6) + HAT.cowboy()],
  ["alien", "Alien", `${body("#6b5fb5", line("M23.6 47.2q8.4 6 16.8 0", 2, "#c9c4f0") + line("M32 53v11", 1.3, "#c9c4f0", 0.7))}${line("M24 16L19 6.6M40 16L45 6.6", 1.8, "#4c6a52")}
    ${[19, 45].map((x) => FE(x, 6.6, 5.6, 5.6, "#ff7ab8", 0.22) + C(x, 6.6, 3.2, "#ff7ab8", 1.6, "#9a2a66") + FE(x - 1, 5.4, 1, 1, "#fff", 0.9)).join("")}
    <path d="M32 12C46 12 50 22 48 30C46 40 38 46 32 46C26 46 18 40 16 30C14 22 18 12 32 12Z" fill="#8ee0a4"/>${F("M44.4 14.6C48.6 19 49 25 47.6 31C45.4 40 39 45 32 45.4C40.4 42 45 34 43.4 24Z", "#5fb87e", 0.8)}${FE(24.2, 17, 5.2, 2.4, "#fff", 0.4, -30)}
    ${outline("M32 12C46 12 50 22 48 30C46 40 38 46 32 46C26 46 18 40 16 30C14 22 18 12 32 12Z", "#2f6b48")}
    ${E(25, 29, 5, 7, "#1d1a2a", 1.2, "#0e0c16", -25)}${E(39, 29, 5, 7, "#1d1a2a", 1.2, "#0e0c16", 25)}${FE(23.6, 26.4, 1.7, 2.6, "#fff", 0.95, -25)}${FE(37.4, 26.4, 1.7, 2.6, "#fff", 0.95, 25)}${FE(27, 33, 1.6, 1, "#7a78d0", 0.7)}${FE(37, 33, 1.6, 1, "#7a78d0", 0.7)}
    ${line("M29 40q3 2 6 0", 1.6, "#2f6b48")}${FE(22, 38, 2.4, 1.5, "#f59aa8", 0.5)}${FE(42, 38, 2.4, 1.5, "#f59aa8", 0.5)}`],
  ["wizard", "Wizard", person({ skin: "light", eyes: "dots", mouth: "none", hair: "none", outfit: "robe" }) +
    P("M19.8 34C19 47 25 56.6 32 60.4C39 56.6 45 47 44.2 34C41 38.4 37 39.6 32 39.6C27 39.6 23 38.4 19.8 34Z", "#f4f1ea", 1.8, "#8d8790") + F("M40.6 37C42.6 46 39 54 33.4 58.6C40 55 44 47 43.8 36Z", "#cfc9c4", 0.8) + line("M26 43q3 6 6 14M35 41q-1 7-3.6 13", 1, "#c9c2bd", 0.9) +
    E(32, 34.8, 2.4, 1.8, "#eaaa88", 1.2, "#b8704e") + line("M23.4 26.8q2.8-2.2 5.8-.4M34.8 26.4q3-1.8 5.8.4", 2.6, "#f4f1ea") + line("M23.4 26.8q2.8-2.2 5.8-.4M34.8 26.4q3-1.8 5.8.4", 0.8, "#a8a29c") +
    E(32, 23.2, 17.4, 3.6, "#4a2f8a") + P("M19 23.2L34.6 1.8L45 23.2Z", "#6a4bc0") + F("M36 6.6L45 23.2H38.6Z", "#4a2f8a", 0.6) + line("M25 17l5-7.6", 1.4, "#fff", 0.35) + star(34.6, 12.4, 3.4, "#ffd23f", "#b8860b") + sparkle(26.6, 19.6, 1.6, "#ffe9a0") + sparkle(41, 18, 1.2, "#ffe9a0")],
  ["shark", "Shark", `${body("#5f84a3")}${P("M29 15L40.4 1L44.4 17Z", "#6f95b5")}${F("M38.6 4.6L44.4 17L40.6 16Z", "#4f7494", 0.7)}
    <ellipse cx="32" cy="31" rx="18" ry="16" fill="#7aa3c4"/>${crescent(32, 31, 18, 16, "#5a82a6", 0.8)}${F("M17 34C20 45 26 47 32 47C38 47 44 45 47 34C40 39 24 39 17 34Z", "#eef3f7")}${FE(24.6, 19.2, 5.4, 2.6, "#fff", 0.35, -30)}
    <ellipse cx="32" cy="31" rx="18" ry="16" fill="none" stroke="#2e4a63" stroke-width="2"/>${line("M21 36C27 40.4 37 40.4 43 36", 2, "#2e4a63")}${line("M24 37.5l2 2.8 2-2.5 2 2.8 2-2.6 2 2.8 2-2.6 2 2.7 2-2.8", 1.1, "#fff")}
    ${[24, 40].map((x) => `<circle cx="${x}" cy="27" r="2.4" fill="${EYEC}"/><circle cx="${x + 0.8}" cy="26" r=".9" fill="#fff"/>`).join("")}${line("M20 22.4l7 3M44 22.4l-7 3", 2, "#2e4a63")}${line("M15.4 29q2 3 0 6M48.6 29q-2 3 0 6", 1.2, "#3e6280", 0.8)}`],
  ["duck", "Duck", `${body("#3f8fd6", P("M20.6 46.6L32 56L43.4 46.6", "#fbfbfa", 1.6))}
    <circle cx="32" cy="29" r="15" fill="#ffd23f"/>${crescent(32, 29, 15, 15, "#e8a928", 0.8)}${FE(24.6, 20, 4.6, 2.4, "#fff", 0.45, -32)}<circle cx="32" cy="29" r="15" fill="none" stroke="${ol("#ffd23f")}" stroke-width="2"/>
    ${P("M30 14.4q1-6.2 5.4-3.2q-1.6 1.6-3.6 3.2", "#ffd23f", 1.6)}${[26, 38].map((x) => `<ellipse cx="${x}" cy="26" rx="2.1" ry="2.5" fill="${EYEC}"/><circle cx="${x + 0.8}" cy="25" r=".85" fill="#fff"/>`).join("")}
    ${E(32, 34, 9.4, 4.4, "#ff8c2b", 1.8)}${line("M23.6 34h16.8", 1.2, "#a8480c")}${FE(30, 32.6, 3.6, 1, "#fff", 0.4)}${cheeks(31.4, 20, 44)}`],
  ["ghost", "Ghost", `<path d="M12 63V30C12 16 21 8 32 8S52 16 52 30V63L46 58L40 63L34 58L28 63L22 58L16 63Z" fill="#f4f1ff"/>${F("M44.5 10.5C49.4 14.6 52 21 52 30V62.6L46 58L44.6 59.4C47.4 42 47 22 40.6 9.2Z", "#d2cbee", 0.9)}${line("M17 28C17 20 21 14.6 27 12.4", 2, "#fff", 0.9)}
    ${outline("M12 63V30C12 16 21 8 32 8S52 16 52 30V63L46 58L40 63L34 58L28 63L22 58L16 63Z", "#6c62a6")}
    ${[25, 39].map((x) => `<ellipse cx="${x}" cy="28" rx="3.5" ry="5" fill="${EYEC}"/><circle cx="${x + 1.1}" cy="26" r="1.3" fill="#fff"/><circle cx="${x - 1}" cy="30.4" r=".6" fill="#fff" opacity=".7"/>`).join("")}
    <ellipse cx="32" cy="40" rx="3" ry="4" fill="#4a3a6a"/><ellipse cx="32" cy="41.4" rx="1.6" ry="1.2" fill="#ee7f9a"/>${cheeks(35, 20, 44)}`],
  ["robot", "Robot", `${body("#8f9399", R(16, 52, 32, 7, 3, "#7d8189", 1.4) + [22, 32, 42].map((x, i) => C(x, 55.5, 1.5, ["#ff5a4f", "#ffd23f", "#5ff0ff"][i], 0.8)).join(""))}${R(28, 40, 8, 6.4, 1, "#6d7177", 1.6)}
    ${line("M32 14V7.4", 2, "#5d6066")}${FE(32, 5, 5.2, 5.2, "#ff5a4f", 0.22)}${C(32, 5, 3, "#ff5a4f", 1.6)}${FE(31, 4, 0.9, 0.9, "#fff")}
    ${R(11.4, 23, 5.6, 9.4, 2, "#8f9399", 1.6)}${R(47, 23, 5.6, 9.4, 2, "#8f9399", 1.6)}${R(16, 14, 32, 28, 7, "#c3c6cb")}${F("M40 15.4C45.4 17 47 21 47 28V36C44 36.6 41 34 41 30Z", "#9ea2a8", 0.55)}${FE(24, 17.8, 6, 1.8, "#fff", 0.5, -8)}${R(16, 14, 32, 28, 7, "none", 2, "#4f545b")}
    ${[25, 39].map((x) => C(x, 26, 4.4, "#3a3c44", 1.4, "#22232a") + C(x, 26, 2.6, "#5ff0ff", 0.6, "#1a8aa0") + FE(x + 1, 25, 1, 1, "#fff", 0.9)).join("")}
    ${R(23, 33, 18, 5.4, 1.8, "#6d7177", 1.2, "#4f545b")}${line("M27 33.6v4.2M31 33.6v4.2M35 33.6v4.2", 1, "#c3c6cb")}${C(19.4, 17.8, 0.8, "#6d7177", 0.4)}${C(44.6, 17.8, 0.8, "#6d7177", 0.4)}`],
  ["zombie", "Zombie", `${body("#7b6a58", line("M14 64l3-5 3 5M44 64l3-6 3 6M24 50l3 4 2-4", 1.6, "#5b4d40") + line("M38 47.6l3 4M20 52l2 3", 1, "#5b4d40", 0.8))}${neck("#9fb58f")}
    ${head("#9fb58f")}${line("M21 21q3-6 7-6l-1 4 4-5 1 5 4-4", 2.2, "#3d4a33")}${line("M40 21l4 5M40.6 23.6l1.8-1.4M42 25.4l1.8-1.4", 1.2, "#6e4a3a")}${line("M18 33.6l5 .6M19.6 32.4v2.4M22 32.6v2.2", 1, "#4a5a40", 0.9)}
    <circle cx="26" cy="29" r="3.5" fill="#fbfbfa" stroke="#4a5a40" stroke-width="1.2"/><circle cx="26.5" cy="29.6" r="1.7" fill="#b33a3a"/><circle cx="26.5" cy="29.6" r=".9" fill="${EYEC}"/><circle cx="27.2" cy="28.6" r=".6" fill="#fff"/>
    <ellipse cx="38" cy="30" rx="2" ry="2.3" fill="${EYEC}"/><circle cx="38.8" cy="29" r=".8" fill="#fff"/>${line("M22.6 25.4l5.4.8M35.4 26.8l5-1", 1.5, "#3d4a33")}
    ${line("M27 37.5l2-1.4 2 1.4 2-1.4 2 1.4 2-1.4", 1.6, MC)}`],
  ["skeleton", "Skeleton", `${body("#3d3b44", line("M22 50h20M19 55h26M16 60h32", 2.2, "#f3efe6") + line("M32 46v18", 2.4, "#f3efe6") + line("M23 49.2q9 3 18 0", 0.8, "#cfc9bc", 0.6))}
    <path d="M18 29C18 19 24 15 32 15S46 19 46 29C46 35 43 37 41 38V43H23V38C21 37 18 35 18 29Z" fill="#f3efe6"/>${F("M41.4 20C45 23 46 27 46 29C46 35 43 37 41 38V43H37C40 38 41.6 28 41.4 20Z", "#d7d0c0", 0.85)}${FE(25, 19.4, 5, 2.2, "#fff", 0.6, -30)}
    ${outline("M18 29C18 19 24 15 32 15S46 19 46 29C46 35 43 37 41 38V43H23V38C21 37 18 35 18 29Z", ol("#f3efe6"))}
    ${[26, 38].map((x) => `<ellipse cx="${x}" cy="29" rx="3.8" ry="4.2" fill="#2e2c33"/><circle cx="${x + 1.2}" cy="27.8" r=".9" fill="#fff" opacity=".85"/>`).join("")}${P("M32 33l-1.9 3h3.8z", "#2e2c33", 0.8)}
    ${line("M26 38.8v4.2M29.4 38.8v4.2M32.8 38.8v4.2M36.2 38.8v4.2", 1.1, "#7d7668")}${line("M24 38.4h14", 1, "#7d7668", 0.7)}`],
  // Only ever given, never listed: the 🐛 emoji. Bristly yellow-green segments with dark bands trail down to the right
  // from an orange head with black antennae. Drawn past the 64 box, so scaled and shifted to sit centred in it.
  ["bug", "Bug", `<g transform="translate(25 24) scale(.76) translate(-32 -27)">${[[56, 64, 8], [51, 56, 8.6], [46, 48.4, 9.2], [41, 41, 9.6]].map(([x, y, r]) =>
      [0, 45, 90, 135, 180, 225, 270, 315].map((a) => { const c = Math.cos(a * Math.PI / 180), d = Math.sin(a * Math.PI / 180); return line(`M${(x + c * r).toFixed(1)} ${(y + d * r).toFixed(1)}l${(c * 3.4).toFixed(1)} ${(d * 3.4).toFixed(1)}`, 0.9, "#d8e6a0"); }).join("") +
      P(`M${x - r * 0.5} ${y + r * 0.6}l-3 4.4h4z`, "#ff8c2b", 1.2, "#a8480c") +
      C(x, y, r, "#2f3a14", 1.6, "#1c2410") + E(x - r * 0.18, y - r * 0.2, r * 0.8, r * 0.78, "#b9d63a", 0, "none") + FE(x - r * 0.4, y - r * 0.5, r * 0.3, r * 0.16, "#f4ffc0", 0.7, -35)).join("")}
    ${line("M26.4 15Q21 7 13.4 7.4M37.6 15Q43 7 50.6 7.4", 2.6, "#1c1c22")}${line("M24.6 12.6Q20.6 8.6 15.4 8.6", 0.8, "#6a6a78", 0.8)}
    <circle cx="32" cy="27" r="14" fill="#f57a1f"/>${crescent(32, 27, 14, 14, "#c9500e", 0.85)}${FE(25.4, 19.4, 4.6, 2.4, "#ffd9a8", 0.75, -32)}<circle cx="32" cy="27" r="14" fill="none" stroke="#8a3208" stroke-width="2"/>
    ${[26.6, 37.4].map((x) => `<circle cx="${x}" cy="27" r="3.6" fill="#1e1612"/><circle cx="${x + 1.2}" cy="25.6" r="1.3" fill="#fff"/><circle cx="${x - 1}" cy="28.6" r=".6" fill="#fff" opacity=".7"/>`).join("")}
    ${line("M28.6 34q3.4 2.4 6.8 0", 1.6, "#6a2406")}</g>`],
  ["vampire", "Vampire", `<path d="M6 64C6 50 12 42 22 41L32 52L42 41C52 42 58 50 58 64Z" fill="#33333d"/>${F("M44 44C52 47 57 53 57.6 64H50C50 56 48 50 42 44Z", "#24242c", 0.8)}${outline("M6 64C6 50 12 42 22 41L32 52L42 41C52 42 58 50 58 64Z", "#15151c")}
    ${P("M22 41L32 52L42 41L46.4 46L32 58.4L17.6 46Z", "#b3202b", 1.6)}${line("M20 46.6l12 9.6", 1, "#e0505a", 0.6)}${neck("#e9e4f0")}
    ${head("#e9e4f0")}${P("M17.2 28C17.4 16.4 25 12.6 32 12.6S46.6 16.4 46.8 28C42.4 22 38 20 32 25C26 20 21.6 22 17.2 28Z", "#2e2c33", 1.6, "#15151c")}${line("M22 17.4q4-2.4 9-2.6M36 14.8q4.4.8 7 4", 1.3, "#6a6a78", 0.8)}
    ${[26.5, 37.5].map((x) => `<ellipse cx="${x}" cy="30" rx="2.1" ry="2.5" fill="#c4222f"/><circle cx="${x + 0.8}" cy="29" r=".8" fill="#fff"/>`).join("")}${line("M23.4 26.8l5.2 1.2M40.6 26.8l-5.2 1.2", 1.7, "#3a2a30")}
    ${line("M27.6 35.6q4.4 3 8.8 0", 1.7, MC)}<path d="M29 36.6l1 2.8 1-2.3zM35 36.6l-1 2.8-1-2.3z" fill="#fff" stroke="#8a5a50" stroke-width=".9" stroke-linejoin="round"/>`],
  ["princess", "Princess", person({ skin: "light", eyes: "dots", mouth: "smile", face: "blush", hair: "long", hairColor: "blonde" }) +
    body("#f48fc0", C(15.4, 52.6, 4.6, "#f9b3d6", 1.6) + C(48.6, 52.6, 4.6, "#f9b3d6", 1.6) + line("M22.4 47.6Q27.4 52.4 32 49.2Q36.6 52.4 41.6 47.6", 1.8, "#fff", 0.9)) +
    line("M27 45.8q5 4.2 10 0", 1, "#e2b443") + C(32, 50, 1.5, "#5ff0ff", 0.8, "#1a8aa0") +
    P("M22 17.6L21.4 11L25.6 14.4L28.6 8.6L32 4.6L35.4 8.6L38.4 14.4L42.6 11L42 17.6Q32 15.4 22 17.6Z", "#f2c94c", 1.4, "#a97a10") + C(32, 10.6, 1.8, "#ff7ab8", 0.8, "#9a2a66") +
    C(25.6, 14.2, 0.9, "#5ff0ff", 0) + C(38.4, 14.2, 0.9, "#5ff0ff", 0) + line("M24 15.4q3-1.2 6-1.4", 0.9, "#fffbe0", 0.8) + sparkle(45, 8, 1.7)],
  ["witch", "Witch", person({ skin: "light", eyes: "dots", mouth: "smirk", face: "freckles", hair: "long", hairColor: "ginger" }) +
    body("#3d2b5a", P("M22 46.4L27 52.4L32 47.8L37 52.4L42 46.4Q32 50.4 22 46.4Z", "#6a4bc0", 1.4) + C(32, 55, 1.4, "#9ad46e", 0.8)) +
    E(32, 19.8, 19.4, 3.8, "#3a2d4a") + P("M21 19.6Q27 10 30.6 1.6Q36 6 38.6 4.4Q38.4 10 43 19.6Q32 22 21 19.6Z", "#4a3a5e") +
    line("M21.8 17.4Q32 19.6 42.2 17.4", 2.4, "#9ad46e") + R(29.4, 15.8, 5.2, 3.8, 0.6, "#e2b443", 1, "#a97a10") + line("M25.4 13q2.6-5 4.4-9", 1.2, "#fff", 0.3)],
  ["athena", "Athena", person({ skin: "tan", eyes: "dots", mouth: "smile", hair: "long", hairColor: "black" }) +
    body("#f4f1ea", P("M42 46.6L53 53L30 64H19Z", "#e6dfcf", 1.2, "#b8ae98") + line("M42.4 47L20.6 64", 1.6, "#e2b443") + C(42.6, 48.8, 2.3, "#e2b443", 1, "#a97a10")) +
    P("M17.4 22Q16 30 18.6 37.4L22.2 36.4Q20.8 29.4 22 23Z", "#d9a441", 1.6) + P("M46.6 22Q48 30 45.4 37.4L41.8 36.4Q43.2 29.4 42 23Z", "#d9a441", 1.6) +
    P("M23 12.4Q22 2.6 32 1.8Q42 2.6 41 12.4Q32 8 23 12.4Z", "#c8352e", 1.6) + line("M26 9.6q1-4 3-5.6M32 7.8V3M38 9.6q-1-4-3-5.6", 1, "#8a1e1a", 0.7) +
    P("M16.8 25C16.4 13.6 23.6 9.4 32 9.4S47.6 13.6 47.2 25Q32 20.6 16.8 25Z", "#d9a441") + line("M17.6 23.4Q32 19.2 46.4 23.4", 1.4, "#f2c94c") +
    P("M30.8 21.8h2.4v5.6l-1.2 1.4-1.2-1.4z", "#d9a441", 1) + line("M22 16q4-4 9-4.6", 1.4, "#fff", 0.5)],
  // Myco, Nate's own (Seed 0): a mushroom on a glowing mycelium net, a gold 0 on its cap.
  ["myco", "Myco", line("M14 62L22 54L32 60L42 52L50 62M22 54L32 46L42 52M32 60V64", 1.4, "#5ff0ff", 0.85) + [[14, 62], [22, 54], [32, 60], [42, 52], [50, 62], [32, 46]].map(([x, y]) => C(x, y, 1.8, "#5ff0ff", 1, "#1a8aa0")).join("") +
    P("M24 50C24 40 25 34 26 30H38C39 34 40 40 40 50Q32 54 24 50Z", "#f3e6cf", 2, "#9a8466") +
    C(29, 38, 1.6, "#2a1d18", 0) + C(35, 38, 1.6, "#2a1d18", 0) + line("M29.4 42.6q2.6 2.2 5.2 0", 1.4, "#7a3f33") + FE(26, 41, 1.8, 1.1, "#f28b9b", 0.6) + FE(38, 41, 1.8, 1.1, "#f28b9b", 0.6) +
    P("M8 30C8 12 20 4 32 4S56 12 56 30Q32 36 8 30Z", "#d9463a", 2, "#7a1e18") + crescent(32, 20, 24, 14, "#b0352b", 0.5) +
    [[18, 16, 3.4], [32, 10, 4], [46, 17, 3], [26, 24, 2.4], [40, 25, 2.6]].map(([x, y, r]) => FE(x, y, r, r * 0.8, "#fff4e6")).join("") + zero(32, 10, 3)],
  // Cinnamon Roll, ozziedafart's own: the whole bun fresh from the pan, icing down its side, its face below.
  ["cinnamon", "Cinnamon Roll", steam(22, 8) + steam(32, 7) + steam(42, 8) + FE(32, 60, 24, 3, "#000", 0.18) +
    line("M8.6 40q-5 1-5.6-4M55.4 40q5 1 5.6-4", 3.2, CRUST) + E(23, 59.4, 5, 2.8, CRUST, 1.6) + E(41, 59.4, 5, 2.8, CRUST, 1.6) +
    P("M8 18V48C8 55 19 59 32 59S56 55 56 48V18Z", DOUGH, 2, ROLL_LN) + F("M49 26C50 38 48 50 42 57.6C50.6 56 55 52.6 55 48V22Z", CRUST, 0.6) +
    // the top, flattened so the face sits high enough to clear the card fan at a seat
    '<g transform="translate(0 -.75) scale(1 .75)">' + E(32, 25, 24, 12.6, "#f3c388", 2, ROLL_LN) + swirl(32, 25, 1, 21, 3, 2.8, 0.52) +
    P("M9 24C9 15.6 19 13 27 14.6C22 17 24 20.4 31 19.4C40 18 47 14.6 52 19C56.6 23 56 27 55.4 31C55 34.6 51 34.6 50.8 31.4C50.4 28.6 46.4 30 46.2 33.4C46 38 41.4 38 41.2 34.4C41 31.4 38 30.4 34 31C29 31.6 26 32 25.6 35C25 39.4 20 39 19.8 35C19.6 31.8 16.6 31 15.6 33C14 36.4 9.4 34.4 9 30Z", ICING, 1.5, ICE_LN) +
    swirl(33, 24.4, 0.6, 7.2, 1.7, 2, 0.5) + line("M12.4 23q1.6-4.4 6.6-5.8", 1.8, "#fff") + "</g>" +
    bigEye(26, 34.4, 2.8) + bigEye(38, 34.4, 2.8) + cheeks(39, 19, 45) + P("M28.8 38.4h6.4q-.4 4.6-3.2 4.6t-3.2-4.6z", "#7a2f24", 1.2) + FE(32, 41.8, 1.6, 0.9, "#f28b9b")],
  ["surfer", "Surfer", surfer], ["pineapple", "Pineapple", pineapple], ["volcano", "Volcano", volcano],
  ["luau", "Luau", person({ skin: "tan", eyes: "happy", mouth: "grin", face: "blush", hair: "long", hairColor: "black", outfit: "luau" }) + crownArt],
];
// Where each premade skin's head is, as [centre y, radius, eye y, centre x (32 if left out)], so a hat and glasses land on it.
const ANCHOR = { plain: [29, 14, 30], doctor: [29, 14, 30], frog: [24, 15, 20], cat: [31, 16, 29], cowboy: [29, 14, 30], alien: [29, 16, 29], wizard: [29, 14, 30],
  shark: [31, 17, 27], duck: [29, 15, 26], ghost: [27, 19, 28], robot: [28, 16, 26], zombie: [29, 14, 29.5], skeleton: [29, 14, 29], vampire: [29, 14, 30],
  plainlong: [29, 14, 30], princess: [29, 14, 30], witch: [29, 14, 30], athena: [29, 14, 30], bug: [24, 10.64, 24, 25], myco: [38, 8, 38], cinnamon: [30, 14, 34.4],
  surfer: [29, 14, 30], pineapple: [31, 15, 30], volcano: [33, 12, 32.7], luau: [29, 14, 30] };
function accessories(l) {
  const [cy, r, ey, cx = 32] = ANCHOR[l.base] ?? ANCHOR.plain, s = r / 14;
  const hat = hatAllowed(l) ? (HAT[l.hat] ?? HAT.none)() : "";
  const glasses = (GLASSES[l.glasses] ?? GLASSES.none)();
  return (glasses ? `<g transform="translate(${cx} ${ey}) scale(${s.toFixed(3)}) translate(-32 -${EY})">${glasses}</g>` : "") +
    (hat ? `<g transform="translate(${cx} ${cy}) scale(${s.toFixed(3)}) translate(-32 -29)">${hat}</g>` : "");
}

// An open chair: a dashed outline.
const EMPTY = `<g fill="none" stroke="currentColor" stroke-width="2" stroke-dasharray="4 3" opacity=".6"><path d="M8 64C8 51 18 45 32 45S56 51 56 64"/><circle cx="32" cy="29" r="13"/></g>`;

export const isAvatar = (k) => AVATARS.some(([a]) => a === k);
// The bust's inner markup for a look (object) or a premade skin key (string).
export function lookInner(look) {
  const l = typeof look === "string" ? { ...DEFAULT_LOOK, base: look, hat: "none", glasses: "none" } : { ...DEFAULT_LOOK, ...look };
  if (l.base === "custom") return customSvg(l);
  return (AVATARS.find(([k]) => k === l.base) ?? AVATARS[0])[2] + accessories(l);
}
// key: a premade skin key, a look object, or null for an open chair.
export const avatarSvg = (key, cls = "") => `<svg viewBox="0 0 64 64" aria-hidden="true"${cls ? ` class="${cls}"` : ""}>${key ? lookInner(key) : EMPTY}</svg>`;

// Skins by player name (case and spaces around it don't matter), for players who haven't picked a look:
// anyone who sits down as "beer" shows as the doctor.
export const SKINS = { beer: "doctor" };

// A table's avatars, one per seat: open chairs none, bots the robot, a player their look (the server sends it with the
// seat), else a listed name's skin, else plain.
export const seatAvatar = (s) => s.kind === "open" ? null : s.kind === "bot" ? "robot"
  : s.look && typeof s.look === "object" ? s.look : SKINS[String(s.name ?? "").trim().toLowerCase()] ?? "plain";
export const tableAvatars = (seats) => seats.map(seatAvatar);

// Frost aura art (cosmetics.js AURAS "frost", the Frost crown's palette; render.js places it). bits: an ice floe under the
// wearer's avatar with crystal clusters poking out (viewBox 0 0 100 60, behind the face). snow: snow piled on the
// shoulders and two drifting flakes, drawn into the avatar svg. rim: the wearer's quarter of the table iced over,
// icicles off the edge, drawn for a seat at the top (centre 0,0, disc edge r 50); render.js turns it to the seat.
const ICE = "#bfe8fb", ICE_L = "#e8f8ff", ICE_S = "#8ccbee", ICE_O = "#3f78a8";
const shard = (x, y, h, w, t, lw = 1.4) => { // a crystal standing on (x, y), tilted t degrees: light left face, shaded right
  const tip = `${x} ${y - h}`, sh = `${x + w * 0.85} ${y - h * 0.62}`, sl = `${x - w * 0.85} ${y - h * 0.62}`;
  return `<g transform="rotate(${t} ${x} ${y})">` + P(`M${x - w} ${y}L${sl}L${tip}L${sh}L${x + w} ${y}Z`, ICE, lw, ICE_O) +
    F(`M${tip}L${sh}L${x + w} ${y}L${x} ${y}Z`, ICE_S) + F(`M${tip}L${sl}L${x - w * 0.4} ${y - h * 0.6}Z`, ICE_L) +
    outline(`M${x - w} ${y}L${sl}L${tip}L${sh}L${x + w} ${y}Z`, ICE_O, lw) + line(`M${x - w * 0.45} ${y - h * 0.15}L${x - w * 0.45} ${y - h * 0.5}`, lw * 0.75, "#fff", 0.9) + `</g>`;
};
const lump = (d, lw) => P(d, "#fbfdff", lw, ICE_O); // a snow drift
const flake = (x, y, s) => { const d = [0, 60, 120].map((a) => { const c = Math.cos((a * Math.PI) / 180) * s, n = Math.sin((a * Math.PI) / 180) * s; return `M${(x - c).toFixed(1)} ${(y - n).toFixed(1)}L${(x + c).toFixed(1)} ${(y + n).toFixed(1)}`; }).join("");
  return line(d, s * 0.55, ICE_O) + line(d, s * 0.25, "#fff"); };
const polar = (r, deg) => { const a = (deg * Math.PI) / 180; return `${(r * Math.sin(a)).toFixed(1)} ${(-r * Math.cos(a)).toFixed(1)}`; };
const FROST_RIM = (() => {
  const crust = Array.from({ length: 8 }, (_, k) => 48 - (k + 1) * 12).map((d) => `Q${polar(35, d + 6)} ${polar(42, d)}`).join("");
  const sheet = `M${polar(50, -48)}A50 50 0 0 1 ${polar(50, 48)}L${polar(41, 48)}${crust}Z`;
  const band = `M${polar(50, -47)}A50 50 0 0 1 ${polar(50, 47)}L${polar(46.5, 45)}A46.5 46.5 0 0 0 ${polar(46.5, -45)}Z`;
  const sicle = (d, len, w) => { const a = polar(49.6, d - w), b = polar(49.6, d + w), tip = polar(50 + len, d), mid = polar(49.6, d);
    return P(`M${a}L${tip}L${b}Z`, ICE, 0.8, ICE_O) + F(`M${mid}L${tip}L${b}Z`, ICE_S) + outline(`M${a}L${tip}L${b}Z`, ICE_O, 0.8); };
  const chunk = (r, d, s) => { const [x, y] = polar(r, d).split(" ").map(Number); // an ice cube lying on the sheet, seen from above
    const p = (k, rr = s) => `${(x + rr * Math.cos((k * Math.PI) / 3 + 0.3)).toFixed(1)} ${(y + rr * Math.sin((k * Math.PI) / 3 + 0.3)).toFixed(1)}`;
    return P(`M${[0, 1, 2, 3, 4, 5].map((k) => p(k)).join("L")}Z`, ICE, 0.7, ICE_O) + F(`M${p(0)}L${p(1)}L${p(2)}L${x} ${y}Z`, ICE_S) + F(`M${p(3)}L${p(4)}L${p(5)}L${x} ${y}Z`, ICE_L) + outline(`M${[0, 1, 2, 3, 4, 5].map((k) => p(k)).join("L")}Z`, ICE_O, 0.7); };
  const spark = (r, d, s) => { const [x, y] = polar(r, d).split(" ").map(Number); return sparkle(x, y, s); };
  return `<svg viewBox="-50 -50 100 100" aria-hidden="true"><g opacity=".95">` + P(sheet, "#dcf2fd", 0.8, ICE_O) + F(band, "#a9dbf3", 0.85) + `</g>` +
    line(`M${polar(44, -34)}L${polar(40, -29)}L${polar(42, -24)}M${polar(45, 26)}L${polar(41, 31)}M${polar(41, 31)}L${polar(39, 28)}`, 0.5, "#7cc4e8") +
    [[-41, 3.2, 3], [-33, 5.6, 3.4], [-24, 3, 2.6], [-15, 5, 3.2], [15, 4.6, 3.2], [24, 2.8, 2.6], [33, 5.6, 3.4], [41, 3.4, 3]].map(([d, l, w]) => sicle(d, l, w)).join("") +
    chunk(41, -16, 2.2) + chunk(43.5, 14, 1.7) + chunk(38.5, 36, 1.4) +
    lump(`M${polar(47, -44)}Q${polar(43, -42)} ${polar(44.5, -38)}Q${polar(42.5, -34)} ${polar(46, -32)}Z`, 0.6) + lump(`M${polar(47, 21)}Q${polar(43.5, 24)} ${polar(45, 28)}Q${polar(44, 31)} ${polar(47, 32)}Z`, 0.6) +
    line(`M${polar(47.8, -28)}L${polar(47.8, -18)}M${polar(47.8, 2)}L${polar(47.8, 8)}`, 0.9, "#fff", 0.9) +
    spark(38, -6, 1.8) + spark(44, -24, 1.3) + spark(40, 24, 1.5) + spark(36, -38, 1.1) + `</svg>`;
})();
const FROST_BITS = `<svg class="icebits" viewBox="0 0 100 60" aria-hidden="true">` +
  E(50, 46, 46, 12, "#dcf2fd", 1.6, ICE_O) + F("M6 48C14 56 34 58.6 50 58.6S86 56 94 48C88 53 70 55 50 55S12 53 6 48Z", ICE_S, 0.9) + line("M18 40q10-3.6 22-4.2M64 37q9 .6 16 2.6", 1.4, "#fff", 0.9) +
  shard(9, 47, 18, 4, -24) + shard(17, 45, 30, 5.4, -8) + shard(25, 47, 14, 3.6, 12) +
  shard(76, 47, 15, 3.8, -12) + shard(84, 45, 32, 5.6, 8) + shard(92, 47, 19, 4, 26) +
  shard(35, 53, 8, 3, -6, 1.2) + shard(66, 53, 9, 3, 8, 1.2) +
  lump("M28 55C28 51 33 50 35 52C37 50 41 51 41 55Z", 1.2) + lump("M60 55C60 52 64 50.6 66 52.4C68 51 72 52 72 55Z", 1.2) +
  sparkle(30, 30, 3) + sparkle(72, 24, 2.4) + sparkle(46, 40, 1.8) + `</svg>`;
const FROST_SNOW = `<g class="snow">` + lump("M5 60C5 53 9 49.6 13 51C15 47.6 20 47 22.6 49.6C25 49 27 51 26 53C20 54 12 56.6 5 60Z", 1.1) + F("M6 58.6C12 55.4 20 53.4 26 53C25.6 54.2 18 56 6 60Z", ICE_S, 0.75) +
  lump("M59 60C59 53 55 49.6 51 51C49 47.6 44 47 41.4 49.6C39 49 37 51 38 53C44 54 52 56.6 59 60Z", 1.1) + F("M58 58.6C52 55.4 44 53.4 38 53C38.4 54.2 46 56 58 60Z", ICE_S, 0.75) +
  line("M10 52q2.4-1.6 5-1.4M46 49.6q2.6-.4 4.6 1", 1, "#fff", 0.95) + flake(7, 34, 3.2) + flake(57.6, 40, 2.6) + `</g>`;
const FROST = { rim: FROST_RIM, bits: FROST_BITS, snow: FROST_SNOW };
// Bloom (AURAS "bloom", the Luau skin): the same three pieces in the same places, in flowers and leaves; loose petals for snow.
const at = (r, d) => polar(r, d).split(" ").map(Number);
const BLOOM = {
  rim: `<svg viewBox="-50 -50 100 100" aria-hidden="true">` + line(`M${polar(48, -46)}A48 48 0 0 1 ${polar(48, 46)}`, 2.4, "#1f6b3c") +
    Array.from({ length: 31 }, (_, i) => { const d = -45 + i * 3, [x, y] = at(i % 2 ? 48.6 : 47, d); return leaf(x, y, i % 2 ? 6.5 : 7.5, d + (i % 2 ? 38 : 150), i % 3 ? "#2f9e58" : "#56b84e"); }).join("") +
    [-42, -32, -22, -11, 0, 11, 22, 32, 42].map((d, i) => { const [x, y] = at(i % 2 ? 45.6 : 47.6, d); return i % 2 ? plumeria(x, y, 3.8, d) : hibiscus(x, y, i === 4 ? 6 : 4.8, i % 4 ? "#ffb02e" : "#ff4f6d", d); }).join("") +
    [[38, -26], [35, -8], [39, 9], [36, 28]].map(([r, d], i) => { const [x, y] = at(r, d); return FE(x, y, 1.5, 0.9, i % 2 ? "#ffd9e4" : "#ff8fb0", 0.95, i * 50); }).join("") + `</svg>`,
  bits: `<svg class="icebits" viewBox="0 0 100 60" aria-hidden="true">` + E(50, 48, 45, 10, "#2f7d46", 1.6) +
    [[12, 50, 30, -38], [18, 48, 36, -16], [26, 50, 24, 8], [88, 50, 30, 38], [82, 48, 36, 16], [74, 50, 24, -8], [38, 54, 14, -30], [62, 54, 14, 30]].map(([x, y, l, r], i) => leaf(x, y, l, r, i % 2 ? "#3fae5c" : "#2f9e58")).join("") +
    hibiscus(14, 46, 9) + hibiscus(86, 46, 9, "#ffb02e", 30) + plumeria(27, 52, 7, 12) + plumeria(73, 52, 7, 40) + hibiscus(41, 55, 5.4, "#ff8fc2") + plumeria(58, 55.6, 5, 20) + `</svg>`,
  snow: `<g class="snow">` + [[6, 20, 30], [58, 14, -20], [60, 40, 60], [3, 42, -50]].map(([x, y, r], i) => FE(x, y, 2.3, 1.3, i % 2 ? "#ffd9e4" : "#ff7a9c", 0.95, r)).join("") + `</g>`,
};
export const AURA_ART = { frost: FROST, bloom: BLOOM };
