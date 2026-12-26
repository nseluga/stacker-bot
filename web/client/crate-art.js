// Reward crate art: a treasure chest that steps up in grandeur by tier (common wood and iron, rare blue steel, epic
// purple with gems, legendary gold with a glow), closed (crateArt) and with the lid popped open and light bursting out
// (crateOpenArt, the tap-to-open moment). Both are viewBox 0 0 64 56. Tier in, SVG markup out; the first crate drawn
// also adds one hidden <svg id="cr-defs"> with every tier's gradients ("cr-<tier>-..."), which all crates share.
import { ensureDefs } from "./card-full.js";

const INK = "#2e2c33";
const O = `stroke="${INK}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"`;

// hi/lo: the body's light and dark; m1/m2: the metal's; lining: inside of an open lid; light: the light that bursts out.
export const T = {
  common: { hi: "#d79a58", lo: "#8f5a2c", m1: "#c3c8d2", m2: "#6a707d", lining: "#5a3a22", light: "#ffe9a8" },
  rare: { hi: "#6a9aea", lo: "#2f56a8", m1: "#e2eefb", m2: "#86a4cc", lining: "#1f3466", light: "#a8ecff" },
  epic: { hi: "#a36cf0", lo: "#5a2fb0", m1: "#fbe7a0", m2: "#d29a2e", lining: "#35196e", light: "#ffb8ee" },
  legendary: { hi: "#ffe070", lo: "#d4961a", m1: "#fffbd0", m2: "#f0b830", lining: "#8c5a0c", light: "#fff3a8" },
};

const star = (x, y, r, fill = "#fff") => `<path d="M${x} ${y - r}Q${x} ${y} ${x + r} ${y}Q${x} ${y} ${x} ${y + r}Q${x} ${y} ${x - r} ${y}Q${x} ${y} ${x} ${y - r}Z" fill="${fill}"/>`;
const gem = (x, y, r, fill) => `<path d="M${x} ${y - r}l${r * 0.9} ${r * 0.9}-${r * 0.9} ${r * 1.1}-${r * 0.9}-${r * 1.1}z" fill="${fill}" ${O} stroke-width="1.4"/><path d="M${x - r * 0.3} ${y - r * 0.2}l${r * 0.3}-${r * 0.4}" stroke="#fff" stroke-width="1.2" stroke-linecap="round" opacity=".85"/>`;

function defs(t) {
  const p = T[t], id = (n) => `cr-${t}-${n}`;
  return `<linearGradient id="${id("body")}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${p.hi}"/><stop offset="1" stop-color="${p.lo}"/></linearGradient>` +
    `<linearGradient id="${id("metal")}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${p.m1}"/><stop offset="1" stop-color="${p.m2}"/></linearGradient>` +
    `<radialGradient id="${id("glow")}"><stop offset="0" stop-color="${p.light}" stop-opacity=".95"/><stop offset=".55" stop-color="${p.light}" stop-opacity=".4"/><stop offset="1" stop-color="${p.light}" stop-opacity="0"/></radialGradient>` +
    `<linearGradient id="${id("ray")}" gradientUnits="userSpaceOnUse" x1="0" y1="28" x2="0" y2="0"><stop offset="0" stop-color="${p.light}" stop-opacity=".9"/><stop offset="1" stop-color="${p.light}" stop-opacity="0"/></linearGradient>` +
    `<clipPath id="${id("lid")}"><path d="M6.5 27V20Q6.5 8 32 8Q57.5 8 57.5 20V27Z"/></clipPath>`;
}
const share = () => ensureDefs("cr-defs", `<defs>${Object.keys(T).map(defs).join("")}</defs>`);

const SHADOW = `<ellipse cx="32" cy="52.6" rx="26" ry="3" fill="${INK}" opacity=".22"/>`;
// A strap: a plain rectangle, so it can run on the box and (clipped to the lid) on the lid.
const strap = (x, y, h, m) => `<rect x="${x}" y="${y}" width="7" height="${h}" fill="${m}" stroke="${INK}" stroke-width="1.6"/>`;
const rivets = (pts) => pts.map(([x, y]) => `<circle cx="${x}" cy="${y}" r="1" fill="${INK}" opacity=".55"/>`).join("");

// The tier's extras on the closed lid, between and around the straps.
function dressing(t) {
  if (t === "common") return "";
  if (t === "rare") return rivets([[10.5, 32], [53.5, 32], [10.5, 45.5], [53.5, 45.5]]) + `<path d="M24 14Q32 11 40 14" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" opacity=".7"/>`;
  const gems = gem(32, 16, 4.6, "#ff7ab8") + `<circle cx="24.4" cy="18" r="2.3" fill="#5ff0ff" ${O} stroke-width="1.3"/><circle cx="39.6" cy="18" r="2.3" fill="#ffd23f" ${O} stroke-width="1.3"/>`;
  if (t === "epic") return gems + star(59, 6, 4, "#e9d2ff") + star(5, 11, 3, "#e9d2ff") + rivets([[10.5, 45.5], [53.5, 45.5]]);
  return `<path d="M24 9V4.6L28 7.6L32 2L36 7.6L40 4.6V9Z" fill="url(#cr-legendary-metal)" ${O} stroke-width="1.6"/>` + gems.replace("#ff7ab8", "#ff4d5e") +
    star(58, 7, 5, "#fff") + star(5, 12, 3.6, "#fff") + star(60, 44, 3, "#fff3a8") + star(4, 40, 2.6, "#fff3a8") + rivets([[10.5, 45.5], [53.5, 45.5], [10.5, 32], [53.5, 32]]);
}

// The lock plate. Its keyhole is a gem on rare and above.
function lock(t, y) {
  const g = { common: `<circle cx="32" cy="${y + 5}" r="1.9" fill="${INK}"/><path d="M31 ${y + 6}h2l.8 4h-3.6z" fill="${INK}"/>`,
    rare: gem(32, y + 7, 3.6, "#5ff0ff"), epic: gem(32, y + 7, 3.6, "#5ff0ff"), legendary: gem(32, y + 7, 4.4, "#ff4d5e") }[t];
  return `<rect x="26" y="${y}" width="12" height="13.4" rx="2.6" fill="url(#cr-${t}-metal)" ${O} stroke-width="1.8"/>${g}`;
}

export function crateArt(tier) {
  share();
  const t = T[tier] ? tier : "common", id = (n) => `url(#cr-${t}-${n})`;
  const aura = t === "legendary" ? `<circle cx="32" cy="29" r="31" fill="${id("glow")}"/>` : "";
  return `<svg viewBox="0 0 64 56" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">${aura}${SHADOW}` +
    `<path d="M6.5 27H57.5V47Q57.5 50 54.5 50H9.5Q6.5 50 6.5 47Z" fill="${id("body")}" ${O}/><path d="M7.5 38.5H56.5M7.5 44.5H56.5" stroke="${INK}" stroke-width="1.2" opacity=".28"/>` +
    `<path d="M6.5 27V20Q6.5 8 32 8Q57.5 8 57.5 20V27Z" fill="${id("body")}"/><path d="M22.5 15.6Q25 11.6 31 10.4" fill="none" stroke="#fff" stroke-width="2.4" stroke-linecap="round" opacity=".5"/>` +
    `<g clip-path="${id("lid")}">${strap(13, 6, 22, id("metal"))}${strap(44, 6, 22, id("metal"))}</g>` +
    `<path d="M6.5 27V20Q6.5 8 32 8Q57.5 8 57.5 20V27Z" fill="none" ${O}/>` +
    strap(13, 28, 22, id("metal")) + strap(44, 28, 22, id("metal")) + `<path d="M9.5 50H54.5" stroke="${INK}" stroke-width="2" stroke-linecap="round"/>` +
    `<rect x="5" y="24.5" width="54" height="5.5" rx="2" fill="${id("metal")}" ${O} stroke-width="1.8"/>` + lock(t, 25.5) +
    rivets([[16.5, 33], [47.5, 33], [16.5, 44], [47.5, 44]]) + dressing(t) + `</svg>`;
}

// The same crate with the lid thrown back and light pouring out of the open box.
export function crateOpenArt(tier) {
  share();
  const t = T[tier] ? tier : "common", p = T[t], id = (n) => `url(#cr-${t}-${n})`;
  const loot = { common: ["#ffd23f", "#e8b84a"], rare: ["#5ff0ff", "#a8ecff"], epic: ["#ff7ab8", "#5ff0ff"], legendary: ["#ff4d5e", "#fff3a8"] }[t];
  return `<svg viewBox="0 0 64 56" xmlns="http://www.w3.org/2000/svg" aria-hidden="true"><circle cx="32" cy="27" r="31" fill="${id("glow")}"/>${SHADOW}` +
    `<path d="M9 28L13 7Q32 1.5 51 7L55 28Z" fill="${p.lining}" ${O}/><path d="M14.4 25L17.2 10.6Q32 6.6 46.8 10.6L49.6 25Z" fill="${id("body")}" opacity=".85"/>` +
    `<rect x="17" y="6" width="6" height="22" fill="${id("metal")}" stroke="${INK}" stroke-width="1.5"/><rect x="41" y="6" width="6" height="22" fill="${id("metal")}" stroke="${INK}" stroke-width="1.5"/>` +
    `<path d="M32 28L27 0H37ZM32 28L11 0H22ZM32 28L42 0H53ZM32 28L-2 4V0H4ZM32 28L60 0H66V4Z" fill="${id("ray")}"/>` +
    `<path d="M6.5 31H57.5V47Q57.5 50 54.5 50H9.5Q6.5 50 6.5 47Z" fill="${id("body")}" ${O}/><path d="M7.5 41H56.5" stroke="${INK}" stroke-width="1.2" opacity=".28"/>` +
    `<path d="M8 31L11 25.5H53L56 31Z" fill="${p.lining}" ${O} stroke-width="1.6"/><ellipse cx="32" cy="28.6" rx="21" ry="3.6" fill="${p.light}"/>` +
    `<circle cx="22" cy="26" r="3.2" fill="${loot[0]}" ${O} stroke-width="1.4"/><circle cx="32" cy="24" r="3.6" fill="${loot[1]}" ${O} stroke-width="1.4"/><circle cx="42" cy="26.4" r="3.2" fill="${loot[0]}" ${O} stroke-width="1.4"/>` +
    strap(13, 33, 17, id("metal")) + strap(44, 33, 17, id("metal")) +
    `<rect x="5" y="29.5" width="54" height="5" rx="2" fill="${id("metal")}" ${O} stroke-width="1.8"/>` +
    `<rect x="26" y="33" width="12" height="11" rx="2.6" fill="${id("metal")}" ${O} stroke-width="1.8"/><circle cx="32" cy="37.6" r="1.8" fill="${INK}"/><path d="M31 38.6h2l.8 3h-3.6z" fill="${INK}"/>` +
    star(20, 12, 3.4) + star(46, 9, 4) + star(33, 5, 2.6) + star(56, 20, 2.8) + star(8, 19, 2.8) + `</svg>`;
}
