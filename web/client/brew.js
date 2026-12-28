// Cold brew (emote:cold brew): the can and everything that flies around the sender's seat while they shotgun it. Punch,
// chug, crush it on the forehead, then the caffeine hits: 2.5 s. camera.css "cold brew" moves it, each piece offset by
// --tel so a redraw resumes it. --at: ms in; --x/--y: hundredths of the avatar from its middle.
import { C, E, F, FE, P, R, line } from "./avatars.js";

const svg = (vb, inner, attr = "") => `<svg xmlns="http://www.w3.org/2000/svg" viewBox="${vb}" ${attr}>${inner}</svg>`;
const spots = [[8, 40, 2.2], [13, 36.4, 1.6], [26, 38, 2], [30, 44, 1.7], [6, 50, 1.6], [30.6, 54, 2], [9.6, 60, 1.8], [25, 63, 1.7], [18, 36, 1.3]];
// Drawn from scratch: a silver can with a spotted cat, teal bars and COLD BREW. No other company's name, logo or art.
export const canSvg = svg("0 0 60 120", P("M11 9Q30 4 49 9L54 18V104Q54 112 48 115Q30 119 12 115Q6 112 6 104V18Z", "#d3d8de", 2.4, "#4b515b") +
  F("M44 10L49 9L54 18V104Q54 112 48 115L42 116Z", "#9aa2ad", 0.75) + F("M11 14h5v99l-5-3z", "#ffffff", 0.75) + E(30, 9, 19, 4, "#eef1f4", 1.8, "#4b515b") + E(30, 8.8, 6, 1.6, "#9aa2ad", 1, "#4b515b") +
  R(11, 20, 38, 11, 1.5, "#1d1d22", 0) + `<text x="30" y="28.4" text-anchor="middle" font-family="Big Shoulders Display,Impact,sans-serif" font-weight="900" font-size="9" letter-spacing=".6" fill="#fff">STACKER</text>` +
  P("M7.4 46L8.4 35L15 40.4Q19 38.8 23 40.4L29.6 35L30.6 46Q33 58 25.4 63.6Q19 67.6 12.6 63.6Q5 58 7.4 46Z", "#f0b04a", 1.6, "#3a2414") + spots.map(([x, y, r]) => (y > 38 ? FE(x * 0.82 + 3.4, y * 0.9 + 4.4, r, r * 0.8, "#3a2414") : "")).join("") +
  [13.6, 24.4].map((x) => E(x, 50, 2.9, 2.5, "#4fd8cf", 1, "#1c120a") + FE(x, 50, 0.9, 2.2, "#1c120a")).join("") + P("M16.8 55.4h4.4L19 58Z", "#1c120a", 0.6) + line("M19 58v1.6M15.6 61q3.4 1.6 6.8 0", 1.1, "#1c120a") +
  `<g font-family="Big Shoulders Display,Impact,sans-serif" font-weight="900" fill="#1d1d22"><text x="33" y="50" font-size="11" textLength="18.5" lengthAdjust="spacingAndGlyphs">COLD</text><text x="33" y="61" font-size="11" textLength="18.5" lengthAdjust="spacingAndGlyphs">BREW</text></g>` +
  F("M6 72H54V80H6Z", "#1fa7a0") + `<text x="30" y="78.4" text-anchor="middle" font-family="Big Shoulders Display,Impact,sans-serif" font-weight="800" font-size="6.6" letter-spacing=".5" fill="#fff">100% AWAKE</text>` + F("M6 84H54V86H6Z", "#1d1d22") +
  [[14, 95], [24, 100], [36, 94], [46, 101], [19, 107], [40, 108], [30, 91]].map(([x, y]) => FE(x, y, 2.6, 1.7, "#1d1d22", 0.85, x * 7)).join(""), `aria-hidden="true"`);

const word = (t, at, x, y, r, fs, c = "") => `<b class="bw" style="--at:${at}ms;--x:${x};--y:${y};--t:${r}deg;--fs:${fs};${c}">${t}</b>`;
const ringFx = (at, rs, c) => `<i class="bring" style="--at:${at}ms;--rs:${rs};--rc:${c}"></i>`;
const drops = (at, n, r, y = 58, c = ["#5a3218", "#7a4826", "#a8713f"]) => Array.from({ length: n }, (_, k) => `<i class="bdrop" style="--at:${at + (k % 3) * 30}ms;--a:${Math.round((k * 360) / n + (k % 2) * 9)}deg;--r:${r + (k % 4) * 14};--y0:${y};--sz:${7 + (k % 3) * 5};--bc:${c[k % c.length]}"></i>`).join("");
const can = `<span class="bcan">${canSvg}</span>`;
const bolt = (at, x, y, r) => `<span class="bbolt" style="--at:${at}ms;--x:${x};--y:${y};--t:${r}deg">${svg("0 0 24 40", P("M14 2L3 22H11L8 38L21 16H13Z", "#ffe14d", 2.4, "#6a4300"))}</span>`;
const eyes = `<span class="beyes">${svg("0 0 64 28", [17, 47].map((x) => C(x, 14, 12, "#ffffff", 2.4, "#3a2a20") + `<circle class="pup" cx="${x}" cy="14" r="3.4" fill="#1c120a"/>`).join("") + line("M7 11l5 2M8 20l4-2M57 11l-5 2M56 20l-4-2", 1, "#e05a5a"))}</span>`;
export const BREW = can + ringFx(250, 1.2, "#ffffff") + drops(260, 7, 46, 60) + word("GLUG", 440, -62, -20, -14, 28) + word("GLUG", 720, 66, -44, 12, 34) + ringFx(1180, 3.2, "#ffffff") + drops(1180, 16, 92, 20) + word("CRUNCH!", 1180, 0, -108, -5, 48) +
  eyes + ringFx(1500, 3, "#5ad0d8") + ringFx(1740, 3, "#ffe14d") + ringFx(1980, 3, "#5ad0d8") + bolt(1500, -70, -40, -24) + bolt(1610, 72, -46, 22) + bolt(1740, -66, 24, -50) + bolt(1860, 70, 22, 46) + bolt(1980, -74, -30, -16) + word("BZZZZT!", 1560, 0, -100, 4, 50, "--hold:1");
