// PROTOTYPE — throwaway (branch proto/profile-avatar). Three ways to show your avatar on the Profile page and the home
// Profile tab, switchable via ?variant=A|B|C (e.g. /?variant=B#profile). The switcher bar only shows on localhost.
import { avatarSvg } from "./avatars.js";
import { lockerLook } from "./locker.js";

const VARIANTS = { A: "ID card", B: "Hero banner", C: "Title badge" };
const KEYS = Object.keys(VARIANTS);
export const variant = () => { const v = new URLSearchParams(location.search).get("variant"); return KEYS.includes(v) ? v : "A"; };

// Profile page: wraps the name block (A), sits above it (B), or goes in the h2 (C).
export function pageAvatar(where, nameHtml) {
  const v = variant(), av = avatarSvg(lockerLook(), "pav-svg");
  if (where === "title") return v === "C" ? `<span class="pavC">${av}</span>` : "";
  if (v === "A") return `<div class="pavA"><div class="pavA-stage">${av}</div><div class="pavA-meta">${nameHtml}</div></div>`;
  if (v === "B") return `<div class="pavB"><a class="pavB-stage" href="#locker" aria-label="Change your look">${av}<span class="pavB-edit">Change look</span></a></div>${nameHtml}`;
  return nameHtml;
}
// Home Profile tab: a small bust beside the name (A, C) or a larger centered one (B).
export function tabAvatar(nameHtml) {
  const v = variant(), av = avatarSvg(lockerLook(), "pav-svg");
  if (v === "B") return `<div class="pavB small"><a class="pavB-stage" href="#locker">${av}</a></div>${nameHtml}`;
  return `<div class="pavRow ${v}"><span class="pavRow-av">${av}</span>${nameHtml}</div>`;
}

const CSS = `
.pav-svg { width: 100%; height: 100%; overflow: visible; filter: drop-shadow(0 3px 5px rgba(0,0,0,.35)); }
.pavA { display: flex; gap: 16px; align-items: center; margin-bottom: 14px; }
.pavA-stage { flex: none; width: 104px; height: 104px; padding: 8px; border-radius: 14px; background: radial-gradient(circle at 50% 40%, rgba(220,164,87,.22), transparent 70%), var(--field); box-shadow: inset 0 0 0 2px var(--field-line); }
.pavA-meta .pname { margin-bottom: 6px; } .pavA-meta .bio { margin: 0; }
.pavB { display: grid; place-items: center; margin: 0 0 12px; }
.pavB-stage { position: relative; display: block; width: 150px; height: 150px; padding: 14px; border-radius: 50%; background: radial-gradient(circle at 50% 40%, rgba(220,164,87,.28), transparent 70%), var(--field); box-shadow: inset 0 0 0 3px var(--amber); }
.pavB.small .pavB-stage { width: 96px; height: 96px; padding: 10px; box-shadow: inset 0 0 0 2px var(--field-line); }
.pavB-edit { position: absolute; left: 50%; bottom: -10px; transform: translateX(-50%); white-space: nowrap; font: 600 .7rem "Archivo", sans-serif; text-transform: uppercase; letter-spacing: .08em; background: var(--amber); color: #1b1a1f; border-radius: 999px; padding: .2rem .6rem; opacity: 0; transition: opacity .15s; }
.pavB-stage:hover .pavB-edit, .pavB-stage:focus-visible .pavB-edit { opacity: 1; }
@media (hover: none) { .pavB-edit { opacity: 1; } }
.pavB + .pname { justify-content: center; text-align: center; }
.pavC { display: inline-block; width: 52px; height: 52px; padding: 4px; margin-right: 10px; vertical-align: middle; border-radius: 50%; background: var(--field); box-shadow: inset 0 0 0 2px var(--amber); }
.pavRow { display: flex; align-items: center; gap: 10px; margin-bottom: 14px; } .pavRow .pname { margin: 0; }
.pavRow-av { flex: none; width: 52px; height: 52px; padding: 4px; border-radius: 10px; background: var(--field); box-shadow: inset 0 0 0 2px var(--field-line); }
.pavRow.C .pavRow-av { border-radius: 50%; width: 40px; height: 40px; padding: 3px; box-shadow: inset 0 0 0 2px var(--amber); }
.proto-bar { position: fixed; left: 50%; bottom: 14px; transform: translateX(-50%); z-index: 9999; display: flex; align-items: center; gap: 10px; padding: 6px 10px; border-radius: 999px; background: #ff2d87; color: #fff; font: 700 13px system-ui, sans-serif; box-shadow: 0 6px 20px rgba(0,0,0,.45); }
.proto-bar button { border: 0; background: rgba(255,255,255,.2); color: #fff; width: 28px; height: 28px; border-radius: 50%; cursor: pointer; font: 700 14px system-ui; }
`;

// Switcher: localhost only, so a stray merge can't ship it.
export function mountSwitcher(rerender) {
  if (!["localhost", "127.0.0.1"].includes(location.hostname)) return;
  document.head.insertAdjacentHTML("beforeend", `<style>${CSS}</style>`);
  const bar = document.createElement("div");
  bar.className = "proto-bar";
  document.body.append(bar);
  const go = (d) => {
    const i = (KEYS.indexOf(variant()) + d + KEYS.length) % KEYS.length;
    const u = new URL(location.href); u.searchParams.set("variant", KEYS[i]);
    history.replaceState(null, "", u); draw(); rerender();
  };
  const draw = () => { bar.innerHTML = `<button aria-label="Previous">←</button><span>PROTOTYPE ${variant()} — ${VARIANTS[variant()]}</span><button aria-label="Next">→</button>`; const [p, n] = bar.querySelectorAll("button"); p.onclick = () => go(-1); n.onclick = () => go(1); };
  draw();
  addEventListener("keydown", (e) => {
    if (e.target.closest?.("input, textarea, select, [contenteditable]")) return;
    if (e.key === "ArrowLeft") go(-1); else if (e.key === "ArrowRight") go(1);
  });
}
