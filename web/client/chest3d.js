// The crate opening's chest: a CSS-3D treasure chest (wood box, domed lid of slats, metal bands, a lock) in the tier's
// colours. You tap it TAPS[tier] times: each tap knocks it, throws splinters and cracks its front a little more, light
// showing through. Then it shudders, harder as it goes, the lid rattling and light leaking out, for SHUDDER_MS[tier]
// (longer for Epic and Legendary, so people who tapped Watch see it), then the lid flings open with a flash and a beam
// the reel rises out of. The stage (stageHtml) is the same for the opener (locker.js) and a watcher (cratewatch.js);
// chestRig drives one stage. No game state here.
import { T } from "./crate-art.js";
import { crateFling, crateHit, crateRumble } from "./sfx.js";
import { seeded } from "./cosmetics.js";

const reduce = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
// Box width, height, depth; the lid is a half cylinder of radius R over the box, built from N slats; WALL: inset of
// the inside walls. CY: the point the chest turns about (below the hinge line, the box's top edge, y = 0).
const W = 180, H = 96, D = 116, R = D / 2, N = 7, WALL = 7, CY = 20;
const OPEN_DEG = 106, CALM_MS = 9000; // lid angle when open; a shudder with no answer stops after this (a lost reply)

const fast = (tier) => !reduce() && T[tier];
export const tapsFor = (tier) => (fast(tier) ? { common: 3, rare: 4, epic: 5, legendary: 6 }[tier] : 1);
export const SHUDDER_MS = { common: 1400, rare: 2000, epic: 3400, legendary: 4800 };
export const shudderFor = (tier) => (fast(tier) ? SHUDDER_MS[tier] : 0);

// The cracks, the same on every chest: CRACK_N groups of jagged lines out from the lock, shown a few more per tap.
const CRACK_N = 8;
const CRACKS = (() => {
  const r = seeded(20261220), lines = [], out = [];
  for (let i = 0; i < CRACK_N; i++) {
    // The first few start at the lock plate's edge; later ones branch off an earlier crack.
    let [x, y] = i < 4 || !lines.length ? [W / 2 + (r() - 0.5) * 30, 30 + r() * 16] : lines[Math.floor(r() * lines.length)];
    let a = i < 4 ? [Math.PI * 0.85, Math.PI * 0.15, Math.PI * 0.6, Math.PI * 0.4][i] + (r() - 0.5) * 0.5 : r() * Math.PI * 2;
    let d = `M${x.toFixed(1)} ${y.toFixed(1)}`;
    for (let s = 0, n = 4 + Math.floor(r() * 3); s < n; s++) {
      a += (r() - 0.5) * 1.2;
      const len = 8 + r() * 10;
      x = Math.max(3, Math.min(W - 3, x + Math.cos(a) * len));
      y = Math.max(3, Math.min(H - 3, y + Math.sin(a) * len));
      d += `L${x.toFixed(1)} ${y.toFixed(1)}`;
      lines.push([x, y]);
    }
    out.push(d);
  }
  return out;
})();

// One face, centred on the chest's origin, then moved into place by tf.
const face = (cls, w, h, tf, inner = "", style = "") => `<i class="c3f ${cls}" style="width:${w}px;height:${h}px;margin:${-h / 2}px 0 0 ${-w / 2}px;transform:${tf};${style}">${inner}</i>`;

function chestHtml() {
  const iw = W - 2 * WALL, id = D - 2 * WALL, ih = H - WALL, iy = H / 2 + WALL / 2;
  const cracks = `<svg class="c3ck" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-hidden="true">${CRACKS.map((d) => `<g class="ck"><path d="${d}"/><path d="${d}"/></g>`).join("")}</svg>`;
  const box = face("c3front", W, H, `translate3d(0,${H / 2}px,${D / 2}px)`, `<b class="c3lock"></b>${cracks}`) +
    face("c3back", W, H, `translate3d(0,${H / 2}px,${-D / 2}px) rotateY(180deg)`) +
    face("c3side", D, H, `translate3d(${-W / 2}px,${H / 2}px,0) rotateY(-90deg)`) +
    face("c3side", D, H, `translate3d(${W / 2}px,${H / 2}px,0) rotateY(90deg)`) +
    face("c3bottom", W, D, `translate3d(0,${H}px,0) rotateX(-90deg)`) +
    // The inside, seen once the lid lifts: walls that glow as the light builds, a bright floor, the rim.
    face("c3in", iw, ih, `translate3d(0,${iy}px,${D / 2 - WALL}px) rotateY(180deg)`) +
    face("c3in", iw, ih, `translate3d(0,${iy}px,${-D / 2 + WALL}px)`) +
    face("c3in", id, ih, `translate3d(${-W / 2 + WALL}px,${iy}px,0) rotateY(90deg)`) +
    face("c3in", id, ih, `translate3d(${W / 2 - WALL}px,${iy}px,0) rotateY(-90deg)`) +
    face("c3floor", iw, id, `translate3d(0,${H - WALL}px,0) rotateX(90deg)`) +
    face("c3rim", W, D, `translate3d(0,0,0) rotateX(90deg)`);
  const step = 180 / N, chord = 2 * R * Math.sin(Math.PI / (2 * N)), ap = R * Math.cos(Math.PI / (2 * N));
  let slats = "";
  for (let i = 0; i < N; i++) {
    const a = (i + 0.5) * step, sh = (Math.abs(a - 75) / 105) * 0.38; // lit from above and a little in front
    slats += face("c3slat", W, chord + 0.8, `rotateX(${a.toFixed(2)}deg) translateZ(${ap.toFixed(2)}px)`, i === 1 ? `<b class="c3gem"></b>` : "", `--sh:${sh.toFixed(2)}`);
  }
  const lid = slats + face("c3cap", D, R, `translate3d(${-W / 2}px,${-R / 2}px,0) rotateY(-90deg)`) + face("c3cap", D, R, `translate3d(${W / 2}px,${-R / 2}px,0) rotateY(90deg)`) +
    face("c3lining", W, D, `translate3d(0,-1px,0) rotateX(90deg)`);
  return `<div class="c3">${box}<div class="c3lid">${lid}</div></div>`;
}

// The whole stage: the reel (hidden until the lid opens), the chest with its glow behind and beam in front, the flash.
// act: the chest button's data-act (the opener's tap), or null for a watcher's chest, which takes no taps.
export function stageHtml(tier, act) {
  const t = T[tier] ? tier : "common", p = T[t];
  const gem = { common: p.m2, rare: "#5ff0ff", epic: "#ff7ab8", legendary: "#ff4d5e" }[t];
  const vars = `--hi:${p.hi};--lo:${p.lo};--m1:${p.m1};--m2:${p.m2};--lin:${p.lining};--lit:${p.light};--gem:${gem}`;
  const btn = act ? `data-act="${act}" aria-label="Tap the chest to break it open"` : `tabindex="-1" aria-hidden="true"`;
  return `<div class="cvstage t-${t}" style="${vars}"><div class="cvreel" hidden><div class="cvstrip"></div><i class="cvline"></i><i class="cvptr"></i></div>` +
    `<button type="button" class="cvchest" ${btn}><i class="cvaura"></i>${chestHtml()}<i class="cvbeam"></i></button><i class="cvflash"></i></div>`;
}

// Bits that fly off: n spans from (x, y) in the stage (x 0: its middle), each a colour from colors, thrown outward (up: biased upward)
// and falling as they fade.
function burst(stage, x, y, n, colors, { up = 0, speed = 120, size = 7, ms = 650, star = false } = {}) {
  if (reduce()) return;
  x ||= stage.clientWidth / 2;
  for (let i = 0; i < n; i++) {
    const s = document.createElement("i");
    s.className = star ? "cvp star" : "cvp";
    const w = size * (0.6 + Math.random() * 0.8);
    s.style.cssText = `left:${x}px;top:${y}px;width:${w}px;height:${star ? w : w * 0.5}px;background:${colors[i % colors.length]}`;
    stage.append(s);
    const a = -Math.PI / 2 * up + (Math.random() - 0.5) * Math.PI * (2 - up * 1.3), v = speed * (0.5 + Math.random());
    const dx = Math.cos(a) * v, dy = Math.sin(a) * v, rot = (Math.random() - 0.5) * 720;
    s.animate([{ transform: "translate(-50%,-50%) rotate(0)", opacity: 1 },
      { transform: `translate(calc(-50% + ${dx * 0.8}px), calc(-50% + ${dy * 0.8}px)) rotate(${rot * 0.6}deg)`, opacity: 1, offset: 0.45 },
      { transform: `translate(calc(-50% + ${dx}px), calc(-50% + ${dy + speed * 0.7}px)) rotate(${rot}deg)`, opacity: 0 }],
    { duration: ms * (0.7 + Math.random() * 0.6), easing: "cubic-bezier(.2,.7,.4,1)" }).onfinish = () => s.remove();
  }
}

const rigs = new WeakMap(); // stage → its rig, for land()

// Drive a stage (stageHtml's .cvstage): an idle sway, then hit / shudder / fling / land as the opening goes.
export function chestRig(stage, tier) {
  const btn = stage.querySelector(".cvchest"), c3 = btn.querySelector(".c3"), lid = btn.querySelector(".c3lid");
  const p = T[tier] ?? T.common, taps = tapsFor(tier), cracks = [...btn.querySelectorAll(".ck")];
  const s = { hits: 0, k: 0, kv: 0, dir: 1, hop: 0, hv: 0, lid: 0, lidv: 0, lidT: null, shakeAt: 0, shakeMs: 1, lv: 0, open: false, live: true, rumble: null };
  let last = performance.now();
  const t0 = last;
  const j = (a) => (Math.random() * 2 - 1) * a;
  const stopRumble = () => { s.rumble?.stop(); s.rumble = null; };
  function frame(now) {
    if (!s.live) return;
    if (!btn.isConnected || !btn.getClientRects().length) return rig.stop(); // closed or replaced
    const dt = Math.min(0.05, (now - last) / 1000), t = (now - t0) / 1000;
    last = now;
    // Springs: k, the squash and tilt of a tap; hop, the jump as the lid flies; lid, once it is thrown open.
    s.kv += (-320 * s.k - 15 * s.kv) * dt; s.k += s.kv * dt;
    s.hv += (-150 * s.hop - 9 * s.hv) * dt; s.hop += s.hv * dt;
    let level = 0;
    if (s.shakeAt) {
      const e = now - s.shakeAt;
      level = 0.3 + 0.7 * Math.min(1, e / s.shakeMs) ** 1.3; // shaking from the first frame, then harder
      if (Math.random() < dt * (0.8 + 2.2 * level)) { s.kv += 2 + 5 * level; s.dir = -s.dir; } // a lurch now and then
      if (e > s.shakeMs + CALM_MS) { s.shakeAt = 0; stopRumble(); }
    }
    s.lv = s.open ? Math.min(1, s.lv + dt * 4) : level;
    if (s.lidT !== null) { s.lidv += (-170 * (s.lid - s.lidT) - 11 * s.lidv) * dt; s.lid += s.lidv * dt; }
    const still = reduce();
    const lidA = s.lidT !== null ? (still ? s.lidT : s.lid) : level ? Math.random() ** 2 * 11 * level : 0; // rattles while it strains
    const sway = still ? 0 : Math.sin(t * 0.6) * (s.open ? 12 : 8), bob = still || s.shakeAt || s.open ? 0 : Math.sin(t * 1.7) * 4;
    const buzz = Math.sin(t * 2 * Math.PI * 17);
    const x = buzz * 5 * level + j(3 * level), y = bob + j(3 * level) + s.hop;
    const rz = j(3.5 * level) + s.dir * 6 * s.k, rx = -15 - 5 * s.k + j(2 * level), ry = -24 + sway + j(3 * level);
    const sy = 1 - 0.1 * s.k, sx = 1 + 0.06 * s.k;
    c3.style.transform = `translate3d(${x.toFixed(2)}px,${y.toFixed(2)}px,0) translateY(${CY}px) rotateX(${rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg) rotateZ(${rz.toFixed(2)}deg) translateY(${H - CY}px) scale3d(${sx.toFixed(3)},${sy.toFixed(3)},${sx.toFixed(3)}) translateY(${-H}px)`;
    lid.style.transform = `translateZ(${-D / 2}px) rotateX(${lidA.toFixed(2)}deg) translateZ(${D / 2}px)`;
    stage.style.setProperty("--lv", s.lv.toFixed(3));
    s.rumble?.set(level);
    requestAnimationFrame(frame);
  }
  const rig = {
    taps,
    // A tap at (cx, cy) in the stage (a keyboard press has none: the chest's middle). Returns the taps so far.
    hit(cx, cy) {
      if (s.shakeAt || s.open) return s.hits;
      s.hits++;
      s.kv += 11; s.dir = Math.random() < 0.5 ? -1 : 1;
      const show = Math.round((CRACK_N * s.hits) / taps);
      cracks.forEach((c, i) => c.classList.toggle("on", i < show));
      crateHit(s.hits, taps);
      burst(stage, cx, cy || 190, 7 + 3 * s.hits, [p.hi, p.lo, p.m2, p.light], { up: 0.6, speed: 90 + 15 * s.hits });
      globalThis.navigator?.vibrate?.(s.hits === taps ? 30 : 12);
      return s.hits;
    },
    // Strain: the shake and rumble build over ms (they hold at full past it, until fling).
    shudder(ms) {
      s.shakeAt = performance.now(); s.shakeMs = Math.max(1, ms);
      cracks.forEach((c) => c.classList.add("on"));
      s.rumble = crateRumble();
    },
    // The lid flies back, the chest jumps and settles lower, a flash, a beam, sparks out of the mouth.
    fling() {
      if (s.open) return;
      s.shakeAt = 0; stopRumble();
      s.open = true; s.lidT = OPEN_DEG; s.lidv = 1100; s.hv = -650; s.kv += 7;
      stage.classList.add("open", "flash");
      setTimeout(() => stage.classList.remove("flash"), 900);
      crateFling(tier);
      burst(stage, 0, 165, tier === "legendary" ? 40 : tier === "epic" ? 32 : 24, [p.light, "#fff", p.m1], { up: 1, speed: 220, size: 9, ms: 1000, star: true });
    },
    stop() { s.live = false; stopRumble(); },
  };
  rigs.set(stage, { land(rarity) {
    stage.style.setProperty("--beam", `var(--r-${rarity})`);
    stage.classList.add("landed");
    if (rarity !== "epic" && rarity !== "legendary") return;
    const c = getComputedStyle(stage).getPropertyValue(`--r-${rarity}`).trim() || p.light;
    burst(stage, 0, 74, rarity === "legendary" ? 46 : 30, [c, "#fff", p.light], { speed: 260, size: 8, ms: 1200, star: true });
  } });
  requestAnimationFrame(frame);
  return rig;
}

// The reel stopped on something of rarity: the beam takes its colour (and a shower of sparks for Epic and Legendary).
export function landChest(v, rarity) {
  const stage = v.querySelector(".cvstage");
  if (stage) rigs.get(stage)?.land(rarity);
}
