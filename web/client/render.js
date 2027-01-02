// Pure view functions: plain data in, HTML string out. No game or network state here.
import { DECK_CHOICE } from "/engine/cards.js";
import { classify } from "/engine/patterns.js";
import { placePoints } from "/engine/game.js";
import { PLATFORM } from "./net.js";
import { botLabel, offeredBots } from "./bots.js";
import { groupHand } from "./hand-sort.js";
import { BREW } from "./brew.js";
import { ANIMS, CUSTOM, emoteMs, isCustom, isPhrase, isSaid } from "./emote.js";
import { RANK_MIN_MATCHES, rankOf, rankStep } from "./ranks.js";
import { AURA_ART, avatarSvg, tableAvatars } from "./avatars.js";
import { cardBackSvg, cardName, cardSvg, describePlay } from "./cards-svg.js";
import { helpTip } from "./help.js";
import { auraOf, deckOf, rankedSecs, themeOf } from "./cosmetics.js";
import { MILK_PX } from "./milkfx.js";
export { describePlay };

export const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

const ordinal = (n) => ["1st", "2nd", "3rd"][n] ?? `${n + 1}th`;
const cardsHtml = (ids, opts) => [...ids].sort((a, b) => a - b).map((id) => cardSvg(id, opts)).join("");

// A button; `pending` shows a working state and disables it.
const btn = (act, label, { disabled = false, pending = false, cls = "" } = {}) =>
  `<button type="button" data-act="${act}" class="btn ${cls}"${disabled || pending ? " disabled" : ""}>${pending ? esc(label) + "…" : esc(label)}</button>`;


// ---------- round table ----------
const seatName = (lobby, i) => lobby.seats[i]?.name || `Seat ${i + 1}`;
const plaque = (i) => i + 1;
const angle = (d, n) => 90 + (d * 360) / n; // display slot d; slot 0 (you) at the bottom
// A seat's spot on the flat table, in % of the ring (square). The pile and the dealt cards fly in this plane.
const flat = (d, n) => { const a = (angle(d, n) * Math.PI) / 180; return [50 + 44 * Math.cos(a), 50 + 44 * Math.sin(a)]; };

// Camera: top-down only (a tilted "Seated" view was tried and dropped). `tilt` degrees with a perspective of `persp`
// ring widths; `sq` squashes the table into an oval (1 = round); `ar` is the ring's width / height; `rim` is the
// table's radius (ring widths × 100; the seats sit 9 outside it). pos() projects each seat with these numbers.
export const CAMS = [
  ["", "Top-down", { tilt: 0, persp: 0, sq: 1, ar: 1, rim: 35 }],
];
const camOf = () => (CAMS.find(([k]) => k === (globalThis.document?.documentElement.dataset.cam ?? "")) ?? CAMS[0])[2];
const camStyle = () => { const c = camOf(); return `--tilt:${c.tilt}deg;--persp:${c.persp};--sq:${c.sq};--ar:${c.ar};--rim:${c.rim}`; };
// A point on the tilted table, r (ring widths × 100) out from the centre at angle a (radians): [x%, y% of the ring, depth scale].
function onTable(r, a) {
  const c = camOf(), t = (c.tilt * Math.PI) / 180;
  const xr = r * Math.cos(a), yr = r * c.sq * Math.sin(a);
  const P = c.persp * 100, z = yr * Math.sin(t); // z: towards the viewer
  const s = P ? P / (P - z) : 1;
  return [50 + xr * s, 50 + yr * Math.cos(t) * s * c.ar, s];
}
// A seat sits a fixed distance (on screen) outside the rim, so a tilt never pushes the near seat onto the table.
// Top-down this is the old ring: rim 35 + 9 = 44.
// extra: more gap, for a seat that has gone out and stepped back from the table (camera views).
// extra: a seat that went out steps back by this much, up or down only: a side seat sits near the screen's edge on a
// phone, so stepping sideways would put it off screen.
function pos(d, n, extra = 0) {
  const a = (angle(d, n) * Math.PI) / 180, [x, y, s] = onTable(camOf().rim, a);
  return [x + 9 * Math.cos(a), y + (9 + extra) * Math.sin(a) * camOf().ar, s];
}
const camOn = () => !!globalThis.document?.documentElement.dataset.cam;

// emote: { emoji, el } (el = ms since it was sent; a negative delay keeps the float steady across re-renders).
// An emoji floats big, a picture token (CUSTOM) as its image, anything else as a speech bubble (typed text wraps;
// at a side seat it leans inward so it stays on screen).
function emoteHtml(e, x) {
  const at = `style="animation-delay:-${Math.round(e.el)}ms"`;
  if (isCustom(e.emoji)) return `<img class="emote" src="${CUSTOM[e.emoji]}" alt="${esc(e.emoji.replace("-", " "))}" ${at}>`;
  if (!isSaid(e.emoji)) return `<span class="emote" ${at}>${esc(e.emoji)}</span>`;
  return `<span class="emote say${isPhrase(e.emoji) ? "" : " typed"}${x < 35 ? " l" : x > 65 ? " r" : ""}" ${at}>${esc(e.emoji)}</span>`;
}
// menu: null, or the open seat's card (app.js seatMenu): { muted, report, reported, kind, name, lb, ask, player, friends, newTab }.
// tap: the name or the figure opens that card (another person's seat); the name is the one a keyboard reaches. The card is a small profile: avatar, leaderboard name, rank and
// rating (from the `player` reply for `ask`), Add friend / its state, a Profile link, then Mute and Report.
function seatMenu(i, m, avatar) {
  const p = m.player, found = p && !p.missing;
  const elo = !m.ask ? `<span class="aside">${m.kind === "bot" ? "Bot" : "Guest · not ranked"}</span>`
    : !p ? `<span class="aside">Loading…</span>`
    : found && p.rating != null ? `${tierChip(p.rating, p.rated.matches)}<b class="elo">${p.rating}</b>`
    : tierChip(null, found ? p.rated?.matches : 0);
  const shown = m.lb ?? m.name, also = m.lb && m.lb !== m.name ? `<small>at the table: ${esc(m.name)}</small>` : "";
  const link = found ? `<a class="btn ghost" href="#player=${encodeURIComponent(p.name ?? m.ask)}"${m.newTab ? ' target="_blank" rel="noopener"' : ""}>Profile</a>` : "";
  const acts = friendBtn(m.lb, m.friends) + link;
  return `<div class="seatmenu seatcard" role="dialog" aria-label="${esc(shown)}"><div class="pchd">${avatar === undefined ? "" : `<span class="pcav">${avatarSvg(avatar)}</span>`}<div><b class="pcname">${esc(shown)}</b>${m.kind === "bot" ? ' <span class="tag">bot</span>' : ""}${also}</div></div>` +
    `<div class="pcelo">${elo}</div>${acts ? `<div class="pcacts">${acts}</div>` : ""}<hr>` +
    `<button type="button" data-act="mute" data-seat="${i}">${m.muted ? "Unmute messages" : "Mute messages"}</button>` +
    (m.report ? `<button type="button" data-act="report" data-seat="${i}"${m.reported ? " disabled" : ""}>${m.reported ? "Reported" : "Report"}</button>` : "") + `</div>`;
}
// Camera views only (camera.css): avatar (a key, or null for an open chair; undefined draws none; avatars.js
// picks it), fan (cards held in front, null for none), count (cards left, on a chip to the avatar's left;
// it stands in for the line under the name), out (gone out: stands back from the table), fx ({ kind: "play" | "pass" | "out", el }: a one-off
// move animation, el ms in), typing (a typing bubble), back (the table's deck, whose back the held cards show). Every
// animation resumes mid-way on a re-render (negative delays).
const FAN_MAX = 13;
// Auras (cosmetics.js AURAS; art in avatars.js AURA_ART, "frost" and "bloom"): bits behind the wearer's face, snow (or
// petals) over them, and their quarter of the table's rim iced over or in flower (rimHtml turns it to their seat).
const rimHtml = (avs, me, n) => avs.map((a, i) => AURA_ART[auraOf(a)] ? `<div class="icerim" style="rotate:${angle((i - (me ?? 0) + n) % n, n) + 90}deg">${AURA_ART[auraOf(a)].rim}</div>` : "").join("");
function avatarHtml({ i, avatar, fan, typing, count, frame, back = null }) {
  if (avatar === undefined) return "";
  // frame: a season top-3 finish ("gold" | "silver" | "bronze", server board.frameOf) rings the face.
  const art = AURA_ART[auraOf(avatar)];
  const face = `${art ? art.bits : ""}<span class="face${frame ? ` frame-${frame}` : ""}">${art ? avatarSvg(avatar).replace(/<\/svg>$/, `${art.snow}</svg>`) : avatarSvg(avatar)}</span>`;
  const k = Math.min(fan ?? 0, FAN_MAX);
  const cb = k || count ? cardBackSvg(back) : "";
  const cards = k ? `<span class="fan" aria-hidden="true">${Array.from({ length: k }, (_, j) => `<i style="--j:${(j - (k - 1) / 2).toFixed(1)}">${cb}</i>`).join("")}</span>` : "";
  const dots = typing ? `<span class="typing" aria-label="typing"><i></i><i></i><i></i></span>` : "";
  const chip = count ? `<span class="cnt${count <= 2 ? " low" : ""}" title="${count} card${count === 1 ? "" : "s"} left"><i class="cb" aria-hidden="true">${cb}</i>${count}</span>` : "";
  return `${face}${cards}${dots}${chip}`;
}

// A seat's spot on the ring for display slot d, which may be fractional mid-spin (app.js spins the table when a
// watcher opens another hand). [left%, top%].
export const seatSpot = (d, n) => pos(d, n).slice(0, 2);

const short = (name) => name.replace(/ v[\d.]+(?= #\d+$)/, ""); // "stackerbot v0.1 #3": one short line, so the number that tells the bots apart is what stays
// peek: the avatar opens this seat's hand (you watch, or you're out); "on" marks the hand open now.
function pod({ i, d, n, name, sub, status, cls, control = "", emote = null, tap = false, menu = null, avatar, fan = null, fx = null, typing = false, count = null, out = false, frame = null, deckBack = null, peek = null }) {
  const away = out && camOn() ? 7 : 0;
  const [x, y, sc] = pos(d, n, away);
  // Just gone out: the step back starts from the old spot (camera.css "stepaway").
  const [x0, y0] = away ? pos(d, n) : [x, y];
  const back = fx?.kind === "out" && away ? `;--bx:${(x0 - x).toFixed(2)}cqw;--by:${((y0 - y) / camOf().ar).toFixed(2)}cqw` : "";
  const label = esc(short(name));
  const nm = tap ? `<button type="button" class="nm" data-act="seatMenu" data-seat="${i}" aria-haspopup="menu">${label}</button>` : `<span class="nm">${label}</span>`;
  const now = Math.round(globalThis.performance?.now() ?? 0);
  // left / right: a side seat; up: one of the upper side seats, whose foot is close to the rim; tight: a neighbour
  // stands close where this seat's chip would go (just below a middle side seat at 7 and 8 seats, beside the top seat
  // at 6 and 8 and the bottom seat at 7 and 8: the bottom seat's neighbours stand higher, so they have to be closer
  // to crowd it). camera.css places the cards-left chip by these (at 3 and 4 seats it pinwheels them instead: far, the
  // top row, which also stays put when a phone table sits lower, mobile.css --drop; down, the lower half).
  const sideOf = (sx) => (sx > 55 ? "right" : sx < 45 ? "left" : ""), side = sideOf(x), up = y < 35;
  const near = [pos((d + 1) % n, n), pos((d + n - 1) % n, n)];
  const tight = side ? !up && near.some(([nx, ny]) => sideOf(nx) === side && ny > y && ny - y < 40) : near.some(([nx]) => Math.abs(nx - x) < (y < 50 ? 40 : 36));
  const aura = auraOf(avatar), anim = emote && !emote.typed && Object.hasOwn(ANIMS, emote.emoji) ? ANIMS[emote.emoji] : null, glyph = anim?.[0] === "brew" ? BREW : anim?.[1];
  const more = [aura && `aura-${aura}`, fx && `fx-${fx.kind}`, typing && "typing", emote && "talking", anim && `emo-${anim[0]}`, side, y < 15 && "far", up && "up", y > 60 && "down", tight && "tight"].filter(Boolean).map((c) => " " + c).join("");
  // --ux/--uy: the unit step from the table's centre out through this seat, so a skin can set its seats further back
  const outA = (angle(d, n) * Math.PI) / 180;
  const vars = `;--ph:-${(now + i * 730) % 3200}ms;--bph:-${(now + i * 2900) % 9000}ms;--ux:${Math.cos(outA).toFixed(3)};--uy:${Math.sin(outA).toFixed(3)}${fx ? `;--fel:-${Math.round(fx.el)}ms` : ""}${emote ? `;--tel:-${Math.round(emote.el)}ms` : ""}${back}`;
  return `<div class="pod ${cls}${more}" data-seat="${i}" data-pod="${i}" style="left:${x.toFixed(2)}%;top:${y.toFixed(2)}%;--s:${sc.toFixed(3)}${vars}"><div class="av${peek ? " peek" : ""}"${peek ? ` data-act="view" data-seat="${i}" role="button" tabindex="0" aria-pressed="${peek === "on"}" aria-label="See ${esc(name === "You" ? "your" : `${name}'s`)} cards"` : tap ? ` data-act="seatMenu" data-seat="${i}"` : ""}><span class="num" aria-hidden="true">${plaque(i)}</span>${avatarHtml({ i, avatar, fan, typing, count, frame, back: deckBack })}${glyph && avatar !== undefined ? `<span class="emofx" aria-hidden="true">${glyph}</span>` : ""}</div>` +
    `${nm}${sub ? `<span class="ct">${esc(sub)}</span>` : ""}<span class="st">${esc(status)}</span>${control}${menu ? seatMenu(i, menu, avatar) : ""}${emote ? emoteHtml(emote, x) : ""}</div>`;
}
// A rating's rank in words: "Gold II", "Placement 2/5" in the placement matches, "Unranked" before them.
const rankText = (rating, matches) => { const r = rankOf(rating, matches); return r.name ?? (matches > 0 && matches < RANK_MIN_MATCHES ? `Placement ${matches}/${RANK_MIN_MATCHES}` : r); };
// The same as a chip in the tier's colour.
const tierChip = (rating, matches) => { const r = rankOf(rating, matches); return `<span class="rank ${(r.tier ?? r).toLowerCase()}"><i aria-hidden="true"></i>${rankText(rating, matches)}</span>`; };
const day = (t) => new Date(t).toLocaleDateString(undefined, { month: "short", day: "numeric" });
// Shown season number: the server's season 2 (fixed points) is Season 1; the first one, before it, is Season 0.
const sn = (n) => n - 1;
// "Season 1 · ends Dec 21"; nothing until the server has said which season it is.
const seasonLine = (s) => (s?.season ? `Season ${sn(s.season)}${s.seasonEnds ? ` · ends ${day(s.seasonEnds)}` : ""}` : "");

// Small deterministic jitter so the pile looks thrown, not stacked, and stays still across re-renders.
function jitter(seed) {
  let t = (seed * 2654435761) >>> 0;
  return () => { t = (t + 0x6d2b79f5) >>> 0; let x = Math.imul(t ^ (t >>> 15), 1 | t); x ^= x + Math.imul(x ^ (x >>> 7), 61 | x); return ((x ^ (x >>> 14)) >>> 0) / 4294967296; };
}
// land: ms since the top play arrived (null: no animation). It slides in from the seat that played it. The plays under
// it get the same clock as --sk (the Pool scene sinks them a step when a play lands on them).
// deck: the table's deck (lobby.deck, the host's): every card on the pile is drawn in it.
// p.from: a play you threw (app.js takeThrow): { x, y, r }, px from the pile's middle and degrees. It lands from there, not from your seat.
// sweep: the trick is over, so when these plays leave they go to the top one's seat (feel.css "sweep") instead of fading.
export function pileHtml(pile, land, me = 0, n = 4, deck = {}, sweep = false) {
  const won = sweep && pile.at(-1)?.seat != null ? flat((pile.at(-1).seat - me + n) % n, n) : null;
  const to = won ? `;--wx:${(won[0] - 50).toFixed(1)}cqw;--wy:${(won[1] - 48).toFixed(1)}cqw` : "";
  return pile.map((p, k) => {
    const top = k === pile.length - 1;
    const r = jitter(p.cards[0] * 31 + p.cards.length); // by its cards, not its place: only the last few plays are drawn, so places shift
    const spread = top ? 0.35 : 1;
    const dx = (r() - 0.5) * 70 * spread, dy = (r() - 0.5) * 44 * spread, rot = (r() - 0.5) * (top ? 12 : 40);
    let from = "";
    if (top && land !== null && p.seat != null) {
      const [x, y] = flat((p.seat - me + n) % n, n);
      const at = p.from ? `;--fx:${(p.from.x - dx).toFixed(1)}px;--fy:${(p.from.y - dy).toFixed(1)}px;--fr:${(p.from.r - rot).toFixed(1)}deg;--fs:1.16;--fo:1` : `;--fx:${(x - 50).toFixed(1)}cqw;--fy:${(y - 48).toFixed(1)}cqw`;
      from = `${at};--wt:${Math.min(p.cards.length, 5)};--el:${Math.round(land)}ms`;
    } else if (!top && land !== null) from = `;--sk:${Math.round(land)}ms`;
    // a landing plays once, as it lands; a dart (Casino) stays stuck in its cards for as long as they are on the pile
    const fx = p.fx && ((top && from) || p.fx === "dart") ? ` fx-${p.fx}` : "";
    return `<div class="play${top ? " top" : " old"}${top && from ? " land" : ""}${fx}" style="--dx:${dx.toFixed(1)}px;--dy:${dy.toFixed(1)}px;--rot:${rot.toFixed(1)}deg;z-index:${k}${from}${to}" data-out="${won ? "sweep" : "fade"}" data-key="${p.seat}:${p.cards.join()}">${cardsHtml(p.cards, { themes: deck })}</div>`;
  }).join("");
}

// Milk bomb: one canvas per spill this trick, under the plays; milkfx.js draws on it. spills: [{ id }].
const milkHtml = (spills) => spills.map(({ id }) => `<div class="milk" data-out="fade" data-key="m${id}" aria-hidden="true"><canvas width="${MILK_PX}" height="${MILK_PX}"></canvas></div>`).join("");

// Patio-table clutter (bottle caps, stray cards, cup stains) near the rim. Seeded once per page load, so it is
// different every visit but stays put across re-renders. The bottom wedge stays clear for your seat.
const LOAD_SEED = (Math.random() * 2 ** 31) | 0;
function messHtml(seed, count, near = 18, far = 29) {
  const r = jitter(LOAD_SEED ^ seed);
  const kinds = ["cap gold", "cap silver", "cap red", "cap gold", "stray", "stray", "stain"];
  return `<div class="mess" aria-hidden="true">${Array.from({ length: count }, (_, i) => {
    const a = (125 + (i + 0.1 + r() * 0.8) * (290 / count)) * Math.PI / 180, dist = near + r() * (far - near);
    return `<i class="${kinds[Math.floor(r() * kinds.length)]}" style="left:${(50 + dist * Math.cos(a)).toFixed(1)}%;top:${(50 + dist * Math.sin(a)).toFixed(1)}%;rotate:${Math.round(r() * 360)}deg"></i>`;
  }).join("")}</div>`;
}
const seedOf = (s) => [...String(s)].reduce((h, c) => (h * 31 + c.charCodeAt(0)) | 0, 7);

// Top-left of the ring, or under Exit on a phone (drawn in both, mobile.css shows one): how many people are watching (lobby.watchers), and the last watcher's emote as a
// "name: message" bubble (e: { name, emoji, el } or undefined).
function watchersHtml(k, e) {
  if (!k && !e) return "";
  const said = e && (isCustom(e.emoji) ? `<img src="${CUSTOM[e.emoji]}" alt="${esc(e.emoji.replace("-", " "))}">` : esc(e.emoji));
  return `<div class="watchers">${k ? `<span class="wcount" role="status">👁 ${k} watching</span>` : ""}${e ? `<span class="wsay" style="animation-duration:${emoteMs(e.emoji)}ms;animation-delay:-${Math.round(e.el)}ms"><b>${esc(e.name)}</b> ${said}</span>` : ""}</div>`;
}
// canEmote: a seated player or a watcher gets the emoji button in the ring's empty top-right corner (the popover is in index.html).
// ice: iceHtml, drawn on the table under the pile.
const ring = (inner, turnSlot, n, canEmote = false, watchers = "", ice = "") =>
  `<div class="ring" data-n="${n}" style="${camStyle()}">${watchers}${canEmote ? `<button type="button" data-act="emote" class="emotebtn" aria-label="Chat: send an emoji or a message">${CHAT}</button>` : ""}<div class="disc"></div>${ice}${turnSlot === null ? "" : `<div class="rimarc" style="--a:${angle(turnSlot, n) + 90}deg" aria-hidden="true"></div>`}${inner}</div>`;

const chips = (list, extra = "") => `<div class="topmeta">${list.map((c) => `<span class="chip">${c}</span>`).join("")}${extra}</div>`;

// ---------- screens ----------
// Landing demo: one trick played round a small table, on a loop (id = rank*8 + suit*2 + deck, suits ♠♣♦♥).
// [display slot, cards or null for a pass]: you, left, top, right.
const DEMO = [[0, [19, 23]], [1, [49, 53]], [2, null], [3, [83, 87]]];
const DEMO_S = 8; // seconds per loop
function demoHtml(look) {
  const n = 4, step = 1.25;
  const css = DEMO.map(([d], k) => {
    const t0 = ((0.6 + k * step) / DEMO_S) * 100, t1 = t0 + (0.55 / DEMO_S) * 100;
    return `@keyframes demo${k}{0%,${t0.toFixed(1)}%{opacity:0;translate:var(--fx) var(--fy);scale:.55}${t1.toFixed(1)}%{opacity:1;translate:0 0;scale:1}84%{opacity:1;translate:0 0;scale:1}92%,100%{opacity:0;translate:0 0;scale:1}}`;
  }).join("");
  const plays = DEMO.map(([d, cards], k) => {
    const [x, y] = flat(d, n);
    const v = `--fx:${(x - 50).toFixed(1)}cqw;--fy:${(y - 50).toFixed(1)}cqw;animation-name:demo${k}`;
    if (!cards) return "";
    return `<div class="dplay" style="${v};--rot:${(k * 7 - 9)}deg;--dx:${(k - 1.5) * 10}px">${cardsHtml(cards)}</div>`;
  }).join("");
  // You at the front, three others round the table. A pass shows as a word under that player, never on the pile.
  const seats = DEMO.map(([d, cards], k) => { const [x, y] = flat(d, n); return `<span class="dseat" style="left:${x.toFixed(1)}%;top:${y.toFixed(1)}%">${avatarSvg([look ?? "plain", "frog", "cowboy", "shark"][k])}</span>` +
    (cards ? "" : `<span class="dpass" style="left:${x.toFixed(1)}%;top:calc(${y.toFixed(1)}% + var(--ds) * .72);animation-name:demo${k}">pass</span>`); }).join("");
  return `<div class="demobox" aria-hidden="true"><div class="demo"><style>${css}.demo .dplay,.demo .dpass{animation-duration:${DEMO_S}s}</style><div class="disc"></div>${messHtml(5, 5, 24, 33)}${seats}<div class="dpile">${plays}</div></div></div>`;
}

// A field's error line: always takes its space, so showing an error never moves the page.
const ferr = (err, at) => `<span class="ferr" role="alert">${err.at === at ? esc(err.msg) : ""}</span>`;

// "You have a seat at table X": shown on home, join and the editor while a match is unfinished.
const tableNow = (lobby) => !lobby ? "" : lobby.phase === "lobby" ? " · waiting to deal" : lobby.phase === "matchOver" ? " · game over" : ` · hand ${lobby.handNumber}, in progress`;
// What being away from an unfinished match does: with only bots there it waits, else your turns pass (server/index.js quitSolo).
const awayNote = (lobby) => lobby?.seats?.filter((s) => s.kind === "human").length !== 1 ? "While you're away your turns pass."
  : lobby.rated && lobby.scores?.some((s) => s > 0) ? "Come back within 5 minutes or it counts as last place." : "The match waits 5 minutes for you.";
export function seatBanner({ code, here, name, lobby, pending }) {
  const what = tableNow(lobby);
  return `<div class="seatbanner"><span><b>Table ${esc(code)}</b>${esc(what)}<br><span class="aside">${here ? (lobby?.phase === "matchOver" ? "Joining another table leaves this one." : "Your game is still going.") : `Your seat${name ? ` as ${esc(name)}` : ""} is saved. ${lobby?.phase === "matchOver" ? "The next match deals once everyone is ready." : awayNote(lobby)}`}</span></span>` +
    (here ? `<a class="btn" href="#lobby=${esc(code)}">${lobby?.phase === "matchOver" ? "Back to your table" : "Continue"}</a>` : `<span class="actions">${btn("forfeit", lobby?.phase === "matchOver" ? "Leave" : "Forfeit", { cls: "ghost" })}${btn("rejoin", name ? `Rejoin as ${name}` : "Rejoin", { pending })}</span>`) + `</div>`;
}

// Home: hero on the left, one tabbed panel on the right. Every pane sits in the same grid cell, so the panel
// is as tall as its tallest pane and switching tabs never moves the page.
export const TABS = ["friends", "play", "ranks", "profile"]; // home's own pages; the bar also holds the Locker, a screen of its own
export const NAV = ["locker", ...TABS];
const LOCKER_ICON = '<path d="M12 8.2V7a2.2 2.2 0 1 0-2.2-2.2"/><path d="M12 8.2 3.6 14.4a1.6 1.6 0 0 0 .9 2.9h15a1.6 1.6 0 0 0 .9-2.9z"/>';
// 24x24 line icons
const TAB_ICON = { locker: LOCKER_ICON, play: '<path d="M8 5.5v13l10-6.5z"/>', friends: '<circle cx="9" cy="8" r="3.2"/><path d="M3 19c.6-3.4 3-5 6-5s5.4 1.6 6 5"/><circle cx="17" cy="9" r="2.6"/><path d="M15.5 14.2c2.6-.3 4.8 1.2 5.5 4.3"/>',
  ranks: '<path d="M5 20V12M12 20V5M19 20v-6"/>', profile: '<circle cx="12" cy="8" r="3.6"/><path d="M4.5 20c.8-4 3.7-6 7.5-6s6.7 2 7.5 6"/>' };
export const TAB_LABEL = { locker: "Locker", friends: "Friends", play: "Play", ranks: "Ranks", profile: "Profile" };
const icon = (paths, cls = "ti") => `<svg class="${cls}" viewBox="0 0 24 24" aria-hidden="true">${paths}</svg>`;
// The bar, on every menu page: along the bottom of a phone, a row of tabs elsewhere. A red count is something waiting for
// you (crates to open and trade offers, friend requests); a quiet one is friends online. away: not on home, so its buttons open pages
// instead of switching tabs.
export function navHtml(tab, { crates = 0, trades = 0, asks = 0, on = 0 } = {}, away = tab === "locker") {
  const home = !away;
  const say = [crates && `${crates} to open`, trades && `${trades} trade offer${trades === 1 ? "" : "s"}`].filter(Boolean).join(", ");
  const count = { locker: say && [crates + trades, say, " hot"], friends: asks ? [asks, `${asks} asking to be friends`, " hot"] : on && [on, `${on} online`, ""] };
  const item = (t) => {
    const at = !home ? (t === tab ? ' aria-current="page"' : "") : ` role="tab" aria-selected="${t === tab}" tabindex="${t === tab ? 0 : -1}"${t === "locker" ? "" : ` aria-controls="pane-${t}"`}`;
    const n = count[t];
    return `<button type="button" id="tab-${t}"${at} data-act="tab" data-tab="${t}">${icon(TAB_ICON[t])}<span>${TAB_LABEL[t]}</span>${n ? `<i class="badge${n[2]}" aria-label="${n[1]}">${n[0]}</i>` : ""}</button>`;
  };
  return `<div class="tabs nav" ${home ? 'role="tablist"' : 'role="navigation"'} aria-label="Home" style="--n:${NAV.length}">${NAV.map(item).join("")}</div>`;
}

// ---------- friends ----------
// A friend's status line, and the button it offers: Join a table still filling, Watch one under way.
const isOn = (f) => f.status !== "offline";
export const onlineCount = (friends) => friends?.friends.filter(isOn).length ?? 0;
// `mine`: the code of the table this browser sits at, so a friend there reads "at your table" with no Join.
function friendStatus(f, mine) {
  if (mine && f.code === mine) return ["at your table", ""];
  if (f.status === "offline") return ["offline", ""];
  if (f.status === "online") return ["online", ""];
  if (f.phase === "lobby") return [f.open ? `${f.open} ${f.open === 1 ? "seat" : "seats"} open` : "at a full table", f.open ? `<a class="btn" href="#lobby=${esc(f.code)}">Join</a>` : ""];
  return ["playing", `<a class="btn ghost" href="#lobby=${esc(f.code)}">Watch</a>`];
}
const nameBtn = (act, name, label, cls = "ghost") => `<button type="button" data-act="${act}" data-name="${esc(name)}" class="btn ${cls}">${esc(label)}</button>`;
// A player in a list: their own avatar, with a green dot while they're on.
const face = (look, on = false) => `<span class="pface${on ? " on" : ""}" aria-hidden="true">${avatarSvg(look ?? "plain")}</span>`;
// A page with nothing on it yet: a picture, what goes here, and the way to fill it.
const blank = (pic, title, line, acts = "") => `<div class="blank">${icon(pic, "bki")}<b>${title}</b><p>${line}</p>${acts ? `<div class="actions start">${acts}</div>` : ""}</div>`;
// One friend: a compact row whose actions slide open under it when its chevron (or the name) is tapped. `primary` is
// the one action shown on the row itself; offline, that can only be an invite, which their phone shows. app.js toggles `.open` in place so the slide animates; `open` keeps it across renders.
function friendRow(f, primary, acts, open, mine) {
  return `<li class="frow${open ? " open" : ""}"><div class="frow-hd"><div class="frow-tog" data-act="frow" data-name="${esc(f.name)}">${face(f.look, isOn(f))}<span class="fn"><b>${esc(f.name)}</b><span class="aside">${esc(f.status === "offline" && primary ? "gets notified" : friendStatus(f, mine)[0])}</span></span></div>${primary ? `<span class="fprim">${primary}</span>` : ""}<button type="button" class="chevbtn" data-act="frow" data-name="${esc(f.name)}" aria-label="Actions for ${esc(f.name)}" aria-expanded="${open}"><span class="chev" aria-hidden="true"></span></button></div>
<div class="frow-dd"${open ? "" : " inert"}><div><div class="frow-acts">${acts}</div></div></div></li>`;
}
// The friends list, on the Friends tab and (with `invite`: { lobby, invited }) in the lobby's Friends sheet, where each
// friend who can be reached and is not at this table gets Invite.
function friendList(fr, err, openRow, invite = null, mine = invite?.lobby.code) {
  const li = (name, status, buttons) => `<li class="frow req"><div class="frow-hd">${face()}<span class="fn"><b>${esc(name)}</b>${status ? `<span class="aside">${esc(status)}</span>` : ""}</span><span class="fprim">${buttons}</span></div></li>`;
  const here = new Set(invite?.lobby.seats.map((s) => s.name));
  const canInvite = (f) => invite && (isOn(f) || f.push) && f.code !== invite.lobby.code && !here.has(f.name);
  const friends = [...fr.friends].sort((a, b) => isOn(b) - isOn(a)).map((f) => {
    const go = friendStatus(f, mine)[1];
    const primary = !invite ? go : !canInvite(f) ? "" : invite.invited.has(f.name) ? `<span class="aside">Invited</span>` : nameBtn("invite", f.name, "Invite", "");
    const acts = (invite ? "" : `<a class="btn ghost" href="#player=${encodeURIComponent(f.name)}">Profile</a>`) + nameBtn("dropFriend", f.name, "Remove friend", "ghost danger");
    return friendRow(f, primary, acts, openRow === f.name, mine);
  }).join("");
  const all = invite && fr.friends.filter((f) => canInvite(f) && !invite.invited.has(f.name)).length > 1 ? `<button type="button" class="btn ghost" data-act="inviteAll">Invite all</button>` : "";
  return `<div class="linkrow"><input id="fname" class="link" maxlength="24" autocomplete="off" placeholder="Their leaderboard name" aria-label="Add a friend by leaderboard name"${err.at === "friend" ? ' aria-invalid="true"' : ""}>${btn("addFriend", "Add")}</div>${ferr(err, "friend")}
${fr.incoming.length ? `<h3 class="kick">Wants to be friends</h3><ul class="fl2">${fr.incoming.map((n) => li(n, "", nameBtn("addFriend", n, "Accept", "") + `<button type="button" class="xbtn" data-act="dropFriend" data-name="${esc(n)}" aria-label="Ignore ${esc(n)}">✕</button>`)).join("")}</ul>` : ""}
${fr.friends.length ? `<div class="kickbar"><h3 class="kick">Friends · ${onlineCount(fr)} on</h3>${all}</div><ul class="fl2">${friends}</ul>` : blank(TAB_ICON.friends, "No friends yet", "Type a friend's leaderboard name above to add them. When they're on, you can join their table in one tap.")}
${fr.sent.length ? `<h3 class="kick">Waiting on them</h3><ul class="fl2">${fr.sent.map((n) => li(n, "request sent", nameBtn("dropFriend", n, "Cancel"))).join("")}</ul>` : ""}`;
}
function friendsPane(fr, err, openRow, mine) {
  if (fr === undefined) return `<p class="aside">Loading…</p>`;
  const textInvite = `<button type="button" data-act="shareApp" class="btn ghost">Text someone an invite</button>`;
  if (!fr.name) return blank(TAB_ICON.friends, "Play with friends", "See who's on and join their table in one tap. Friends find you by your leaderboard name, so pick one first.", btn("pickName", "Pick a name") + textInvite);
  return `${friendList(fr, err, openRow, null, mine)}
${(([b, pop]) => `<p class="aside">You show up to them as <b>${esc(fr.name)}</b> ${b}</p>${pop}`)(helpTip("help-friends", "Friends", ["Friends see when you're on and which table you're at."]))}
<div class="actions start">${textInvite}</div>`;
}
// Lobby: a Friends button, and the sheet it opens: the same list as the Friends tab, with Invite on each row.
function lobbyFriends(fr, lobby, invited, err, openRow, open) {
  if (!fr?.name) return ["", ""];
  const button = `<div class="actions start lfr"><button type="button" class="fbtn" data-act="fsheet" aria-expanded="${open}"><svg viewBox="0 0 24 24" aria-hidden="true">${TAB_ICON.friends}</svg><span>Friends</span>${onlineCount(fr) ? `<i class="badge" aria-label="${onlineCount(fr)} online">${onlineCount(fr)}</i>` : ""}</button></div>`;
  const sheet = `<div class="fsheet${open ? " open" : ""}" data-pop="fsheet" role="dialog" aria-label="Friends"${open ? "" : " inert"}><div class="sthd"><b>Friends</b><button type="button" class="xbtn" data-act="fsheet" aria-label="Close">✕</button></div>${friendList(fr, err, openRow, { lobby, invited })}</div><div class="scrim${open ? " open" : ""}" data-pop="fsheet" data-act="fsheet"></div>`;
  return [button, sheet];
}
// Add-friend control for table seat i, from the seat's leaderboard name (`lb`, set only for humans who have one).
// Nothing for bots, you, or people without a name; their state if already friends or asked.
const seatFriend = (lobby, i, seat, fr) => (i === seat ? "" : friendBtn(lobby.seats[i]?.lb, fr));
function friendBtn(lb, fr) {
  if (!lb || !fr?.name || lb === fr.name) return "";
  if (fr.friends.some((f) => f.name === lb)) return `<span class="aside">Friends</span>`;
  if (fr.sent.includes(lb)) return `<span class="aside">Requested</span>`;
  return nameBtn("addFriend", lb, fr.incoming.includes(lb) ? "Accept" : "Add friend");
}

// Invites from friends: one bar each, above the page.
// (ivmsg, ivx: on home the bar docks over the Stacker Pass strip, where the message wraps to two lines and Dismiss is an ✕)
export const invitesHtml = (invites) => invites.map((v) => `<div class="invite" role="status"><span class="ivmsg"><b>${esc(v.from)}</b> invited you to table <b>${esc(v.code)}</b></span>` +
  `<span class="actions"><a class="btn" href="#lobby=${esc(v.code)}" data-act="takeInvite" data-code="${esc(v.code)}">Join</a><button type="button" class="btn ghost ivx" data-act="dismissInvite" data-code="${esc(v.code)}" aria-label="Dismiss">Dismiss</button></span></div>`).join("");
const nameField = (id, name, err) =>
  `<label class="field"><span>Your name</span><input id="${id}" value="${esc(name)}" maxlength="24" autocomplete="nickname"${err.at === "name" ? ' aria-invalid="true"' : ""}>${ferr(err, "name")}</label>`;
const signed = (n) => (n > 0 ? "+" + n : n < 0 ? "−" + -n : "±0");
const recentLi = (m) => `<li${m.place === 1 ? ' class="won"' : ""}><b>${ordinal(m.place - 1)}</b><span class="of">of ${m.opponents.length + 1} · to ${m.target}</span><span class="vs">vs ${esc(m.opponents.join(", "))}</span><em class="${m.change > 0 ? "up" : m.change < 0 ? "down" : ""}">${!m.rated ? "casual" : m.change === null ? "placement" : signed(m.change)}</em></li>`;
// Trophy case: one medal per season finished top 3. The cell shows the medals (best first, up to 3, then a count);
// tapping it opens the full list with each season.
const MEDAL = ["🥇", "🥈", "🥉"];
function trophiesHtml(list) {
  if (!list?.length) return "—";
  const shown = [...list].sort((a, b) => a.place - b.place).slice(0, 3).map((m) => MEDAL[m.place - 1]).join("");
  const more = list.length > 3 ? `<small> +${list.length - 3}</small>` : "";
  const all = [...list].reverse().map((m) => `<li>${MEDAL[m.place - 1]} ${ordinal(m.place - 1)} · Season ${sn(m.season)}</li>`).join("");
  return `<details class="trophies"><summary>${shown}${more}</summary><ul>${all}</ul></details>`;
}
const stat = (v, label, b = "") => `<div><b${b}>${v}</b><span>${label}</span></div>`;
// A rank's width in its tile, in capital letters (an I or a space is about half of one): pages.css sizes it to fit.
const rankFit = (name) => ` class="rk" style="--w:${[...name].reduce((n, c) => n + (/[Ii ]/.test(c) ? 0.45 : 1), 0).toFixed(1)}"`;
function statsHtml(p, you = true) {
  const rate = p.played ? Math.round((100 * p.won) / p.played) + "%" : "—";
  // A bot fills several seats of one match; its wins and win rate are per seat so they compare with a person's.
  const seats = p.bot && p.matches != null && p.played !== p.matches;
  const chance = p.chance == null ? "" : `${Math.round(100 * p.chance)}%`;
  const even = chance ? ` Even players at the same tables would win about ${chance}.` : "";
  // How wins are counted: behind a "?" on the Wins label; its popover sits outside .pstats, whose span rules would restyle it.
  const [winsBtn, winsPop] = !p.played ? ["", ""] : helpTip("help-wins", "Wins", (seats ? [`Counted per seat: ${p.played} seats over ${p.matches} match${p.matches === 1 ? "" : "es"}. A match where it held 3 seats counts as 3 tries and at most 1 win.`] : []).concat(`Wins are matches finished in first place.${even}`), "How wins are counted");
  return `<div class="pstats">${stat(p.rating ?? "—", "Rating")}${stat(tierChip(p.rating, p.rated?.matches), "Rank", rankFit(rankText(p.rating, p.rated?.matches)))}${stat(p.rank ? "#" + p.rank : "—", p.rank ? `Place, of ${p.ranked}` : "Place")}${stat(trophiesHtml(p.medals), "Trophy case")}${stat(seats ? p.played : (p.matches ?? p.played), seats ? "Seats played" : "Matches")}${stat(p.won, `Wins ${winsBtn}`)}${stat(rate, "Win rate")}${stat(p.finish ? `#${p.finish.place}<small> S${sn(p.finish.season)}</small>` : "—", "Best season")}${stat(p.streak ?? 0, "Best streak")}</div>${winsPop}${p.bot ? "" : valueHtml(p.value)}`;
}
// Value score: how well this person's own choices kept Q, 0 (greedy) to 100 (stackerbot v0.1) (server: leaderboard.js
// valueOf). Shown as a stat row; the "?" opens a native popover in the panel style.
export const VALUE_HELP = [
  "How well you choose your moves. 0 = always playing your lowest card. 100 = playing as well as stackerbot v0.1.",
  "It judges your choices, not your luck. It shows after 100 choices, about 15 hands.",
];
function valueHtml(v) {
  // The popover goes outside .pstats: its div and span rules would otherwise show the closed popover and restyle its text.
  const [help, pop] = helpTip("vhelp", "Value score", VALUE_HELP, "How value score works");
  const moves = v?.moves ?? 0;
  const left = Math.max(0, (v?.min ?? 100) - moves);
  const score = v?.score != null ? `${v.score}<small>/100</small>` : "—";
  const lost = v?.lost != null ? v.lost.toFixed(2) : "—";
  const note = left > 0 ? `<p class="aside">Value score shows after ${left} more choice${left === 1 ? "" : "s"}.</p>` : "";
  return `<div class="pstats vstats"><div><b>${score}</b><span>Value score ${help}</span></div>${stat(lost, "Given up a choice")}${stat(moves, "Choices")}</div>${note}${pop}`;
}
// The Play page: the big button opens a table for friends, the first tile deals a game against bots. Both use the setup you
// used last, which shows on the line between them and opens there.
const TILE_ICON = { cards: '<rect x="4" y="6" width="9.5" height="13" rx="2" transform="rotate(-8 8.7 12.5)"/><path d="M14 5.6l4.4 1.1a1.6 1.6 0 0 1 1.2 2l-2.5 9"/>', bots: '<rect x="4.5" y="8.5" width="15" height="11" rx="3.5"/><path d="M12 8.5V5M9 13v1.6M15 13v1.6M2.2 12.5v3M21.8 12.5v3"/><circle cx="12" cy="3.8" r="1.2"/>', join: '<rect x="3.5" y="6.5" width="17" height="11" rx="2.5"/><path d="M7.5 10.5v3M11 10.5v3M14.5 12h3"/>', learn: '<path d="M4 5.5c3-1 5.5-1 8 1 2.5-2 5-2 8-1v13c-3-1-5.5-1-8 1-2.5-2-5-2-8-1zM12 6.5v13"/>' };
const GEAR = '<path d="M4 7h9M17 7h3M4 17h3M11 17h9"/><circle cx="15" cy="7" r="2"/><circle cx="9" cy="17" r="2"/>';
// seat: a table you still have to finish or give up (app.js). One table at a time, so going back to it is all Play can do.
function playPane({ name, code, target, numPlayers, numDecks, clock, rankedSecs: secs = 30, botWait, pending, dealing, bots, fold, err, seat }) {
  const learn = `<a class="ptile" href="#howto">${icon(TILE_ICON.learn, "pti")}<b>How to play</b><small>${seat ? "The rules" : "Rules and practice"}</small></a>`;
  if (seat) return `${seat.here ? `<a class="btn bigplay" href="#lobby=${esc(seat.code)}">` : `<button type="button" data-act="rejoin" class="btn bigplay"${pending ? " disabled" : ""}>`}<b>Continue</b><small>${seat.lobby?.tutorial ? "Your tutorial" : `Table ${esc(seat.code)}${esc(tableNow(seat.lobby))}`}</small>${seat.here ? "</a>" : "</button>"}
${seat.here ? "" : `<p class="seatnote"><span>${awayNote(seat.lobby)}</span>${btn("forfeit", "Forfeit", { cls: "ghost" })}</p>`}
${ferr(err, "create")}<div class="ptiles">${learn}</div>`;
  const seg = [3, 4, 5, 6, 7, 8].map((n) => `<label><input type="radio" name="numPlayers" value="${n}"${n === numPlayers ? " checked" : ""}><span>${n}</span></label>`).join("");
  const decks = [1, 2].map((d) => `<label><input type="radio" name="numDecks" value="${d}"${d === numDecks ? " checked" : ""}><span>${d} deck${d > 1 ? "s" : ""}</span></label>`).join("");
  const opt = (v, t, now) => `<option value="${v}"${String(v) === String(now) ? " selected" : ""}>${t}</option>`;
  const ranked = isRankedSetup({ numPlayers, target, moveSecs: clock, rankedSecs: secs });
  if (err.at === "name") fold = "setup";
  if (err.at === "code") fold = "join";
  const slide = (id, body, open = fold === id) => `<div class="fold${open ? " open" : ""}" id="fold-${id}"${open ? "" : " inert"}><div>${body}</div></div>`;
  const tile = (art, attrs, title, sub, off = pending) => `<button type="button" class="ptile" ${attrs}${off ? " disabled" : ""}>${icon(TILE_ICON[art], "pti")}<b>${title}</b><small>${sub}</small></button>`;
  return `<button type="button" data-act="create" class="btn bigplay long"${pending ? " disabled" : ""}><b>Play with friends</b><small>Open a table and invite them</small></button>
<div class="setup"><button type="button" class="setline" data-act="fold" data-fold="setup" aria-expanded="${fold === "setup"}" aria-controls="fold-setup">${icon(GEAR, "pti")}<span>${numPlayers} players · first to ${esc(target || 6)} · ${Number(clock) ? `${clock}s` : "no clock"}</span><em class="${ranked ? "ranked" : ""}">${ranked ? "Ranked" : "Casual"}</em>${icon('<path d="m7 10 5 5 5-5"/>', "chv")}</button>
${slide("setup", `<fieldset class="field"><legend>Players</legend><div class="seg">${seg}</div></fieldset>
<fieldset class="field" id="decks"${DECK_CHOICE.includes(numPlayers) ? "" : " hidden"}><legend>Decks</legend><div class="seg seg2">${decks}</div></fieldset>
<div class="setrow"><label class="field"><span>Play to</span><input id="target" type="number" inputmode="numeric" min="1" value="${esc(target)}"></label>
<label class="field"><span>Move time</span><select id="clock" class="clock">${[0, 10, 15, 20, 30, 45, 60].map((v) => opt(v, v ? `${v} sec` : "None", clock)).join("")}</select></label>
<label class="field"><span>Bots think</span><select id="botwait" class="clock">${[["1", "1 sec"], ["3-5", "3-5 sec"], ["6-8", "6-8 sec"]].map(([v, t]) => opt(v, t, botWait)).join("")}</select></label></div>
${nameField("name", name, err)}
<p class="aside">${ranked ? "Counts toward your rank." : `Won't count toward your rank. Ranked is 4 players, first to 6, ${secs} seconds.`}</p>`)}</div>
${ferr(err, "create")}
${slide("ways", `<div class="ptiles">${tile("bots", `data-act="quick"${bots ? "" : " data-why"}`, "Play bots", dealing ? "Dealing…" : bots ? "Starts right away" : `None play ${numPlayers} players yet`, pending || !bots)}${tile("join", `data-act="fold" data-fold="join" aria-expanded="${fold === "join"}" aria-controls="fold-join"`, "Join a table", "Enter a code")}${learn}</div>`, fold !== "setup")}
${slide("join", `<div class="joinrow"><input id="code" value="${esc(code)}" maxlength="12" autocapitalize="characters" autocomplete="off" enterkeyhint="go" placeholder="Table code" aria-label="Table code"${err.at === "code" ? ' aria-invalid="true"' : ""}>${btn("join", "Join", { pending })}</div>${ferr(err, "code")}`)}`;
}
// Your rank on the Ranks tab: the tier, how far it is to the next one, and the button that plays for it.
function rankCard(p, play) {
  if (!p) return "";
  const n = p.rated?.matches ?? 0, r = rankOf(p.rating, n), step = r.tier ? rankStep(p.rating) : null, left = RANK_MIN_MATCHES - n;
  const [part, line] = !r.tier ? [n / RANK_MIN_MATCHES, `${left} ranked match${left === 1 ? "" : "es"} to go until your rank is revealed`] : step ? [step.part, `${step.left} point${step.left === 1 ? "" : "s"} to ${step.to}`] : [1, "The top rank"];
  return `<section class="rankcard ${(r.tier ?? r).toLowerCase()}"><span class="gem" aria-hidden="true"><i></i><em>${r.div ?? ""}</em></span><div><b>${r.name ?? (n ? "Placement" : r)}</b><span class="rksub">${r.tier ? `${p.rating} rating${p.rank ? ` · #${p.rank} of ${p.ranked}` : ""}` : `${n} of ${RANK_MIN_MATCHES} placement matches played`}</span><span class="rkbar"><i style="width:${Math.round(100 * part)}%"></i></span><small>${line}</small></div>${play ? `<div class="actions start">${btn("ranked", "Play ranked")}<a class="btn ghost" href="#ratings">How it works</a></div>` : ""}</section>`;
}
function panes(form) {
  const { err, board, profile, look, friends, openRow, myTable, pid, codeErr, saved, locker, site } = form;
  const top = (board ?? []).slice(0, 5);
  const mine = board?.find((r) => r.me);
  const row = (r, i) => `<li><a class="prow p${i + 1}${r.me ? " me" : ""}" href="${r.me ? "#profile" : `#player=${encodeURIComponent(r.name)}`}"><span class="pl">${i + 1}</span>${face(r.bot ? "robot" : r.look)}<b>${esc(r.name)}${r.bot ? ' <span class="tag">bot</span>' : ""}</b><span class="rt">${r.rating ?? "—"}</span></a></li>`;
  return {
    play: playPane(form),
    friends: friendsPane(friends, err, openRow, myTable),
    ranks: board === undefined ? `<p class="aside">Loading…</p>`
      : `${rankCard(profile, !form.seat)}${top.length ? `<div class="kickbar"><h3 class="kick">Top players</h3><a class="morelink" href="#leaderboard">See all</a></div><ol class="prows">${top.map(row).join("")}${mine && !top.includes(mine) ? row(mine, board.indexOf(mine)) : ""}</ol>`
        : blank(TAB_ICON.ranks, "The table is empty", "Nobody has a rank yet this season. Finish 5 ranked matches to be the first.")}`,
    profile: profile === undefined ? `<p class="aside">Loading…</p>` : profileHtml(profile, pid, codeErr, saved, look, locker, site, null, { sound: form.sound, buzz: form.buzz }),
  };
}
// Whether a match will count, as a chip. Shown before it is too late to change: the target on the home form,
// the bots in the lobby. The server's lobby.rated is the answer once every chair is filled.
// The one ranked setup; must match RANKED in server/index.js. s.rankedSecs: the ranked move time there (cosmetics.js
// rankedSecs); an older server sends none, and ranks 30.
export const RANKED = { numPlayers: 4, target: 6 };
export const isRankedSetup = (s) => Number(s.numPlayers) === RANKED.numPlayers && Number(s.target) === RANKED.target && Number(s.moveSecs) === (s.rankedSecs ?? 30);
const casual = (why) => `<span class="rankchip">Casual · ${why}</span>`;
const clockChip = (lobby) => (lobby.moveSecs ? `${lobby.moveSecs}s a move${lobby.rated ? " · ranked" : ""}` : "no move clock") + (lobby.botWait ? ` · bots ${lobby.botWait.replace("-", "–")}s` : "");
function rankChip(lobby, full) {
  if (!isRankedSetup(lobby)) return casual(`only 4 players, first to 6, ${lobby.rankedSecs ?? 30}s a move ranks`);
  if (full && lobby.rated) return `<span class="rankchip ranked">Ranked match</span>`;
  if (full && lobby.seats.some((s) => s.kind === "bot")) return casual("only stackerbots and players with a name rank");
  return "";
}
export function homeHtml({ tab = "play", ...form }) {
  const p = panes(form);
  const body = TABS.map((t) => `<div class="pane" role="tabpanel" id="pane-${t}" aria-labelledby="tab-${t}"${t === tab ? "" : " inert"}>${p[t]}</div>`).join("");
  // rewards: the Stacker Pass and your crates (locker.js rewardsRow), above the logo; invites dock over the row (app.js).
  return `<div class="home at-${tab}${form.fold && tab === "play" ? ` f-${form.fold}` : ""}">
<div class="hero"><div class="bpslot" id="bpslot">${form.rewards ?? ""}</div><span class="kick">by patio</span><h1>Stacker</h1>${demoHtml(form.look)}</div>
<section class="panel tabbed">${navHtml(tab, form.waiting)}${tab === "play" && form.seat ? "" : form.banner}<div class="panes">${body}</div></section></div>`;
}

// A page one step in from a tab (the Locker and past games from Profile, a player from the leaderboard): a way back.
export const backLink = (href, label) => `<a class="backlink" href="${href}"><span aria-hidden="true">‹</span>${esc(label)}</a>`;

// Profile. pid null: someone else's page, opened from the leaderboard or a friend: their name, bio, stats and
// matches. Otherwise yours, the whole Profile tab in one scroll: your avatar (it opens the Locker), the two places
// you go from here (the Locker, past games) as equal tiles up top, then your stats and matches, your name, bio and
// table code, and your player code (the only way to move between browsers).
// locker: { have, all, crates } for the Locker tile (locker.js lockerSummary), or null while it loads.
// An avatar as a round badge, linking to that Locker: yours to change it, someone else's (name) to look through it.
// A long name shrinks to fit rather than break inside a word: --w is its longest word (pages.css .pname).
const fit = (name) => ` style="--w:${Math.max(...(name || "You").split(/\s+/).map((w) => w.length))}"`;
const badge = (look, cls = "", name = null) => `<a class="pbadge${cls ? ` ${cls}` : ""}" href="${name === null ? "#locker" : `#locker=${encodeURIComponent(name)}`}" aria-label="${name === null ? "Your look: change it in the Locker" : `${esc(name)}'s look: see their Locker`}">${avatarSvg(look)}</a>`;
const recentHtml = (p) => p.recent.length ? `<h3 class="kick">Last ${p.recent.length === 1 ? "match" : `${p.recent.length} matches`}</h3><ol class="recent">${p.recent.map(recentLi).join("")}</ol>` : `<p class="aside">No finished matches yet.</p>`;
const DOOR_ICON = { locker: LOCKER_ICON,
  games: '<path d="M4.6 12a7.6 7.6 0 1 0 2.2-5.4"/><path d="M4.5 3.8v3.6h3.6M12 8v4.4l3 1.9"/>' };
const door = (href, icon, title, sub, count = 0) => `<a class="pdoor" href="${href}"><svg viewBox="0 0 24 24" aria-hidden="true">${DOOR_ICON[icon]}</svg><span><b>${title}</b><small>${sub}</small></span>${count ? `<i class="badge" aria-label="${count} to open">${count}</i>` : ""}</a>`;
// site: where invite links point (app.js serverOrigin()).
export function profileHtml(p, pid, codeErr = "", saved = null, look = null, locker = null, site = "https://stackerbot.org", friends = null, { sound = true, buzz = null, back = ["#leaderboard", "Leaderboard"] } = {}) {
  if (pid === null) {
    const body = !p || p.wait ? `<p class="aside loading">Loading…</p>`
      : p.missing ? `<p class="aside">No ranked player goes by that name.</p>`
      : `<div class="pcol">${statsHtml(p, false)}</div>
<div class="pcol">${recentHtml(p)}</div>`;
    return `<div class="narrow profilepage">${backLink(...back)}<section class="panel pmain"><div class="phead">${p?.locker ? badge(p.locker.look, "", p.name ?? p.ask) : p?.bot ? face("robot") : p?.wait ? `<span class="pbadge"></span>` : ""}<div class="phname"><h2 class="pname"${fit(p?.name ?? p?.ask)}>${esc(p?.name ?? p?.ask ?? "") || "Player"}${p?.bot ? ` <span class="tag">bot</span>` : ""}</h2>${p?.bio ? `<p class="bio">${esc(p.bio)}</p>` : ""}</div>${p?.locker ? `<a class="btn plocker" href="#locker=${encodeURIComponent(p.name ?? p.ask)}">Locker</a>` : ""}</div>${p && !p.missing && !p.bot && !p.wait ? `<div class="pfr">${friendBtn(p.name, friends)}</div>` : ""}<div class="pgrid">${body}</div></section></div>`;
  }
  const head = `<div class="phead">${badge(look)}<div class="phname"><p class="pname"${fit(p?.name)}>${esc(p?.name ?? "") || "You"}${p?.rating === null && !p.rated?.matches ? ' <span class="tag">unranked</span>' : ""}</p>${p?.bio ? `<p class="bio">${esc(p.bio)}</p>` : ""}</div></div>`;
  if (!p) return `<div class="pyou">${head}<p class="aside">Loading…</p></div>`;
  const doors = `<div class="pdoors">${door("#locker", "locker", "Locker", !locker ? "Your look, decks and crates" : locker.crates ? `${locker.crates} crate${locker.crates === 1 ? "" : "s"} to open` : `${locker.have} of ${locker.all} unlocked`, locker?.crates)}${door("#games", "games", "Past games", "Replay a hand")}</div>`;
  const ok = (what) => (saved === what ? ` <span class="aside">Saved</span>` : "");
  const box = (html) => `<section class="pbox">${html}</section>`;
  const edit = `<h3 class="kick">Name, bio and table</h3>
${(([b, pop]) => `<label class="field" for="pname"><span>Leaderboard name ${b}</span></label>${pop}`)(helpTip("help-pname", "Leaderboard name", [`Your name for ${p.season ? `Season ${sn(p.season)}` : "this season"}. Once you save it, it is locked until the season ends.`, "The name you use at a table is set on the Play page."]))}<div class="linkrow"><input id="pname" class="link" maxlength="24" autocomplete="nickname" value="${esc(p.name ?? "")}"${p.named ? " disabled" : ""}>${p.named ? "" : btn("rename", "Save", { cls: "ghost" })}</div>${ok("rename")}
${p.named ? `<p class="aside">Locked until Season ${p.season ?? 1}${p.seasonEnds ? ` (${day(p.seasonEnds)})` : ""}.</p>` : ""}
${(([b, pop]) => `<label class="field" for="pbio"><span>Bio ${b}</span></label>${pop}`)(helpTip("help-pbio", "Bio", ["Up to 120 characters. Anyone can see it, so keep it friendly. Clear it and save to remove it."]))}<div class="linkrow"><input id="pbio" class="link" maxlength="120" autocomplete="off" placeholder="A line about you, for anyone who opens your profile" value="${esc(p.bio ?? "")}">${btn("setBio", "Save", { cls: "ghost" })}</div>${ok("setBio")}
${(([b, pop]) => `<label class="field" for="pcode"><span>Your table code ${b}</span></label>${pop}`)(helpTip("help-pcode", "Table code", ["Every table you start opens at this code, so your group can keep the same link. 3 to 8 letters or digits, and nobody else can take it."]))}<div class="linkrow"><input id="pcode" class="link" maxlength="8" autocapitalize="characters" autocomplete="off" placeholder="Picked when you first host" value="${esc(p.code ?? "")}">${btn("setCode", "Save", { cls: "ghost" })}</div>${ok("setCode")}`;
  const code = `${(([b, pop]) => `<h3 class="kick">Your player code ${b}</h3>${pop}`)(helpTip("help-mycode", "Player code", ["There are no accounts. This code is how Stacker knows you: it holds your name and rating.", "If you clear your browser, reinstall the app or switch devices, paste it below to get them back."]))}
<p class="aside">Keep it private: anyone with the code can play as you.</p>
<div class="linkrow"><input id="mycode" readonly value="${esc(pid)}" class="link" aria-label="Your player code" onfocus="this.select()"><button type="button" data-act="copy" data-src="mycode" class="btn ghost">Copy</button></div>
<label class="field" for="usecode"><span>Use a saved code</span></label><div class="linkrow"><input id="usecode" class="link" autocomplete="off"${codeErr ? ' aria-invalid="true"' : ""}><button type="button" data-act="useCode" class="btn ghost">Use</button></div>
${codeErr ? `<p class="ferr">${esc(codeErr)}</p>` : ""}`;
  const stacked = p.stacked ? `<div class="actions start"><a class="btn" href="#stacked">Your Season ${sn(p.stacked.season)}, Stacked</a></div>` : ""; // last season's recap (stacked.js)
  const invite = `<h3 class="kick">Invite a friend</h3><p class="aside">Someone new who opens your link, or types your name when Stacker asks who invited them, gets a Legendary crate, and so do you.</p>
${p.name ? `<div class="linkrow"><input id="reflink" readonly value="${esc(`${site}/#ref=${encodeURIComponent(p.name)}`)}" class="link" aria-label="Your invite link" onfocus="this.select()"><button type="button" data-act="copy" data-src="reflink" class="btn ghost">Copy</button></div>` : `<div class="actions start">${btn("pickName", "Pick a name to get your link")}</div>`}`;
  return `<div class="pyou">${head}${doors}${p.played || p.value?.moves ? box(`<h3 class="kick">Stats</h3>${statsHtml(p)}${stacked}`) + box(recentHtml(p)) : box(blank(TAB_ICON.ranks, "No matches yet", "Finish a match and your wins, rank and best streak show up here."))}${box(invite)}${box(edit)}${box(`<h3 class="kick">Sound</h3>${tog("soundpref", "Game sounds", sound)}${buzz == null ? "" : tog("buzzpref", "Vibration", buzz)}`)}${box(code)}
<p class="aside plinks"><a href="/how-to-play.html">Rules</a> · <a href="/support.html">Support and reporting a player</a> · <a href="/privacy.html">Privacy</a></p></div>`;
}

// Past games: pick one of your recent matches or type a table code, then a hand; the review stepper mounts in #review.
// list: your matches (undefined while loading). match: the open one (null: none found). hand: its index.
const when = (t) => new Date(t).toLocaleString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
const matchLabel = (m) => `${when(m.t)} · ${m.code} · ${m.names.map((n, i) => `${i === m.me ? "You" : n} ${m.scores[i]}`).join(", ")}`;
export function gamesHtml({ list, match, hand = 0, code = "", err = "" }) {
  const pick = list === undefined ? `<label class="field" for="pastpick"><span>Your recent games</span></label><select id="pastpick" class="pastpick" disabled><option>Loading your games…</option></select>`
    : list.length === 0 ? blank(TILE_ICON.cards, "No games yet", "Every hand you finish shows up here, so you can step through it and see what the bot would have played.")
    : `<label class="field" for="pastpick"><span>Your recent games</span></label><select id="pastpick" class="pastpick"><option value="">Pick a game…</option>${list.map((m) => `<option value="${esc(m.id)}"${match?.id === m.id ? " selected" : ""}>${esc(matchLabel(m))}</option>`).join("")}</select>`;
  const hands = match
    ? `<section class="panel"><h2>Table ${esc(match.code)}</h2><p class="aside">${match.numPlayers} players · first to ${match.target} · ${match.names.map((n, i) => `${esc(n)}${i === match.me ? " (you)" : ""} ${match.scores[i]}`).join(", ")}</p>
<label class="field" for="pasthand"><span>Hand</span></label><select id="pasthand" class="pasthand">${match.hands.map((h, i) => `<option value="${i}"${i === hand ? " selected" : ""}>Hand ${i + 1}${match.me >= 0 ? ` · you ${h.points[match.me] > 0 ? "+" : ""}${h.points[match.me]}` : ""}</option>`).join("")}</select>
<div id="review"></div></section>` : "";
  return `<div class="overgrid">${backLink("#profile", "Profile")}<section class="panel"><h2>Review past games</h2>${pick}
<label class="field" for="pastcode"><span>${list?.length ? "Or a table code" : "Table code"}</span></label><div class="linkrow"><input id="pastcode" class="link" autocomplete="off" autocapitalize="characters" maxlength="8" placeholder="From a table you played at" value="${esc(code)}"${err ? ' aria-invalid="true"' : ""}><button type="button" data-act="pastCode" class="btn ghost">Open</button></div>
${err ? `<p class="ferr">${esc(err)}</p>` : ""}</section>${hands}</div>`;
}

// How to play: one step at a time. Cards are drawn with the same faces as the game.
const c = (rank, suit, deck = 1) => rank * 8 + suit * 2 + deck;
const show = (ids, label = "") => `<figure class="hshow"><div class="hcards">${ids.map((id) => cardSvg(id)).join("")}</div>${label ? `<figcaption>${esc(label)}</figcaption>` : ""}</figure>`;
export const HOWTO = [
  ["Empty your hand", `<p>Everyone gets a hand of cards. Take turns playing onto the middle. Get rid of all your cards before anyone else.</p><p>The hand ends as soon as two players are out. First out scores <b>+2</b>, second out <b>+1</b>, everyone else 0. With 6+ players (two decks) the hand runs until three are out: <b>+3</b>, <b>+2</b>, <b>+1</b>. First to the target score wins the match.</p>`],
  ["Card order", `<p>3 is the lowest card and 2 is the highest. Between two cards of the same rank, the suit decides: ♠ is lowest, then ♣, ♦, and ♥ is highest.</p>${show([c(0, 0), c(4, 2), c(10, 3), c(11, 1), c(12, 3)], "low → high")}<p>Games with 6 or more players use two decks, so every card has a twin. The second copy has a light black tint and ranks just below the first copy, which has a light red tint. The card border shows the copy: black on the second, red on the first.</p><div class="decks2">${show([c(6, 3, 0), c(6, 3, 1)], "second copy, then first copy")}</div>`],
  ["What you can play", `<p><b>Sets</b> are cards of one rank: a single, a pair or a triple.</p>${show([c(5, 1), c(5, 3)], "a pair of 8s")}<p><b>Runs</b> are three or more ranks in a row, with the same number of cards at each rank. Runs don't wrap around, so A-2-3 is not a run. When you lead, 6-7 also counts as a run.</p>${show([c(1, 0), c(2, 2), c(3, 1)], "4-5-6")}${show([c(4, 0), c(4, 2), c(5, 1), c(5, 3), c(6, 0), c(6, 2)], "7-7, 8-8, 9-9")}`],
  ["Beat it or pass", `<p>To beat the table, play the same kind of hand with the same number of cards and a higher top card. A pair beats a lower pair. A three-card run beats a lower three-card run.</p>${show([c(7, 0), c(7, 3)], "10♥ is on top, so this beats a pair of 9s")}<p>If you can't or don't want to beat it, pass. After you pass, you sit out until the round ends. Once everyone else has passed, the last player who played leads a new round with anything.</p>`],
  ["Bombs", `<p>Four of a kind is a bomb. With two decks, a bomb is five or more of a kind. A bomb beats anything that isn't a bomb. Between two bombs, the one with more cards wins. If they have the same number of cards, the higher one wins.</p>${show([c(2, 0), c(2, 1), c(2, 2), c(2, 3)], "four 5s")}`],
  ["The first play", `<p>Whoever was dealt the lowest card leads the first round, and their play has to include that card. After that, the winner of each round leads the next one.</p>`],
  ["At the table", `<p>Click cards to select them, or drag across several at once. Then press Play, or Pass.</p><p>To arrange your hand, hold a card for a moment, then drag it where you want it. <b>Sort</b> puts the hand back in order.</p><p>Not your turn? Select a play and press <b>Premove</b>. It moves to the side and plays the moment your turn comes, if it still beats the table. You can queue more: each plays on your next turn after the one before. If the next one can't be played, they all go back to your hand, and you pass only if nothing in it can be played. <b>Pass every turn</b> passes for you until the match ends (you still play when you lead).</p><p><b>Auto-pass</b> is on by default: the game passes for you whenever nothing in your hand beats the table. Untick it to pass by hand.</p><p>After each hand, <b>Review hand</b> steps through every move and shows what the bot would have played.</p>`],
];
const place = (rows) => `<table class="standings"><tbody>${rows.map(([p, ...ds]) => `<tr><td>${p}</td>${ds.map((d) => `<td class="num"><b>${d}</b></td>`).join("")}</tr>`).join("")}</tbody></table>`;
export const RATINGS = [
  ["Which matches count", (season) => `<p>A ranked match is 4 players, first to 6 points, with ${rankedSecs(season)} seconds a move. Every seat has to be a real person or a stackerbot.</p><p>Everyone starts each season at <b>1000</b>.</p>`],
  ["Your result", (season) => season >= 3
    ? `<p>Only your final place counts: 1st, 2nd, 3rd or 4th. The score doesn't matter, so a 6–5 win is worth the same as a 6–0 win.</p><p>If two players tie, they share what their places are worth.</p>`
    : `<p>Every match gives you a result. Half of it is your final place. The other half is your points: against each opponent, your share of the points you two scored.</p><p>A close loss costs less than a blowout, and a big win pays more than a narrow one.</p>`],
  // The server's rule changes with its season 3 (leaderboard.js, ELO_FROM), so the text does too.
  ["What a match is worth", (season) => season < 3
    ? `<p>A match is worth the same whoever you play. A 6–4–2–0 finish moves:</p>${place([["1st · 6", "about +6"], ["2nd · 4", "+2"], ["3rd · 2", "−2"], ["4th · 0", "−6"]])}<p>The four changes always add up to zero.</p>`
    : `<p>Your rating and your opponents' ratings predict a result. Do better than that and you go up. Do worse and you go down. So the higher your opponents are rated, the more you gain for a win and the less you lose for a loss.</p><p>As an opponent, stackerbot v0.1 always counts as <b>1500</b>, the bottom of Master, and v1.0 as <b>1650</b>. Play as well as v0.1 for long enough and you end up around Master. A finish against three v0.1s moves you about:</p>${place([["", "at 1000", "at 1300"], ["1st", "+17", "+14"], ["2nd", "+6", "+3"], ["3rd", "−1", "−4"], ["4th", "−3", "−6"]])}<p>Your first 5 ranked matches of a season are <b>placement matches</b>. They count for more, and your rating stays hidden until the 5th, when your rank is revealed.</p><p>The bots start at 1000 too and climb by the same rules.</p>`],
  ["Ranks", `<p>Your rating puts you in a rank. Each rank but Master has three divisions, III up to I. You have no rank until you finish 5 ranked matches.</p>${place([["Master", "1500 and up"], ["Diamond", "1300 to 1499"], ["Platinum", "1150 to 1299"], ["Gold", "1050 to 1149"], ["Silver", "950 to 1049"], ["Bronze", "under 950"]])}<p>Your first 5 matches decide where you start.</p>`],
  ["Seasons", `<p>A season lasts one calendar month. When a new one starts, every rating goes back to 1000 and the leaderboard empties. Your profile keeps your matches and wins from every season.</p><p>You pick your leaderboard name before your first table of a season. It is locked until the season ends. Then every name is free again, first come, first served.</p>`],
  ["If you leave", `<p>If you leave or disconnect, your turns pass until you rejoin (after 10 seconds, if you just lost connection). Gone a minute or more in one go, and you're disqualified: the match counts as a loss for you, and stackerbot plays for you until you're back. </p><p>At a table with only bots, none of that applies: the match waits 5 minutes for you, and you're never disqualified. If you're not back by then, a ranked match counts as last place. If the first game hadn't ended yet, it doesn't count at all.</p><p>With other people at the table, if everyone leaves, the match pauses and ends without counting after 2 minutes.</p>`],
];
// Step-by-step guides: kicker, steps, where the first Back goes, and where the last step goes.
export const GUIDES = {
  howto: { kick: "How to play", steps: HOWTO, back: ["#", "Home"], done: ["#tutorial", "Try it: play the tutorial"] },
  ratings: { kick: "How ratings work", steps: RATINGS, back: ["#leaderboard", "Leaderboard"], done: ["#leaderboard", "Back to leaderboard"] },
};
// seated: you still have a table, so no tutorial or practice (one table at a time).
// season: the server's season number, for a step whose text depends on it (a function); unknown reads as the newest.
export function howtoHtml(step, guide = "howto", seated = false, season = Infinity) {
  const { kick, steps, back, done } = GUIDES[guide];
  const [title, body] = steps[step];
  const dots = steps.map((_, k) => `<span class="${k === step ? "on" : ""}"></span>`).join("");
  return `<div class="narrow howtopage"><section class="panel"><span class="kick">${kick} · ${step + 1} of ${steps.length}</span>
<div class="howstep" key="${step}"><h2>${esc(title)}</h2>${typeof body === "function" ? body(season) : body}</div><div class="hdots" aria-hidden="true">${dots}</div>
<div class="actions start">${step > 0 ? btn("howBack", "Back", { cls: "ghost" }) : `<a class="btn ghost" href="${back[0]}">${back[1]}</a>`}${step < steps.length - 1 ? btn("howNext", "Next") : `<a class="btn" href="${done[0]}">${done[1]}</a>`}</div></section>${guide === "howto" && !seated ? `<div class="learn"><a href="#tutorial">${icon(TILE_ICON.learn, "bki")}<b>Tutorial</b><span>A guided hand against bots, one move at a time.</span></a><a href="#scenario=">${icon(TILE_ICON.cards, "bki")}<b>Practice</b><span>Set up any position and see what the bot would play.</span></a></div>` : ""}</div>`;
}

// The game in one line, for someone who has never played it.
const WHAT = "Stacker is a card game: be the first to play your whole hand.";
// Join form for /#lobby=CODE when this tab has no seat in it. peek: that table's public lobby
// (undefined while loading, null when there is none); mine: this browser holds a seat there.
// first: they have no leaderboard name yet, so this one becomes it. fresh: they have never finished a match.
export function joinHtml({ code, name, first = false, fresh = false, pending, peek, mine, banner = "", err = {}, getApp = false }) {
  const home = `<a class="btn ghost" href="#">Start your own table</a>`;
  let status = `<p class="aside">Checking the table…</p>`, open = false;
  if (peek === null) status = `<p>There's no table with code <b>${esc(code)}</b>. It may have ended, or the code has a typo.</p>`;
  else if (peek) {
    const taken = peek.seats.filter((s) => s.kind !== "open");
    const names = taken.map((s) => esc(s.kind === "bot" ? `${s.name} (bot)` : s.name)).join(", ");
    const free = peek.seats.length - taken.length;
    open = peek.phase === "lobby" && free > 0;
    status = `<p class="aside">${peek.numPlayers} players · first to ${peek.target}</p><p>${names ? `At the table: ${names}.` : "Nobody is seated yet."} ` +
      (peek.phase !== "lobby" ? "The game has already started, so new players can't join. You can still watch." : free ? `${free} chair${free === 1 ? "" : "s"} open.` : "Every chair is taken.") + `</p>`;
  }
  // Watching comes first once the chairs are gone (the prototype's layout); "Start your own" is the fallback.
  const watch = peek && !mine ? btn("spectate", "Watch the game", { cls: open ? "ghost" : "" }) : "";
  const action = mine ? btn("rejoin", "Rejoin your seat", { pending }) : open
    ? `<label class="field"><span>Your name</span><input id="name" value="${esc(name)}" maxlength="24" autocomplete="nickname"${err.at === "name" ? ' aria-invalid="true"' : ""}>${ferr(err, "name")}</label>${first ? `<p class="aside">This is your leaderboard name too, so it stays until the season ends.</p>` : ""}
<input id="code" type="hidden" value="${esc(code)}"><div class="actions start">${btn("join", "Sit down", { pending })}${watch}</div>${ferr(err, "code")}`
    : "";
  const tail = mine || open || peek === undefined ? "" : `<div class="actions start">${watch}${home}</div>`;
  // getApp: an iPhone or iPad browser. The invite link opens the app by itself once it is installed.
  const app = getApp && !mine && peek ? `<section class="panel"><h2>Play in the Stacker app</h2><p>Get the app, then tap your invite link again to open table <b>${esc(code)}</b> in it.${open ? " Or join in this browser below." : ""}</p><div class="actions start"><a class="btn" href="${APP_STORE_WEB}">Get the app</a></div></section>` : "";
  return `<div class="narrow">${banner}${app}<section class="panel"><span class="kick">Table ${esc(code)}</span><h2>${mine ? "Your seat is waiting" : peek && peek.phase !== "lobby" ? `Watch table ${esc(code)}` : "Pull up a chair"}</h2>${fresh && !mine ? `<p>${WHAT}</p>` : ""}${status}${action}${tail}</section></div>`;
}

// The host's table settings, at the top of the lobby's settings sheet: every `create` choice, changeable until the deal.
// Players sends setSize; the rest send setTable (app.js).
function settingsHtml(lobby, bots) {
  const n = lobby.numPlayers, people = lobby.seats.filter((s) => s.kind === "human").length;
  const opts = (list, cur) => list.map(([v, t]) => `<option value="${v}"${String(v) === String(cur) ? " selected" : ""}>${t}</option>`).join("");
  return `<h3 class="sthd">${(([b, pop]) => `Table settings ${b}${pop}`)(helpTip("help-tablesettings", "Table settings", ["Only the host can change these.", `Ranked needs 4 players, first to 6, ${lobby.rankedSecs ?? 30} seconds.`]))}</h3>
<fieldset class="field"><legend>Players</legend><div class="seg">${[3, 4, 5, 6, 7, 8].map((k) => `<label><input type="radio" name="tableSize" value="${k}"${k === n ? " checked" : ""}${k < people ? " disabled" : ""}><span>${k}</span></label>`).join("")}</div></fieldset>
${DECK_CHOICE.includes(n) ? `<fieldset class="field"><legend>Decks</legend><div class="seg seg2">${[1, 2].map((d) => `<label><input type="radio" name="tableDecks" value="${d}"${d === lobby.numDecks ? " checked" : ""}><span>${d} deck${d > 1 ? "s" : ""}</span></label>`).join("")}</div></fieldset>` : ""}
<label class="field"><span>Play to</span><input id="sttarget" type="number" min="1" max="1000" value="${lobby.target}"></label>
<label class="field"><span>Move time</span><select id="stclock" class="stclock">${opts([0, 10, 15, 20, 30, 45, 60].map((v) => [v, v ? `${v} seconds` : "No limit"]), lobby.moveSecs)}</select></label>
${bots ? `<label class="field"><span>Bot thinking time</span><select id="stbot" class="stbot">${opts([["1", "1 second"], ["3-5", "3 to 5 seconds"], ["6-8", "6 to 8 seconds"]], lobby.botWait)}</select></label>` : ""}`;
}
export function lobbyHtml({ lobby, seat, agents, models = [], link, pending, fillAgent, friends, invited = new Set(), emotes = {}, menu = null, sheet = null, sheetEl = 0, prefs = {}, autoPass = true, fsheet = false, openRow = null, err = {}, typing = new Set(), texts = false }) {
  const n = lobby.seats.length;
  const isHost = lobby.host === seat || (seat !== null && !lobby.seats[lobby.host].connected); // the host away: anyone runs the lobby
  const playing = lobby.bots ?? offeredBots(agents, models, lobby.numPlayers); // an older server sends no bots
  // A ranked table with two versions playing: the server deals them at the start, so the lobby offers one "stackerbot".
  const dealt = lobby.bots?.length > 1 && isRankedSetup(lobby) && !lobby.scenario;
  const offered = dealt ? playing.slice(0, 1) : playing;
  const label = (a, fallback) => (dealt ? "stackerbot" : botLabel(models, a, fallback));
  const avs = tableAvatars(lobby.seats);
  const pods = lobby.seats.map((s, i) => {
    const me = i === seat;
    const undecided = dealt && s.kind === "bot"; // its version comes with the deal: no player card yet
    const botStatus = s.kind === "bot" ? label(s.agent, "bot").split(" · ")[0] : ""; // short name: the full label wraps a 92px pod into the chips above
    const picks = isHost && s.kind !== "human" && offered.length > 0; // you choose this seat's bot: the picker names it, so nothing else does
    const status = s.kind === "open" ? "open seat" : s.kind === "bot" ? (picks ? "" : botStatus) : !s.connected ? "away" : i === lobby.host ? "host" : n > 4 ? "" : "joined"; // past 4 seats the word lands on a neighbour's name, and a face with a name says it
    let control = "";
    // A guest who dropped before the deal keeps the seat until they're back; the host may free it.
    const ghost = s.kind === "human" && !s.connected && i !== lobby.host;
    if (picks || (isHost && ghost)) { // a ghost can always be opened, bots or not
      const opts = (ghost ? [`<option selected disabled>${esc(s.name)} · away</option>`] : [])
        .concat(`<option value=""${s.kind === "open" ? " selected" : ""}>${s.kind === "open" ? "Add bot" : "Open seat"}</option>`)
        .concat(offered.map((a) => `<option value="${esc(a)}"${s.kind === "bot" && (dealt || s.agent === a) ? " selected" : ""}>${esc(label(a, a))}</option>`));
      control = `<select data-seat="${i}" aria-label="Seat ${i + 1}">${opts.join("")}</select>`;
    }
    control += seatFriend(lobby, i, seat, friends);
    const cls = [s.kind === "bot" && "bot", s.kind === "open" && "open", me && "me"].filter(Boolean).join(" ");
    return pod({ i, d: (i - seat + n) % n, n, name: me ? "You" : s.kind === "open" ? "—" : s.name, status, cls, control, emote: emotes[i], tap: s.kind !== "open" && !me && !undecided, menu: menu?.seat === i && !undecided ? menu : null, avatar: avs[i], frame: lobby.seats[i].frame, typing: typing.has(i) });
  }).join("");
  const filled = lobby.seats.filter((s) => s.kind !== "open").length;
  const full = filled === n;
  const [friendsBtn, friendsSheet] = seat !== null && !full ? lobbyFriends(friends, lobby, invited, err, openRow, fsheet) : ["", ""];
  const center = `<div class="center"><small class="codelabel">Table code</small><div class="code">${esc(lobby.code)}</div><small>${filled} of ${n} seats<span> filled</span></small></div>`;
  // The host's deck is the table's: a chip names it, so everyone knows what they'll be playing with.
  const deck = themeOf(deckOf(lobby.deck));
  const rank = rankChip(lobby, full);
  const rules = [`${n} players · ${lobby.numDecks} deck${lobby.numDecks > 1 ? "s" : ""}`, `first to ${lobby.target}`, clockChip(lobby), ...(deck ? [`${esc(deck.name)} cards`] : [])];
  // Laid out like the game (tableHtml): the same top bar (Exit, the logo, settings), the table in the same place, and
  // under it what the hand and Play / Pass take in a game: the share link, bots for open chairs, then Deal. The host's
  // table settings sit in the settings sheet, above the player's own settings.
  const mbar = `<div class="mbar"><button type="button" class="mexit" data-act="leave" aria-label="${seat === null ? "Stop watching" : "Leave the table"}"><span aria-hidden="true">‹</span> Exit</button>${watchersHtml(lobby.watchers, emotes[null])}<span class="mbrand">${LOGO}<span class="wordmark">Stacker</span></span>
<div class="mright"><button type="button" class="mgear" data-act="sheet" data-sheet="settings" aria-label="Settings">${TGEAR}</button><span class="mlast" aria-hidden="true" style="visibility: hidden"><span class="who">No plays yet</span></span></div></div>`; // the game's last-move chip's room, so the table sits where it will in the game
  // One bright button at a time, the next thing to do: invite while you're alone, then bots for the rest, then Deal.
  // texts: this device sends texts itself, so Text link is the invite; a laptop's is Copy link.
  const invite = isHost && !full && (filled === 1 || !offered.length), dim = (on) => (on ? "" : " ghost"), open = n - filled;
  const opts = `<div class="panel lbopts"><div class="linkrow"><input id="sharelink" readonly value="${esc(link)}" class="link" aria-label="Share link" onfocus="this.select()"><button type="button" data-act="copy" class="btn${dim(invite && !texts)}">Copy link</button><button type="button" data-act="share" class="btn${dim(invite && texts)}">Text link</button>${friendsBtn}</div>
${isHost && !full && offered.length ? `<div class="linkrow fillrow"><select id="fillagent" aria-label="Bot for open seats">${offered.map((a) => `<option value="${esc(a)}"${a === fillAgent ? " selected" : ""}>${esc(label(a, a))}</option>`).join("")}</select>${btn("fillSeats", "Fill with bots", { cls: invite ? "ghost" : "" })}</div>` : ""}
<p class="aside${isHost ? "" : " waits"}">${!isHost ? `Waiting for ${esc(lobby.seats[lobby.host].name)} to deal.` : offered.length > 0 ? (full ? "Every seat is filled." : "Fill every seat to deal: pick a bot for any open seat, or wait for someone to join.") : `Bots for ${n}-player tables are coming soon. For now, fill every seat with people.`}</p>
${dealt && full ? `<p class="aside split">Each stackerbot is ${playing.map((a) => esc(botLabel(models, a, a).split(" ").at(-1))).join(" or ")}, dealt so both play equally.</p>` : ""}
${rank}</div>
<div class="actions">${!isHost ? "" : full ? btn("start", "Deal", { pending }) : `<button type="button" data-act="start" class="btn" disabled><span>Deal</span><small>${open} seat${open === 1 ? "" : "s"} open</small></button>`}${seat !== null ? `<button type="button" class="btn ghost" data-act="lookPop">Your look</button>` : ""}<button type="button" data-act="emote" class="mchat" aria-label="Chat: send an emoji or a message">${CHAT}</button></div>`;
  const sheetBody = sheet === "settings" ? `${isHost && !lobby.scenario ? settingsHtml(lobby, offered.length > 0) : ""}${quickSettingsHtml({ prefs, autoPass, watch: seat === null })}` : "";
  const sheetHtml = sheetBody ? `<div class="sheetwrap" data-out data-act="sheet" data-sheet="" style="--shel:${Math.round(sheetEl)}ms"><section class="sheet settings" role="dialog" aria-modal="true" aria-label="Settings" data-act="noop">
<button type="button" class="sheetx" data-act="sheet" data-sheet="" aria-label="Close">✕</button>${sheetBody}</section></div>` : "";
  return `${mbar}${chips([`Table ${esc(lobby.code)}`, ...rules.slice(1)])}<div class="tablegrid lobbygrid">
<div class="tablecol">${ring(center + pods, null, n, true, watchersHtml(lobby.watchers, emotes[null]), rimHtml(avs, seat, n))}${opts}</div>
<aside class="panel"><h3>Table ${esc(lobby.code)}</h3><ul class="rules">${rules.map((r) => `<li>${r}</li>`).join("")}</ul><p class="aside">${filled} of ${n} seats filled.${isHost && !lobby.scenario ? " Change the table in settings (⚙)." : ""}</p></aside></div>${friendsSheet}${sheetHtml}`;
}

const pct = (v, t) => Math.min(100, Math.max(0, (v / t) * 100)).toFixed(1);
const scoresHtml = (lobby, me) => `<ul class="scores">${lobby.seats.map((s, i) => {
  const v = lobby.scores[i] ?? 0;
  return `<li><span>${esc(i === me ? "You" : seatName(lobby, i))}</span><b>${v} / ${lobby.target}</b><div class="bar${i === me ? " me" : ""}"><i style="width:${pct(v, lobby.target)}%"></i></div></li>`;
}).join("")}</ul>`;

// Indexes in history where a new round (fresh lead) starts. Replays the round rule from card counts:
// a round ends when no seat but the table seat still holds cards without having passed.
export function roundStarts(history, cardsLeft) {
  const cnt = [...cardsLeft];
  history.forEach((h) => h.action !== "pass" && (cnt[h.seat] += h.action.length));
  const passed = cnt.map(() => false);
  let tableSeat = null, fresh = false;
  const starts = new Set();
  history.forEach((h, k) => {
    if (fresh) starts.add(k);
    fresh = false;
    if (h.action === "pass") passed[h.seat] = true;
    else { cnt[h.seat] -= h.action.length; tableSeat = h.seat; }
    if (tableSeat !== null && !cnt.some((c, i) => i !== tableSeat && c > 0 && !passed[i])) { passed.fill(false); tableSeat = null; fresh = true; }
  });
  return starts;
}

// pile: [{ seat, cards }] plays of the current trick, oldest first (tracked by app.js); land: animate the top play.
// ending: ms since the hand ended (its last play is on the table), else null. hold: ms a bomb's show keeps it there past the usual.
export function tableHtml({ lobby, st, selected, canPlay, canPass, stuck = false, autoPass = false, combos = false, order = null, canPremove = false, premoves = [], passAll = false, pending, sheet = null, prefs = {}, holding = null, status = "", clockLeft = null, sheetEl = 0, pmEl = null, pile = [], land = null, burn = null, sweep = false, milk = [], history = 5, dealt = null, ending = null, hold = 0, watch = null, emotes = {}, menu = null, fx = {}, typing = new Set(), tray = { up: true, el: null } }) {
  // watch (spectate): { view: the seat drawn at the bottom with its hand open, you: your own seat or null }.
  // tray: your hand's tray (a scene draws it: Casino's), up (you hold a hand or watch one) or down (you're out); el: ms
  // since it started to slide there, null once it has (the column is marked trayin / trayout, settled down trayaway)
  const n = lobby.seats.length;
  const me = watch ? watch.view : st.seat;
  const you = watch ? watch.you : st.seat;
  const name = (i) => (i === you ? "You" : seatName(lobby, i));
  const mine = st.turn === you;
  const queued = new Set(watch ? [] : premoves.filter((p) => p !== "pass").flat());
  const shown = watch ? st.hands[watch.view] : st.hand.filter((c) => !queued.has(c));
  // combos: false (by rank), "runs" or "sets" first (hand-sort.js); each group after the first starts with a gap.
  // order: the player's own arrangement (dragged into place); it wins while it still covers the whole hand.
  const groups = !watch && order && shown.every((c) => order.includes(c)) ? [order.filter((c) => shown.includes(c))] : combos ? groupHand(shown, combos) : [shown];
  const myHand = groups.flat();
  const gs = new Set(groups.slice(1).map((g) => g[0]));
  const avs = tableAvatars(lobby.seats);
  const back = deckOf(lobby.deck); // the table's deck: the back of every face-down card there (null: classic)
  // Hands open to look at (you watch, or you're out and the server sends every hand): a tap on an avatar opens one.
  const peeking = !!st.hands && ending === null && (!!watch || st.finishOrder.includes(you));
  const pods = lobby.seats.map((s, i) => {
    const place = st.finishOrder.indexOf(i);
    const turn = st.turn === i;
    const away = s.kind === "human" && !s.connected;
    const status = place >= 0 ? `out · ${ordinal(place)}` : st.passed[i] ? "passed"
      : away ? (turn ? "away · bot plays" : "away") : ""; // whose turn it is shows on the seat itself, so no label for it
    const cls = [s.kind === "bot" && "bot", away && "away", turn && "turn", place >= 0 && "out", st.passed[i] && "passed", i === you && "me"].filter(Boolean).join(" ");
    const left = st.cardsLeft[i];
    return pod({ i, d: (i - me + n) % n, n, name: name(i), sub: `${s.kind === "bot" ? "bot · " : ""}${left} card${left === 1 ? "" : "s"}`, status, cls, emote: emotes[i], tap: s.kind !== "open" && i !== you, menu: menu?.seat === i ? menu : null,
      avatar: avs[i], frame: lobby.seats[i].frame, fan: i === me || place >= 0 ? null : left, fx: fx[i] ?? null, typing: typing.has(i),
      count: place >= 0 ? null : left, out: place >= 0, deckBack: back, peek: peeking && s.kind !== "open" ? (watch && i === me ? "on" : "tap") : null });
  }).join("");
  const plays = pile.length ? pile : st.table ? [{ seat: st.tableSeat, cards: st.table.cards }] : [];
  const what = st.table ? describePlay(st.table.cards, st.table.pattern) : "";
  // Deal: card backs fly from a deck in the middle to every seat, then your hand lands one card at a time.
  const el = dealt === null ? "" : `--el:${Math.round(dealt)}ms`;
  const flies = dealt === null ? "" : lobby.seats.map((_, i) => {
    const [x, y] = flat((i - me + n) % n, n);
    return [0, 1, 2].map((k) => `<span class="fly" style="--tx:${(x - 50).toFixed(1)}cqw;--ty:${(y - 50).toFixed(1)}cqw;--d:${(k * n + i) * 40}ms">${cardBackSvg(back)}</span>`).join("");
  }).join("");
  const deck = dealt === null ? "" : `<div class="deck" style="${el}" aria-hidden="true">${cardBackSvg(back)}${cardBackSvg(back)}${cardBackSvg(back)}${flies}</div>`;
  const center = `${messHtml(seedOf(lobby.code), 11)}${deck}<div class="pile${burn === null ? "" : " burn"}"${burn === null ? "" : ` style="--bel:${Math.round(burn)}ms"`}>${milkHtml(milk)}${pileHtml(plays, land, me, n, lobby.deck ?? {}, sweep)}</div>`;

  const hist = st.history.slice(-history);
  const start = st.history.length - hist.length;
  const starts = roundStarts(st.history, st.cardsLeft);
  // Newest first. The newest row slides in while its play lands.
  const log = hist.map((h, k) => `<li value="${start + k + 1}" class="${[k === hist.length - 1 && "cur", k === hist.length - 1 && land !== null && "fresh", starts.has(start + k) && "newround"].filter(Boolean).join(" ")}"${k === hist.length - 1 && land !== null ? ` style="--el:${Math.round(land)}ms"` : ""}><span>${esc(name(h.seat))}</span>${h.action === "pass" ? "<em>pass</em>" : `<span class="mini">${cardsHtml(h.action, { small: true })}</span>`}</li>`).reverse().join("");

  // Watching, cards are for looking at: no data-card, so nothing selects them. Every hand is drawn in the table's deck.
  const themes = lobby.deck ?? {};
  const button = (id) => watch ? `<span class="cbtn${gs.has(id) ? " gs" : ""}" style="--i:${myHand.indexOf(id)}" role="img" aria-label="${cardName(id)}">${cardSvg(id, { themes })}</span>`
    : `<button type="button" class="cbtn${gs.has(id) ? " gs" : ""}" style="--i:${myHand.indexOf(id)}" data-card="${id}" aria-pressed="${selected.has(id)}" aria-label="${cardName(id)}">${cardSvg(id, { selected: selected.has(id), themes })}</button>`;
  // Big hands split into two overlapping rows on narrow screens (CSS keeps one row when there is room).
  const half = myHand.length >= 14 ? Math.ceil(myHand.length / 2) : myHand.length;
  const rows = [myHand.slice(0, half), myHand.slice(half)].filter((r) => r.length);
  const hand = watch && !myHand.length ? `<p class="aside">${esc(name(me))} ${me === you ? "are" : "is"} out this hand.</p>` : rows.map((r) => `<div class="handrow" style="--rk:${r.length};--rg:${r.filter((id) => gs.has(id)).length}">${r.map(button).join("")}</div>`).join("");

  const out = st.finishOrder.includes(you);
  // You're out: your place fills the empty hand until the hand ends. A wide screen's note says the second line already.
  const place = st.finishOrder.indexOf(you), pts = placePoints(st)[place] ?? 0;
  const youOut = !out || watch ? "" : `<div class="youout"><b>You're out ${ordinal(place)}!</b>${pts ? `<em>+${pts} point${pts === 1 ? "" : "s"}</em>` : ""}<span>${ending !== null ? "That's the hand." : peeking ? "Tap a player to see their cards." : "Sit back and watch it finish."}</span></div>`;
  const note = ending !== null ? `${name(st.tableSeat)} ${st.tableSeat === you ? "go" : "goes"} out. That's the hand.`
    : watch ? `${st.turn === null ? "Watching" : `Watching · ${name(st.turn)} to play`}${peeking ? ". Tap a player to see their cards." : ""}`
    : out ? `You're out this hand.${peeking ? " Tap a player to see their cards." : " Sit back and watch it finish."}`
    : mine && stuck ? `Nothing in your hand beats the ${what}. Pass.`
    : mine ? st.openingCard != null ? `Your lead. Your play must include the ${cardName(st.openingCard)}.` : st.table ? `Your turn. Beat the ${what} or pass.` : "Your lead. Play anything."
    : st.turn === null ? "" : `Waiting on ${name(st.turn)}…${premoves.length ? ` Premove${premoves.length > 1 ? "s" : ""}: ${premoves.map((p) => p === "pass" ? "pass" : describePlay(p, classify(p, st.numDecks, true))).join(", then ")}.` : passAll ? " Passing every turn." : ""}`;

  const auto = `<label class="autopass"><input type="checkbox" id="autopass"${autoPass ? " checked" : ""}> Auto-pass when I can't beat it</label><label class="autopass"><input type="checkbox" id="passall"${passAll ? " checked" : ""}> Pass every turn</label>`;
  // Pass: on your turn a tap passes. Off it, holding Pass (HOLD_PASS_MS, a fill shows it) queues a pass for your next
  // turn, like auto-pass for one turn; a tap alone only says so, so a stray touch doesn't give a turn away.
  const offTurn = st.turn !== null && st.turn !== you && !out;
  const passBtn = offTurn
    ? `<button type="button" class="btn ghost holdpass${holding !== null ? " holding" : ""}" data-act="holdHint" data-hold="pass"${holding !== null ? ` style="--hel:${Math.round(holding)}ms"` : ""} aria-label="Hold to pass your next turn"><span class="fill" aria-hidden="true"></span>Pass<small>hold</small></button>`
    : btn("pass", "Pass", { disabled: !canPass, pending, cls: "ghost" });
  // Sort says the order the hand is in now; a tap moves to the next (rank → runs → sets).
  const sortBtn = `<button type="button" data-act="sortHand" class="btn ghost sortbtn" aria-label="Card order: ${combos === "sets" ? "sets first" : combos ? "runs first" : "by rank"}. Change it"><span aria-hidden="true">⇅</span>${combos === "sets" ? "Sets first" : combos ? "Runs first" : "By rank"}</button>`;
  // Once you are out the buttons fade but keep their room, so the chat button and your seat never move.
  const actions = watch ? ""
    : `<div class="actions${out ? " gone" : ""}"${out ? " inert" : ""}>${offTurn ? btn("premove", "Premove", { disabled: !canPremove }) : btn("play", "Play", { disabled: !canPlay, pending })}${passBtn}${sortBtn}${auto}</div>`;
  // Premoves: a row above the hand, oldest on the left, each new one added on the right; ✕ cancels them all.
  // Only the newest chip pops in, and only once: pmEl is ms since it was queued (null: no recent one), so a re-render
  // resumes the pop instead of replaying it.
  const pmNew = (k) => k === premoves.length - 1 && pmEl !== null ? ` new" style="--pmel:${Math.round(pmEl)}ms` : "";
  const pmRow = premoves.length && !watch ? `<div class="premoves" aria-label="Premoves, in order">${premoves.map((p, k) => p === "pass"
    ? `<span class="pm pass${pmNew(k)}"><small>${k + 1}</small><em>Pass</em></span>`
    : `<span class="pm${pmNew(k)}"><small>${k + 1}</small><span class="mini">${cardsHtml(p, { small: true })}</span></span>`).join("")}<button type="button" class="pmx" data-act="unpremove" aria-label="Cancel ${premoves.length > 1 ? "all premoves" : "the premove"}">✕</button></div>` : "";
  // The move clock, on your turn only (a timed table): a bar just above your cards, beside the chat button, that drains to the left as the turn runs out, amber (red near the end). When auto-pass (or "pass every
  // turn") is about to pass for you, your clock never starts: the bar stands full and gray. The bar starts at the share
  // left and a CSS animation drains it from there over the ms left (--l0, --rem), so a redraw restarts it in the same
  // place; app.js keeps your seconds counting. The drain only moves things (transform, mobile.css), so a busy frame
  // can't make it hitch.
  const total = (lobby.moveSecs || 0) * 1000;
  const passing = mine && ((passAll && canPass) || (autoPass && stuck));
  const left = passing ? null : clockLeft;
  const frac = left == null ? 1 : Math.max(0, Math.min(1, left / total));
  const run = left == null ? "" : ` run" style="--l0:${frac.toFixed(4)};--rem:${Math.round(left)}ms`;
  const turnbar = total && mine && ending === null
    ? `<div class="turnbar${passing ? "" : " mine"}${run}" id="turnclock" data-total="${total}" role="timer" aria-label="Your time left"><i><u></u></i><span class="tk"><b>${left == null ? "" : Math.ceil(left / 1000)}</b></span></div>` : "";
  // Top bar (the site header is hidden on the table): exit on the left, the logo, settings on the right. A phone held
  // upright also shows the last move under settings, which opens the game stats sheet (wide screens keep the panel).
  const lastH = st.history.at(-1);
  const last = lastH ? `<span class="who">${esc(short(name(lastH.seat)))}</span>${lastH.action === "pass" ? "<em>passed</em>" : `<span class="mini">${cardsHtml(lastH.action, { small: true })}</span>`}` : `<span class="who">No plays yet</span>`;
  const mbar = `<div class="mbar"><button type="button" class="mexit" data-act="leave" aria-label="${watch ? "Stop watching" : "Leave to the main menu"}"><span aria-hidden="true">‹</span> Exit</button>${watchersHtml(lobby.watchers, emotes[null])}<span class="mbrand">${LOGO}<span class="wordmark">Stacker</span></span>${status ? `<span class="mstat" role="status">${esc(status)}</span>` : ""}
<div class="mright"><button type="button" class="mgear" data-act="sheet" data-sheet="settings" aria-label="Settings">${TGEAR}</button><button type="button" class="mlast" data-act="sheet" data-sheet="stats" aria-label="Last move. Open the game stats">${last}<i aria-hidden="true">›</i></button></div></div>`;
  const rules = [`Room ${esc(lobby.code)}`, `${n} players · ${lobby.numDecks} deck${lobby.numDecks > 1 ? "s" : ""}`, `first to ${lobby.target}`, `places score ${placePoints({ numDecks: lobby.numDecks }).join("-")}`, clockChip(lobby)];
  const sheetBody = sheet === "stats"
    ? `<h3>Table ${esc(lobby.code)}</h3><ul class="rules">${rules.map((r) => `<li>${r}</li>`).join("")}</ul><h4>Scores</h4>${scoresHtml(lobby, you)}<h4>Recent plays</h4>${log ? `<ol class="log">${log}</ol>` : `<p class="aside">No plays yet.</p>`}`
    : sheet === "settings" ? quickSettingsHtml({ prefs, autoPass, watch }) : "";
  const sheetHtml = sheetBody ? `<div class="sheetwrap" data-out data-act="sheet" data-sheet="" style="--shel:${Math.round(sheetEl)}ms"><section class="sheet ${sheet}" role="dialog" aria-modal="true" aria-label="${sheet === "stats" ? "Game stats" : "Settings"}" data-act="noop">
<button type="button" class="sheetx" data-act="sheet" data-sheet="" aria-label="Close">✕</button>${sheetBody}</section></div>` : "";
  return `${mbar}${chips([`Table ${esc(lobby.code)}`, `first to ${lobby.target}`, clockChip(lobby)], watch && you !== null ? btn("watchAll", "Back to my seat", { cls: "ghost chipbtn" }) : btn("leave", watch ? "Stop watching" : "Leave match", { cls: "ghost chipbtn" }))}<div class="tablegrid${ending !== null ? " ending" : ""}"${ending !== null ? ` style="--el:${Math.round(ending)}ms;--hold:${hold}ms"` : ""}>
<div class="tablecol${tray.el === null ? (tray.up ? "" : " trayaway") : tray.up ? " trayin" : " trayout"}"${tray.el === null ? "" : ` style="--tel:${Math.round(tray.el)}ms"`}>${ring(center + pods, st.turn === null ? null : (st.turn - me + n) % n, n, true, watchersHtml(lobby.watchers, emotes[null]), rimHtml(avs, me, n))}
<p class="note" role="status">${esc(note)}</p>
<div class="handtop">${turnbar}${pmRow}<button type="button" data-act="emote" class="mchat" aria-label="Chat: send an emoji or a message">${CHAT}</button></div><div class="hand${rows.length > 1 ? " split" : ""}${dealt === null ? "" : " dealing"}" style="--k:${myHand.length};--g:${gs.size};${el}">${youOut || hand}</div>
${actions}</div>
<aside class="panel"><h3>Table ${esc(lobby.code)}</h3><ul class="rules">${rules.slice(1).map((r) => `<li>${r}</li>`).join("")}</ul><h3>Scores</h3>${scoresHtml(lobby, you)}
<h3>Recent plays</h3>${log ? `<ol class="log">${log}</ol>` : `<p class="aside">No plays yet.</p>`}</aside></div>${sheetHtml}`;
}

const LOGO = `<svg aria-hidden="true" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect x="6" y="9" width="15" height="20" rx="2.5" fill="#4a3a36" stroke="#111" transform="rotate(-14 13 19)"/><rect x="9" y="6" width="15" height="20" rx="2.5" fill="#ece3d1" stroke="#111" transform="rotate(4 16 16)"/><text x="17" y="21" text-anchor="middle" font-size="11" font-weight="800" fill="#a63a30" font-family="system-ui,sans-serif" transform="rotate(4 16 16)">♥</text></svg>`;
// The phone's chat button: a speech bubble in the theme's own colours (currentColor), by the hand.
const CHAT = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 5.5A2.5 2.5 0 0 1 6.5 3h11A2.5 2.5 0 0 1 20 5.5v8a2.5 2.5 0 0 1-2.5 2.5H11l-4.6 3.6c-.5.4-1.2 0-1.2-.6V16h0A2.5 2.5 0 0 1 4 13.5z" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linejoin="round"/><circle cx="8.5" cy="9.6" r="1.2" fill="currentColor"/><circle cx="12" cy="9.6" r="1.2" fill="currentColor"/><circle cx="15.5" cy="9.6" r="1.2" fill="currentColor"/></svg>`;
const TGEAR = `<svg viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M19.4 13a7.5 7.5 0 0 0 0-2l2.1-1.6-2-3.5-2.5 1a7.6 7.6 0 0 0-1.7-1L15 3.3h-4l-.4 2.6a7.6 7.6 0 0 0-1.7 1l-2.5-1-2 3.5L6.6 11a7.5 7.5 0 0 0 0 2l-2.2 1.6 2 3.5 2.5-1a7.6 7.6 0 0 0 1.7 1l.4 2.6h4l.4-2.6a7.6 7.6 0 0 0 1.7-1l2.5 1 2-3.5zM13 15.5a3.5 3.5 0 1 1 0-7 3.5 3.5 0 0 1 0 7z" transform="translate(-1 0)"/></svg>`;

const tog = (id, label, on) => `<label class="tog"><span>${label}</span><input type="checkbox" id="${id}"${on ? " checked" : ""}><i aria-hidden="true"></i></label>`;
// Quick settings (the phone's ⚙ sheet). prefs: { skins: [[key, name]], skin, sound }. Toggles keep the ids the
// desktop checkboxes use, so one change handler serves both.
function quickSettingsHtml({ prefs, autoPass, watch }) {
  const seg = (act, list, cur) => `<div class="segrow">${list.map(([k, label]) => `<button type="button" data-act="${act}" data-k="${k}" aria-pressed="${k === cur}">${esc(label)}</button>`).join("")}</div>`;
  return `<h3>Settings</h3>
${watch ? "" : `<h4>Passing</h4>${tog("autopass", "Auto-pass when I can't beat it", autoPass)}`}
<h4>Sound</h4>${tog("soundpref", "Game sounds", prefs.sound)}${prefs.buzz == null ? "" : tog("buzzpref", "Vibration", prefs.buzz)}
<h4>Theme</h4>${seg("setSkin", prefs.skins ?? [], prefs.skin ?? "")}
${prefs.hostView == null ? "" : tog("hostview", "View as host: their background", prefs.hostView)}
${prefs.myDeck == null ? "" : tog("mydeck", "My deck: every card in my own deck", prefs.myDeck)}
`;
}

// el: ms since the results appeared, so the entrance animation survives re-renders.
// reviewing: the hand review is open, as its own screen that slides in from the right (Back on its bar slides the
// summary back). swing: { el, back } ms since the last open/close (back: it was a close), so a redraw resumes the slide.
export function handOverHtml({ lobby, over, seat, handScores = [], reviewing, pending, el = 1e5, friends, swing = null, gains = "" }) {
  const name = (i) => (i === seat ? "You" : seatName(lobby, i));
  const perfect = over.perfect ?? [];
  const perf = (i) => perfect.find((p) => p.seat === i);
  const out = (i) => (over.lost?.includes(i) ? 1 : 0); // away 1+ minute: ranked below everyone who stayed
  const order = lobby.seats.map((_, i) => i).sort((a, b) => out(a) - out(b) || over.scores[b] - over.scores[a] || over.points[b] - over.points[a]);
  const rows = order.map((i, k) => `<tr style="--d:${250 + k * 70}ms"${i === seat ? ' class="me"' : ""}><td class="num">${k + 1}</td><td><span class="nm">${esc(name(i))}</span>${lobby.seats[i]?.kind === "bot" ? ' <small class="bottag">(bot)</small>' : ""}${over.lost?.includes(i) ? " <small>(away · counts as a loss)</small>" : ""}${perf(i) ? ` <span class="perftag" title="Every choice this hand was stackerbot's top move">Perfect ${perf(i).moves}/${perf(i).moves}</span>` : ""} ${seatFriend(lobby, i, seat, friends)}</td>` +
    `<td class="num">${over.points[i] > 0 ? "+" : ""}${over.points[i]}</td><td class="barcell"><div class="bar${i === seat ? " me" : ""}"><i style="width:${pct(over.scores[i], lobby.target)}%;--from:${pct(over.scores[i] - over.points[i], lobby.target)}%"></i></div></td><td class="num"><b>${over.scores[i]}</b></td></tr>`).join("");
  const best = order.reduce((a, i) => (over.points[i] > over.points[a] ? i : a), order[0]);
  const won = over.matchWinner !== null && over.matchWinner !== undefined;
  const tied = !won && over.scores.some((s) => s >= lobby.target);
  const champ = won && out(over.matchWinner) ? order[0] : over.matchWinner;
  const winner = won ? champ : best, took = `${name(winner)} ${won ? (winner === seat ? "win" : "wins") + " the match" : (winner === seat ? "take" : "takes") + " the hand"}`;
  // The headline is about you: your place when somebody else won (in a hand, only if you went out); the winner goes under it.
  const place = seat === null || seat === winner ? -1 : won ? order.indexOf(seat) : over.points[seat] > 0 ? over.points.filter((p) => p > over.points[seat]).length : -1;
  const title = place > 0 ? `You came ${ordinal(place)}` : took;
  // a 13+ letter word may break (zero-width spaces), shorter ones never do; on a phone fitTitle sizes it
  const titleHtml = `<p class="winner">${esc(title.replace(/\S{13,}/gu, (w) => w.replace(/.{6}(?=.)/gu, "$&\u200b")))}</p>`;
  const avgScore = handScores.length ? Math.round(handScores.reduce((a, b) => a + b, 0) / handScores.length) : 0;
  const avg = won && handScores.length ? `<div class="avgstat"><span class="kick">Average hand score</span><b>${avgScore}</b><small>/100 over ${handScores.length} hand${handScores.length === 1 ? "" : "s"}</small></div>` : "";
  // Your rating change, as a big tilted stamp beside the title; a placement match counts up to 5 and the last reveals
  // your rank; a casual match says so instead of showing nothing.
  const mine = won && seat !== null ? over.ratings?.[seat] : null;
  const stamp = mine?.placed ? `<div class="elostamp casual${mine.rating === null ? "" : " up"}" role="status"><b>${mine.rating === null ? "Placement" : rankText(mine.rating, RANK_MIN_MATCHES)}</b><span>${mine.rating === null ? `match ${mine.placed} of ${RANK_MIN_MATCHES}` : `rating ${mine.rating}`}</span></div>`
    : mine ? `<div class="elostamp ${mine.change > 0 ? "up" : mine.change < 0 ? "down" : ""}" role="status"><b>${signed(mine.change)}</b><span>rating ${mine.rating}</span></div>`
    : won && seat !== null && lobby.rated === false ? `<div class="elostamp casual" role="status"><b>Casual</b><span>not rated</span></div>` : "";
  const seal = perfect.length ? perfectSeal(perfect.map((p) => name(p.seat)), perfect[0].moves) : "";
  const sub = (place > 0 ? `${esc(took)}. ` : "") + (won ? "" : tied ? "Tied at the top, so there's another hand." : `Nobody has reached ${lobby.target} yet.`);
  // The next hand deals once lobby.readyNeeded of the people here are ready (server rule: 3/4, rounded up).
  const readyTally = `${(lobby.ready ?? []).length}/${lobby.readyNeeded ?? 1} ready`;
  const alone = seat !== null && lobby.seats.every((s, i) => i === seat || s.kind === "bot"); // nobody to wait for, so nothing to count
  const next = !won
    ? seat === null ? `<span class="aside">Waiting for players: ${readyTally}.</span>${btn("leave", "Stop watching", { cls: "ghost" })}`
      : (lobby.ready ?? []).includes(seat) ? `<span class="aside">You're ready. Waiting for others: ${readyTally}.</span>`
      : btn("nextHand", alone ? "Next hand" : `Ready for next hand (${readyTally})`, { pending })
    : seat === null ? btn("leave", "Back to home")
    // with other people it is the same ready count: a new match at this table once everyone still here says so
    : (alone ? btn("again", "Play again")
      : (lobby.ready ?? []).includes(seat) ? `<span class="aside">You're in. Waiting for others: ${readyTally}.</span>`
      : btn("nextHand", lobby.readyNeeded > 1 ? `Play again (${readyTally.split(" ")[0]})` : "Play again", { pending })) + btn("leave", "Home", { cls: "ghost" });
  // the review screen's bar: Back (left), the title, and the same next step as the summary, compact (right)
  const barNext = seat === null ? (won ? btn("leave", "Home", { cls: "rvnext" }) : `<span class="rvnext aside">${readyTally}</span>`)
    : won && alone ? btn("again", "Play again", { cls: "rvnext" })
    : (lobby.ready ?? []).includes(seat) ? `<span class="rvnext aside">Ready · ${readyTally}</span>`
    : btn("nextHand", won ? "Play again" : alone ? "Next hand" : `Ready (${readyTally})`, { pending, cls: "rvnext" });
  const sw = swing && swing.el < 600 ? ` swing${swing.back ? " back" : ""}" style="--el:${Math.round(el)}ms;--swel:${Math.round(swing.el)}ms` : `" style="--el:${Math.round(el)}ms`;
  const review = reviewing ? `<section class="rvscreen" data-out aria-label="Hand review"><div class="rvbar"><button type="button" class="btn ghost rvback" data-act="review"><span aria-hidden="true">‹</span> Back</button><b>Hand review</b>${barNext}</div>
<div class="rvbody"><div id="review"></div></div></section>` : "";
  return `${chips([`Table ${esc(lobby.code)}`], won || seat === null ? "" : `<button type="button" class="mexit" data-act="leave" aria-label="Leave to the main menu"><span aria-hidden="true">‹</span> Exit</button>`)}<div class="overgrid reveal${reviewing ? " reviewing" : ""}${sw}"><section class="panel"${reviewing ? " inert" : ""}>
<div class="overhead">${seal}${stamp}<span class="kick">${won ? "Match over" : "Hand over"}</span>${titleHtml}${sub ? `<p>${sub.trim()}</p>` : ""}${avg}</div>
<div class="overbody"><table class="standings"><thead><tr><th class="num">#</th><th>Player</th><th class="num">Hand</th><th>To ${lobby.target}</th><th class="num">Total</th></tr></thead><tbody>${rows}</tbody></table>
<div id="hostr" class="hostr"></div></div>
${gains}<div class="actions start">${next}${btn("review", "Review hand", { cls: "ghost" })}</div></section>
${review}</div>`;
}

// Phone results never scroll (mobile.css), so the title gives way: 1px smaller at a time until its longest word fits
// the line, the heading fits its box and, upright, the tables fit under it. Not enough at 15px: the same again with .tight
// rows. If even that can't fit (8 players, a tiny phone) the tables scroll at the normal size.
export function fitTitle(root) {
  const head = root.querySelector(".overgrid.reveal .overhead"), title = head?.querySelector(".winner");
  if (!title) return;
  const grid = head.closest(".overgrid");
  grid.classList.remove("tight"); title.style.fontSize = "";
  if (!matchMedia("(max-width: 700px) and (orientation: portrait), (orientation: landscape) and (max-height: 500px)").matches) return;
  const body = root.querySelector(".overbody"), last = body.querySelector(".hostr");
  const shrink = (over, min) => { for (let px = parseFloat(getComputedStyle(title).fontSize); over() && px > min;) title.style.fontSize = `${(px = Math.max(min, px - 1))}px`; };
  const side = matchMedia("(orientation: landscape)").matches; // on its side the heading's box is a fixed height
  // offsets, not head.scrollHeight: that counts the stamp at 1.8x while it lands. 5px: its tilt, and letters below their line
  const wide = () => title.scrollWidth > title.clientWidth || (side && [...head.children].some((e) => e.offsetTop + e.offsetHeight > head.offsetTop + head.clientHeight - 5));
  shrink(wide, 11);
  if (side) return;
  const at = body.scrollTop, was = title.style.fontSize, tall = () => last.getBoundingClientRect().bottom + body.scrollTop > body.getBoundingClientRect().bottom + .1; // not scrollHeight: the rows slide in
  shrink(tall, 15);
  if (!tall()) return;
  grid.classList.add("tight"); title.style.fontSize = was;
  shrink(tall, 15);
  if (tall()) { grid.classList.remove("tight"); title.style.fontSize = was; body.scrollTop = at; } // measuring shortened the tables, which moves their scroll
}

// Perfect hand: a gold seal pinned to the results' top-left corner, for everyone at the table. names: who got it.
function perfectSeal(names, moves) {
  const who = names.length === 1 ? names[0] : `${names.length} players`;
  return `<div class="perfseal" role="status" aria-label="Perfect hand: ${esc(names.join(", "))}, every choice was stackerbot's top move" title="${esc(names.join(", "))}: every choice was stackerbot's top move"><svg viewBox="0 0 100 100" aria-hidden="true">
<circle cx="50" cy="50" r="48" fill="#e6b84a"/><circle cx="50" cy="50" r="40" fill="#c9952c"/>
<g class="ring"><path id="perfring" d="M50 50 m-44 0 a44 44 0 1 1 88 0 a44 44 0 1 1 -88 0" fill="none"/><text font-size="8" font-weight="900" letter-spacing="1.4" fill="#1b140c" font-family="system-ui,sans-serif" textLength="272" lengthAdjust="spacingAndGlyphs"><textPath href="#perfring" textLength="272" lengthAdjust="spacingAndGlyphs">PERFECT HAND · PLAYED LIKE STACKERBOT ·</textPath></text></g>
<rect x="31" y="30" width="38" height="28" rx="7" fill="#1b140c"/><circle cx="42" cy="42" r="4.5" fill="#e6b84a"/><circle cx="58" cy="42" r="4.5" fill="#e6b84a"/><rect x="41" y="50" width="18" height="3" rx="1.5" fill="#e6b84a"/><rect x="48" y="22" width="4" height="8" fill="#1b140c"/><circle cx="50" cy="21" r="3.5" fill="#1b140c"/>
<text x="50" y="70" text-anchor="middle" font-size="8" font-weight="900" fill="#1b140c" font-family="system-ui,sans-serif" textLength="${Math.min(46, 6 * who.length)}" lengthAdjust="spacingAndGlyphs">${esc(who.toUpperCase())}</text>
<text x="50" y="80" text-anchor="middle" font-size="8" font-weight="900" fill="#1b140c" font-family="system-ui,sans-serif">${names.length === 1 ? `${moves}/${moves}` : ""}</text></svg></div>`;
}

// The hand-over screen redraws on every message (someone leaving, a ready tally). A review already open
// on the same hand (key) is left alone instead of remounted, so it keeps its place until the player closes
// it. old: the #review before the redraw; fresh: the one there now (the same element when the redraw kept it).
export function keepReview(old, fresh, key, mount) {
  if (old && old.reviewKey === key) return void (old !== fresh && fresh.replaceWith(old));
  if (fresh.reviewKey !== undefined) { const empty = fresh.cloneNode(false); fresh.replaceWith(empty); fresh = empty; } // it holds another hand's review
  fresh.reviewKey = key;
  mount(fresh);
}

// Leaderboard: rows from the server, already sorted by rating. undefined = still loading. One page of them at a time.
export const BOARD_PAGE = 25;
export function boardHtml(rows, all = false, friends, season = null, page = 0) {
  const n = rows?.length ?? 0, last = Math.max(0, Math.ceil(n / BOARD_PAGE) - 1), at = Math.min(page, last), from = at * BOARD_PAGE; // a page that has gone (fewer players now) is the last one
  const turn = (to, label, sign) => `<button type="button" data-act="boardPage" data-page="${to}" aria-label="${label}"${to < 0 || to > last ? " disabled" : ""}>${sign}</button>`;
  const pager = last ? `<div class="pager" role="group" aria-label="Pages">${turn(at - 1, `Previous ${BOARD_PAGE} players`, "‹")}<span aria-live="polite">${at + 1} of ${last + 1}</span>${turn(at + 1, `Next ${BOARD_PAGE} players`, "›")}</div>` : "";
  const body = rows === undefined ? `<p class="aside loading">Loading…</p>`
    : rows.length === 0 ? `<p>${all ? "No ranked matches yet. Finish one and it shows up here." : "No one has played 5 ranked matches yet. Tap Everyone to see all players."}</p>`
    : `<table class="standings board"><thead><tr><th class="num">#</th><th>Player</th><th>Rank</th><th class="num">Rating</th><th class="num hm">Matches</th><th class="num">Wins</th></tr></thead><tbody>${rows.slice(from, from + BOARD_PAGE)
        .map((r, i) => `<tr class="${r.me ? "me" : ""}"><td class="num">${from + i + 1}</td><td><div class="who">${face(r.bot ? "robot" : r.look)}<a class="plink" href="${r.me ? "#profile" : `#player=${encodeURIComponent(r.name)}`}">${esc(r.name)}</a>${r.bot ? ` <span class="tag">bot</span>` : ""}${r.me ? ` <span class="tag">you</span>` : ""} ${r.bot || r.me ? "" : friendBtn(r.name, friends)}</div></td><td>${tierChip(r.rating, r.matches)}</td><td class="num">${r.rating ?? "—"}</td><td class="num hm">${r.matches}</td><td class="num">${r.wins}</td></tr>`)
        .join("")}</tbody></table>`;
  const pick = (v, label, on) => `<label><input type="radio" name="boardall" value="${v}"${on ? " checked" : ""}><span>${label}</span></label>`;
  return `<div class="narrow wideboard"><section class="panel"><div class="boardhead"><div>${seasonLine(season) ? `<span class="seasonline">${seasonLine(season)}</span>` : ""}${(([b, pop]) => `<h2>Leaderboard ${b}</h2>${pop}`)(helpTip("help-board", "Leaderboard", [all ? "Everyone with a ranked match." : "Players with 5 or more ranked matches.", "Tap a name to see their stats."]))}</div></div>
<div class="boardbar"><div class="seg seg2" role="radiogroup" aria-label="Who to show">${pick("ranked", "Ranked", !all)}${pick("all", "Everyone", all)}</div><a class="morelink" href="#ratings">How ratings work</a>${pager}${friends && !friends.name ? `${btn("pickName", "Pick a name to add friends")}` : ""}</div>
<div class="boardlist">${body}</div></section></div>`;
}

// Blocking screens (app.js draws them over everything).
// The server refused this client as too old: the app updates from its store, a browser reloads.
export const APP_STORE = "itms-apps://apps.apple.com/app/id6843182837";
const ANDROID = PLATFORM === "android";
const STORE = ANDROID ? "Google Play" : "the App Store", STORE_LINK = ANDROID ? "market://details?id=org.stackerbot.app" : APP_STORE;
export const APP_STORE_WEB = "https://apps.apple.com/app/id6843182837";
// First visit, before the tutorial: who invited you (refer), or skip.
export const inviteAskHtml = ({ name = "", err = "", pending = false }) => `<section class="panel" role="dialog" aria-label="Invited by a friend?"><span class="kick">Welcome to Stacker</span><p>${WHAT.replace("Stacker is a", "A")}</p><h2>Invited by a friend, or got a code?</h2>
<p>Type your friend's leaderboard name and you <b>both get a Legendary crate</b>. Got a code from a video? Type it here for yours.</p>
<label class="field" for="rname"><span>Friend's name or code</span></label><input id="rname" maxlength="24" autocomplete="off" autocapitalize="off" value="${esc(name)}"${err ? ' aria-invalid="true"' : ""}>
${err ? `<p class="ferr">${esc(err)}</p>` : ""}
<div class="actions start">${btn("inviteSend", "Get my crate", { pending })}${btn("inviteSkip", "No, skip", { cls: "ghost" })}</div></section>`;
export const updateHtml = (app) => `<section class="panel" role="alertdialog" aria-label="Update needed"><h2>${app ? "Update Stacker to keep playing" : "This page is out of date"}</h2>
<p>${app ? `This version of the app is too old for the tables. Get the new one from ${STORE}, then open Stacker again.` : "Reload it to get the new version and keep playing."}</p>
<div class="actions start">${app ? `<a class="btn" href="${STORE_LINK}">Update</a>` : btn("reload", "Reload")}</div></section>`;
// This season's leaderboard name, picked once before the first table. err: why the last try was refused.
// The App Store has a newer app than this one: a popup, not a block (Later closes it).
export const storeUpdateHtml = (version) => `<section class="panel" role="dialog" aria-label="Update available"><h2>Stacker ${esc(version)} is out</h2>
<p>A new version of the app is on ${STORE}.</p>
<div class="actions start"><a class="btn" href="${STORE_LINK}" data-act="gateBack">Update</a>${btn("gateBack", "Later", { cls: "ghost" })}</div></section>`;
export const seasonNameHtml = ({ season, seasonEnds, name = "", err = "", pending = false, play = true }) => `<section class="panel" role="dialog" aria-label="Pick your name"><h2>Pick your name for ${season ? `Season ${sn(season)}` : "this season"}</h2>
<p>Everyone at your tables sees this name, and it goes on the leaderboard. It is <b>locked until the season ends</b>${seasonEnds ? ` (${day(seasonEnds)})` : ""}, so pick one you like.</p>
<label class="field" for="sname"><span>Leaderboard name</span></label><input id="sname" maxlength="24" autocomplete="nickname" value="${esc(name)}"${err ? ' aria-invalid="true"' : ""}>
${err ? `<p class="ferr">${esc(err)}</p>` : ""}
<div class="actions start">${btn("seasonName", play ? "Save and play" : "Save", { pending })}${btn("gateBack", "Not now", { cls: "ghost" })}</div></section>`;
