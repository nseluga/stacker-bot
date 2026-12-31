// Locker (#locker): build your avatar from parts, pick a premade skin, collect decks a suit at a time and pick the one
// you play with, a background, picture emotes and a bomb animation, open crates, unlock missing items with fragments, and the Stacker Pass.
// The server holds what you own and what you wear (server/locker.js); this module keeps the screen's own state and
// draws it. app.js routes #locker here: lockerHtml() for the screen, onLockerClick() for its buttons, onLocker() for
// each "locker" message. Three overlays live outside the screen so its re-renders leave them be: the crate opening
// (#crateview), the look popup opened from a lobby (#lookview) and the Stacker Pass (#passview).
import { avatarSvg } from "./avatars.js";
import { cocoIcon } from "./bombfx.js";
import { canSvg } from "./brew.js";
import { cardBackSvg, cardSvg, setCardThemes } from "./cards-svg.js";
import { BACKGROUNDS, CARD_RANKS, CRAFT_COST, CRATES, FRAGMENTS, CUSTOM_START, DECK_LOOT, DEFAULT_LOOK, ITEMS, LOOT, RANK_WORD, RARITIES, RARITY_NAME, SLOTS, SLOT_NAME, SUIT_NAMES, SUIT_RARITY,
  SUIT_SYMS, THEMES, XP, bases, canGive, cleanBg, cleanBomb, cleanCards, cleanLook, craftable, deckCards, deckComplete, deckHave, deckId, deckOf, hatAllowed, isTier, owns, partsOf, passFor, reelItems, seasonEndAfter, seeded, WATCHED, WATCH_MS,
  SORRY, themeOf, themeSuitName, tierOf, dayOf, isOut, stockCrates } from "./cosmetics.js";
import { crateArt, crateOpenArt } from "./crate-art.js";
import { tradeBadge } from "./trades.js";
import { loadCrate, openCrate, showCrate } from "./crate3d.js";
import { CUSTOM } from "./emote.js";
import { helpTip } from "./help.js";
import { glide, replay } from "./motion.js";
import { serverOrigin } from "./net.js";
import { paint } from "./patch.js";
import { pop, tick, win } from "./sfx.js";
import { buzz } from "./haptics.js";

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const pref = { get: (k) => { try { return localStorage.getItem(k); } catch { return null; } }, set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* ignore */ } } };
const reduce = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

// data: the last "locker" message (undefined until it comes). draft / cards / bg / bomb: the look, deck, background and
// bomb animation being edited; they save as you go (pending: a save is waiting to be sent). view: the deck the Decks tab shows.
// ask: the locked item tapped last, shown in the unlock bar over the tab (askBar) until it's unlocked or dismissed.
const L = { data: undefined, tab: "build", slot: "skin", view: null, ask: null, draft: null, cards: null, bg: null, bomb: null, saveTimer: 0, pending: false, flash: null, play2At: 0, gain: null, haul: null, landedAt: -1e9, send: () => {}, pid: "" };
const owned = () => new Set(L.data?.owned ?? []);

// Your deck applies as soon as we know it: from the last visit at once, then from the server.
try { const c = JSON.parse(pref.get("cardThemes")); if (c) setCardThemes(c); } catch { /* none saved */ }

// ---------- icons ----------
const card = (rank, suit) => rank * 8 + suit * 2 + 1;
const RANK_IX = { J: 8, Q: 9, K: 10, A: 11, 2: 12 };
// The engine card a cards-map key stands for: "0:J" → J♠.
const faceCard = (ck) => { const [s, r] = ck.split(":"); return card(RANK_IX[r], +s); };
// The bust a part's tile shows: a neutral mannequin wearing just that part, cropped to where the part is.
// A slot's parts to list: a personal one (PERSONAL) shows only to whoever holds it.
// One whose day hasn't come (cosmetics.js isOut) shows to nobody else either.
const listed = (it) => owned().has(it.id) || (!it.personal && isOut(it));
const listedParts = (slot) => partsOf(slot).filter(listed);
const MANNEQUIN = { base: "custom", skin: "light", eyes: "dots", mouth: "smile", face: "none", hair: "none", hairColor: "brown", outfit: "plain", hat: "none", glasses: "none" };
const CROP = { skin: "6 4 52 52", eyes: "14 16 36 30", mouth: "14 20 36 30", face: "12 16 40 34", glasses: "12 16 40 30", hair: "4 -2 56 56", hairColor: "8 2 48 44", hat: "4 -6 56 52", outfit: "0 18 64 46" };
// Bomb animations' icons: four cards under a BOMB stamp (normal), a table cracking (shatter), a mushroom cloud (nuke),
// a milk puddle with drops (milk). 64×64, ink #2e2c33.
const INK = "#2e2c33";
const svg64 = (inner) => `<svg viewBox="0 0 64 64" aria-hidden="true" stroke="${INK}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round">${inner}</svg>`;
const BOMB_ICON = {
  normal: svg64(`${[-12, -4, 4, 12].map((dx, i) => `<rect x="${22 + dx}" y="${14 + Math.abs(dx) * .3}" width="20" height="28" rx="3" fill="#ece3d1" transform="rotate(${dx} ${32 + dx} 44)"/>`).join("")}` +
    `<g transform="rotate(-10 32 44)"><rect x="12" y="36" width="40" height="16" rx="3" fill="#a63a30"/><text x="32" y="48.5" text-anchor="middle" font-size="12" font-weight="900" font-family="Big Shoulders Display, Impact, sans-serif" fill="#fff5e6" stroke="none" letter-spacing="1">BOMB</text></g>`),
  crack: svg64(`<ellipse cx="32" cy="36" rx="28" ry="19" fill="#7a4a2c"/><ellipse cx="32" cy="35" rx="23" ry="15" fill="#3f7a4e"/>` +
    `<path d="M31 34L24 28L22 20M31 34L40 30L45 22M31 34L33 43L29 51M31 34L20 38L9 39M31 34L44 39L56 38" fill="none" stroke-width="2.4"/>` +
    `<rect x="26" y="27" width="11" height="15" rx="2" fill="#ece3d1" transform="rotate(-8 31 34)"/>`),
  coconut: cocoIcon,
  nuke: svg64(`<path d="M27 58L29 38h6l2 20z" fill="#9a9590"/><ellipse cx="32" cy="58" rx="20" ry="4" fill="#6e6862"/>` +
    `<circle cx="20" cy="24" r="10" fill="#8a8580"/><circle cx="44" cy="24" r="10" fill="#8a8580"/><circle cx="32" cy="18" r="13" fill="#a8a29c"/>` +
    `<ellipse cx="32" cy="30" rx="18" ry="6" fill="#e8893a"/><circle cx="32" cy="20" r="6" fill="#e9b93f" stroke="none" opacity=".85"/>`),
  milk: svg64(`<path d="M10 42c0-6 8-8 14-7 4-5 14-6 20-1 7-1 12 3 11 8 4 3 0 9-7 9-4 4-14 4-19 1-7 2-17 0-19-4-4 0-4-5 0-6z" fill="#fbf8f1"/>` +
    `<path d="M20 43c4-2 8-2 12 0" fill="none" stroke="#cfc8bb" stroke-width="1.6"/>` +
    `<path d="M14 24c0 3 4 3 4 0 0-2-2-5-2-5s-2 3-2 5zM46 16c0 3 4 3 4 0 0-2-2-5-2-5s-2 3-2 5zM31 12c0 3.5 5 3.5 5 0 0-2.5-2.5-6-2.5-6S31 9.5 31 12z" fill="#fbf8f1"/>`),
};
export function itemIcon(id) {
  const it = ITEMS.get(id);
  if (!it) return "";
  if (it.kind === "deck") return cardSvg(faceCard(`${it.suit}:K`), { themes: { [it.suit]: it.theme } }); // the suit's king
  if (it.kind === "base") return avatarSvg(it.key === "custom" ? { ...CUSTOM_START, base: "custom" } : it.key);
  if (it.kind === "bg") return `<span class="lkscene sc-${it.key}" aria-hidden="true"></span>`;
  if (it.kind === "bomb") return BOMB_ICON[it.key] ?? "";
  if (id === "emote:cold brew") return canSvg;
  if (it.kind === "emote") return CUSTOM[it.key] ? `<img class="lkemote" src="${CUSTOM[it.key]}" alt="">` : `<span class="lkphrase">${esc(it.key)}</span>`;
  const look = { ...MANNEQUIN, [it.slot]: it.key, ...(it.slot === "hairColor" ? { hair: "short" } : {}), ...(it.slot === "skin" ? { eyes: "none", mouth: "none" } : {}) };
  return avatarSvg(look).replace('viewBox="0 0 64 64"', `viewBox="${CROP[it.slot]}"`);
}
const tile = (id, { on = false, act = "lkPick", label = true } = {}) => {
  const it = ITEMS.get(id), have = owns(owned(), id);
  return `<button type="button" class="lktile r-${it.rarity}${on ? " on" : ""}${have ? "" : ` locked${L.ask === id ? " asked" : ""}`}" data-act="${act}" data-item="${esc(id)}" aria-pressed="${on}" title="${esc(it.name)}${have ? "" : ` (${RARITY_NAME[it.rarity]}, ${!craftable(id) ? "Stacker Pass" : `from crates or ${CRAFT_COST[it.rarity]} fragments`})`}">` +
    `<span class="lkic">${itemIcon(id)}</span>${label ? `<span class="lkname">${esc(it.name)}</span>` : ""}${have ? "" : `<span class="lklock" aria-hidden="true">🔒</span>`}</button>`;
};
// Every grid runs free, common, rare, epic, legendary; ties keep the catalog's order. Sorted here and not in
// cosmetics.js: crate rolls index into the catalog's order.
const byRarity = (items) => [...items].sort((a, b) => RARITIES.indexOf(a.rarity) - RARITIES.indexOf(b.rarity)); // free is -1: first
const ofKind = (kind) => byRarity([...ITEMS.values()].filter((it) => it.kind === kind && listed(it)));
// ---------- the screen ----------
// [key, label, 24x24 line icon]: the tabs are a row of equal icon buttons, so all seven fit a phone with none scrolled off.
const TABS = [["build", "Build", '<path d="M5 4.5v15M12 4.5v15M19 4.5v15"/><circle cx="5" cy="9" r="2.1"/><circle cx="12" cy="15" r="2.1"/><circle cx="19" cy="8" r="2.1"/>'],
  ["skins", "Skins", '<circle cx="12" cy="8.2" r="3.6"/><path d="M4.5 20c.8-4 3.7-6 7.5-6s6.7 2 7.5 6"/>'],
  ["decks", "Decks", '<rect x="8" y="3.8" width="11" height="15" rx="2"/><path d="M5.2 7.2v11a2.2 2.2 0 0 0 2.2 2.2h8.2"/>'],
  ["scenes", "Scenes", '<rect x="3.5" y="5" width="17" height="14" rx="2"/><path d="m3.5 16 5-5 4 4 3-3 5 5"/><circle cx="15.5" cy="9.2" r="1.4"/>'],
  ["emotes", "Emotes", '<circle cx="12" cy="12" r="8.5"/><path d="M8.3 14.2c1 1.4 2.3 2.1 3.7 2.1s2.7-.7 3.7-2.1M9.2 9.6v.6M14.8 9.6v.6"/>'],
  ["bombs", "Bombs", '<circle cx="10" cy="14.5" r="6.5"/><path d="M15 7.9 16.6 9.5 15 11.1 13.4 9.5Z"/><path d="M15.8 8.7c.7-1.7 2.2-2.7 4-2.5M21.2 1.8v1.4M23 3.8h-1.4"/>'],
  ["crates", "Crates", '<path d="M3.8 9h16.4v10.5H3.8zM3.8 9l2.4-4.5h11.6L20.2 9M10 12.5h4"/>']];
const unopened = () => Object.values(L.data?.crates ?? {}).reduce((a, b) => a + (b || 0), 0);
const bestCrate = () => Object.keys(CRATES).reverse().find((t) => L.data?.crates[t] > 0); // CRATES runs common to legendary
const crateCount = (n) => (n === 1 ? "a crate" : `${n} crates`);
// "12 of 116 unlocked": yours, out of what crates hold plus what you have from elsewhere (the Stacker Pass).
function tally() {
  const mine = L.data.owned.filter((id) => ITEMS.has(id) && !ITEMS.get(id).personal), loot = new Set(LOOT.map((it) => it.id));
  return { have: mine.length, all: LOOT.length + mine.filter((id) => !loot.has(id)).length };
}
// Where a locked item that no crate holds comes from: a season's own, or one crates get later (cosmetics.js CRATES_FROM).
const passOnly = (it) => it.exclusive ? "Only from the Stacker Pass." : `On the Stacker Pass now, in crates from ${new Date(`${it.from}T12:00`).toLocaleDateString(undefined, { month: "short", day: "numeric" })}.`;
// popup: the lobby's look popup (no page links, no crates: those wait for the Locker).
// The page: a way back to Profile, then your look beside what you own, the Stacker Pass and (when you have some) the
// crates waiting to be opened; the tabs; the open tab.
export function lockerHtml(popup = false) {
  if (L.data === undefined) return `<div class="narrow"><section class="panel"><h2>Locker</h2><p class="aside">Loading…</p></section></div>`;
  const look = L.draft, n = unopened();
  const tabs = TABS.filter(([k]) => !(popup || L.peek) || k !== "crates");
  if ((popup || L.peek) && L.tab === "crates") L.tab = "build";
  const bar = `<div class="lktabs" role="tablist" style="--n:${tabs.length}">${tabs.map(([k, name, icon]) => `<button type="button" role="tab" data-act="lkTab" data-tab="${k}" aria-selected="${L.tab === k}"><svg viewBox="0 0 24 24" aria-hidden="true">${icon}</svg>${name}${k === "crates" && n ? `<b class="lkbadge" aria-label="${n} to open">${n}</b>` : ""}</button>`).join("")}</div>`;
  const body = { build: buildPane, skins: skinsPane, decks: decksPane, scenes: scenesPane, emotes: emotesPane, bombs: bombsPane, crates: cratesPane }[L.tab]?.() ?? "";
  const { have, all } = tally();
  const links = L.peek ? "" : popup ? `<button type="button" class="btn" data-act="lkPopClose">Done</button>`
    : `<button type="button" class="btn ghost lkpill" data-act="passPop">Stacker Pass</button><button type="button" class="btn ghost lkpill" data-act="tradesPop">Trades${tradeBadge() ? ` <b class="lkbadge" aria-label="${tradeBadge()} waiting on you">${tradeBadge()}</b>` : ""}</button>${n && L.tab !== "crates" ? `<button type="button" class="btn lkpill" data-act="cratePop">Open ${crateCount(n)}</button>` : ""}`;
  return `${L.peek ? `<div class="lkback">${peekBack(L.peek)}</div>` : ""}<div class="locker${popup ? " pop" : ""}"><section class="panel lkmain${L.peek ? " lkpeek" : ""}">${popup || L.peek ? "" : nudgeHtml()}<div class="lkhead"><div class="lkstage">${avatarSvg(look, "lkbig")}</div>
<div class="lkmeta"><h2>${L.peek ? `${esc(L.peek)}'s Locker` : popup ? "Your look" : "Locker"}</h2><p class="aside">${have} of ${all} unlocked${L.peek ? " · what they wear is highlighted" : ` · ${L.data.frags} fragment${L.data.frags === 1 ? "" : "s"}${L.data.picked ? "" : " · pick anything to start wearing it"}`}</p>
<div class="actions start">${links}</div></div></div>
${bar}<div class="lkpane" data-key="${L.tab}">${body}</div>${L.peek ? "" : askBar(popup)}</section></div>`;
}
// The unlock bar for the locked item tapped last, floating at the foot of the screen so the grid above never moves: what it is, Unlock for its fragments (or where it comes from), and
// a way to the crates. Gone once the item is yours.
function askBar(popup) {
  const id = L.ask, it = ITEMS.get(id);
  if (!it || owns(owned(), id)) return "";
  const cost = CRAFT_COST[it.rarity], can = craftable(id) && L.data.frags >= cost;
  const say = !craftable(id) ? passOnly(it) : can ? `${cost} fragments (you have ${L.data.frags}).` : `${cost} fragments; you have ${L.data.frags}. Or pull it from a crate.`;
  return `<div class="lkask r-${it.rarity}" data-out="fade" role="region" aria-label="Unlock ${esc(it.name)}"><span class="lkic">${itemIcon(id)}</span><span class="lkasktxt"><b>${esc(it.name)}</b><span class="aside">${RARITY_NAME[it.rarity]} · ${say}</span></span>` +
    (craftable(id) ? `<button type="button" class="btn chipbtn${can ? "" : " ghost"}" data-act="lkCraft" data-item="${esc(id)}"${can ? "" : " disabled"}>Unlock · ${cost}</button>` : "") +
    (popup ? "" : craftable(id) ? `<button type="button" class="btn ghost chipbtn" data-act="lkTab" data-tab="crates">Crates</button>` : `<button type="button" class="btn ghost chipbtn" data-act="passPop">Stacker Pass</button>`) +
    `<button type="button" class="lkaskx" data-act="lkAskClose" aria-label="Close">✕</button></div>`;
}
// Someone else's Locker (peekHtml) goes back to their player page.
const peekBack = (name) => `<a class="backlink" href="#player=${encodeURIComponent(name)}"><span aria-hidden="true">‹</span>${esc(name)}</a>`;
function buildPane() {
  const look = L.draft;
  const slots = `<div class="lkslots">${SLOTS.map((s) => `<button type="button" data-act="lkSlot" data-slot="${s}" aria-pressed="${L.slot === s}">${SLOT_NAME[s]}</button>`).join("")}</div>`;
  const skinNote = look.base !== "custom" && !["hat", "glasses"].includes(L.slot) ? `<p class="aside">You're wearing a premade skin. Picking a part here switches you to your own build.</p>` : "";
  const hatNote = L.slot === "hat" && !hatAllowed(look) ? `<p class="aside">This skin already wears a hat.</p>` : "";
  return slots + skinNote + hatNote + `<div class="lkgrid" data-key="${L.slot}">${byRarity(listedParts(L.slot)).map((it) => tile(it.id, { on: look[L.slot] === it.key && (look.base === "custom" || ["hat", "glasses"].includes(L.slot)) })).join("")}</div>`;
}
function skinsPane() {
  const look = L.draft;
  const row = (slot) => `<h3 class="kick">${SLOT_NAME[slot]}</h3><div class="lkgrid small">${byRarity(listedParts(slot)).map((it) => tile(it.id, { on: look[slot] === it.key, label: false })).join("")}</div>`;
  return `<p class="aside">A premade skin instead of your own build. Hats and glasses still go on top.</p><div class="lkgrid">${byRarity(bases().filter(listed)).map((it) => tile(it.id, { on: look.base === it.key, act: "lkBase" })).join("")}</div>` +
    (hatAllowed(look) ? row("hat") : "") + row("glasses");
}

// Decks: every deck as a tile (how many of its four suits you hold, and "Play it" once you hold them all), then the
// one picked: each suit's five face cards, whether it's yours, and the fragments that unlock it.
function decksPane() {
  const have = owned(), worn = deckOf(L.cards), view = themeOf(L.view) ?? themeOf(worn) ?? THEMES[0];
  const any = DECK_LOOT.some((it) => have.has(it.id));
  const empty = any || L.peek ? "" : `<div class="lkempty"><p><b>No deck suits yet.</b> Every crate can hold one: win a match to earn a Common crate.</p>` +
    (!L.peek && L.data.crates.common ? `<button type="button" class="btn" data-act="lkTab" data-tab="crates" data-flash="common">Open a crate</button>` : "") + `</div>`;
  const ring = (pct, inner, label) => `<span class="lkring" role="img" aria-label="${label}"><svg viewBox="0 0 36 36" aria-hidden="true"><circle class="lkrt" cx="18" cy="18" r="15.9155"/>` +
    (pct ? `<circle class="lkrv" cx="18" cy="18" r="15.9155" stroke-dasharray="${pct} 100"/>` : "") + `</svg><b>${inner}</b></span>`;
  const classic = `<div class="lktheme classic${worn ? "" : " worn"}">${ring(100, "Free", "Classic: free, always yours")}<b class="lkthname">Classic</b><span class="lkpct">The plain faces</span>` +
    (!worn ? `<span class="lkinuse">✓ In use</span>` : L.peek ? "" : `<button type="button" class="btn chipbtn ghost" data-act="lkPlay" data-theme="">Play it</button>`) + `</div>`;
  // A personal deck (PERSONAL) shows only to whoever holds a piece of it.
  const tiles = THEMES.filter((t) => deckHave(have, t.key) || !ITEMS.get(deckId(t.key, 0)).personal).map((t) => {
    const h = deckHave(have, t.key), on = worn === t.key;
    const btn = on ? `<span class="lkinuse">✓ In use</span>`
      : h === 4 && !L.peek ? `<button type="button" class="btn chipbtn" data-act="lkPlay" data-theme="${esc(t.key)}">Play it</button>`
      : `<button type="button" class="btn chipbtn ghost" data-act="lkView" data-theme="${esc(t.key)}" aria-pressed="${view === t}">${view === t ? "Showing" : "See suits"}</button>`;
    return `<div class="lktheme${h ? "" : " none"}${on ? " worn" : ""}${view === t ? " viewing" : ""}"><button type="button" class="lkthview" data-act="lkView" data-theme="${esc(t.key)}" aria-label="See ${esc(t.name)}">${ring(h * 25, `${h}/4`, `${esc(t.name)}: ${h} of 4 suits`)}</button>` +
      `<b class="lkthname">${esc(t.name)}</b><span class="lkpct">${h === 4 ? "Complete" : `${h} of 4 suits`}</span>${btn}</div>`;
  }).join("");

  // The deck picked: each suit's face cards. The 2s play their animation for a moment after you start playing it
  // (--el resumes it across re-renders, as on the pile).
  const el = Date.now() - L.play2At, play = el < 3200 && worn === view.key;
  const suits = [0, 1, 2, 3].map((s) => {
    const id = deckId(view.key, s), mine = have.has(id), rarity = SUIT_RARITY[s], cost = CRAFT_COST[rarity], can = L.data.frags >= cost;
    const status = mine ? `<span class="lkinuse">✓ ${L.peek ? "Theirs" : "Yours"}</span>` : L.peek ? ""
      : `<button type="button" class="btn chipbtn${can ? "" : " ghost"}" data-act="lkCraft" data-item="${esc(id)}"${can ? "" : " disabled"} title="${can ? `Unlock it for ${cost} fragments` : `${cost} fragments, or pull it from a crate`}">Unlock · ${cost}</button>`;
    // A card of a suit you hold opens the inspect view; a locked one is only a preview.
    const cards = CARD_RANKS.map((r) => { const name = view.cards?.[`${s}:${r}`] ?? RANK_WORD[r], label = `${esc(name)}, ${RANK_WORD[r]} of ${SUIT_NAMES[s]}`;
      const inner = `${cardSvg(faceCard(`${s}:${r}`), { themes: { [s]: view.key } })}<span class="lkname">${esc(name)}</span>`;
      return mine ? `<button type="button" class="lkrank r-${rarity}" data-act="lkInspect" data-theme="${esc(view.key)}" data-ck="${s}:${r}" aria-label="${label}: look closer">${inner}</button>`
        : `<span class="lkrank r-${rarity}" aria-label="${label}">${inner}</span>`; }).join("");
    return `<div class="lksuitrow r-${rarity}${mine ? "" : " locked"}"><div class="lksuithead"><b class="${s >= 2 ? "redsuit" : ""}">${SUIT_SYMS[s]} ${esc(themeSuitName(view, s))}</b>` +
      `<span class="lkrar">${RARITY_NAME[rarity]}</span>${mine ? "" : `<span class="lklock" aria-hidden="true">🔒</span>`}${status}</div><div class="lkranks">${cards}</div></div>`;
  }).join("");
  const h = deckHave(have, view.key);
  const foot = L.peek ? "" : `<p class="aside">${esc(view.blurb ?? "")}${view.blurb ? ". " : ""}${h === 4 ? "You hold every suit: play it, then host a table and everyone there plays with it."
    : `Hold all four suits to play with it. Suits come from crates (♠ common, ♣ rare, ♦ epic, ♥ legendary); anything you already hold turns into fragments, and fragments unlock a missing suit. You have ${L.data.frags}.`}</p>`;
  return `${empty}<p class="aside">The deck you play with. At a table everyone plays with the host's deck, so host one to show yours off.</p>` +
    `<div class="lkthemes">${classic}${tiles}</div><div class="lkdeckhead"><h3 class="kick">${esc(view.name)}</h3><span class="lkback" title="${esc(view.name)}: the back of every card">${cardBackSvg(view.key)}<span class="lkname">Back</span></span></div><div class="lkdeck${play ? " play2" : ""}"${play ? ` style="--el:${el}ms"` : ""}>${suits}</div>${foot}`;
}
// Backgrounds: yours alone, on your own screens and at a table.
function scenesPane() {
  return `<p class="aside">Your scene, at the table too. Only you see it.</p><div class="lkgrid">${ofKind("bg").map((it) => tile(it.id, { on: L.bg === it.key, act: "lkBg" })).join("")}</div>`;
}
function emotesPane() {
  return `<p class="aside">Phrases and pictures you can send at a table, next to any emoji or typed message. Locked ones come from crates and the Stacker Pass.</p><div class="lkgrid">${ofKind("emote").map((it) => tile(it.id, { act: "lkNone" })).join("")}</div>`;
}
// Bomb animations: yours plays for everyone at the table when you play a bomb. Normal is everyone's; the rest come
// from crates.
function bombsPane() {
  const on = ITEMS.get(`bomb:${L.bomb ?? "normal"}`);
  return `<p class="aside">What everyone at your table sees when you play a bomb. Normal is everyone's; the others come from crates.</p>` +
    `<div class="lkgrid">${ofKind("bomb").map((it) => tile(it.id, { on: (L.bomb ?? "normal") === it.key, act: "lkBomb" })).join("")}</div>` +
    `<p class="aside lkbombnow"><b>${esc(on.name)}:</b> ${esc(on.blurb)}</p>`;
}
function cratesPane() {
  const c = L.data.crates, have = owned(), flash = L.flash;
  L.flash = null;
  const how = { common: "Win a match or come back tomorrow for one.", rare: "From wins and daily crates (15%) and the Stacker Pass.", epic: "From wins and daily crates (4%) and the Stacker Pass.", legendary: "From wins and daily crates (1%) and the Stacker Pass." };
  const odds = (tier) => `<p class="lkodds">${RARITIES.map((r) => `<span class="r-${r}">${RARITY_NAME[r]} ${CRATES[tier].odds[r]}%</span>`).join("")}</p>`;
  const box = (tier) => {
    const n = c[tier] ?? 0, full = !canGive(tier, have), can = n > 0 && !full;
    const art = crateArt(tier);
    const btn = full ? `<p class="aside lkfull">You own everything it can hold.${n ? " Yours keep for when new ones arrive." : ""}</p>`
      : `<button type="button" class="btn" data-act="lkOpen" data-tier="${tier}"${n ? "" : " disabled"}>${n ? "Open" : "None yet"}</button>`;
    return `<div class="lkcrate t-${tier}${flash === tier ? " flash" : ""}"><button type="button" class="lkbox" data-act="lkOpen" data-tier="${tier}" aria-label="Open a ${CRATES[tier].name}"${can ? "" : " disabled"}>${art}</button><div><b>${CRATES[tier].name}</b> <span class="lkcount">×${n}</span>
<p class="aside">${how[tier]}</p>${odds(tier)}${btn}</div></div>`;
  };
  return Object.keys(CRATES).filter((t) => t === "common" || c[t] > 0).map(box).join("") +
    `<p class="aside">Anything in a crate can come again: a repeat turns into fragments (${RARITIES.map((r) => FRAGMENTS[r]).join(" / ")} by rarity), and fragments unlock anything you're missing (${RARITIES.map((r) => CRAFT_COST[r]).join(" / ")}): tap a locked item. Every finished match at any table counts, bots included.</p>`;
}
// Until you tick "I saved it", the Locker reminds you that your player code is the only way back to it.
function nudgeHtml() {
  if (pref.get("codeSaved") === "1" || (!L.data.owned.length && !L.data.pass.xp)) return "";
  return `<div class="lknudge"><p><b>Save your player code.</b> It is the only way back to your Locker if this device forgets you.</p>
<div class="linkrow"><input id="lklink" class="link" readonly value="${esc(`${serverOrigin()}/#code=${L.pid}`)}" aria-label="Link that moves your player to another device" onfocus="this.select()"><button type="button" class="btn ghost" data-act="copy" data-src="lklink">Copy link</button><button type="button" class="btn ghost" data-act="lkSaved">I saved it</button></div></div>`;
}

// ---------- state ----------
export function lockerOpen(send, pid) {
  // Another player code adopted on this device: start over from what the server says that player has.
  if (L.pid && pid !== L.pid) { L.data = undefined; L.draft = null; }
  L.send = send;
  L.pid = pid;
  send({ type: "locker" });
  send({ type: "trades" }); // offers waiting on you (trades.js)
}
// For trades.js: your fragments, a message to the server, and the toast.
export const lockerFrags = () => L.data?.frags ?? 0;
export const lockerSend = (m) => L.send(m);
export { bring, layer, note as lockerNote, openCrates, shut };
export function onLocker(m) {
  const first = L.data === undefined;
  stockCrates(m.day ?? dayOf(Date.now())); // the items that are out (an older server sends no day)
  L.data = m;
  loadCrate(); // held or not: a crate claimed from the pass opens at once, and it must be 3D by then
  if (first || !L.draft) { L.draft = { ...m.look }; L.bg = m.bg ?? "patio"; }
  else { const have = new Set(m.owned); L.draft = cleanLook(L.draft, have); L.bg = cleanBg(L.bg, have); } // what you traded away comes off
  if (first || L.bomb === null || !L.pending) L.bomb = cleanBomb(m.bomb, new Set(m.owned));
  // The server's cards, unless a change of yours is still waiting to be sent.
  if (first || !L.cards || !L.pending) L.cards = cleanCards(m.cards, new Set(m.owned));
  setCardThemes(L.cards);
  pref.set("cardThemes", JSON.stringify(L.cards));
  if (m.opened) reveal(m.opened);
  if (m.opened && m.opened.tier === L.gain?.crate) L.gain.opened = true; // an older crate like it may still be waiting
  if (m.crafted) crafted(m.crafted);
  if (L.gain) L.gain.fresh = true;
  if (m.claimed) claimed(m.claimed);
  if (m.daily) crateNote(m.daily, "Your daily crate: tap to open.");
  if (m.gift) L.gift = m.gift; // shown by showGift once no tutorial or tour is on screen
  if (m.chest) L.chest = m.chest; // a keepsake, shown the same way
  redraw();
  if (location.hash === "#pass") { history.replaceState(null, "", "#locker"); openPass(); } // a tapped notice: the pass, over the Locker
}
// Every change saves after a short pause (the server drops anything you don't own).
function save() {
  clearTimeout(L.saveTimer);
  L.pending = true;
  L.saveTimer = setTimeout(() => { L.pending = false; L.send({ type: "setLook", look: L.draft, cards: L.cards, bg: L.bg, bomb: L.bomb }); }, 350);
  dispatchEvent(new Event("lockerchange")); // app.js re-renders (and re-applies the background)
}
// Play with a deck ("" or null: classic); only one you hold all four suits of.
function playDeck(theme) {
  if (theme && !deckComplete(owned(), theme)) return;
  if (theme && theme !== deckOf(L.cards)) L.play2At = Date.now();
  if (theme) L.view = theme;
  L.cards = deckCards(theme || null);
  setCardThemes(L.cards);
  save();
}
// Returns true when it handled the click (the caller re-renders).
export function onLockerClick(act, el) {
  if (act === "lookPop") return openLook(), false;
  if (act === "passPop") return openPass(), false;
  if (act === "cratePop") return openCrates(el.dataset.tier), false;
  if (act === "lkSaved") { pref.set("codeSaved", "1"); return true; }
  if (!act?.startsWith("lk") || !L.data) return false;
  if (peeking() && !["lkTab", "lkSlot", "lkView", "lkInspect"].includes(act)) return false;
  const done = handle(act, el);
  if (done) redraw();
  return done;
}
function handle(act, el) {
  const have = owned();
  const item = el.dataset.item, it = ITEMS.get(item);
  if (act === "lkPopClose") { look().hidden = true; return false; }
  if (act === "lkCraft") { if (craftable(item) && !have.has(item) && L.data.frags >= CRAFT_COST[it.rarity]) { el.disabled = true; L.send({ type: "craft", item }); } return false; }
  if (act === "lkAskClose") { L.ask = null; return true; }
  // A locked tile: the unlock bar for it (tap again to close it).
  if (it && !owns(have, item)) { L.ask = L.ask === item ? null : item; return true; }
  if (act === "lkTab") { L.ask = null; if (TABS.some(([k]) => k === el.dataset.tab)) L.tab = el.dataset.tab; L.flash = el.dataset.flash ?? null; }
  else if (act === "lkSlot") L.slot = el.dataset.slot;
  else if (act === "lkView") L.view = themeOf(el.dataset.theme)?.key ?? L.view;
  else if (act === "lkPick") {
    const custom = !["hat", "glasses"].includes(it.slot);
    L.draft = cleanLook({ ...L.draft, ...(custom ? { base: "custom" } : {}), [it.slot]: it.key }, have);
    save();
  } else if (act === "lkBase") { L.draft = cleanLook({ ...L.draft, base: it.key }, have); save(); }
  else if (act === "lkPlay") playDeck(el.dataset.theme ?? "");
  else if (act === "lkInspect") { inspect(el.dataset.theme, el.dataset.ck, el, peeking() ? new Set(L.peekData?.owned ?? []) : have); return false; }
  else if (act === "lkBg") { L.bg = it.key; save(); }
  else if (act === "lkBomb") { L.bomb = it.key; save(); }
  else if (act === "lkOpen") {
    const t = el.dataset.tier;
    if (L.data.crates[t] > 0 && canGive(t, have)) spin(t);
    return false;
  } else return false;
  return true;
}
// Someone else's Locker (#locker=NAME, from their Player page): the same screen, read-only, drawn from the
// `locker` field of their `player` reply. Your own state is swapped out for the draw and put straight back.
const peeking = () => location.hash.startsWith("#locker=");
export function peekHtml(name, p) {
  const lk = p?.locker;
  if (!lk) return `<div class="narrow"><section class="panel"><h2>${esc(name)}'s Locker</h2><p class="aside${p === undefined ? " loading" : ""}">${p === undefined ? "Loading…" : "Nothing to show for this player."}</p><div class="actions start"><a class="btn ghost" href="#">Home</a></div></section></div>`;
  L.peekData = lk;
  const mine = { data: L.data, draft: L.draft, cards: L.cards, bg: L.bg, bomb: L.bomb };
  Object.assign(L, { data: { ...lk, crates: {}, frags: 0 }, draft: lk.look, cards: lk.cards, bg: null, bomb: lk.bomb, peek: p.name ?? name });
  try { return lockerHtml(); } finally { Object.assign(L, mine, { peek: null }); }
}

// The popups draw from the same state as the screen: redraw whichever is open.
function redraw() {
  if (lookView && !lookView.hidden) drawLook();
  if (passView && !passView.hidden) drawPass();
}

// What app.js asks: the background you wear, the ones you own (the in-game settings' Theme row), and whether a picture emote is yours.
export const myBg = () => L.bg ?? null;
// Your own deck (cards map, or null before your locker loads): "My deck" in the settings sheet draws the table in it.
export const myCards = () => L.cards ?? null;
export const ownedBgs = () => BACKGROUNDS.map(([k]) => k).filter((k) => owns(owned(), `bg:${k}`));
export function setBg(k) { if (!L.data) return; L.bg = k; save(); }
export const ownsEmote = (token) => owns(owned(), `emote:${token}`);
export const lockerLook = () => L.data?.look ?? DEFAULT_LOOK;

// ---------- overlays ----------
// One fixed layer per popup, made on first use; a tap on the dimmed backdrop, or Escape while it is on top, closes it.
// back: what that does instead (a crate that is opening shows its prize first).
const tipOpen = () => { try { return !!document.querySelector(":popover-open"); } catch { return false; } }; // a browser without popovers can't read the selector
function layer(id, onClick, back = (v) => (v.hidden = true)) {
  const v = Object.assign(document.createElement("div"), { id, className: "crateview", hidden: true });
  v.innerHTML = `<div class="cvbox"></div>`;
  document.body.append(v);
  // A "?" popover open on top (help.js): the tap or Escape that closes it does nothing else, though the browser lets a tap through to what is under it.
  let tip = false;
  v.addEventListener("pointerdown", () => (tip = tipOpen()), true);
  v.addEventListener("click", (e) => { const shut = tip; tip = false; if (shut && !e.target.closest("[popover], .vq")) return; if (e.target === v) back(v); else onClick?.(e); });
  addEventListener("keydown", (e) => {
    if (e.key !== "Escape" || v.hidden || tipOpen() || [...document.querySelectorAll(".crateview:not([hidden])")].at(-1) !== v) return;
    e.stopImmediatePropagation(); // one press, one popup
    back(v);
  });
  return v;
}
// A big popup (the Stacker Pass) takes a phone 0.1 s to paint, and a fade runs on while it does: the first frame seen was
// nearly the end of it. So the fade waits until the popup has been painted once, as a page's does (motion.js arrive).
function bring(v) {
  if (!v.hidden) return;
  v.hidden = false;
  v.classList.add("held");
  requestAnimationFrame(() => requestAnimationFrame(() => v.classList.remove("held")));
}
// Close a popup that is made anew each time: it fades out, then goes.
const shut = (v) => { v.hidden = true; setTimeout(() => v.remove(), 600); };
let lookView = null, passView = null, giftView = null, haulView = null, view = null;
// It sits outside #screen, so its clicks don't reach app.js: route them to onLockerClick here.
const look = () => (lookView ??= layer("lookview", (e) => {
  const b = e.target.closest("[data-act]");
  if (b && onLockerClick(b.dataset.act, b)) dispatchEvent(new Event("lockerchange"));
}));

// The look popup: the Locker's tabs without its page, opened from a lobby.
function openLook() {
  if (!L.data) return;
  const v = look();
  v.firstChild.className = "cvbox lkpop";
  bring(v);
  drawLook();
}
function drawLook() { paint(lookView.firstChild, lockerHtml(true), "look"); glide(lookView); }

// The one-time gift (PROTOCOL.md, "Locker"): its message and crates, with a way to open them. app.js calls this
// whenever the coach is idle; it shows a gift that is waiting, once. played: they have finished a match (the follow
// popup waits for that, so a first visit is not a row of popups).
export function showGift(played, fix = null) {
  const g = L.gift;
  if (!g) return showChest() ?? showFix(fix) ?? (played && showFollow());
  L.gift = null;
  giftView ??= layer("giftview", (e) => {
    const act = e.target.closest("[data-act]")?.dataset.act;
    if (act === "gfClose" || act === "gfOpen") giftView.hidden = true;
    if (act === "gfOpen") openCrates();
  });
  giftView.firstChild.className = "cvbox gfbox";
  giftView.firstChild.innerHTML = `<span class="kick">${esc(g.title)}</span><h2 class="gfmsg">${esc(g.message)}</h2>
<div class="gfcrates">${Object.keys(CRATES).filter((t) => g.crates.includes(t)).map((t) => { const n = g.crates.filter((x) => x === t).length; return `<span class="r-${t}"><span class="lkbox" aria-hidden="true">${crateArt(t)}</span>${esc(CRATES[t].name)}${n > 1 ? ` ×${n}` : ""}</span>`; }).join("")}</div>
<div class="actions">${g.crates.length ? `<button type="button" class="btn" data-act="gfOpen">Open them</button><button type="button" class="btn ghost" data-act="gfClose">Later</button>` : `<button type="button" class="btn" data-act="gfClose">Nice</button>`}</div>`;
  bring(giftView);
}

// A keepsake (PROTOCOL.md, "Locker"): its note on a closed chest; "Open it" plays the crate reel onto what it holds,
// which the server already gave.
function showChest() {
  const c = L.chest, item = c?.items?.find((id) => ITEMS.has(id));
  if (!item || !isTier(c.tier)) return;
  L.chest = null;
  const v = layer("chestview", (e) => {
    const act = e.target.closest("[data-act]")?.dataset.act;
    if (act === "chClose" || act === "chOpen") shut(v);
    if (act === "chOpen") spin(c.tier, { item, title: c.title });
  });
  v.firstChild.className = "cvbox gfbox";
  v.firstChild.innerHTML = `<span class="kick">${esc(c.title)}</span><h2 class="gfmsg">${esc(c.message)}</h2>
<div class="gfcrates"><span class="r-${c.tier}"><span class="lkbox" aria-hidden="true">${crateArt(c.tier)}</span></span></div>
<div class="actions"><button type="button" class="btn" data-act="chOpen">Open it</button><button type="button" class="btn ghost" data-act="chClose">Later</button></div>`;
  bring(v);
  return true;
}

// The one-time apology (cosmetics.js SORRY) and its crate. fix: your own profile's (PROTOCOL.md, `profile`), null for
// anyone it is not for. Once per browser; phones also get a push.
export function fixHtml(fix) {
  const moves = SORRY.moves(fix), count = SORRY.count(fix);
  return `<span class="kick">Our mistake</span><h2 class="gfmsg">${SORRY.title}</h2>
<p class="flsay">${SORRY.bug}</p>
<p class="flsay">${count && `<b>${count}</b> `}${SORRY.effect(fix)}</p>
${moves.length ? `<div class="pstats two">${moves.map(([name, a, b]) => `<div><b>${a ? `${a} → ` : ""}${b}</b><span>${name}</span></div>`).join("")}</div>` : ""}
<p class="flsay">${SORRY.close}</p>
<p class="flsay"><b>${SORRY.crate}</b></p>
<div class="gfcrates"><span class="r-${SORRY.tier}"><span class="lkbox" aria-hidden="true">${crateArt(SORRY.tier)}</span>${CRATES[SORRY.tier].name}</span></div>
<div class="actions"><button type="button" class="btn" data-act="fxOpen">Open it</button><button type="button" class="btn ghost" data-act="fxClose">Later</button></div>`;
}
function showFix(fix) {
  if (!fix || !L.data || pref.get("fixSeen") === SORRY.key || location.hash.startsWith("#lobby=") || document.querySelector(".crateview:not([hidden])")) return; // as showFollow
  pref.set("fixSeen", SORRY.key);
  const v = layer("fixview", (e) => {
    const act = e.target.closest("[data-act]")?.dataset.act;
    if (act === "fxClose" || act === "fxOpen") shut(v);
    if (act === "fxOpen") openCrates();
  });
  v.firstChild.className = "cvbox gfbox";
  v.firstChild.innerHTML = fixHtml(fix);
  bring(v);
  return true;
}

// The one-time "follow us" popup. Waits behind a gift or chest (they sit on screen, so it skips), shows once per
// browser (pref "followSeen"), and needs no server: it is all client, so PROTOCOL.md does not change.
const SOCIAL = [["TikTok", "https://www.tiktok.com/@stackerbig2"], ["YouTube", "https://www.youtube.com/@stackerbig2"], ["Instagram", "https://www.instagram.com/stackerbig2"]];
function showFollow() {
  // never over a table (the hash is #lobby=CODE whenever you are seated, mid-hand too): it comes once you are back home
  if (!L.data || pref.get("followSeen") === "1" || location.hash.startsWith("#lobby=") || document.querySelector(".crateview:not([hidden])")) return;
  pref.set("followSeen", "1");
  const v = layer("followview", (e) => { if (e.target.closest("[data-act='flClose']")) shut(v); });
  v.firstChild.className = "cvbox gfbox";
  v.firstChild.innerHTML = `<span class="kick">We're on social media</span><h2 class="gfmsg">Give us a follow</h2>
<p class="flsay">Stacker is on TikTok, YouTube and Instagram. A follow is the best way to help the game grow.</p>
<div class="flsocial">${SOCIAL.map(([n, u]) => `<a class="btn" href="${u}" target="_blank" rel="noopener">${n}</a>`).join("")}</div>
<p class="flsay"><b>Got an idea for an ad, or want to make one?</b> We're paying in crates based on how many views it gets. Message us on any of them.</p>
<div class="actions"><button type="button" class="btn ghost" data-act="flClose">Close</button></div>`;
  bring(v);
}

// ---------- card inspect ----------
// A card of a suit you hold, large on a dimmed backdrop. Press it, or drag a finger or the mouse across it, and it tilts
// away from where you touch, as if its centre sat on a swivel; let go and it eases back flat. A 2 plays its landing
// once as it opens. The deck's line about the card (THEMES about) sits under it. Closes on the backdrop, the close
// button or Esc.
const TILT = 11; // degrees at the card's edge
let inspectView = null, inspectFrom = null;
function inspect(theme, ck, from, have = owned()) {
  const t = themeOf(theme), [s, r] = (ck ?? "").split(":"), suit = Number(s);
  if (!t || !CARD_RANKS.includes(r) || !have.has(deckId(t.key, suit))) return;
  if (!inspectView) {
    inspectView = Object.assign(document.createElement("div"), { id: "cardinspect", className: "cardinspect", hidden: true });
    inspectView.setAttribute("role", "dialog");
    inspectView.setAttribute("aria-modal", "true");
    document.body.append(inspectView);
    inspectView.addEventListener("click", (e) => { if (e.target.closest(".cicard")) return; if (e.target === inspectView || e.target.closest("[data-ci-close]") || !e.target.closest(".cibox")) closeInspect(); });
    addEventListener("keydown", (e) => { if (e.key === "Escape" && inspectView && !inspectView.hidden) { e.stopImmediatePropagation(); closeInspect(); } }, true);
    addEventListener("hashchange", () => closeInspect());
  }
  const name = t.cards?.[ck] ?? RANK_WORD[r], about = t.about?.[ck] ?? "";
  const face = cardSvg(faceCard(ck), { themes: { [suit]: t.key } });
  inspectFrom = from ?? null;
  inspectView.setAttribute("aria-label", `${name}, ${RANK_WORD[r]} of ${SUIT_NAMES[suit]}`);
  inspectView.innerHTML = `<button type="button" class="ciclose" data-ci-close aria-label="Close">✕</button>` +
    `<div class="cibox"><div class="cistage"><div class="cicard${face.includes("fx2-full") ? " play2" : ""}" style="--el:0ms">${face}<i class="ciglare" aria-hidden="true"></i></div></div>` +
    `<div class="citext"><h2>${esc(name)}</h2><p class="cisub">${RANK_WORD[r]} of ${esc(themeSuitName(t, suit))} · ${esc(t.name)}</p>${about ? `<p class="ciabout">${esc(about)}</p>` : ""}</div></div>`;
  inspectView.hidden = false;
  tilt(inspectView.querySelector(".cicard"));
  inspectView.querySelector(".ciclose").focus({ preventScroll: true });
}
function closeInspect() {
  if (!inspectView || inspectView.hidden) return;
  inspectView.hidden = true;
  if (inspectFrom?.isConnected) inspectFrom.focus({ preventScroll: true });
  inspectFrom = null;
}
// The swivel: while a pointer is down on the card, the face turns away from it (perspective on .cistage); the glare
// follows the contact point. Pointer capture keeps a drag going past the card's edge. The touch is measured against
// the stage (the card's flat, untilted box): the card's own box moves as it tilts, so measuring that fed each tilt back
// into the next and the card jittered under a finger.
function tilt(c) {
  let id = null;
  const at = (e) => { const b = c.parentElement.getBoundingClientRect(), cl = (v) => Math.max(-1, Math.min(1, v));
    const nx = cl((e.clientX - b.left) / b.width * 2 - 1), ny = cl((e.clientY - b.top) / b.height * 2 - 1);
    c.style.setProperty("--rx", `${(-ny * TILT).toFixed(2)}deg`); c.style.setProperty("--ry", `${(nx * TILT).toFixed(2)}deg`);
    c.style.setProperty("--gx", `${((nx + 1) * 50).toFixed(1)}%`); c.style.setProperty("--gy", `${((ny + 1) * 50).toFixed(1)}%`); };
  const up = (e) => { if (e.pointerId !== id) return; id = null; c.classList.remove("held"); c.style.setProperty("--rx", "0deg"); c.style.setProperty("--ry", "0deg"); };
  c.addEventListener("pointerdown", (e) => { if (id !== null) return; id = e.pointerId; c.setPointerCapture?.(e.pointerId); c.classList.add("held"); at(e); e.preventDefault(); });
  c.addEventListener("pointermove", (e) => { if (e.pointerId === id) at(e); });
  c.addEventListener("pointerup", up);
  c.addEventListener("pointercancel", up);
  c.addEventListener("lostpointercapture", up);
}

// ---------- Stacker Pass ----------
function openPass() {
  if (!L.data) return;
  passView ??= layer("passview", (e) => {
    const b = e.target.closest("[data-act]");
    if (b?.dataset.act === "pvClose") passView.hidden = true;
    if (b?.dataset.act === "pvClaim") { b.disabled = true; L.one = Number(b.dataset.tier); L.send({ type: "claimTier", tier: L.one }); }
    if (b?.dataset.act === "pvAll") claimAll();
  });
  passView.firstChild.className = "cvbox pvbox";
  bring(passView);
  drawPass(true);
}
// Claim all: every waiting tier is asked for at once; the answers are gathered into one popup (L.haul counts them in).
function claimAll() {
  const ready = passModel().tiers.filter((t) => t.state === "claim");
  if (L.haul || !ready.length) return;
  L.haul = { left: ready.length, got: [], late: setTimeout(haulDone, 10_000) }; // an answer that never comes holds nothing up
  L.one = null;
  for (const t of ready) L.send({ type: "claimTier", tier: t.n });
  drawPass();
}
function haulDone() {
  const { got, late } = L.haul;
  clearTimeout(late);
  L.haul = null;
  if (got.length) showHaul(got);
  else redraw();
}
// Highest tier the player's XP reaches this season (bonus tiers past the end count too).
function tierReached(season, xp) {
  let reached = 0;
  while (tierOf(season, reached + 1).xp <= xp) reached++;
  return reached;
}
// Pass icon: an original pennant with a star.
const CREST = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 3h14v13l-7 5-7-5z" fill="#dca457" stroke="#5a3a12" stroke-width="1.6" stroke-linejoin="round"/><path d="M12 7.2l1.4 2.9 3.1.4-2.3 2.1.6 3.1-2.8-1.5-2.8 1.5.6-3.1-2.3-2.1 3.1-.4z" fill="#fff4dc"/></svg>`;
// Everything the card and the popup draw: the season's tiers with art, rarity and state (claimed, claim, next, locked).
function passModel() {
  const { season, xp, claimed: done } = L.data.pass, pass = passFor(season), got = new Set(done);
  const len = pass.tiers.length, reached = tierReached(season, xp);
  const tiers = Array.from({ length: Math.max(len, reached + 2) }, (_, k) => {
    const n = k + 1, r = tierOf(season, n), it = r.item ? ITEMS.get(r.item) : null;
    const state = got.has(n) ? "claimed" : n <= reached ? "claim" : n === reached + 1 ? "next" : "locked";
    return { n, xp: r.xp, bonus: n > len, state, exclusive: !!it?.exclusive, kind: it ? it.kind : "crate", rarity: it ? it.rarity : r.crate,
      name: esc(it ? it.name : CRATES[r.crate].name), art: it ? itemIcon(r.item) : crateArt(r.crate) };
  });
  const prev = reached ? tierOf(season, reached).xp : 0, next = tierOf(season, reached + 1).xp;
  const days = Math.max(1, Math.ceil((seasonEndAfter(Date.now()) - Date.now()) / 86400000));
  const pct = Math.max(0, Math.min(100, ((xp - prev) / (next - prev)) * 100));
  return { name: esc(pass.name), len, reached, xp, prev, next, days, pct, ready: tiers.filter((t) => t.state === "claim").length, tiers };
}
// Home's rewards row, above the logo. The Stacker Pass: your tier, the bar to the next one, what it gives and the days
// left (or how many tiers wait to be claimed). Beside it your crates: a tap brings up the best one, ready to open.
// Empty until the Locker loads (home keeps its slot either way).
export function rewardsRow() {
  if (!L.data) return "";
  const m = passModel(), t = m.tiers.find((x) => x.state === "claim") ?? m.tiers[m.reached], left = m.next - m.xp, n = unopened();
  return `<button type="button" class="passcard r-${t.rarity}${m.ready ? " ready" : ""}" data-act="passPop" aria-label="Stacker Pass, tier ${m.reached}, ${m.days} days left. ${m.ready ? `${m.ready} ready to claim` : `${left} XP to ${t.name}`}. Open the pass">` +
    `<span class="ppgem got"><b>${m.reached}</b></span><span class="pctext"><span class="pchead"><b>Stacker Pass</b></span><span class="bpbar"><i style="width:${m.pct.toFixed(1)}%"></i></span>` +
    `<span class="pcnext">${m.ready ? `<em>${m.ready} to claim</em>` : `Next in <b>${left} XP</b>`}</span></span><span class="bpside" aria-hidden="true"><span class="bpart">${t.art}</span><small>${m.days}d left</small></span></button>` +
    `<button type="button" class="cratetile r-${bestCrate() ?? "common"}${n ? " has" : ""}${performance.now() - L.landedAt < 1500 ? " landed" : ""}" data-act="cratePop" aria-label="${n ? `Open ${crateCount(n)}` : "Crates: how to get one"}">` +
    `<span class="ctart" aria-hidden="true">${crateArt(bestCrate() ?? "common")}</span><b>${n ? "Open" : "Crates"}</b>${n ? `<i class="badge" aria-hidden="true">${n}</i>` : ""}</button>`;
}
// The match that just ended, for the results screen: its XP running into the pass bar, and the crate it won, opened
// right there. earned() asks for the fresh locker; until it lands the bar stands where it was.
export function earned(xp, crate) {
  L.gain = xp || crate ? { xp: xp?.matchXp ?? xp?.xp ?? 0, firstWin: !!xp?.firstWin, crate: crate?.tier ?? null, fresh: false } : null;
  L.send({ type: "locker" });
}
export function earnedHtml() {
  const g = L.gain;
  if (!g || !L.data) return "";
  const m = passModel(), into = m.xp - m.prev, from = Math.max(0, ((into - g.xp) / (m.next - m.prev)) * 100); // a new tier's bar starts empty
  const up = g.fresh && g.xp > into, say = up ? `Tier ${m.reached} reached!` : g.firstWin ? "First win today!" : `${m.next - m.xp} XP to tier ${m.reached + 1}`;
  const can = g.fresh && !g.opened && L.data.crates[g.crate] > 0, done = g.fresh && !can;
  return `<div class="gains"><button type="button" class="gainxp" data-act="passPop" aria-label="${g.xp} XP earned. ${say}${m.ready ? ` ${m.ready} to claim.` : ""} Open the Stacker Pass"><span class="ppgem got"><b>${m.reached}</b></span>` +
    `<span class="pctext"><span class="pchead"><b>+${g.xp} XP</b>${m.ready ? `<em>${up ? say : `${m.ready} to claim`}</em>` : `<small>${say}</small>`}</span><span class="bpbar"><i data-key="${g.fresh ? "new" : "old"}"${g.fresh ? ' class="fill"' : ""} style="width:${m.pct.toFixed(1)}%;--from:${from.toFixed(1)}%"></i></span></span></button>` +
    (g.crate ? `<button type="button" class="gaincrate r-${g.crate}" data-act="cratePop" data-tier="${g.crate}"${can ? "" : " disabled"} aria-label="${CRATES[g.crate].name}: ${done ? "opened" : "open it"}">${done ? crateOpenArt(g.crate) : crateArt(g.crate)}<b>${done ? "Opened" : "Open"}</b></button>` : "") + `</div>`;
}
// The Profile tab's Locker tile: how much you own and how many crates wait to be opened (null until it loads).
export const lockerSummary = () => (L.data ? { ...tally(), crates: unopened() } : null);
// The pass: what it is, the XP bar, every tier hung on a chain (gold up to your tier, iron after), and a footer that
// claims everything waiting, or else shows the next season-exclusive reward. It opens scrolled to the first tier to
// claim, or the next one. key: a new opening is drawn fresh; redraws keep the elements, so the bar fills and the list stays put.
let passKey = 0;
function drawPass(open = false) {
  const m = passModel(), box = passView.firstChild;
  const [helpBtn, helpPop] = helpTip("help-pass", "How the pass works", ["Play hands to earn XP. Each tier unlocks a reward.",
    `${XP.hand} XP a hand, ${XP.place.join(" / ")} for 1st / 2nd / 3rd, and ${XP.firstWin} for your first win of the day.`, "Bot games count."]);
  const goal = m.tiers.find((t) => t.exclusive && t.n > m.reached) ?? m.tiers[m.len - 1];
  paint(box, `<div class="pphead">
  <div class="pptitle"><span class="ppcrest">${CREST}</span><h2><span>Stacker Pass ${helpBtn}</span><small>${m.name} · ${m.days} day${m.days === 1 ? "" : "s"} left</small></h2><button type="button" class="ppx" data-act="pvClose" aria-label="Close">✕</button></div>
  ${helpPop}
  <div class="ppprog"><span class="ppgem got"><b>${m.reached}</b></span><span class="ppbar" role="progressbar" aria-label="XP to the next tier" aria-valuemin="0" aria-valuemax="${m.next - m.prev}" aria-valuenow="${m.xp - m.prev}"><i style="width:${m.pct.toFixed(1)}%"></i><span>${m.xp - m.prev} / ${m.next - m.prev} XP</span></span><span class="ppgem"><b>${m.reached + 1}</b></span></div>
</div>
<div class="ppscroll"><ol class="pplist">${m.tiers.map((t, k) => passRow(t, k, m)).join("")}</ol></div>
${m.ready ? `<div class="ppfoot" data-key="all"><button type="button" class="ppclaim all" data-act="pvAll"${L.haul ? " disabled" : ""}>${L.haul ? "Claiming…" : m.ready === 1 ? "Claim your reward" : `Claim all ${m.ready} rewards`}</button></div>`
    : `<div class="ppfoot r-${goal.rarity}" data-key="goal"><span class="ppfart">${goal.art}</span><span><span class="pkick">Tier ${goal.n}${goal.exclusive ? " · only this season" : ""}</span><b>${goal.name}</b></span><span class="ppfgo">${goal.n > m.reached ? `${goal.n - m.reached} tier${goal.n - m.reached === 1 ? "" : "s"} to go` : "Reached"}</span></div>`}`, open ? ++passKey : passKey);
  if (!open) return;
  const list = box.querySelector(".ppscroll"), at = list.querySelector(".pprow.claim, .pprow.next") ?? list.lastElementChild.lastElementChild;
  list.scrollTop = at.offsetTop - list.clientHeight / 2 + at.offsetHeight / 2;
}
// One tier: the reward card, the chain with the tier's gem, and its status (claim button, claimed, XP needed);
// rows alternate the card left and right of the chain.
function passRow(t, k, m) {
  const left = k % 2 === 0, chain = t.n <= m.reached ? "gold" : t.state === "next" ? "half" : "iron";
  const status = t.state === "claimed" ? `<span class="ppok">✓ Claimed</span>`
    : t.state === "claim" ? `<button type="button" class="ppclaim" data-act="pvClaim" data-tier="${t.n}">Claim</button>`
    : `<span class="ppxp">${t.xp} XP</span>`;
  const rarity = t.exclusive ? "Season exclusive" : t.kind === "crate" ? "Crate" : RARITY_NAME[t.rarity];
  const badge = t.state === "claimed" ? `<span class="ppcheck" aria-label="Claimed">✓</span>` : t.state === "locked" ? `<span class="pplock" aria-hidden="true">🔒</span>` : "";
  const card = `<div class="pprew r-${t.rarity} ${t.state}${t.exclusive ? " excl" : ""}"><span class="ppglow"></span><span class="ppart">${t.art}</span>${badge}<span class="pprname">${t.name}</span><span class="pprar">${rarity}</span></div>`;
  const note = `<div class="ppnote">${status}${t.state === "next" ? `<span class="psub">${Math.max(0, t.xp - m.xp)} XP to go</span>` : ""}</div>`;
  const node = `<div class="ppnode ${chain}"><span class="ppgem${t.n <= m.reached ? " got" : ""}${t.state === "next" ? " now" : ""}"><b>${t.bonus ? "+" : t.n}</b></span></div>`;
  return `<li class="pprow ${t.state}">${left ? card + node + note : note + node + card}</li>`;
}
// A tier just claimed: a crate opens at once on top of the pass (the same open as home's Crates tile), an item shows
// on its reward card. Claim all: each answer joins the pile, shown when the last one is in.
function claimed(got) {
  const alone = got.tier === L.one; // only a tier tapped by itself opens its crate: a late answer to Claim all must not
  if (L.haul && !alone) { L.haul.got.push(got); if (!--L.haul.left) haulDone(); return; }
  if (alone && L.data.crates[got.crate] > 0) openNow(got.crate);
  else showHaul([got]);
}
// The rewards you just claimed fly in one by one; crates among them are opened from here, a lone item can be put on.
function showHaul(got) {
  const cards = new Map();
  for (const { crate, item, frags } of got) {
    const it = ITEMS.get(item), k = crate ?? item;
    if (!it && !isTier(crate)) continue;
    const c = cards.get(k) ?? { n: 0, rarity: it?.rarity ?? crate, name: it?.name ?? CRATES[crate].name, art: it ? itemIcon(item) : crateArt(crate), sub: frags ? `Already yours: +${frags} fragments` : "" };
    cards.set(k, { ...c, n: c.n + 1 });
  }
  const list = [...cards.values()], n = got.some((g) => g.crate) ? unopened() : 0;
  if (!list.length) return;
  const lone = got.length === 1 && ITEMS.get(got[0].item), wear = lone && wearLabel(lone, got[0].frags);
  haulView ??= layer("haulview", (e) => {
    const act = e.target.closest("[data-act]")?.dataset.act;
    if (act) haulView.hidden = true;
    if (act === "hvOpen" && bestCrate()) openNow(bestCrate());
    if (act === "hvWear") wearNow(haulView.dataset.item);
  });
  haulView.dataset.item = lone?.id ?? "";
  const top = list.reduce((a, c) => (RARITIES.indexOf(c.rarity) > RARITIES.indexOf(a) ? c.rarity : a), "common");
  haulView.firstChild.className = `cvbox opener haul r-${top}`;
  haulView.firstChild.innerHTML = `<h2>${got.length === 1 ? "Reward claimed" : `${got.length} rewards claimed`}</h2>
<ul class="hvlist">${list.map((c, k) => `<li class="r-${c.rarity}" style="--k:${k}"><span class="lkic">${c.art}</span><b>${esc(c.name)}${c.n > 1 ? ` ×${c.n}` : ""}</b>${c.sub ? `<small>${c.sub}</small>` : ""}</li>`).join("")}</ul>
<div class="actions">${n ? `<button type="button" class="btn" data-act="hvOpen">Open ${crateCount(n)}</button>` : wear ? `<button type="button" class="btn" data-act="hvWear">${wear}</button>` : ""}<button type="button" class="btn${n || wear ? " ghost" : ""}" data-act="hvClose">${n ? "Later" : "Done"}</button></div>`;
  bring(haulView);
  document.body.append(haulView); // over the pass: popups share a z-index, so the later one in the page is on top
  win(top); buzz("good");
}

// ---------- crate opening ----------
// Tap the crate: it shakes while the server rolls, bursts open, then a strip of tiles slows to a stop on the prize.
// SPIN_MS: the reel's run; LID_MS: the pause for the lid to pop before it starts (the watcher's screen takes it too).
const TILE = 112, WIN_AT = 44, SPIN_MS = 2800;
export const LID_MS = 380;
function overlay() {
  if (view) return view;
  let stray = false; // a phone hands a tap just beside a button to that button: the finger has to be on the crate to spend it
  addEventListener("pointerdown", (e) => {
    const r = view.querySelector("[data-act=cvTap]")?.getBoundingClientRect();
    stray = !!r && (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom);
  }, true);
  view = layer("crateview", (e) => {
    const a = e.target.closest("[data-act]")?.dataset.act;
    if (a === "cvClose" || a === "cvAll" || a === "cvPass") view.hidden = true;
    if (a === "cvTap" && !(stray && e.detail)) tapCrate(); // detail 0: the keyboard
    if (a === "cvEquip") { view.hidden = true; wearNow(view.dataset.item); }
    if (a === "cvAgain") openNext();
    if (a === "cvAll") { L.tab = "crates"; location.hash = "#locker"; }
    if (a === "cvPass") openPass();
  }, backFromCrate);
  return view;
}
// A tap beside the crate, or Escape. The crate is spent once it is tapped, so its prize is always shown: this waits for
// it, or lands the reel now, and closes only before the tap or after the prize.
function backFromCrate(v) {
  if (v.dataset.state === "rolling" || (v.dataset.state === "open" && !v.querySelector(".actions"))) return void v.querySelector(".cvreel").onclick?.();
  v.hidden = true;
}
// From home's Crates tile, the Locker, a gift or a toast: that crate, or your best one, waiting for a tap. None: how to get one.
function openCrates(tier) {
  if (!L.data) return;
  const t = L.data.crates[tier] > 0 ? tier : bestCrate();
  if (t) return spin(t);
  const v = overlay();
  bring(v);
  v.dataset.state = "none";
  v.firstChild.className = "cvbox opener none r-common";
  v.firstChild.innerHTML = `<h2>No crates right now</h2><span class="cvcrate" aria-hidden="true">${crateArt("common")}</span>
<ul class="cvhow"><li><b>Win a match</b>Every win gives you a crate. Bot games count.</li><li><b>Come back tomorrow</b>Your first visit each day gives you one.</li><li><b>Climb the Stacker Pass</b>Many of its tiers hold a crate.</li></ul>
<div class="actions"><button type="button" class="btn" data-act="cvPass">See the Stacker Pass</button><button type="button" class="btn ghost" data-act="cvClose">Close</button></div>`;
}
// Straight to the opening: the player has just asked for it (a claim, "Open next").
// Open next: the last prize fades off the stage before the new crate fades on.
let nexting = false;
function openNext() {
  if (nexting) return; // a double tap opens one crate, not two
  nexting = true;
  const box = view.firstChild, fade = (frames, more) => [...box.children].map((c) => c.animate(frames, { duration: reduce() ? 0 : 130, ...more }).finished);
  Promise.all(fade([{}, { opacity: 0 }], { fill: "forwards" })).then(() => {
    if (view.hidden || !bestCrate()) return;
    openNow(bestCrate());
    fade([{ opacity: 0 }, {}]);
  }).finally(() => (nexting = false));
}
function openNow(tier) {
  spin(tier);
  if ([...document.querySelectorAll(".crateview:not([hidden])")].at(-1) !== view) document.body.append(view); // over the pass and the claimed rewards; only then, for a move restarts its fade
  tapCrate();
}
// chest: a keepsake ({ item, title }) already yours, so a tap reveals it without asking the server.
function spin(tier, chest = null) {
  const v = overlay(), n = chest ? 0 : unopened();
  bring(v);
  v.dataset.tier = tier;
  v.dataset.state = "closed";
  v.dataset.chest = chest?.item ?? "";
  v.firstChild.className = `cvbox opener r-${tier}`;
  v.firstChild.innerHTML = `<h2>${n > 1 ? `<small>${n} to open</small>` : ""}${esc(chest?.title ?? CRATES[tier].name)}</h2><button type="button" class="cvcrate t-${tier}" data-act="cvTap" aria-label="Tap to open"></button>
<div class="cvreel" hidden><div class="cvstrip"></div><i class="cvline"></i></div><p class="aside cvsub">Tap the crate to open it.</p><div class="actions cvwait"><button type="button" class="btn ghost" data-act="cvClose">Close</button>${!chest && document.getElementById("bpslot") ? `<button type="button" class="btn ghost" data-act="cvAll">All crates and odds</button>` : ""}</div>`;
  showCrate(v.querySelector(".cvcrate"), tier);
}
function tapCrate() {
  const v = overlay();
  if (v.dataset.state !== "closed") return;
  v.dataset.state = "rolling";
  v.querySelector(".cvcrate").classList.add("shake");
  const sub = v.querySelector(".cvsub");
  sub.textContent = "Opening…";
  if (v.dataset.chest) return void setTimeout(() => reveal({ tier: v.dataset.tier, items: [v.dataset.chest] }), 900);
  L.send({ type: "openCrate", tier: v.dataset.tier });
  L.data.crates[v.dataset.tier]--; // the server takes it now, but says so only with the result, seconds later for an Epic
  dispatchEvent(new Event("lockerchange"));
  // Epic and Legendary: everyone online gets WATCH_MS to tap Watch before the server sends the result.
  if (!WATCHED.has(v.dataset.tier)) return;
  const end = Date.now() + WATCH_MS;
  const tick = () => {
    if (v.dataset.state !== "rolling") return;
    sub.textContent = `Everyone online can watch this one · ${Math.max(1, Math.ceil((end - Date.now()) / 1000))}`;
    if (Date.now() < end) setTimeout(tick, 200);
  };
  tick();
}
function reveal({ tier, items, frags = 0, seed = Math.floor(Math.random() * 2 ** 32) }) {
  const v = overlay();
  if (v.hidden || v.dataset.tier !== tier || v.dataset.state !== "rolling") { // closed while it opened: say what it held
    const it = ITEMS.get(items?.[0]);
    if (it) note(`<span class="lkbox r-${it.rarity}">${itemIcon(it.id)}</span><span>Your ${CRATES[tier].name} held <b>${esc(it.name)}</b></span>`, () => { L.tab = "crates"; location.hash = "#locker"; });
    return;
  }
  v.dataset.state = "open";
  openCrate(v.querySelector(".cvcrate"), tier);
  pop(); buzz("medium");
  v.querySelector(".cvwait")?.remove(); // the Close shown while waiting (an error or a dropped socket never reveals)
  const item = Array.isArray(items) ? items.find((id) => ITEMS.has(id)) : null;
  if (!item) {
    v.querySelector(".cvsub").textContent = "You already own everything this crate can hold. Yours keep for when new ones arrive.";
    v.firstChild.insertAdjacentHTML("beforeend", `<div class="actions"><button type="button" class="btn" data-act="cvClose">Close</button></div>`);
    return;
  }
  setTimeout(() => roll(v, tier, item, frags, seed), reduce() ? 0 : LID_MS); // let the lid pop first
}
// The reel in overlay v (.cvcrate, .cvreel, .cvstrip, .cvsub): hides the crate and slows a strip of tiles to a stop on
// item, clicking as each tile passes the line. seed picks the filler and where on the winning tile it stops, so a
// watcher's screen rolls the same reel. No item shows twice: the filler is all different, and never the prize.
export function spinReel(v, tier, item, seed, done) {
  const rand = seeded(seed);
  v.querySelector(".cvcrate").hidden = true;
  const reel = v.querySelector(".cvreel");
  reel.hidden = false;
  const items = reelItems(tier, WIN_AT + 5, rand, item);
  items.splice(WIN_AT, 0, item);
  const strip = v.querySelector(".cvstrip");
  strip.innerHTML = items.map((id) => { const it = ITEMS.get(id); return `<div class="cvtile r-${it.rarity}"><span class="lkic">${itemIcon(id)}</span><span class="lkname">${esc(it.name)}</span></div>`; }).join("");
  const mid = reel.clientWidth / 2;
  const jitter = (rand() - 0.5) * (TILE * 0.6);
  const end = -(WIN_AT * TILE + TILE / 2 - mid + jitter);
  strip.style.transform = "translateX(0)";
  void strip.offsetWidth;
  // Fast off the mark, then a firm brake: the last tile ticks past about half a second before it stops (a longer
  // tail crawls inside the winning tile with no clicks).
  strip.style.transition = reduce() ? "none" : `transform ${SPIN_MS}ms cubic-bezier(.2,.65,.35,1)`;
  strip.style.transform = `translateX(${end}px)`;
  v.querySelector(".cvsub").textContent = "";
  // A tick each time a tile edge crosses the line, read off where the strip really is, so they slow with it.
  let at = Math.floor(mid / TILE), last = 0, ticking = !reduce();
  const follow = (now) => {
    if (!ticking || v.hidden || !strip.isConnected) return;
    const i = Math.floor((mid - new DOMMatrix(getComputedStyle(strip).transform).m41) / TILE);
    if (i !== at && now - last > 40) at = i, last = now, tick(), buzz("tick");
    requestAnimationFrame(follow);
  };
  requestAnimationFrame(follow);
  const stop = () => { ticking = false; strip.children[WIN_AT].classList.add("won"); win(ITEMS.get(item).rarity); buzz("good"); done(); };
  if (reduce()) return stop();
  strip.addEventListener("transitionend", stop, { once: true });
  reel.onclick = () => strip.getAnimations().forEach((a) => a.finish()); // a tap on the reel lands it now
}
function roll(v, tier, item, frags, seed) {
  spinReel(v, tier, item, seed, () => {
    const it = ITEMS.get(item), n = unopened(), wear = wearLabel(it, frags);
    v.dataset.item = item;
    const deck = it.kind === "deck";
    const sub = frags ? `<span class="aside">Already yours: +${frags} fragments, toward something you're missing.</span>`
      : it.kind === "emote" ? `<span class="aside">Send it from the emote picker at any table.</span>`
      : deck ? `<span class="aside">${deckComplete(owned(), it.theme) ? "That completes the deck!" : `${deckHave(owned(), it.theme)} of 4 suits. Hold all four to play with it.`}</span>` : "";
    const btn = (act, label, main) => `<button type="button" class="btn${main ? "" : " ghost"}" data-act="${act}">${label}</button>`;
    v.firstChild.className = `cvbox opener won r-${it.rarity}`; // the light behind it takes the prize's colour
    v.firstChild.insertAdjacentHTML("beforeend", `<span class="cvprize" aria-hidden="true"><span class="lkic">${itemIcon(item)}</span></span><div class="cvwon r-${it.rarity}"><span class="kick">${RARITY_NAME[it.rarity]}</span><b>${esc(it.name)}</b>${sub}</div>
<div class="actions">${n ? btn("cvAgain", `Open next (${n} left)`, true) : ""}${wear ? btn("cvEquip", wear, !n) : ""}${btn("cvClose", "Done", !n && !wear)}</div>`);
  });
}

// What the button under a new item says, or "" when there is nothing to put on (an emote, a deck suit you had).
function wearLabel(it, frags) {
  if (it.kind === "emote" || (it.kind === "deck" && frags)) return "";
  return it.kind === "bg" ? "Use scene" : it.kind === "bomb" ? "Use it" : it.kind === "deck" ? (deckComplete(owned(), it.theme) ? "Play with it" : "See the deck") : "Wear it";
}
const wearNow = (id) => { equip(id); dispatchEvent(new Event("lockerchange")); };
// Put on something just unlocked, and show it in its tab. A deck suit shows its deck, which you start playing with
// once you hold all four suits.
function equip(id) {
  const it = ITEMS.get(id), have = owned();
  if (!it) return;
  if (it.kind === "deck") {
    L.tab = "decks"; L.view = it.theme;
    if (deckComplete(have, it.theme)) playDeck(it.theme);
    return;
  }
  if (it.kind === "bg") { L.bg = it.key; L.tab = "scenes"; }
  else if (it.kind === "emote") L.tab = "emotes";
  else if (it.kind === "bomb") { L.bomb = it.key; L.tab = "bombs"; }
  else if (it.kind === "base") { L.draft = { ...L.draft, base: it.key }; L.tab = "skins"; }
  else { L.draft = { ...L.draft, ...(["hat", "glasses"].includes(it.slot) ? {} : { base: "custom" }), [it.slot]: it.key }; L.tab = "build"; L.slot = it.slot; }
  L.draft = cleanLook(L.draft, have);
  save();
}

// ---------- notes ----------
// One toast at the bottom. A tap runs onTap.
function note(html, onTap) {
  let n = document.getElementById("cratenote");
  if (!n) {
    n = Object.assign(document.createElement("button"), { id: "cratenote", className: "cratenote", type: "button" });
    document.body.append(n);
    n.addEventListener("click", () => { n.hidden = true; n._tap?.(); });
  }
  n._tap = onTap;
  n.innerHTML = html;
  n.hidden = false;
  replay(n);
  clearTimeout(n._t);
  n._t = setTimeout(() => (n.hidden = true), 5000); // untapped, it goes after 5 s
}
// A crate you just got. On home it lands on the Crates tile; anywhere else a toast says so, and a tap opens it there.
export function crateNote(tier, why = "Tap to open it.") {
  if (!isTier(tier)) return;
  if (document.getElementById("bpslot")) L.landedAt = performance.now();
  else note(`<span class="lkbox" aria-hidden="true">${crateArt(tier)}</span><span><b>${CRATES[tier].name}!</b> ${why}</span>`, () => openCrates(tier));
}
// An item just unlocked with fragments. A tap wears it (or shows its deck).
function crafted(id) {
  const it = ITEMS.get(id);
  if (!it) return;
  if (L.ask === id) L.ask = null;
  if (it.kind !== "deck") {
    note(`<span class="lkbox">${itemIcon(id)}</span><span><b>${esc(it.name)}</b> unlocked. ${it.kind === "emote" ? "Send it from the emote picker at any table." : "Tap to use it."}</span>`,
      () => { equip(id); location.hash = "#locker"; dispatchEvent(new Event("lockerchange")); });
    return;
  }
  const full = deckComplete(owned(), it.theme);
  note(`<span class="lkbox">${itemIcon(id)}</span><span><b>${esc(it.name)}</b> ${full ? "unlocked. That completes the deck: tap to play with it." : "unlocked."}</span>`,
    () => { L.tab = "decks"; L.view = it.theme; if (full) playDeck(it.theme); location.hash = "#locker"; dispatchEvent(new Event("lockerchange")); });
}
