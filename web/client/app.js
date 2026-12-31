// State and wiring. Views are in render.js, the socket is in net.js.
import { onStacked, showStacked, stackedClaimed, takeStacked } from "./stacked.js";
import { CONFIGS } from "/engine/cards.js";
import { legalPlays } from "/engine/moves.js";
import { BOMB, TOP_CARD, classify, mustPass } from "/engine/patterns.js";
import { decodeScenario } from "/engine/scenario.js";
import { SCRIPTS, TIPS, TOUR } from "./tutorial.js";
import { onTipAct, showTip } from "./coach.js";
import { CARD_CSS, cardSvg } from "./cards-svg.js";
import { BOMB_FX, bombFx } from "./bombfx.js";
import { END as MILK_MS, refill, spill } from "./milkfx.js";
import { earned, earnedHtml, lockerHtml, peekHtml, showGift, lockerLook, lockerOpen, myBg, myCards, onLocker, onLockerClick, ownedBgs, ownsEmote, lockerSummary, rewardsRow, setBg } from "./locker.js";
import { BACKGROUNDS, rankedSecs } from "./cosmetics.js";
import { onCrateSpin, onCrateWatch, watchInit } from "./cratewatch.js";
import { aww, boom, bubble, chime, fanfare, flick, milkSplat, out, passed, press, slap } from "./sfx.js";
import { buzz, canBuzz } from "./haptics.js";
import { onTradeInv, onTradeSent, onTraded, onTrades, openTrades, tradeBadge } from "./trades.js";
import { CUSTOM, DEFAULT_EMOJI, emoteMs, isCustom, isEmote, isPhrase, isSaid, isText, parseFavs, PHRASES, serializeFavs, toggleFav } from "./emote.js";
import { PLATFORM, clearSession, createNet, inApp, isLive, loadSession, newerVersion, saveSession, serverOrigin, unlive } from "./net.js";
import { offeredBots } from "./bots.js";
import { PICKERS, arrive, glide, homeParts, replay, settle, turnPage, whenCalm } from "./motion.js";
import { paint } from "./patch.js";
import { RANKED, isRankedSetup, APP_STORE_WEB, CAMS, GUIDES, NAV, TABS, TAB_LABEL, backLink, esc, fitTitle, inviteAskHtml, invitesHtml, boardHtml, gamesHtml, handOverHtml, homeHtml, profileHtml, howtoHtml, joinHtml, keepReview, lobbyHtml, navHtml, onlineCount, seatBanner, seasonNameHtml, seatSpot, storeUpdateHtml, tableHtml, updateHtml } from "./render.js";

document.head.insertAdjacentHTML("beforeend", `<style>${CARD_CSS}</style>`);

const HOLD_MS = 1600; // the last play of a hand stays on the table this long before the results
const BOMB_HOLD = { milk: MILK_MS, crack: 3300, nuke: 4200, coconut: 2700 }; // a bomb that ends the hand stays for its whole show (bombfx.js), which would cover the results
const holdMs = () => S.final?.hold ?? HOLD_MS;
const LAND_MS = 700; // a play slides from its seat onto the pile
const PILE_FX_MS = 2600; // the top play keeps its landing clock this long: a themed 2 animates after it lands (card-art.js)
const TRAY_MS = 600; // your hand's tray keeps its sliding clock this long (Casino's slides in .5s: skins.css)
const FX_MS = 1500; // a seat's move animation on its avatar (camera views)
const TYPING_MS = 8000; // a typing bubble with no word from that seat after this long goes away
const HOLD_PASS_MS = 650; // hold Pass this long, off your turn, to queue a pass for your next turn
const pref = { get: (k) => { try { return localStorage.getItem(k); } catch { return null; } }, set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* ignore */ } } };
const S = {
  boardAll: pref.get("boardAll") === "1", // leaderboard: everyone, not only players with 5+ matches
  boardPage: 0, boardTop: 0, // the page of it you are on, and how far down its list you were when you opened a player
  emotes: new Map(), // seat → { emoji, name, at }: shown over that seat for emoteMs; seat null = a watcher (name is theirs)
  seatFx: new Map(), // seat → { kind: "play" | "pass" | "out", at }: that seat's last move, animated on its avatar for FX_MS
  typing: new Map(), // seat → at: that seat is typing a message (until it stops, sends, or TYPING_MS)
  muted: new Set((() => { try { return JSON.parse(pref.get("muted")) ?? []; } catch { return []; } })()), // leaderboard (else table) names whose messages you hide
  menu: null, // the seat whose name menu (Mute / Report) is open
  reported: new Set(), // "CODE:seat" you reported, so the button says so
  store: null, // a newer App Store version whose popup is waiting for a calm home screen
  gate: null, // a blocking screen: { kind: "update" } or { kind: "name", retry, name, err, pending }
  retry: null, // the last create / join sent, replayed once this season's name is picked
  agents: [], models: [], handScores: new Map(), // your dealt hands' strength this match: hand key → score 0-100
  premoves: [], // queued premoves, oldest first: each a sorted card list (held out of the hand until it plays) or "pass"
  sheet: null, // the phone sheet open over the table: "settings", "stats" or null
  sheetAt: 0, // when it opened: re-renders resume its open animation instead of replaying it
  pmLen: 0, pmAt: -1e9, // premove count at the last draw, and when the newest one was queued (its chip pops in once)
  sound: pref.get("sound") !== "0", // the your-turn chime
  buzz: canBuzz() ? pref.get("buzz") !== "0" : null, // taps you feel (haptics.js); null: nothing here can make them, so no toggle
  hostView: pref.get("hostview") === "1", // show the host's background at their table (settings sheet)
  myDeck: pref.get("mydeck") === "1", // draw every card at a table you don't host in your own deck, not the host's (settings sheet)
  holdAt: null, // when a hold on Pass (off your turn) started
  joined: null, lobby: null, st: null, over: null, selected: new Set(), pile: [], trick: [], milk: [], landAt: -1e9, // milk: this trick's milk bombs, [{ seat, at }]
  autoPass: pref.get("autopass") !== "0", combos: new Map([["1", "runs"], ["runs", "runs"], ["sets", "sets"]]).get(pref.get("combos")) ?? false, autoKey: null, howto: 0,
  error: "", errAt: null, lastAct: null, pending: false, status: "", reviewing: false, rejoining: isLive(),
  seated: null, // public lobby of the seat saved in localStorage, when this tab is not in it
  peek: undefined, // public lobby for the join screen's code: undefined loading, null no such table
  revealAt: -1e9, final: null,
  watch: null, // spectate: the code of the table this tab watches without a seat
  view: null, // the seat whose hand is open when spectating; null = your own seat's view
  spin: null, // the table turning to a newly opened hand (setView)
  trayUp: null, trayAt: -1e9, // your hand's tray (a scene's, Casino's): up while you hold a hand or watch one, down once you're out; when it last moved
  friends: undefined, // { name, friends:[{ name, status, code?, phase?, open? }], incoming:[name], sent:[name] }
  invites: [], // [{ from, code }] from friends, newest first, one per table
  invited: new Set(), // friends invited to the table this tab is at
};
const $ = (id) => document.getElementById(id);
// This browser's leaderboard identity: random, kept in localStorage, never shown. Clearing site data starts a new player.
// #friends, #ranks and #profile open home at that tab (the Profile tab is your whole profile; there is no page apart from it).
// Where a player's page goes back to: the page its link was on, as [href, label]. null from another player's page or
// Locker, which keeps the way back you already had.
const cameFrom = (hash, tab) => (hash.startsWith("#lobby=") ? [hash, "Table"] : hash === "" || TAB_HASH[hash] ? [`#${tab}`, TAB_LABEL[tab]] : hash === "#leaderboard" ? [hash, "Leaderboard"] : hash === "#games" ? [hash, "Past games"] : /^#howto/.test(hash) ? ["#howto", "How to play"] : null);
const TAB_HASH = { "#play": "play", "#friends": "friends", "#ranks": "ranks", "#profile": "profile" };
S.tab = TAB_HASH[location.hash] ?? (TABS.includes(pref.get("tab")) ? pref.get("tab") : "play");
function setTab(t, focus = false) {
  if (t === "locker") return void (location.hash = "#locker");
  S.tab = t; S.error = ""; S.errAt = null;
  pref.set("tab", t);
  if (TAB_HASH[location.hash] && TAB_HASH[location.hash] !== t) history.replaceState(null, "", location.pathname + location.search); // a reload opens the tab you're on
  if (route().home) render(); else location.hash = t; // the Locker's bar: hashchange draws home
  if (focus) $("tab-" + t)?.focus();
}
// What a page needs from the server is asked for as the finger goes down, so most of the wait is over when it opens. Not
// from another player's page: it is still showing the answer that this one would replace.
document.addEventListener("pointerdown", (e) => {
  const to = e.target.closest?.('a[href^="#player="], a[href="#games"]')?.getAttribute("href"), r = route();
  if (to === "#games") net.send({ type: "games", pid });
  else if (to && (r.player ?? r.peek) === undefined) net.send({ type: "player", name: decodeURIComponent(to.slice(8)) });
});
// Tabs follow the ARIA pattern: arrow keys (and Home/End) move between them. The Locker is another screen, so reaching it
// only focuses it; Enter opens it.
document.addEventListener("keydown", (e) => {
  if (e.target.getAttribute?.("role") !== "tab") return;
  const i = NAV.indexOf(e.target.dataset.tab), n = NAV.length;
  if (i < 0) return;
  const to = { ArrowRight: (i + 1) % n, ArrowLeft: (i + n - 1) % n, Home: 0, End: n - 1 }[e.key];
  if (to === undefined) return;
  e.preventDefault();
  if (NAV[to] === "locker" || NAV[to] === S.tab) $("tab-" + NAV[to]).focus(); else setTab(NAV[to], true);
});
// A first visit (no player id yet) opens the tutorial table (#tutorial); How to play links to it too.
// A link from "Save your player code" (Locker): #code=<pid> opens Profile with that code in "Use a saved code", so
// nothing switches until the player taps Use.
function takeCodeLink() {
  if (!location.hash.startsWith("#code=")) return;
  S.linkCode = decodeURIComponent(location.hash.slice(6));
  history.replaceState(null, "", "#profile");
  S.tab = "profile";
}
takeCodeLink();
// An invite link (Profile): #ref=NAME is kept until the server hears it (refer, on hello); a first visit still gets the
// tutorial. In Safari on an iPhone or iPad it goes to the App Store instead (the app asks who invited you, below).
const IOS = /iPhone|iPad|iPod/.test(navigator.userAgent) || (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1);
if (location.hash.startsWith("#ref=") && IOS && !inApp()) location.replace(APP_STORE_WEB);
else if (location.hash.startsWith("#ref=")) {
  try { pref.set("ref", decodeURIComponent(location.hash.slice(5))); pref.set("invAsked", "1"); } catch { /* a broken link: no invite */ }
  history.replaceState(null, "", location.pathname + location.search);
}
if (!pref.get("pid") && !location.hash) history.replaceState(null, "", "#tutorial");
// A first visit from a tagged link (?src=TAG: our videos, bios and web pages) skips the invite screen below, now and later.
// The videos promise the code STACK, so a video's, a bio's or a tracked link's (go-TAG) visitor is sent it for them, the way an
// invite link sends a name: for a tracked link with a post's number (go-ig51), that post's own code (STACK51).
const srcTag = (new URLSearchParams(location.search).get("src") ?? "").toLowerCase().slice(0, 32);
if (!pref.get("pid") && srcTag) {
  pref.set("invAsked", "1");
  const post = /^go-[a-z]+(\d{1,4})$/.exec(srcTag)?.[1];
  if (/^v\d{1,4}$|-bio$|^go-/.test(srcTag) && !pref.get("ref")) pref.set("ref", post ? `STACK${post}` : "STACK");
}
// A first visit headed for the tutorial, not from an invite link: ask first whether a friend invited you.
if (!pref.get("pid") && !pref.get("ref") && !srcTag && location.hash === "#tutorial") S.gate = { kind: "invite", name: "", err: "", pending: false }, pref.set("invAsked", "1");
// A new player's first-touch source (PROTOCOL.md, `source`): ?src=TAG from a video link, else ios-app, android-app or direct. Sent once on hello.
if (!pref.get("pid")) pref.set("src", srcTag || (inApp() ? `${PLATFORM}-app` : "direct"));
let pid = pref.get("pid") || (() => { const id = crypto.randomUUID(); pref.set("pid", id); return id; })();
const fetchLocker = () => lockerOpen((x) => net.send({ ...x, pid }), pid);
const screen = $("screen");
// The bar above the page: someone's crate you can watch (cratewatch.js), then invites from friends.
const inviteBox = Object.assign(document.createElement("div"), { id: "invites" });
const watchBar = document.createElement("div"), inviteList = document.createElement("div");
inviteBox.append(watchBar, inviteList);
document.body.append(inviteBox);
watchInit(watchBar);
function invites() { inviteList.innerHTML = invitesHtml(S.invites); }
inviteList.addEventListener("click", (e) => {
  const b = e.target.closest("[data-act]");
  if (!b) return;
  const { code } = b.dataset;
  S.invites = S.invites.filter((v) => v.code !== code);
  invites();
  // Mid-match somewhere else, Join is just the link: its page has the way back to your own seat.
  if (b.dataset.act !== "takeInvite" || (tableCode() && tableCode() !== code && !freeToGo())) return;
  e.preventDefault();
  if (!tableCode() || tableCode() === code) return takeInvite(code);
  // Your own table goes only once this one has a chair for you: a refused Join would leave you with neither (onMessage, "peek").
  if (net.send({ type: "peek", code, pid })) S.asked = code; else location.hash = `lobby=${code}`;
});
// Opens the table's join page and sits you down at once, so that page shows only if the table can't take you.
function takeInvite(code) {
  const sit = () => sitAt(code, S.profile?.name || store.get() || "Player");
  if (route().lobbyCode === code) return sit();
  // Once the page has changed: that is what gets up from a table you were watching, and it would get up from this one too.
  window.addEventListener("hashchange", sit, { once: true });
  location.hash = `lobby=${code}`;
}

// Patio floor: the night's mess, scattered fresh on every page load (one prop per cell of a jittered grid so it
// spreads out). After each render, props that would sit under content are hidden.
const PROPS = ["cup", "cup", "can", "can", "canside", "bottle", "lighter", "back", "back", "back", "face", "face", "cap gold", "cap silver", "cap red", "cap gold", "cap silver", "cap red"];
const floor = document.createElement("div");
floor.className = "floor";
floor.setAttribute("aria-hidden", "true");
const pick = (a) => a[Math.floor(Math.random() * a.length)];
const COLS = 12, ROWS = 8;
for (let row = 0; row < ROWS; row++)
  for (let col = 0; col < COLS; col++) {
    if (Math.random() < 0.55) continue;
    const k = pick(PROPS), i = document.createElement("i");
    i.className = k;
    i.style.cssText = `left:${((col + 0.1 + Math.random() * 0.8) / COLS * 100).toFixed(1)}%;top:${((row + 0.1 + Math.random() * 0.8) / ROWS * 100).toFixed(1)}%;rotate:${Math.round(Math.random() * 360)}deg`;
    if (k === "face") i.innerHTML = cardSvg(Math.floor(Math.random() * 104));
    floor.append(i);
  }
document.body.prepend(floor);

// Backgrounds (skins.css): Locker items. Yours only, at a table too: nobody else sees it. You change it in the Locker
// or in the in-game settings (the ⚙ sheet's Theme row, the ones you own). index.html applies the last one before first paint.
const root = document.documentElement;
const ownedSkins = () => BACKGROUNDS.filter(([k]) => ownedBgs().includes(k)).map(([k, name]) => [k === "patio" ? "" : k, name]);
const ownSkin = () => { const bg = myBg() ?? pref.get("skin") ?? ""; return bg === "patio" ? "" : bg; };
// "View as host" (settings sheet, pref hostview): at a table you don't host, show the host's background instead
// (lobby.hostBg; card backs take its colours too). Never saved as yours.
const hostSkin = () => (S.hostView && S.lobby && S.joined?.seat !== S.lobby.host ? (S.lobby.hostBg === "patio" ? "" : S.lobby.hostBg ?? "") : null);
const newSkin = () => (hostSkin() ?? ownSkin()) !== (root.dataset.skin ?? ""); // the next draw changes the scene
function applySkin() {
  if (!newSkin()) return;
  const host = hostSkin(), k = host ?? ownSkin();
  if (k) root.dataset.skin = k; else delete root.dataset.skin;
  if (host === null) pref.set("skin", k);
}

// Bomb animations (bombfx.js), in every view, top-down too. A bomb plays the bomber's own, picked in their Locker
// (lobby seat .bomb): "normal" (everyone's default) is just the pile's bomb drop and shake; "crack" (Shatter), "nuke",
// "milk" and "coconut" are Locker items from crates. Everyone at the table sees the bomber's. ("flip", the player who was winning
// the trick flipping the table, is benched: no item plays it; a bomb that leads a trick beat nobody, so it never flips.)
// Easter eggs: now and then an ordinary play lands some other way (extras.css, "Rare landings"). The roll comes from the
// play itself (table, hand, move number, seat, cards), not from Math.random, so every browser at the table, watchers
// too, rolls the same and the whole table sees the same play land the same way. Odds per play; ?playfx=ufo (or spin,
// boomerang, dart, or a list: ufo,spin) forces one on this page (from the list at random).
// A background can add its own, rolled on a second roll of the same play, only while you wear it: Casino throws a play
// down with a dart through it. A background's own never plays in another, forced or not (?playfx=dart does nothing
// outside Casino); a rare landing that everyone shares wins over it.
const RARE_FX = [["spin", 0.015], ["boomerang", 0.01], ["ufo", 0.005]];
const SKIN_FX = { casino: [["dart", 0.12]] };
const FORCE_FX = (new URLSearchParams(location.search).get("playfx") ?? "").split(",").filter((k) => [...RARE_FX, ...Object.values(SKIN_FX).flat()].some(([n]) => n === k));
// a string to a number in [0, 1): the same string gives the same number in every browser
function seedRoll(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) h = Math.imul(h ^ str.charCodeAt(i), 16777619);
  h ^= h >>> 15; h = Math.imul(h, 2246822507); h ^= h >>> 13; h = Math.imul(h, 3266489909); h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}
function rareFx(seed) {
  const mine = [...(SKIN_FX[root.dataset.skin] ?? []), ...RARE_FX];
  const forced = FORCE_FX.filter((k) => mine.some(([n]) => n === k));
  if (forced.length) return forced[Math.floor(seedRoll(`${seed}:force`) * forced.length)];
  let r = seedRoll(seed);
  for (const [k, p] of RARE_FX) if ((r -= p) < 0) return k;
  r = seedRoll(`${seed}:skin`);
  for (const [k, p] of SKIN_FX[root.dataset.skin] ?? []) if ((r -= p) < 0) return k;
  return "";
}

const podOf = (seat) => (seat === null ? null : document.querySelector(`.pod[data-pod="${seat}"]`));
// ?bombfx=milk (or nuke, crack, coconut, flip) forces one for every bomb on this page.
const FORCE_BOMB = new URLSearchParams(location.search).get("bombfx");
function bombKind(seat, winning = null) {
  const own = S.lobby?.seats?.[seat]?.bomb;
  return [...BOMB_FX, "flip"].includes(FORCE_BOMB) && !(FORCE_BOMB === "flip" && winning === null) ? FORCE_BOMB : BOMB_FX.includes(own) ? own : "normal";
}
function playBomb(bomb, winning, seat) {
  const kind = bombKind(seat, winning);
  if (kind === "normal") return; // the pile's own bomb drop (extras.css .fx-bomb) is the show
  if (kind === "milk") { // no bomb drop or "Bomb" on the pile: the carton is the show (milkfx.js, extras.css .fx-milk)
    const at = performance.now(), one = { id: Math.round(at), seat, at };
    S.milk = [...S.milk, one]; spill(one);
    S.pile = S.pile.map((p, k) => (k === S.pile.length - 1 ? { ...p, fx: "milk" } : p));
    return;
  }
  const trick = S.trick;
  requestAnimationFrame(() => bombFx(kind, { ring: document.querySelector(".ring"), seatEl: podOf(winning), cards: kind === "flip" ? trick : bomb }));
}

// Emote picker (the 😀 in the table ring): the phone's own keyboard types into one field. An emoji on its own is
// sent at once, so anything you can text works; a short message is sent on Enter / Send. Your last 8 emoji stay
// as one-tap buttons, after the fixed phrases and pictures.
const emotePop = $("emotepop"), emoteIn = $("emotein");
const recentEmotes = () => { try { return (JSON.parse(pref.get("emoteRecent")) ?? []).filter(isEmote); } catch { return []; } };
// Typing: the table sees a bubble over your seat while the message box holds text (camera views draw it).
let typingOn = false;
const setTyping = (on) => { if (on !== typingOn) (typingOn = on), net.send({ type: "typing", on }); };
// Favorites (pref emoteFav) sit in a row above All; Edit makes a tap pin / unpin instead of send.
let emoteFavs = [], emoteEditing = false;
// Pictures and phrases are Locker items; a pinned one you no longer hold (another player code adopted) stays hidden.
const canSend = (e) => !(isPhrase(e) || isCustom(e)) || ownsEmote(e);
const emoteChip = (e) => {
  const pin = emoteEditing && emoteFavs.includes(e) ? " pinned" : "";
  if (isCustom(e)) return `<button type="button" class="pic${pin}" data-emoji="${e}" aria-label="${e.replace("-", " ")}"><img src="${CUSTOM[e]}" alt=""></button>`;
  return `<button type="button" class="${isPhrase(e) ? "phrase" : ""}${pin}" data-emoji="${esc(e)}">${esc(e)}</button>`;
};
function drawEmotes() {
  $("emoteedit").textContent = emoteEditing ? "Done" : "Edit";
  $("emoteallhd").textContent = emoteEditing ? "Tap to pin or unpin" : "All";
  emotePop.classList.toggle("editing", emoteEditing);
  const folded = pref.get("emoteFold") === "1";
  emotePop.classList.toggle("folded", folded);
  $("emotefold").textContent = folded ? "+" : "−";
  $("emotefold").ariaLabel = folded ? "Show all emotes" : "Hide the other emotes";
  $("emotefav").innerHTML = emoteFavs.filter(canSend).map(emoteChip).join("") || `<span class="aside">Tap Edit, then tap any emote to pin it here.</span>`;
  $("emoterecent").innerHTML = [...PHRASES.filter(ownsEmote), ...Object.keys(CUSTOM).filter(ownsEmote), ...new Set([...DEFAULT_EMOJI, ...recentEmotes()])].map(emoteChip).join("");
}
// Wide screens: in the margin right of the table, top level with the 😀, kept on screen. Phones: just above it, right edges level.
// A phone (either way up) spans the screen with it (mobile.css): only its height is placed, measured at that width.
const phoneChat = matchMedia("(max-width: 600px), (orientation: landscape) and (max-height: 500px)"); // the same query as mobile.css's picker rule
function placeEmotePop() {
  // The visible chat button: the table's speech bubble by the hand, else the 😀 (lobby).
  const btn = [...document.querySelectorAll(".mchat, .emotebtn")].find((e) => e.offsetParent !== null); if (emotePop.hidden || !btn) return;
  const s = emotePop.style, wide = phoneChat.matches;
  if (wide) s.left = "";
  const b = btn.getBoundingClientRect(), w = emotePop.offsetWidth, left = (x) => { if (!wide) s.left = `${x}px`; };
  if (btn.classList.contains("mchat")) { // by the hand: open above it, right edges level
    left(Math.max(8, b.right - w)); s.bottom = "auto";
    s.top = `${Math.max(8, b.top - 8 - emotePop.offsetHeight)}px`;
  } else if (innerWidth > 600) {
    left(Math.max(8, Math.min(b.right + 10, innerWidth - w - 12)));
    s.top = `${Math.max(8, Math.min(b.top, innerHeight - emotePop.offsetHeight - 8))}px`; s.bottom = "auto";
  } else {
    // Phone: above the 😀 when there is room (the lobby); in a game the 😀 sits near the top, so the picker drops below it.
    const h = emotePop.offsetHeight, above = b.top - 8 - h;
    left(Math.max(8, b.right - w)); s.bottom = "auto";
    s.top = `${above >= 8 ? above : Math.min(b.bottom + 8, innerHeight - h - 8)}px`;
  }
}
addEventListener("resize", placeEmotePop);
addEventListener("scroll", placeEmotePop, { passive: true }); // the 😀 moves with the page, the picker is fixed
function emotePicker(open) {
  emotePop.hidden = !open;
  if (!open) return setTyping(false), emoteIn.blur();
  emoteIn.value = "";
  emoteFavs = parseFavs(pref.get("emoteFav")); emoteEditing = false;
  drawEmotes(); placeEmotePop();
  if (!matchMedia("(pointer: coarse)").matches) emoteIn.focus(); // touch: no keyboard until they tap the chat box
}
$("emoteedit").addEventListener("click", () => { emoteEditing = !emoteEditing; drawEmotes(); placeEmotePop(); });
$("emotefold").addEventListener("click", () => { pref.set("emoteFold", pref.get("emoteFold") === "1" ? "0" : "1"); drawEmotes(); placeEmotePop(); });
function sendEmote(emoji, typed = false) { // typed: from the message box, not a picker button (a typed phrase doesn't animate)
  typingOn = false; // the emote ends it on the server too
  net.send({ type: "emote", emoji, ...(typed && { typed }) });
  if (isEmote(emoji)) pref.set("emoteRecent", JSON.stringify([emoji, ...recentEmotes().filter((e) => e !== emoji)].slice(0, 8)));
  emotePicker(false);
}
emoteIn.addEventListener("input", () => { const e = emoteIn.value.trim(); if (isEmote(e)) sendEmote(e); else setTyping(e !== ""); });
$("emoteform").addEventListener("submit", (e) => { e.preventDefault(); const t = emoteIn.value.trim(); if (isText(t)) sendEmote(t, true); });
emotePop.addEventListener("click", (e) => { const b = e.target.closest("[data-emoji]"); if (!b) return; if (!emoteEditing) return sendEmote(b.dataset.emoji); emoteFavs = toggleFav(emoteFavs, b.dataset.emoji); pref.set("emoteFav", serializeFavs(emoteFavs)); drawEmotes(); });
addEventListener("keydown", (e) => e.key === "Escape" && !emotePop.hidden && emotePicker(false));
// Seat menu: a click anywhere else, or Escape, closes it.
const closeMenu = () => S.menu !== null && ((S.menu = null), render());
// The lobby's Friends sheet ("fsheet"; the host's table settings are in the settings sheet, S.sheet). Opened and
// closed in place, not by a re-render, so the CSS transition runs; S[key] keeps the state for the next render.
function setPop(key, on) {
  S[key] = on;
  // The Friends sheet opens on the Friends button's side: its left edge lines up with the button (phones: CSS centers it).
  const fb = on && key === "fsheet" && screen.querySelector('.fbtn[data-act="fsheet"]');
  if (fb) screen.style.setProperty("--fs-left", `${Math.max(12, Math.min(fb.getBoundingClientRect().left, innerWidth - 412))}px`);
  for (const el of screen.querySelectorAll(`[data-pop="${key}"]`)) { el.classList.toggle("open", on); el.inert = !on; }
  for (const el of screen.querySelectorAll(`[data-act="${key}"][aria-expanded]`)) el.setAttribute("aria-expanded", on);
}
// Escape closes an open dropdown list first (dropdown.js); only an Escape with no list open closes the popup.
let ddOpenAtKey = false;
addEventListener("keydown", () => (ddOpenAtKey = !!document.querySelector(".dd[data-open]")), true);
addEventListener("keydown", (e) => e.key === "Escape" && !ddOpenAtKey && S.fsheet && setPop("fsheet", false));
// A friend row's actions slide open under it; opening one closes the others.
function toggleFriendRow(name) {
  S.openRow = S.openRow === name ? null : name;
  for (const li of screen.querySelectorAll(".frow:not(.req)")) {
    const b = li.querySelector(".chevbtn"), on = b.dataset.name === S.openRow;
    li.classList.toggle("open", on);
    b.setAttribute("aria-expanded", on);
    li.querySelector(".frow-dd").inert = !on;
  }
}
addEventListener("click", (e) => !e.target.closest?.('.seatmenu, [data-act="seatMenu"]') && closeMenu());
addEventListener("lockerchange", () => render()); // the crate overlay equipped something
addEventListener("keydown", (e) => e.key === "Escape" && closeMenu());
// Mute is kept by leaderboard name, so it follows the person from table to table (their table name when they have none).
const muteKey = (seat) => { const s = S.lobby?.seats[seat]; return s ? s.lb ?? s.name : null; };

// Blocking screens, drawn over everything else. Redrawn only when they change, so a half-typed name survives.
const gateEl = $("gate");
let gateShown = "";
function drawGate() {
  const g = S.gate;
  const html = !g || g.quiet ? "" : g.kind === "update" ? updateHtml(inApp()) : g.kind === "store" ? storeUpdateHtml(g.version) : g.kind === "invite" ? inviteAskHtml(g) : seasonNameHtml({ season: S.profile?.season, seasonEnds: S.profile?.seasonEnds, name: g.name, err: g.err, pending: g.pending, play: !!g.retry });
  if (html === gateShown) return;
  const field = $("sname") ? "sname" : "rname", typed = gateEl.hidden ? undefined : $(field)?.value;
  gateShown = html; gateEl.hidden = !html;
  if (!html) return; // what it showed stays while it fades out
  gateEl.innerHTML = html;
  const f = $("sname") ?? $("rname");
  if (f) { if (typed !== undefined && f.id === field) f.value = typed; f.focus(); }
}
// The first-visit "invited by a friend?" screen: refer with the typed name, or skip; either way the tutorial follows.
function sendInvite() {
  const g = S.gate, name = $("rname").value.trim();
  if (!name) return;
  Object.assign(g, { name, err: "", pending: true });
  S.lastAct = "refer";
  if (!net.send({ type: "refer", pid, name })) Object.assign(g, { pending: false, err: "Not connected to the server. Wait a moment and try again." });
  render();
}
function inviteDone() { S.gate = null; S.lastAct = null; render(); startTutorial(); }
function saveSeasonName() {
  const g = S.gate, name = $("sname").value.trim();
  Object.assign(g, { name, err: "", pending: true });
  S.lastAct = "seasonName";
  if (!net.send({ type: "rename", name, pid })) Object.assign(g, { pending: false, err: "Not connected to the server. Wait a moment and try again." });
  render();
}
gateEl.addEventListener("click", (e) => {
  const act = e.target.closest("[data-act]")?.dataset.act;
  if (act === "reload") location.reload();
  else if (act === "gateBack") { S.gate = S.quick = null; render(); }
  else if (act === "seasonName") saveSeasonName();
  else if (act === "inviteSend") sendInvite();
  else if (act === "inviteSkip") inviteDone();
});
gateEl.addEventListener("keydown", (e) => e.key === "Enter" && (e.target.id === "sname" ? saveSeasonName() : e.target.id === "rname" && sendInvite()));
const once = { get: (k) => { try { return sessionStorage.getItem(k); } catch { return null; } }, set: (k, v) => { try { v === null ? sessionStorage.removeItem(k) : sessionStorage.setItem(k, v); } catch { /* ignore */ } } };
addEventListener("pointerdown", (e) => !emotePop.hidden && !emotePop.contains(e.target) && !e.target.closest('[data-act="emote"]') && emotePicker(false));
const CONTENT = "header > *, #status, #error, #screen .bpslot, #screen .tabs.nav, #screen .panel, #screen .mbar > *, #screen .ring, #screen .pod .av, #screen .demo, #screen h1, #screen .kick, #screen .hand, #screen .actions, #screen .note, #screen .topmeta, #screen aside, #screen section, #screen .narrow, #screen h2";
// Within one screen props only ever get hidden, never shown again, so the mess stays the same while you play.
// The home panel is measured with every tab open at once, so switching tabs hides nothing new.
let clearing = 0, settled = 0, floorKey = "";
function clearFloor(fresh) {
  cancelAnimationFrame(clearing);
  clearing = requestAnimationFrame(() => {
    if (!floor.offsetParent || getComputedStyle(floor).visibility === "hidden") return; // hidden (a phone at a table, another skin): nothing to measure
    const key = location.hash + "|" + [...screen.children].map((c) => c.className).join();
    const reset = fresh === true || key !== floorKey;
    floorKey = key;
    const shut = [...screen.querySelectorAll(".home .pane[inert]")];
    shut.forEach((p) => (p.style.display = "flex"));
    const pad = 14;
    const busy = [...document.querySelectorAll(CONTENT)].map((e) => e.getBoundingClientRect()).filter((b) => b.width && b.height);
    shut.forEach((p) => (p.style.display = ""));
    for (const i of floor.children) {
      if (!reset && i.classList.contains("off")) continue;
      const p = i.getBoundingClientRect();
      const hit = busy.some((b) => p.left < b.right + pad && p.right > b.left - pad && p.top < b.bottom + pad && p.bottom > b.top - pad);
      i.classList.toggle("off", hit);
    }
  });
}
// Measured again once a page has slid in: on the way it stands somewhere else.
new MutationObserver(() => { clearFloor(); clearTimeout(settled); settled = setTimeout(clearFloor, 700); }).observe(screen, { childList: true, subtree: true });
addEventListener("resize", () => clearFloor(true));
const store = { get: () => { try { return localStorage.getItem("name") ?? ""; } catch { return ""; } }, set: (v) => { try { localStorage.setItem("name", v); } catch { /* ignore */ } } };

// Server errors are short and technical; say what happened and what to do next.
const FRIENDLY = {
  "not enough fragments": "You don't have enough fragments for that.",
  "you can only trade with friends": "You can only trade with your friends.",
  "that can't be traded": "Free, season-pass and personal items can't be traded.",
  "you don't have that item": "You don't have one of those items anymore.",
  "they already have that item": "They already have one of the items you're offering.",
  "they don't have that item": "They don't have one of the items you asked for anymore.",
  "you already have that item": "You already have one of the items you asked for.",
  "a trade needs something in it": "Add an item or some fragments to the trade first.",
  "too many open offers": "You have 10 offers waiting already. Cancel one first.",
  "that offer is gone": "That offer isn't there anymore: it was answered or taken back.",
  "that trade can't go through anymore": "Something in that trade changed hands or was spent, so it can't go through. It's been closed.",
  "no such lobby": "There's no table with that code. Check it with whoever sent it, or start your own table.",
  "the game has already started": "That table has already dealt, so you can't sit down. You can watch it instead.",
  "lobby is full": "That table is full. Ask the host to free a chair, or start your own table.",
  "unknown lobby or token": "Your seat at that table is gone: the game ended, or a new one started without you. Start or join another.",
  "already in a lobby": "This tab is already at a table. Leave it first.",
  "not in a lobby": "You're no longer seated here. Go home and rejoin your table.",
  "not your turn": "It's not your turn yet.",
  "illegal move": "That play isn't allowed. Play the same kind of hand, higher, or pass.",
  "only the host can do that": "Only the host (whoever started the table) can do that.",
  "seats can only change in the lobby": "Chairs can only change before the deal.",
  "that seat is taken by a person": "Someone is sitting in that chair.",
  "every seat must be a person or a bot": "Fill every chair with a person or a bot before you deal.",
  "that name is taken": "Someone else already plays under that name. Pick another one.",
  "that name isn't allowed": "That name isn't allowed here. Pick another one.",
  "that table code is taken": "Someone else already has that table code. Pick another one.",
  "that table code isn't allowed": "That table code isn't allowed here. Pick another one.",
  "table code must be 3 to 8 letters or digits": "Table codes are 3 to 8 letters or digits.",
  "server full, try again later": "The server is busy right now. Try again in a minute.",
  "name must be 1 to 24 characters": "Names can be 1 to 24 characters long.",
  "unknown agent": "That bot isn't available on this server.",
  "set your name first": "Pick a leaderboard name in your Profile first, so friends can find you.",
  "no player has that name": "Nobody has that leaderboard name. Check the spelling with them.",
  "that's you": "That's your own name.",
  "you can only invite friends": "You can only invite people who are your friends.",
  "they're not online": "They just went offline.",
  "server error": "Something went wrong on our side. Try that again.",
  "pick your season name first": "Pick your leaderboard name for this season first. Open your Profile to set it.",
  "a bio is one line of plain text": "A bio is one line of plain text: no line breaks or special characters.",
  "a bio is at most 120 characters": "A bio is at most 120 characters.",
  "your name is locked until next season": "Your leaderboard name is locked until the next season starts.",
  "that isn't an emoji or a short message": "Messages are one line, up to 60 characters.",
  "wait a few seconds before you report again": "You just sent a report. Wait a few seconds before the next one.",
  "tutorial: play the highlighted cards": "Follow the tutorial: play the glowing cards.",
};
// Any other message that already reads as a sentence is shown as one. The rest are for whoever reads the logs.
const TECHNICAL = /^(bad|unknown|code|already|no such|no next|no hand)\b|[a-z][A-Z]/;
const friendly = (msg) =>
  FRIENDLY[msg] ?? (msg.startsWith("bad scenario") ? `This position can't be played: ${msg.replace(/^bad scenario:?\s*/, "") || "it isn't valid"}.` : TECHNICAL.test(msg) ? (console.warn("server:", msg), "That didn't work. Try it once more.") : `${msg[0].toUpperCase()}${msg.slice(1)}${/[.!?]$/.test(msg) ? "" : "."}`);

const oneTable = (code) => `You still have a seat at table ${code}. One table at a time: rejoin it above, or finish that game first.`;
const tableCode = () => S.joined?.code ?? S.seated?.code;
// Your table hasn't dealt and no one else is sitting at it, or its match is over (matchDone): joining or starting another one leaves it for you.
const aloneAt = (lobby) => lobby?.phase === "lobby" && lobby.seats.filter((s) => s.kind === "human").length <= 1;
const matchDone = (lobby) => lobby?.phase === "matchOver";
const freeToGo = (at = S.joined ? S.lobby : S.seated) => aloneAt(at) || matchDone(at) || !!at?.tutorial; // whether starting another game may simply leave this table
// Give up your seat without leaving the page you're on, so the next message can sit you somewhere else.
function dropSeat() {
  // This tab sits there: leave it. Saved in another tab or an earlier visit: give the seat up with its token.
  const s = loadSession();
  if (S.joined) net.send({ type: "leave" });
  else if (s) net.send({ type: "forfeit", code: s.code, token: s.token });
  clearSession();
  Object.assign(S, { joined: null, lobby: null, st: null, over: null, final: null, reviewing: false, seated: null });
}

// Your dealt hand's blind strength (server-cached), kept for the match-over average. Set-up positions and watchers: none.
function scoreMyHand(record) {
  const seat = S.joined?.seat, hand = seat == null ? null : record.hands[seat];
  const agent = S.agents.find((a) => typeof a === "string");
  const start = record.start ?? {};
  const fresh = start.table == null && !(start.finishOrder ?? []).length && record.hands.every((h) => h.length === CONFIGS[record.numPlayers].handSize);
  if (!hand || !agent || !fresh) return;
  const key = [...hand].sort((a, b) => a - b).join(",");
  if (S.handScores.has(key)) return;
  S.handScores.set(key, null);
  net.askStrength(record.numPlayers, hand, agent).then((r) => { S.handScores.set(key, r?.score ?? null); render(); }, () => {});
}

const net = createNet({
  onStatus(s) {
    S.status = s === "connected" ? "" : "Reconnecting…";
    if (s !== "connected") S.quick = S.asked = null; // whatever table Play had opened shows as it is
    if (s === "connected") peekAll();
    if (s === "connected") S.autoKey = null; // an auto-pass sent on a dead socket never arrived: let it fire again
    if (s === "connected" && S.watch) net.send({ type: "spectate", code: S.watch, name: store.get(), pid }); // a new socket watches nothing yet
    render();
  },
  onMessage(m) {
    // Before pending is cleared: someone's emoji must not re-enable a button you just pressed.
    if (m.type === "emote") return void (bubble(), S.typing.delete(m.seat), S.emotes.set(m.seat, { emoji: m.emoji, typed: m.typed, name: m.name, at: performance.now() }), setTimeout(render, emoteMs(m.emoji) + 50), render());
    if (m.type === "typing") return void (m.on ? S.typing.set(m.seat, performance.now()) : S.typing.delete(m.seat), setTimeout(render, TYPING_MS + 50), render());
    S.pending = false;
    if (m.type === "hello") {
      once.set("reloaded", null);
      // A new server run means a deploy: an open browser tab reloads to get the new client. The app is updated
      // over the air instead, and a reload there would only bring back its built-in copy.
      if (S.build && S.build !== m.build && !inApp()) return void location.reload();
      S.build = m.build;
      syncRanked(m.season);
      if (String(S.agents) !== String(m.agents)) shown = null; // remount the editor so its bot picker gets the list
      S.agents = m.agents;
      S.models = m.models ?? [];
      // Your look and card sets, on every connect: your hand and plays wear them. Only a server that has lockers
      // says so (an older one would answer "unknown message type").
      if (m.locker) fetchLocker();
      if (m.locker) takeStacked(stackedHost);
      if (m.locker && pref.get("ref")) { net.send({ type: "refer", pid, name: pref.get("ref") }); pref.set("ref", ""); } // one try
      if (m.locker && pref.get("src")) { net.send({ type: "source", pid, src: pref.get("src") }); pref.set("src", ""); } // one try
      startTutorial();
    } else if (m.type === "joined") {
      if (S.watch) S.watch = S.view = null; // seated now
      if (S.joined?.code !== m.code) S.handScores.clear(), S.invited.clear();
      S.invites = S.invites.filter((v) => v.code !== m.code); invites();
      // The seat reconnecting on its own (page load, dropped socket) must not pull you off another table's link you opened.
      const auto = S.joined?.code === m.code || (S.rejoining && S.lastAct !== "rejoin");
      const stay = auto && route().lobbyCode && route().lobbyCode !== m.code;
      S.joined = { code: m.code, seat: m.seat }; S.rejoining = false; S.seated = null; S.error = "";
      saveSession({ code: m.code, token: m.token, name: loadSession()?.code === m.code ? loadSession().name : store.get() });
      // #tutorial is a doorway, not a page: the lesson takes its place in the history, or Back would land on it
      if (!stay && location.hash !== `#lobby=${m.code}`) { if (location.hash === "#tutorial") location.replace(`#lobby=${m.code}`); else location.hash = `lobby=${m.code}`; }
    } else if (m.type === "watching") {
      S.watch = m.code; S.error = "";
    } else if (m.type === "lobby") {
      if (m.phase === "hand" && matchDone(S.lobby)) S.handScores.clear(); // Play again: a new match, a new average
      // You had said play again and the server took it back: someone left (see nextHand in PROTOCOL.md).
      if (m.phase === "matchOver" && matchDone(S.lobby) && S.lobby.code === m.code && S.lobby.ready?.includes(S.joined?.seat) && !m.ready.includes(S.joined.seat)) notice("Someone left, so the new match was cancelled.");
      S.lobby = m;
      if (m.phase === "hand" || m.phase === "lobby") {
        if (S.final) (S.pile = []), (S.trick = []), (S.milk = []); // the finished hand's: a set-up position deals onto a table that isn't empty
        S.over = null; S.final = null; S.reviewing = false;
      }
      if (m.phase === "lobby") (S.st = null), S.handScores.clear(), (S.passAll = false);
      if (m.phase === "matchOver") S.passAll = false; // "pass every turn" lasts one match
      if (route().lobbyCode) S.error = "";
      quickStep();
    } else if (m.type === "state") {
      // A new deal starts with nothing selected (a selection left from a match you walked away from would carry over).
      if (m.history.length === 0 && (!S.st || S.st.history.length > 0)) (S.dealAt = performance.now()), S.selected.clear(), (S.order = null), (S.premoves = []), S.watch || (S.view = null);
      // A watcher opens on whoever is to act.
      if (S.watch && S.view === null) S.view = m.turn ?? 0;
      // A chime when the turn comes to you (not on every re-send of the same turn, nor a turn the server passes for you).
      if (m.seat !== null && m.turn === m.seat && (S.st?.turn !== m.seat || S.st.history.length !== m.history.length) && !mustPass(m.hand.length, m.table, m.numDecks)) chime(), buzz("light"), buzz("light", 130);
      const prev = S.st;
      // Each seat's newest move this message (a play, a pass, going out) gets a one-off avatar animation.
      const was = prev, t = performance.now();
      if (was && m.history.length > was.history.length) {
        for (const h of m.history.slice(was.history.length)) S.seatFx.set(h.seat, { kind: h.action === "pass" ? "pass" : "play", at: t });
        for (const seat of m.finishOrder.slice(was.finishOrder.length)) S.seatFx.set(seat, { kind: "out", at: t }), out(seat === m.seat), seat === m.seat && buzz("good", 450);
        const acts = m.history.slice(was.history.length).map((h) => h.action);
        if (acts.some((a) => a !== "pass")) m.table?.pattern.kind !== BOMB ? slap() : bombKind(m.tableSeat) === "milk" ? milkSplat() : boom();
        else passed();
        if (acts.some((a) => a !== "pass")) landBuzz(m.table?.pattern.kind === BOMB, m.history.at(-1).seat === m.seat && m.history.at(-1).action);
      }
      S.st = m; if (route().lobbyCode) S.error = ""; // away from the table, a bot's move must not wipe what that page just said
      S.turnEnds = m.clockMs == null ? null : performance.now() + m.clockMs;
      // The pile is this trick's plays, oldest first; the server only sends the top one.
      const key = (c) => [...c].sort((a, b) => a - b).join(",");
      const playNo = m.history.findLastIndex((h) => h.action !== "pass"); // this play's place in the hand, the same for everyone
      const fx = (cards, kind, seat) => cards.includes(TOP_CARD) ? "crown" : kind === BOMB ? "bomb" : rareFx(`${S.lobby?.code}:${S.lobby?.handNumber}:${playNo}:${seat}:${key(cards)}`);
      const last = m.history.at(-1);
      // S.trick: every card played this trick, for the table flip. The pile keeps every play of the trick too: capped, a
      // long trick's bottom play dropped off the table as the next one landed.
      if (!m.table) {
        S.trick = [];
        // A play with everyone else already passed ends the round at once (the table comes back empty):
        // land it on the pile and hold it HOLD_MS before clearing, so it doesn't look skipped.
        if (prev && m.history.length === prev.history.length + 1 && last.action !== "pass") {
          S.pile = [...(prev.table ? S.pile : []), { seat: last.seat, cards: last.action, fx: fx(last.action, null, last.seat), from: takeThrow(last.seat, last.action) }];
          S.landAt = performance.now(); S.holdUntil = S.landAt + HOLD_MS; setTimeout(trickWon, HOLD_MS + 20, S.pile);
        } else if (prev?.table && m.history.length > prev.history.length) {
          // The round ended on passes: the winning play stays HOLD_MS, so you see who took it before the lead.
          S.holdUntil = performance.now() + HOLD_MS; setTimeout(trickWon, HOLD_MS + 20, S.pile);
        } else if (!(performance.now() < S.holdUntil)) (S.pile = []), (S.milk = []);
      } else {
        if (!prev?.table) (S.pile = []), (S.trick = []), (S.milk = []), (S.holdUntil = 0); // a new trick: drop a held one
        if (key(S.pile.at(-1)?.cards ?? []) !== key(m.table.cards)) {
          const winning = S.pile.at(-1)?.seat ?? null; // who held the trick before this play
          S.pile = [...S.pile, { seat: m.tableSeat, cards: m.table.cards, fx: fx(m.table.cards, m.table.pattern.kind, m.tableSeat), from: takeThrow(m.tableSeat, m.table.cards) }]; S.landAt = performance.now();
          S.trick = [...S.trick, ...m.table.cards];
          if (m.table.pattern.kind === BOMB) playBomb(m.table.cards, winning, m.tableSeat); // full screen, after this render
        }
      }
      S.selected = new Set([...S.selected].filter((c) => m.hand?.includes(c)));
      autoPass();
    } else if (m.type === "handOver") {
      // The same hand again (rejoin after a reconnect resends it) is no new reveal: an open review stays put.
      const again = S.over && JSON.stringify(S.over.record) === JSON.stringify(m.record);
      S.over = m; S.selected.clear(); if (route().lobbyCode) S.error = "";
      if (again) return render();
      // The hand's last move arrives only here (no state carries it): its slap, and its player going out.
      const fin = m.record.history.slice(S.st?.history.length ?? Infinity).filter((h) => h.action !== "pass").at(-1);
      S.final = S.st ? finalState(S.st, m.record) : null;
      const bomb = fin && S.final?.table.pattern.kind === BOMB, show = bomb ? bombKind(fin.seat) : null;
      if (fin) (show === "milk" ? milkSplat : bomb ? boom : slap)(), out(fin.seat === S.joined?.seat), landBuzz(bomb, fin.seat === S.joined?.seat && fin.action);
      if (S.joined && (fin?.seat === S.joined.seat || m.matchWinner === S.joined.seat)) buzz("good", bomb ? 900 : 450);
      // Match over: the results show the XP it gave you and the crate you won (every other hand's XP lands quietly).
      const mine = (list) => list?.find((x) => x.seat === S.joined?.seat), crate = mine(m.crates), xp = mine(m.xp);
      if (m.matchWinner != null) earned(xp, crate);
      if (m.matchWinner != null && S.joined) (m.matchWinner === S.joined.seat ? fanfare : aww)();
      // You won a real match: a fresh profile says how many you have finished, and so whether to ask for a rating.
      if (AppReview && m.matchWinner != null && m.matchWinner === S.joined?.seat && !S.lobby?.tutorial && !S.lobby?.scenario) S.wonNow = net.send({ type: "profile", pid });
      scoreMyHand(m.record);
      S.revealAt = performance.now();
      if (S.final) {
        const { cards } = S.final.table, seat = S.final.tableSeat;
        if (!S.st.table) (S.pile = []), (S.trick = []), (S.milk = []); // it led a new trick: drop a held one
        const winning = S.pile.at(-1)?.seat ?? null;
        S.pile = [...S.pile, { seat, cards, fx: bomb ? "bomb" : "", from: takeThrow(seat, cards) }]; S.trick = [...S.trick, ...cards];
        if (bomb) playBomb(cards, winning, seat);
        if (!matchMedia("(prefers-reduced-motion: reduce)").matches) S.final.hold = BOMB_HOLD[show];
        S.landAt = S.revealAt; setTimeout(render, holdMs() + 20);
      }
    } else if (m.type === "peek") {
      const s = loadSession();
      if (s && m.code === s.code && !S.joined && m.held !== undefined) {
        // Your seat counts for as long as the table holds it: until the match ends, or past that if you said "play again".
        if (m.held) S.seated = m.lobby; else { clearSession(); S.seated = null; }
      }
      if (m.code === route().lobbyCode) S.peek = m.lobby && { ...m.lobby, yours: m.yours };
      if (m.code === S.asked) {
        S.asked = null;
        if (m.yours >= 0 || (m.lobby?.phase === "lobby" && m.lobby.seats.some((x) => x.kind === "open"))) takeInvite(m.code);
        else location.hash = `lobby=${m.code}`; // its page says why not
      }
    } else if (m.type === "error" && m.message === "pick your season name first") {
      // Not an error to read: show the name screen, then send the same create / join again. A join page has just asked
      // for that name and said what it is for, so it goes in at once; the screen comes up only if the name is refused.
      const asked = S.retry?.type === "join" && !!$("name")?.value.trim() && net.send({ type: "rename", name: store.get(), pid });
      S.gate = { kind: "name", retry: S.retry, name: store.get(), err: "", pending: !!asked, quiet: !!asked };
      if (asked) S.lastAct = "seasonName";
      net.send({ type: "profile", pid }); // which season it is and when it ends
    } else if (m.type === "error" && S.gate?.kind === "invite" && S.lastAct === "refer") {
      Object.assign(S.gate, { err: m.message === "invites are for new players" ? "Codes and invites are for new players only." : m.message === "no player goes by that name" ? "No player goes by that name. Check the spelling." : friendly(m.message), pending: false });
    } else if (m.type === "error" && S.gate?.kind === "name" && S.lastAct === "seasonName") {
      Object.assign(S.gate, { err: friendly(m.message), pending: false, quiet: false });
      // Named on another device meanwhile: the profile reply says so, closes this screen and sends the retry.
      if (m.message === "your name is locked until next season") net.send({ type: "profile", pid });
    } else if (m.type === "reported") {
      S.reported.add(`${S.lobby?.code}:${m.seat}`);
    } else if (m.type === "error" && m.message === "already claimed") {
      fetchLocker(); // yours already (another tab, or an answer that got lost): show it as claimed
    } else if (m.type === "error") {
      S.quick = null; // the table it got to, if any, shows as it is
      throwBack(); // a throw the server refused
      S.error = friendly(m.message);
      S.errAt = S.lastAct === "addFriend" ? "friend" : ["rename", "setCode", "setBio"].includes(S.lastAct) ? null : m.message === "that name is taken" || m.message === "that name isn't allowed" ? "name" : S.lastAct === "join" ? "code" : S.lastAct === "create" ? "create" : null;
      if (["not your turn", "illegal move", "bad action", "no hand in progress", "tutorial: play the highlighted cards",
        "that trade can't go through anymore", "that offer is gone", "you can only trade with friends", "you don't have that item", "they already have that item", "they don't have that item", "you already have that item", "too many open offers"].includes(m.message)) moveError(S.error);
      if (S.lastAct === "join") peekAll();
      if (m.message === "the game has already started" && S.joinCode) location.hash = `lobby=${S.joinCode}`;
    } else if (m.type === "friends") {
      // Someone you asked has added you back: say so (only for a change seen live, not on the first list).
      const sent = new Set(S.friends?.sent ?? []);
      const back = m.friends.filter((f) => sent.has(f.name)).map((f) => f.name);
      if (back.length) { notice(`${back.join(", ")} added you back. You're friends now.`); chime(); }
      S.friends = m;
      if (m.friends.length) askPush(); // once there's someone to hear from, ask to allow notifications
    } else if (m.type === "invited") {
      S.invites = [m, ...S.invites.filter((v) => v.code !== m.code)].slice(0, 3);
      chime();
      invites();
    } else if (m.type === "crateWatch") {
      onCrateWatch(m);
      chime();
    } else if (m.type === "crateSpin") {
      onCrateSpin(m);
    } else if (m.type === "inviteSent") {
      S.invited.add(m.name);
    } else if (m.type === "leaderboard") {
      S.board = m.rows;
      S.season = { season: m.season, seasonEnds: m.seasonEnds };
    } else if (m.type === "player") {
      S.player = m;
    } else if (m.type === "locker") {
      if (location.hash === "#tutorial" || S.lobby?.tutorial || (route().lobbyCode && !S.joined)) delete m.daily; // a first lesson or an invite, nothing over it: the Crates tile counts it
      onLocker(m);
      if ("stacked" in m) stackedClaimed(m.stacked);
      if (m.referred && S.gate?.kind === "invite") inviteDone(); // its popup waits for the tutorial
      if (m.traded) onTraded(m.traded);
    } else if (m.type === "stacked") {
      onStacked(m, route().home && !S.joined && !S.pending && !S.gate);
    } else if (m.type === "trades") {
      onTrades(m);
    } else if (m.type === "tradeInv") {
      onTradeInv(m);
    } else if (m.type === "tradeSent") {
      onTradeSent(m);
    } else if (m.type === "profile") {
      if (S.friends && S.friends.name !== m.name) net.send({ type: "friends", pid }); // a new name: friends can find you now
      if (S.profile && S.profile.name !== m.name) lockerOpen((x) => net.send({ ...x, pid }), pid); // a first name can bring kept items (cosmetics.js KEPT)
      S.profile = m;
      syncRanked(m.season);
      if (S.wonNow) { S.wonNow = false; askRating(m.played); }
      else if (m.played) askPush(); // past the first match: crates and invites are worth hearing about
      if (["rename", "setCode", "setBio"].includes(S.lastAct)) { S.saved = S.justSaved = S.lastAct; S.lastAct = null; }
      // The invite screen once more for a pid that never finished a match and was never asked on this device: an App Store
      // install's first launch runs the store build's built-in copy, which may predate the screen, and that launch makes the pid.
      if (!m.played && !pref.get("invAsked") && !S.gate && route().home && !S.joined && !loadSession() && location.hash !== "#tutorial" && !location.hash.startsWith("#stacked")) S.gate = { kind: "invite", name: "", err: "", pending: false }, pref.set("invAsked", "1");
      if (S.gate?.quiet && !m.named) Object.assign(S.gate, { quiet: false, pending: false }); // the name never got there (a dropped connection): ask on screen
      if (S.gate?.kind === "name" && m.named) { const { retry } = S.gate; S.gate = null; S.lastAct = null; store.set(m.name); if (retry) return send({ ...retry, name: store.get() }); }
    } else if (m.type === "games") {
      S.pastList = m.list;
    } else if (m.type === "game") {
      S.past = m.match ?? S.past;
      S.pastHand = 0;
      S.pastErr = m.match ? "" : m.code ? `No game found at table ${m.code}. Codes are kept for finished hands only.` : "That game is gone.";
    } else if (m.type === "replaced") {
      // Another tab rejoined this seat; this tab steps back to home, where Rejoin takes it back.
      unlive();
      Object.assign(S, { joined: null, lobby: null, st: null, over: null, final: null, reviewing: false, seated: null });
      const why = () => { S.error = "Your seat is open in another tab or device now. Rejoin here to take it back."; S.errAt = null; render(); };
      // Going home clears errors on hashchange, so say why after it.
      // Only the table page leaves; elsewhere (practice, home) you keep your place and the banner refreshes.
      if (route().lobbyCode) { window.addEventListener("hashchange", why, { once: true }); location.hash = ""; } else { peekAll(); why(); }
    } else if (m.type === "outdated") {
      S.status = "Update needed";
      // A browser only needs the new page: reload once. The guard (cleared on hello) stops a loop when the reload is still too old.
      if (!inApp() && !once.get("reloaded")) { once.set("reloaded", "1"); if (once.get("reloaded")) return location.reload(); } // no storage, no guard: no reload
      S.gate = { kind: "update" };
    } else if (m.type === "rejoinFailed") {
      Object.assign(S, { rejoining: false, joined: null, lobby: null, st: null, seated: null, error: friendly("unknown lobby or token"), errAt: null });
      peekAll(); // the page behind may be this table's join screen: ask again, or it says "Checking the table…" for good
    }
    render();
  },
});

// Links that leave the app always point at the site (inside the apps, location is not it: net.js).
const SITE = serverOrigin();
// Share sheet where there is one (phones, the app); else a text message on a phone; else copy to the clipboard.
function shareText(text, url, button) {
  if (navigator.share) return void navigator.share({ text, url }).catch(() => {});
  if (matchMedia("(pointer: coarse)").matches) return void (location.href = `sms:?&body=${encodeURIComponent(`${text} ${url}`)}`);
  navigator.clipboard?.writeText(`${text} ${url}`).then(() => { const was = button.textContent; button.textContent = "Copied, paste it in a text"; setTimeout(() => (button.textContent = was), 2000); });
}
// What the season recap (stacked.js) needs from here.
const stackedHost = { send: (x) => net.send({ ...x, pid }), share: (text, code, button) => shareText(text, `${SITE}/#stacked=${code}`, button), played: () => !!S.profile?.played };
// Apps only (no-op on the web): notifications for invites and crates. The device token goes to the
// server, which pushes through Apple or Google. The Android app has no plugin until Firebase is set up (app/sync.sh). Tapping a notification opens what it points at (#lobby=CODE, #locker, #pass or #stacked).
const Push = window.Capacitor?.isNativePlatform?.() && window.Capacitor.Plugins?.PushNotifications;
if (Push) {
  Push.addListener("registration", ({ value }) => { S.pushToken = value; net.send({ type: "pushToken", pid, token: value, platform: PLATFORM }); });
  Push.addListener("pushNotificationActionPerformed", ({ notification }) => {
    const to = notification.data?.open;
    if (typeof to === "string" && /^#(lobby=[A-Za-z0-9]+|friends|locker|pass|stacked)$/.test(to)) location.hash = to;
  });
  Push.checkPermissions().then((p) => p.receive === "granted" && Push.register()); // already allowed: refresh the token
}
// iOS app only: a tapped table link (stackerbot.org/t/CODE) opens that table. Fires on a cold start too. Shells before
// 1.7 have no App plugin and never get these links.
if (window.Capacitor?.isPluginAvailable?.("App")) window.Capacitor.Plugins.App.addListener("appUrlOpen", ({ url }) => {
  const code = /^https:\/\/(?:www\.)?stackerbot\.org\/t\/([A-Za-z0-9]{3,8})\/?(?:[?#]|$)/.exec(url)?.[1];
  if (code) location.hash = `#lobby=${code.toUpperCase()}`;
});
// Apps only: the phone's own rating prompt, on the first match win past 3 finished matches and the first past 20. Apple and
// Google decide whether it really shows and never say. Shells older than the plugin have none, so nothing happens there.
const AppReview = window.Capacitor?.isPluginAvailable?.("AppReview") && window.Capacitor.Plugins.AppReview;
const RATE_AFTER = [3, 20], RATE_WAIT_MS = 2000; // the wait: your results are read before anything covers them
function askRating(played) {
  const due = RATE_AFTER.filter((n) => played > n).at(-1);
  if (!due || Number(pref.get("rateAsked")) >= due) return;
  setTimeout(() => {
    if (screenKind() !== "results" || S.reviewing || document.querySelector(".crateview:not([hidden])")) return; // moved on, or opening a crate: the next win asks
    pref.set("rateAsked", String(due));
    AppReview.requestReview().catch(() => {});
  }, (S.final?.hold ?? HOLD_MS) + RATE_WAIT_MS);
}
let pushAsked = false;
function askPush() {
  if (!Push || pushAsked) return;
  pushAsked = true;
  Push.requestPermissions().then((p) => p.receive === "granted" && Push.register()).catch(() => {});
}
function peekAll() {
  net.send({ type: "friends", pid }); // who this socket is: friends see you on, and your list keeps itself fresh
  if (S.pushToken) net.send({ type: "pushToken", pid, token: S.pushToken, platform: PLATFORM });
  const s = loadSession();
  if (s && !S.joined && !S.rejoining) net.send({ type: "peek", code: s.code, token: s.token });
  const code = route().lobbyCode;
  if (code && code !== S.joined?.code) net.send({ type: "peek", code, pid }); // pid: is a seat here yours (from another device)?
  const r = route();
  // The home tabs and the two pages show the leaderboard and this browser's profile; refresh on every visit.
  if (r.board || r.home) net.send({ type: "leaderboard", pid, all: S.boardAll });
  if (r.home || r.howto === "ratings" || (code && !S.joined)) net.send({ type: "profile", pid }); // ratings: which season's rule to explain; an invite's page: does this player have a name yet?
  if (r.games) net.send({ type: "games", pid });
  if (r.player || r.peek) net.send({ type: "player", name: r.player ?? r.peek });
}

const route = () => {
  const h = location.hash;
  if (h.startsWith("#scenario=")) return { scenario: h.slice(10) };
  if (h === "#howto") return { howto: "howto" };
  if (h === "#ratings") return { howto: "ratings" };
  if (h === "#leaderboard") return { board: true };
  if (h === "#games") return { games: true };
  if (h === "#locker" || h === "#pass") return { locker: true }; // #pass opens the Stacker Pass over it (locker.js onLocker)
  if (h.startsWith("#locker=")) return { peek: decodeURIComponent(h.slice(8)) };
  if (h.startsWith("#player=")) return { player: decodeURIComponent(h.slice(8)) };
  const lobbyCode = h.startsWith("#lobby=") && !S.quick ? h.slice(7).toUpperCase() : null; // Play: home stays up until its table is dealt
  return { lobbyCode, home: !lobbyCode };
};

// The hand's last play ends it, so the server never sends it as a state: rebuild it from the record.
function finalState(st, record) {
  const last = record.history.at(-1);
  if (!last || last.action === "pass") return null;
  const cardsLeft = [...st.cardsLeft];
  cardsLeft[last.seat] -= last.action.length;
  const finishOrder = cardsLeft[last.seat] === 0 && !st.finishOrder.includes(last.seat) ? [...st.finishOrder, last.seat] : st.finishOrder;
  return {
    ...st, turn: null, cardsLeft, finishOrder, history: record.history, passed: st.passed.map(() => false),
    hand: last.seat === st.seat ? st.hand.filter((c) => !last.action.includes(c)) : st.hand,
    hands: st.hands?.map((h, i) => (i === last.seat ? h.filter((c) => !last.action.includes(c)) : h)),
    table: { cards: last.action, pattern: classify(last.action, st.numDecks, true) }, tableSeat: last.seat,
  };
}

// Legal plays for the selection, from the engine (never re-implemented here).
function legality(cards = S.selected) {
  const { st } = S;
  if (!st || st.seat === null || st.turn !== st.seat || st.sweep) return { canPlay: false, canPass: false, stuck: false, ...premoveable() };
  const plays = legalPlays(st.hand, st.numDecks, st.table ? st.table.pattern : null, st.openingCard);
  const pick = [...cards].sort((a, b) => a - b).join(",");
  return { canPlay: plays.some((p) => [...p.cards].sort((a, b) => a - b).join(",") === pick), canPass: st.table !== null, stuck: st.table !== null && plays.length === 0, premoves: S.premoves };
}

// Off your turn, a selection that makes a pattern can be queued as a premove; its cards leave the hand until it plays.
function premoveable() {
  const { st } = S;
  const live = st && st.seat !== null && st.turn !== null && st.turn !== st.seat && !st.finishOrder.includes(st.seat) && !S.watch;
  return { canPremove: !!live && S.selected.size > 0 && !!classify([...S.selected], st.numDecks, true), premoves: S.watch ? [] : S.premoves };
}

// The play that just came down, as you feel it: a bomb hits everyone, on its boom; otherwise only your own play (yours:
// its cards, or false), on its slap, harder for five cards. Everyone else's plays stay quiet or the phone never stops.
function landBuzz(bomb, yours) {
  if (bomb) buzz("heavy", 450);
  else if (Array.isArray(yours)) buzz(yours.length >= 5 ? "heavy" : "medium", 110);
}
// A move that isn't allowed: its toast fades after 2 s (.fades in style.css draws the fade), unless another error took its place.
function moveError(text) {
  S.error = S.moveErr = text; S.errAt = null;
  buzz("bad");
  clearTimeout(S.moveErrTimer);
  S.moveErrTimer = setTimeout(() => { if (S.error === text) S.error = "", bar(); }, 2300);
}

// On your turn: the next premove plays at once if it's still legal. If not, every premove goes back to the hand (the
// failed one selected), and you pass only when nothing in the hand can be played.
// Then auto-pass: "pass every turn" passes whenever a pass is allowed (not on a lead); otherwise only when nothing
// in the hand beats the table. Both after a short beat, once per turn.
function autoPass() {
  const { st } = S;
  // Mid 2♥ sweep the queue waits; one premove per turn, so a re-sent state can't fire the next one too.
  if (S.premoves.length && S.joined && st.turn === st.seat && !st.sweep) {
    const key = `${S.joined.code}:${S.lobby?.handNumber}:${st.history.length}`;
    if (S.premoveKey === key) return;
    S.premoveKey = key;
    const cards = S.premoves.shift();
    if (cards === "pass") {
      if (legality().canPass) return send({ type: "move", action: "pass" });
      S.premoves = [];
      moveError("It's your lead, so you can't pass. Any other premoves are back in your hand.");
      return render();
    }
    const can = legality(cards);
    if (can.canPlay) return send({ type: "move", action: cards });
    S.premoves = [];
    S.selected = new Set(cards.filter((c) => st.hand.includes(c)));
    // Pass for you only when nothing in your hand can be played; otherwise the turn is yours to pick another move.
    if (can.canPass && legality().stuck) return send({ type: "move", action: "pass" });
    moveError("Your premove can't be played now, so your premoves are back in your hand to adjust.");
    return render();
  }
  const when = legality();
  if (!S.joined || !((S.passAll && when.canPass) || (S.autoPass && when.stuck))) return;
  const key = `${S.joined.code}:${S.lobby?.handNumber}:${st.history.length}`;
  if (S.autoKey === key) return;
  S.autoKey = key;
  setTimeout(() => S.st === st && (S.passAll ? legality().canPass : legality().stuck) && send({ type: "move", action: "pass" }), 900);
}

let shown = null; // key of the mounted scenario editor, so it is not rebuilt on every message

// review.js and scenario-editor.js come from another module set; a missing one must not break play.
function mountExtra(name, el, opts, fn, then) {
  el.textContent = "Loading…";
  import(`./${name}.js`).then(
    (mod) => { el.textContent = ""; Promise.resolve(mod[fn](el, opts)).then(then); },
    () => { el.textContent = `${name.replace("-", " ")} is not available.`; },
  );
}

// Errors on the home and join forms sit under the field they belong to; any other error is a toast.
const onForm = () => route().scenario === undefined && !(S.joined && S.lobby && route().lobbyCode === S.joined.code);
function bar() {
  $("status").textContent = S.status;
  const toast = !!S.error && !((onForm() && S.errAt) || (S.fsheet && S.errAt === "friend")); // the lobby Friends sheet shows its own
  $("error").hidden = !toast;
  $("error").classList.toggle("fades", toast && S.error === S.moveErr);
  if (toast) $("error").textContent = S.error; // the old words stay while it fades out
}

// The turn arc slides to whoever plays next, always the way play runs, and does a full lap first when the turn comes to
// the hand at the bottom (yours). The slide is added to where the arc rests, so one that starts before the last is done,
// or while the table turns (spinTable), carries on from where the arc is.
let arcView = null;
function slideMarker(draw) {
  const place = (el) => parseFloat(el?.style.getPropertyValue("--a"));
  const old = screen.querySelector(".rimarc"), was = place(old), sameView = arcView === S.view;
  arcView = S.view;
  draw();
  const el = screen.querySelector(".rimarc"), to = place(el);
  if (!old || !el || to === was || !sameView || calm.matches) return;
  const mine = to % 360 === 180, by = (((to - was) % 360) + 360) % 360 + (mine ? 360 : 0);
  el.animate([{ rotate: `${-by}deg` }, { rotate: "0deg" }], { duration: mine ? 750 : 450, easing: "cubic-bezier(.3, .7, .2, 1)", composite: "add" });
}

// The setup you played last (players, decks, target, clock, bot speed), kept on this device. Every change to the form lands here.
S.setup = { numPlayers: 4, numDecks: CONFIGS[4].numDecks, target: 6, clock: 30, rankedSecs: 30, botWait: "1" };
try { const was = JSON.parse(pref.get("setup")); if (CONFIGS[was?.numPlayers]) Object.assign(S.setup, was); } catch { /* the usual setup */ }
// A new season can change the ranked move time: a kept setup that was the ranked one stays the ranked one, once, so a
// 30 picked by hand afterwards is left alone. Called with every message that says the season.
function syncRanked(season) {
  const secs = rankedSecs(season), s = S.setup;
  if (!season || s.rankedSecs === secs) return;
  if (isRankedSetup({ ...s, moveSecs: s.clock })) s.clock = secs;
  s.rankedSecs = secs;
  pref.set("setup", JSON.stringify(s));
}
const SETUP_FIELD = { numPlayers: "numPlayers", numDecks: "numDecks", target: "target", clock: "clock", botwait: "botWait" };
const setupChange = (e) => {
  if (e.target.id === "name") store.set(e.target.value.trim());
  const k = e.target.closest?.("#fold-setup") && SETUP_FIELD[e.target.name || e.target.id];
  if (!k) return;
  S.setup[k] = k === "botWait" ? e.target.value : Math.max(k === "target" ? 1 : 0, Math.floor(Number(e.target.value)) || 0);
  if (k === "numPlayers") S.setup.numDecks = CONFIGS[S.setup.numPlayers].numDecks; // that size's house rule
  pref.set("setup", JSON.stringify(S.setup));
  render();
};
screen.addEventListener("change", setupChange);
screen.addEventListener("change", (e) => e.target.id === "fillagent" && (S.fillAgent = e.target.value));
// The name is the one saved as it was typed, so every name box shows the latest; a typed code survives a redraw.
const formValues = () => ({ name: store.get(), code: $("code")?.value ?? "", ...S.setup });

// The move clock counts down between server states (each state carries the time left).
setInterval(() => {
  const el = $("turnclock");
  if (!el || S.turnEnds == null) return;
  const ms = Math.max(0, S.turnEnds - performance.now()), left = Math.ceil(ms / 1000);
  if (el.classList.contains("turnbar")) { // the table's bar drains by itself (mobile.css): only the seconds change here
    const b = el.querySelector("b");
    if (b.textContent !== String(left)) b.textContent = left;
  } else el.textContent = `${left}s`;
  el.classList.toggle("low", left <= 5);
}, 200);

// A typed name is kept as it's typed, so switching tabs (which re-renders the form) doesn't bring back an old one.
screen.addEventListener("input", (e) => {
  if (e.target.id === "name" || e.target.id === "jname") store.set(e.target.value.trim());
});

// The hand's results are up: they come once its last play has had its moment on the table.
const resultsUp = () => !!S.over && ["handOver", "matchOver"].includes(S.lobby?.phase) && !(S.final && performance.now() - S.revealAt < (S.final.hold ?? HOLD_MS));
// Which screen render() draws; a change of screen cross-fades instead of cutting.
function screenKind() {
  const r = route();
  if (r.scenario !== undefined) return tableCode() ? "blocked" : "scenario";
  if (r.howto) return "howto";
  if (r.board) return "board";
  if (r.locker || r.peek) return "locker";
  if (r.player) return "player";
  if (r.games) return "games";
  const { lobby } = S, at = S.joined?.code ?? S.watch;
  if (at && lobby && r.lobbyCode === at) return lobby.phase === "lobby" ? "lobby" : resultsUp() ? "results" : "table";
  return S.rejoining ? "wait" : r.lobbyCode ? "join" : "home";
}
// How far in from home each screen is: a deeper one opens towards you, going back sinks away (motion.css "Screens").
const DEPTH = { home: 0, lobby: 2, table: 3, results: 3, player: 2, games: 2 };
const deep = (kind) => DEPTH[/^\w*/.exec(kind)[0]] ?? 1;
// The menu's pages: home's tabs, a Locker, the leaderboard, a player, your past games, the guides. They all have the bar.
const isMenu = (kind) => /^(home|locker|board|player|games|howto)\b/.test(kind);
// The page lit on the bar: the one you are on, or the one this page was opened from.
const litTab = () => { const r = route(); return r.locker ? "locker" : r.board || r.howto === "ratings" ? "ranks" : r.games ? "profile" : S.tab; };
let lastKind = null, lastTab = null, turning = false, landing = false;
// A page about something the server knows (a player, the leaderboard, your past games, a table) that hasn't been told yet.
const WAIT_MS = 300;
let waiter = null; // the timer that stops waiting; "up" once it has
function waits() {
  const r = route(), who = r.player ?? r.peek, kind = screenKind(), { lobby } = S;
  if (who !== undefined) return S.player?.ask !== who;
  if (r.board || r.games) return !(r.board ? S.board : S.pastList);
  if (r.lobbyCode && r.lobbyCode === (S.joined?.code ?? S.watch)) return !lobby || (lobby.phase === "hand" && !S.st); // seated, cards not here yet
  return kind === "wait" || (kind === "join" && S.peek === undefined);
}
// A page that is still waiting for its data is another screen than the page itself: its loading panel fades into it.
// Home's tabs count as pages too.
const pageKind = () => { const k = screenKind(); return k + (k === "home" ? `/${S.tab}` : "") + (waits() ? "…" : ""); };
const calm = matchMedia("(prefers-reduced-motion: reduce)");
function render() {
  // Play again: the results stay up until the next deal, so home does not flash past in between.
  if (S.again && S.quick) return drawGate();
  S.again = false;
  // The browser takes its picture of the old screen a moment after it is asked. A redraw in that gap would put the new
  // screen in the picture, and it would flash up whole before fading in. So nothing draws until next() does.
  if (turning) return;
  if (["code", "create"].includes(S.errAt) && onForm()) S.tab = "play"; // the message shows there
  const kind = pageKind(), html = document.documentElement, moved = lastKind !== null && kind !== lastKind;
  // Drawn before its answer is here, a page opens as one line of text and then jumps to full size. The old page stays up
  // until the answer comes, or for WAIT_MS: a slower server gets the page with its loading panel.
  if (moved && waiter !== "up" && waits()) return void (waiter ??= setTimeout(() => { waiter = "up"; render(); }, WAIT_MS));
  const menu = moved && isMenu(kind) && isMenu(lastKind);
  // A second change while the new page is still faint would take a picture of almost nothing, and the floor stood empty
  // for a moment. It waits until the page can be seen (0.2 s or so), then goes to the last page asked for.
  if (moved && !menu && landing && !document.hidden) return;
  clearTimeout(waiter); waiter = null;
  if (!moved && lastKind !== null && newSkin() && !calm.matches && document.startViewTransition && !document.hidden) return rescene();
  // From one menu page to another there is no picture and nothing to wait for: the browser keeps the old page up until
  // the new one is painted, and then it settles in from the side its tab is on, or from a little small or large.
  if (menu && !calm.matches) {
    const from = NAV.indexOf(lastTab), way = deep(kind) >= deep(lastKind) ? "in" : "back", bar = screen.querySelector(".tabs.nav")?.getBoundingClientRect(), had = homeParts(screen);
    lastKind = kind; lastTab = litTab();
    draw();
    return settle(screen, Math.sign(NAV.indexOf(lastTab) - from), way, bar, had);
  }
  if (!moved || calm.matches) return lastKind = kind, lastTab = litTab(), draw();
  // Into a table and out of it, only the old screen is turned into a picture, which fades out over the new one. The new one
  // is live from its first frame: a screen that is itself a picture can't be tapped until the transition ends.
  const next = () => {
    const old = lastKind; turning = false; lastKind = pageKind(); lastTab = litTab(); // what was asked for in the meantime counts
    html.classList.remove("leaving"); html.dataset.way = deep(lastKind) >= deep(old) ? "in" : "back";
    draw();
    landing = true;
    arrive(screen, html.dataset.way, () => { landing = false; if (pageKind() !== lastKind) render(); });
  };
  if (!document.startViewTransition || document.hidden) return next();
  turning = true;
  html.classList.add("leaving");
  document.startViewTransition(next).ready.catch(() => {}); // a newer transition can cut this one short; that is fine
}

// Another scene on the same page: a picture of the whole window in the old colours fades out over the new ones, once
// those have been painted. As in render(), only the old one is a picture, so the page can be tapped all the while.
function rescene() {
  turning = true;
  root.classList.add("rescene");
  document.startViewTransition(() => {
    turning = false; lastKind = pageKind();
    root.classList.remove("rescene"); root.classList.add("held");
    draw();
    whenCalm(() => root.classList.remove("held"), 2, 300);
  }).ready.catch(() => {});
}

function draw() {
  const f = document.activeElement?.dataset;
  const key = f?.act ? `[data-act="${f.act}"]${f.seat ? `[data-seat="${f.seat}"]` : ""}` : null;
  // A field in the settings sheet (the host's table settings) or the Friends sheet keeps focus and its half-typed text when a push
  // (an emote, someone joining) redraws the lobby: without this the host's typed "Play to" is lost unsent.
  const a = document.activeElement, field = a?.matches?.(".sheet input, .fsheet input") ? a : null;
  const fieldSel = field && (field.id ? `#${field.id}` : `input[name="${field.name}"]:checked`), typed = field?.type === "radio" ? null : field?.value;
  applySkin();
  drawScreen();
  // Profile redraws when its data arrives; refill the linked code each time until the player taps Use.
  if (S.linkCode && $("usecode") && !$("usecode").value) $("usecode").value = S.linkCode;
  const again = fieldSel ? screen.querySelector(fieldSel) : null;
  if (again) { if (typed != null) again.value = S.clearFname ? "" : typed; again.focus(); } // a just-added friend's name clears, focus stays
  S.clearFname = false; // the lobby's Friends sheet has an #fname too; the home screen resets this itself
  drawGate();
  updateCoach();
  if (!emotePop.hidden && !document.querySelector(".emotebtn")) emotePicker(false); // left the table
  if (key && document.activeElement === document.body) document.querySelector(key)?.focus();
  dock();
  glide(screen);
}
// Home's invites (a friend's, or someone's crate to watch) dock over the rewards row, at its place and size
// (locker.css "Docked"); on every other screen they keep their own spots. The row's box is
// measured after each draw and on resize, in page coordinates, so the docked notice scrolls with it.
function dock() {
  fitLogo();
  const slot = $("bpslot"), r = slot?.getClientRects().length ? slot.getBoundingClientRect() : null;
  document.body.classList.toggle("docked", !!r);
  if (!r) return;
  const st = document.body.style;
  st.setProperty("--dock-x", `${r.left + scrollX}px`); st.setProperty("--dock-y", `${r.top + scrollY}px`);
  st.setProperty("--dock-w", `${r.width}px`); st.setProperty("--dock-h", `${r.height}px`);
}
addEventListener("resize", dock);
document.fonts?.addEventListener("loadingdone", dock); // a theme's display font arriving changes the logo's width
// Home's logo on a phone takes the room the demo table leaves it (mobile.css "Phone home"): set in a theme's wide
// display font it would run under the table, so it shrinks until it fits. Starts from the stylesheet's size each time.
function fitLogo() {
  const logo = document.querySelector(".hero h1");
  if (!logo) return;
  logo.style.fontSize = "";
  const room = logo.clientWidth, need = logo.scrollWidth; // whole pixels: aim a pixel under the room
  if (need > room) logo.style.fontSize = `${(parseFloat(getComputedStyle(logo).fontSize) * (room - 1)) / need}px`;
}
// Casino's wordmark is a roulette reel: each letter tumbles through the wheel's red, green and gold, slows, and stops on a
// colour of its own, left to right, the last about 4 s in; now and then (REEL_GOLD) every letter lands gold and they
// glint. It spins when the page opens in Casino, when you change to Casino, when home opens and when you tap it. Every
// wordmark on the page (the header's,
// home's big one, the table's) runs the same reel off the same clock (REEL.at), so a redraw, which makes a new one,
// carries on where the last left off. Where motion is reduced the letters only show where they land.
const REEL_GOLD = 1 / 6;
const REEL_INK = { r: "#e0473f", g: "#3cb46e", y: "#e9c978" }; // the wheel's red, green and gold (skins.css .rl: the same)
const REEL = { at: -1e9, lands: [], skin: undefined, home: false };
const reelDur = (i) => 1400 + 420 * i; // ms: letter i stops 420 ms after the one before it
function spinReel() {
  const gold = Math.random() < REEL_GOLD;
  let lands;
  do lands = Array.from({ length: 7 }, () => (gold ? "y" : "rgy"[Math.floor(Math.random() * 3)]));
  while (!gold && lands.every((c) => c === "y")); // a mixed landing is never all gold by chance: that's the jackpot's look
  Object.assign(REEL, { at: performance.now(), lands });
}
// letter i's tumble: 5 + i whole turns, slowing (ease-out cubic), dropping into place; its colour changes each time it
// turns edge-on (red, green, gold, round again), so the face it lands on shows its landing colour
function reelLetter(span, i, el) {
  const turns = 5 + i, A = 360 * turns, D = reelDur(i);
  const ease = (t) => 1 - (1 - t) ** 3;
  const at = (a) => 1 - (1 - a / A) ** (1 / 3); // the time (0..1) the turn reaches angle a
  const move = Array.from({ length: 25 }, (_, k) => {
    const t = k / 24;
    return { offset: t, transform: `perspective(300px) translateY(${(-0.18 * (1 - t) ** 3).toFixed(3)}em) rotateX(${(A * ease(t)).toFixed(1)}deg)` };
  });
  const faces = 2 * turns, land = REEL.lands[i];
  const cycle = ["r", "g", "y"], start = (cycle.indexOf(land) - (faces % 3) + 3 * faces) % 3; // count back from the landing colour
  const colour = (k) => REEL_INK[cycle[(start + k) % 3]];
  const tint = [{ offset: 0, color: colour(0) }];
  for (let k = 1; k <= faces; k++) { const o = at(180 * k - 90); tint.push({ offset: o, color: colour(k - 1) }, { offset: o, color: colour(k) }); }
  tint.push({ offset: 1, color: colour(faces) });
  for (const frames of [move, tint]) span.animate(frames, { duration: D, fill: "both" }).currentTime = Math.min(el, D);
}
function reelLogo() {
  const skin = root.dataset.skin, home = !!document.querySelector(".hero h1");
  if (skin === "casino" && (REEL.skin !== "casino" || (home && !REEL.home))) spinReel();
  Object.assign(REEL, { skin, home });
  for (const w of document.querySelectorAll(".wordmark, .hero h1")) {
    if (skin !== "casino") { if (w.dataset.word != null) { w.textContent = w.dataset.word; delete w.dataset.word; delete w.dataset.reel; w.classList.remove("jackpot"); } continue; }
    if (w.dataset.reel === String(REEL.at)) continue;
    const word = (w.dataset.word ??= w.textContent);
    w.dataset.reel = String(REEL.at);
    const el = performance.now() - REEL.at, done = calm.matches || el >= reelDur(word.length - 1);
    w.innerHTML = [...word].map((ch, i) => `<span class="rl ${REEL.lands[i] ?? "y"}" style="--i:${i}" aria-hidden="true">${esc(ch)}</span>`).join("");
    w.setAttribute("aria-label", word);
    // the jackpot's glint runs once, after the last letter lands (--jel: ms since it started; style.css plays it)
    const gold = REEL.lands.every((c) => c === "y");
    w.classList.toggle("jackpot", gold);
    if (gold) w.style.setProperty("--jel", `${Math.round(el - reelDur(word.length - 1))}ms`);
    if (!done) [...w.children].forEach((s, i) => reelLetter(s, i, el));
  }
}
new MutationObserver(reelLogo).observe(root, { attributes: true, attributeFilter: ["data-skin"], childList: true, subtree: true });
document.addEventListener("click", (e) => { if (root.dataset.skin === "casino" && e.target.closest?.(".wordmark, .hero h1")) { spinReel(); reelLogo(); } });

// Emotes still floating, as { seat: { emoji, el } } for the pods.
// A muted seat's messages (anything in a speech bubble) are left out; its emoji still show.
function liveEmotes() {
  const now = performance.now(), live = {};
  for (const [seat, e] of S.emotes) {
    if (now - e.at >= emoteMs(e.emoji)) S.emotes.delete(seat);
    else if (!(isSaid(e.emoji) && S.muted.has(muteKey(seat)))) live[seat] = { emoji: e.emoji, typed: e.typed, name: e.name, el: now - e.at };
  }
  return live;
}
// Avatar animations still running, as { seat: { kind, el } }, and the seats typing, for the pods (camera views).
// The feel layer (feel.css) is for phones, and never with motion turned off.
const FEEL = matchMedia("(max-width: 700px) and (orientation: portrait), (orientation: landscape) and (max-height: 500px)"), STILL = matchMedia("(prefers-reduced-motion: reduce)");
const feels = () => FEEL.matches && !STILL.matches;
// The hold on a won trick is over: its plays sweep to the winner, whose avatar bounces as they arrive. pile: the plays
// held; if another has landed since, there is nothing left to sweep.
function trickWon(pile) {
  const seat = pile.at(-1)?.seat;
  if (feels() && S.pile === pile && seat != null && !S.st?.table && !Object.hasOwn(liveFx(), seat)) S.seatFx.set(seat, { kind: "win", at: performance.now() }), seat === S.joined?.seat && buzz("light", 200);
  render();
}
function liveFx() {
  const now = performance.now(), live = {};
  for (const [seat, f] of S.seatFx) if (now - f.at < FX_MS) live[seat] = { kind: f.kind, el: now - f.at }; else S.seatFx.delete(seat);
  return live;
}
function liveTyping() {
  const now = performance.now();
  for (const [seat, at] of S.typing) if (now - at >= TYPING_MS) S.typing.delete(seat);
  return new Set(S.typing.keys());
}
// The open seat menu for the pods: null, or { seat, muted, report (a watcher can't), reported }.
const seatMenu = (mySeat) => {
  const s = S.menu === null ? null : S.lobby?.seats[S.menu];
  if (!s) return null;
  const ask = seatAsk(s);
  return { seat: S.menu, muted: S.muted.has(muteKey(S.menu)), report: mySeat !== null && s.kind === "human", reported: S.reported.has(`${S.lobby.code}:${S.menu}`),
    kind: s.kind, name: s.name, lb: s.lb, ask, player: ask && S.player?.ask === ask ? S.player : null, friends: S.friends, newTab: !inApp() };
};
// Whose leaderboard stats the seat card shows: a person's leaderboard name, a bot's own name (bots have board rows); null for a guest.
const seatAsk = (s) => s.lb ?? (s.kind === "bot" ? s.name.replace(/ #\d+$/, "") : null); // a bot seat is "Greedo #3"; its board row is "Greedo"

// the results title is fitted again whenever its tables fill in or the screen turns, and when a skin's font arrives
const titleFit = new ResizeObserver(() => fitTitle(screen));
document.fonts.addEventListener("loadingdone", () => fitTitle(screen));

// What the bar counts: crates to open, trade offers, friend requests, friends online.
const waiting = () => ({ crates: lockerSummary()?.crates ?? 0, trades: tradeBadge(), asks: S.friends?.incoming.length ?? 0, on: onlineCount(S.friends) });
// The screen this is, for paint(): home's tabs are one screen, every other address is its own.
const show = (html) => paint(screen, html, screenKind() === "home" ? "home" : screenKind() + location.hash);
// The bar, on the menu's pages apart from home, which has it in its panel. Not on a player's page opened from a table:
// there the way out is the way back.
const menuBar = (r) => ((r.player ?? r.peek) !== undefined && S.back?.[0].startsWith("#lobby=") ? "" : navHtml(litTab(), waiting(), true));
function drawScreen() {
  bar();
  document.documentElement.classList.toggle("nologo", !/^(lobby|table|results|join|wait)$/.test(screenKind())); // the logo is for a table's pages
  document.documentElement.classList.toggle("decks2", ((S.joined?.code ?? S.watch) === route().lobbyCode ? S.lobby?.numDecks : null) === 2);
  const r = route();
  const { askRank, askStrength, askControl } = net;
  const code = tableCode();
  const banner = code && !S.quick ? seatBanner({ code, here: !!S.joined, name: loadSession()?.name, lobby: S.joined ? S.lobby : S.seated, pending: S.pending }) : "";
  if (r.board) {
    shown = null;
    const list = () => screen.querySelector(".boardlist"), first = !list();
    show(menuBar(r) + boardHtml(S.board, S.boardAll, S.friends, S.season, S.boardPage));
    if (first) list().scrollTop = S.boardTop; // back from a player's page: where you left it
    return;
  }
  if (r.locker) {
    shown = null;
    show(menuBar(r) + lockerHtml());
    return;
  }
  if (r.peek) {
    shown = null;
    show(menuBar(r) + peekHtml(r.peek, S.player?.ask === r.peek ? S.player : undefined));
    return;
  }
  if (r.player) {
    shown = null;
    show(menuBar(r) + profileHtml(S.player?.ask === r.player ? S.player : { ask: r.player, wait: true }, null, undefined, undefined, undefined, undefined, undefined, S.friends, { back: S.back }));
    return;
  }
  if (r.games) {
    // Drawn only when what it shows changes, so the mounted review survives unrelated messages.
    const { pastList: list, past: match, pastHand: hand = 0, pastErr: err = "" } = S;
    const key = `games:${list?.map((m) => m.id + m.hands)}:${match?.id}:${match?.hands.length}:${hand}:${err}`;
    if (shown === key) return;
    shown = key;
    paint(screen, menuBar(r) + gamesHtml({ list, match, hand, err, code: S.pastCode ?? "" }), null);
    if (match?.hands[hand]) mountExtra("review", $("review"), { record: match.hands[hand].record, names: match.names, agents: S.agents, askRank, askStrength, askControl, me: match.me }, "mountReview");
    return;
  }
  if (r.howto) {
    shown = null;
    show(menuBar(r) + howtoHtml(S.howto, r.howto, !!code, S.profile?.season ?? S.season?.season)); // the profile is asked for on every visit here, so it is the fresher one
    return;
  }
  const back = backLink(...(S.back ?? ["#howto", "How to play"]));
  if (r.scenario !== undefined && code) {
    shown = null;
    show(`<div class="narrow">${back}${banner}<section class="panel"><h2>Practice a position</h2><p>You're in the middle of a match. Finish it (or wait for it to end), then come back to practice.</p></section></div>`);
    return;
  }
  if (r.scenario !== undefined) {
    const key = `scenario:${r.scenario}:${code ?? ""}`;
    if (shown === key) return;
    shown = key;
    let scenario = null;
    try { scenario = r.scenario ? decodeScenario(r.scenario) : null; } catch { S.error = "That position link is damaged or incomplete, so it can't be opened."; bar(); }
    paint(screen, `${back}${banner}<div id="extra"></div>`, null);
    mountExtra("scenario-editor", $("extra"), {
      scenario, agents: S.agents, askRank, askStrength, askControl,
      onPlay(sc) {
        if (code) { S.error = oneTable(code); S.errAt = null; return bar(); }
        S.pending = true; S.lastAct = "create";
        S.retry = { type: "create", name: store.get() || `Player ${pid.slice(0, 4)}`, pid, target: 6, scenario: sc };
        if (!net.send(S.retry)) { S.pending = false; S.error = "Not connected to the server. Wait a moment and try again."; bar(); }
      },
    }, "mountScenarioEditor");
    return;
  }
  shown = null;
  const { lobby, st, over, joined } = S;
  // A watcher has no seat: it is drawn like a seat at the table, with seat null.
  const at = joined ?? (S.watch ? { code: S.watch, seat: null } : null);
  if (at && lobby && r.lobbyCode === at.code) {
    const joined = at;
    const phase = lobby.phase;
    const sinceReveal = performance.now() - S.revealAt;
    if (phase === "lobby") {
      show(lobbyHtml({ emotes: liveEmotes(), menu: seatMenu(joined.seat), typing: liveTyping(), lobby, seat: joined.seat, agents: S.agents, models: S.models, link: `${serverOrigin()}/t/${lobby.code}`, texts: matchMedia("(pointer: coarse)").matches, pending: S.pending, fillAgent: S.fillAgent, friends: S.friends, invited: S.invited, sheet: S.sheet, sheetEl: performance.now() - S.sheetAt, prefs: { skins: ownedSkins(), skin: ownSkin(), sound: S.sound, buzz: S.buzz, hostView: joined.seat === lobby.host ? null : S.hostView }, autoPass: S.autoPass, fsheet: !!S.fsheet, openRow: S.openRow, err: S.errAt === "friend" ? { at: "friend", msg: S.error } : {} }));
    } else if (resultsUp()) {
      const open = $("review"), openStr = $("hostr"), bodyTop = screen.querySelector(".overbody")?.scrollTop ?? 0;
      show(handOverHtml({ lobby, over, seat: joined.seat, handScores: [...S.handScores.values()].filter((x) => x !== null), reviewing: S.reviewing, swing: S.swingAt == null ? null : { el: performance.now() - S.swingAt, back: !S.reviewing }, pending: S.pending, gains: phase === "matchOver" && joined.seat !== null ? earnedHtml() : "", friends: S.friends, el: Math.max(0, sinceReveal - (S.final ? holdMs() : 0)) }));
      // a results screen opens at the top once (the table's scroll would hide its head under the status-bar mask); redraws keep the user's scroll
      const top = lobby.code + JSON.stringify(over.record.hands);
      const sameHand = S.overTop === top;
      if (!sameHand) { S.overTop = top; scrollTo(0, 0); }
      // the starting-hands table is kept across redraws like the review, so its scores aren't asked for again
      keepReview(openStr, $("hostr"), JSON.stringify(over.record.hands), (el) => mountExtra("review", el, { record: over.record, names: lobby.seats.map((s) => s.name), agents: S.agents, askStrength, askControl, me: joined.seat }, "mountStartingHands"));
      titleFit.disconnect(); titleFit.observe($("hostr")); titleFit.observe(screen.querySelector(".overgrid")); // fires before the first paint too
      if (sameHand) screen.querySelector(".overbody").scrollTop = bodyTop; // on a phone the tables scroll, not the page (mobile.css)
      if (S.reviewing) keepReview(open, screen.querySelector(".rvscreen:not(.out) #review"), JSON.stringify(over.record), (el) => mountExtra("review", el, { record: over.record, names: lobby.seats.map((s) => s.name), agents: S.agents, askRank, askStrength, askControl, editorLink: phase === "matchOver", me: joined.seat }, "mountReview",
        () => S.scrollReview && ((S.scrollReview = false), $("review").scrollIntoView({ behavior: "smooth", block: "start" }))));
    } else if (st) {
      import("./review.js").catch(() => {}); // ready before the results need it, so their tables are there on the first paint
      const ending = (phase === "handOver" || phase === "matchOver") && S.final;
      const dealt = performance.now() - (S.dealAt ?? -1e9);
      // the tray slides away when you go out and back when you open a hand to watch (or are dealt in); the first draw
      // of a table only places it
      const trayUp = !st.finishOrder.includes(joined.seat) || (S.view !== null && !!st.hands);
      if (S.trayUp !== trayUp) { if (S.trayUp !== null) S.trayAt = performance.now(); S.trayUp = trayUp; }
      const trayEl = !ending && dealt < 2500 ? dealt : performance.now() - S.trayAt < TRAY_MS ? performance.now() - S.trayAt : null;
      if (S.premoves.length > S.pmLen) S.pmAt = performance.now();
      S.pmLen = S.premoves.length;
      const was = cardSpots();
      slideMarker(() => show(tableHtml({ emotes: liveEmotes(), menu: seatMenu(joined.seat), fx: liveFx(), typing: liveTyping(),
        lobby: S.myDeck && joined.seat !== lobby.host ? { ...lobby, deck: myCards() } : lobby, st: ending ? S.final : st, selected: S.selected, ...(ending ? { canPlay: false, canPass: false } : legality()), pending: S.pending,
        pile: ending ? S.pile : st.table || performance.now() < S.holdUntil ? S.pile : [], autoPass: S.autoPass, combos: S.combos, order: S.order, passAll: S.passAll,
        sheet: S.sheet, sheetEl: performance.now() - S.sheetAt, pmEl: performance.now() - S.pmAt < 400 ? performance.now() - S.pmAt : null, prefs: { skins: ownedSkins(), skin: ownSkin(), sound: S.sound, buzz: S.buzz, hostView: joined.seat === lobby.host ? null : S.hostView, myDeck: joined.seat === lobby.host ? null : S.myDeck }, holding: S.holdAt === null ? null : performance.now() - S.holdAt, status: S.status, clockLeft: S.turnEnds == null ? null : Math.max(0, S.turnEnds - performance.now()),
        land: performance.now() - S.landAt < PILE_FX_MS ? performance.now() - S.landAt : null,
        // a finished trick held on the table: ms since it ended (render.js marks it .burn, a hook for a scene)
        burn: !ending && !st.table && performance.now() < S.holdUntil ? performance.now() - (S.holdUntil - HOLD_MS) : null,
        sweep: feels() && !ending && !st.table, // the trick is won: its plays leave for the winner's seat
        milk: ending || st.table || performance.now() < S.holdUntil ? S.milk : [],
        dealt: !ending && dealt < 2500 ? dealt : null, ending: ending ? sinceReveal : null, hold: holdMs() - HOLD_MS, tray: { up: trayUp, el: trayEl },
        watch: S.view !== null && st.hands ? { view: S.view, you: joined.seat } : null,
      })));
      hintCards();
      slideCards(was);
      spinTable();
      refill();
    } else show("<p>Loading the table…</p>");
    return;
  }
  if (S.rejoining) { show("<p>Reconnecting to your seat…</p>"); return; }
  if (location.hash === "#tutorial" && !S.error) { show("<p>Dealing your tutorial…</p>"); return; }
  const form = formValues();
  const err = onForm() ? { at: S.errAt, msg: S.error } : {};
  const fin = $("fname"), fname = fin?.value, ffocus = fin && document.activeElement === fin && [fin.selectionStart, fin.selectionEnd]; // a half-typed friend name survives list pushes
  // The Profile tab's fields: typed, unsaved text survives re-renders; only the field just saved takes the server's
  // value. Only fields the player edited count as typed (value differs from what the last render put there).
  const edited = (id) => { const el = $(id); return el && el.value !== el.defaultValue ? el.value : undefined; };
  const typed = { pname: edited("pname"), pcode: edited("pcode"), pbio: edited("pbio") };
  const actOf = { pname: "rename", pcode: "setCode", pbio: "setBio" };
  show(r.lobbyCode
    ? joinHtml({ getApp: IOS && !inApp(), code: r.lobbyCode, name: form.name, first: !!S.profile && !S.profile.named, fresh: !S.profile?.played, pending: S.pending || !!S.gate?.quiet, peek: S.peek, mine: code === r.lobbyCode || S.peek?.yours >= 0, banner: code === r.lobbyCode ? "" : banner, err })
    : homeHtml({ ...form, sound: S.sound, buzz: S.buzz, rewards: rewardsRow(), pending: S.pending || !!S.quick, dealing: !!S.quick, bots: !S.build || !!quickBot(form.numPlayers), fold: S.fold, waiting: waiting(), banner, seat: code && !S.quick && !freeToGo() ? { code, here: !!S.joined, lobby: S.joined ? S.lobby : S.seated } : null, err, tab: S.tab, board: S.board, profile: S.profile, look: lockerLook(), friends: S.friends, openRow: S.openRow, myTable: tableCode(),
      pid, codeErr: S.codeErr, saved: S.saved, locker: lockerSummary(), site: serverOrigin() }));
  if (!r.lobbyCode && S.tabOn !== S.tab) { S.tabOn = S.tab; for (const el of screen.querySelectorAll(".panes, .pane")) el.scrollTop = 0; } // each tab opens at its top; on a phone they share one scroll box
  for (const [id, v] of Object.entries(typed)) if (v !== undefined && $(id) && !$(id).disabled && actOf[id] !== S.justSaved) $(id).value = v;
  const done = $(Object.keys(actOf).find((id) => actOf[id] === S.justSaved));
  if (done) done.value = done.defaultValue; // still focused, so the redraw left its text alone
  S.justSaved = null;
  if ($("fname")) $("fname").value = S.clearFname ? "" : fname ?? "";
  if (ffocus && $("fname")) $("fname").focus(), $("fname").setSelectionRange(...ffocus);
  S.clearFname = false;
}

// Play, one tap: the table it opened fills its chairs with bots, then deals. Each step waits for the lobby that shows the
// one before it landed. S.quick: "open", "filled", "dealt", or null when no such table is on its way.
const quickBot = (n) => { const bots = offeredBots(S.agents ?? [], S.models ?? [], n); return bots.includes(S.fillAgent) ? S.fillAgent : bots[0]; };
function quickStep() {
  const { lobby, quick } = S;
  if (!quick || lobby.phase !== "lobby") return void (S.quick = null);
  const open = lobby.seats.flatMap((s, i) => (s.kind === "open" ? [i] : []));
  if (quick === "open") { S.quick = "filled"; for (const seat of open) send({ type: "setSeat", seat, agent: quickBot(lobby.numPlayers) }); }
  else if (quick === "filled" && !open.length) { S.quick = "dealt"; send({ type: "start" }); }
}

function send(msg) {
  if (msg.type !== "move" || route().lobbyCode) S.error = "", S.errAt = null; // a move played for you (autoPass) while you're on another page leaves that page's message alone
  S.pending = true; S.lastAct = msg.type;
  if (msg.type === "create" || msg.type === "join") S.retry = msg;
  if (!net.send(msg)) { S.pending = false; S.quick = null; S.error = "Not connected to the server. Wait a moment and try again."; }
  render();
}

// Take a chair at table `code`: your own seat back if it is yours, and one table at a time.
function sitAt(code, name) {
  const mine = tableCode();
  S.joinCode = code; S.quick = null;
  if (mine === code) return rejoin();
  if (mine && freeToGo()) dropSeat();
  else if (mine) { S.error = oneTable(mine); S.errAt = "code"; return render(); }
  send({ type: "join", code, name, pid });
}

function rejoin() {
  const code = route().lobbyCode, yours = S.peek?.yours ?? -1;
  if (S.joined && matchDone(S.lobby) && code && code !== S.joined.code && yours >= 0) dropSeat();
  const s = loadSession();
  if (S.joined) { location.hash = `lobby=${S.joined.code}`; return; }
  // A seat this player code holds from another device: join by player code, which hands it back.
  if (code && s?.code !== code && yours >= 0) return send({ type: "join", code, name: S.peek.seats[yours].name, pid });
  if (!s) return;
  S.rejoining = true;
  send({ type: "rejoin", code: s.code, token: s.token });
}

// Card selection: press a card to toggle it, keep the button down and drag across more to give them the same state.
let drag = null; // { on: select or deselect, seen: ids already set in this drag }
const cardAt = (x, y) => document.elementFromPoint(x, y)?.closest("button[data-card]");
function dragTo(el) {
  const id = Number(el.dataset.card);
  if (drag.seen.has(id)) return;
  drag.seen.add(id);
  if (S.selected.has(id) !== drag.on) flick(drag.on, drag.seen.size - 1); // each card a sweep changes, a step higher each
  const was = playable();
  drag.on ? S.selected.add(id) : S.selected.delete(id);
  buzz(!was && playable() ? "medium" : "tick"); // a firmer tap when the cards picked become a play
  render();
}
const playable = () => !!S.st && S.st.seat !== null && !!throwAct();
// Every button bloops; a card in your hand flicks as it changes state (dragTo, and the keyboard toggle below).
addEventListener("pointerdown", (e) => {
  const b = e.button === 0 && e.target.closest?.("button:not(:disabled), .btn:not(:disabled), [role=button], label:has(input)");
  if (b && !b.matches("[data-card]")) press(), buzz("light");
}, true);
screen.addEventListener("pointerdown", (e) => {
  if (e.button === 0 && e.target.closest("[data-hold=pass]")) return holdPass(e);
  const el = e.button === 0 && e.target.closest("button[data-card]");
  if (!el) return;
  e.preventDefault(); // no text selection or native drag while sweeping
  const id = Number(el.dataset.card), picked = S.selected.has(id) && !!el.closest(".hand");
  drag = { on: !S.selected.has(id), seen: new Set(), x: e.clientX, y: e.clientY, el };
  // Pressing a card that is already picked waits to see what you do: let go and it unpicks, sweep sideways and it
  // unpicks the cards you cross, or pull up out of the hand and the picked cards come with you (throwCards).
  if (picked) drag.wait = true; else dragTo(el);
  if (el.closest(".hand")) drag.hold = setTimeout(() => liftCard(id, drag), LIFT_MS);
});
addEventListener("pointermove", (e) => {
  if (thrown) return moveThrow(e);
  if (lift) return moveLift(e);
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  if (Math.hypot(dx, dy) > 6) clearTimeout(drag.hold); // moving early: a sweep or a throw, not a lift
  // Pulling up out of the hand throws: from a picked card, the picked cards; from an unpicked one, the card the press
  // just picked joins them. (A sweep that has already crossed other cards stays a sweep.)
  const up = dy < -14 && -dy > Math.abs(dx) && drag.el.closest(".hand");
  if (up && (drag.wait || drag.seen.size <= 1) && (S.selected.size || drag.unpicked != null)) {
    // A press on a picked card that wobbled sideways first unpicked it as a sweep; the pull up means it was a throw.
    if (drag.unpicked != null && drag.seen.size <= 1) S.selected.add(drag.unpicked), render();
    return startThrow(e);
  }
  if (drag.wait) {
    // From a picked card only a clearly sideways move is a sweep: a finger heading up is still deciding to throw.
    if (Math.abs(dx) <= 10 || Math.abs(dx) < Math.abs(dy)) return;
    drag.wait = false;
    drag.unpicked = Number(drag.el.dataset.card);
    dragTo(drag.el);
  }
  const el = cardAt(e.clientX, e.clientY);
  if (el) dragTo(el);
});
const letGo = (e) => {
  clearTimeout(drag?.hold);
  if (thrown) return endThrow(e);
  if (drag?.wait) dragTo(drag.el); // a tap on a picked card unpicks it
  drag = null;
  if (lift) (lift = null), render();
};
addEventListener("pointerup", letGo);
addEventListener("pointercancel", (e) => { if (thrown) thrown.cancel = true; letGo(e); });

// Throwing: the picked cards follow your finger as one stack; let go above the hand and they play (your turn) or
// queue as a premove (off it). Anywhere else, or if they can't go, they slide back into the hand.
let thrown = null; // { ghost, cards, x, y (start), act: "play" | "premove" | null, ready }
function startThrow(e) {
  clearTimeout(drag?.hold);
  drag = null;
  const cards = [...S.selected].sort((a, b) => a - b);
  const ghost = document.createElement("div");
  ghost.className = "throwghost";
  ghost.innerHTML = `<div class="stack">${cards.map((id) => cardSvg(id, { themes: S.lobby?.deck ?? {} })).join("")}</div><b></b>`;
  const stack = ghost.firstChild;
  [...stack.children].forEach((c, i, all) => c.style.setProperty("--j", i - (all.length - 1) / 2)); // its place in the fan
  throwBack();
  document.body.append(ghost);
  screen.classList.add("throwing");
  thrown = { ghost, cards, x: e.clientX, y: e.clientY, act: null, ready: false };
  buzz("light");
  moveThrow(e);
  if (feels()) swing(thrown);
}
// The stack leans the way it is dragged and its cards trail, as far as the finger has got ahead of a slower follower.
const THROW_LAG_MS = 70, TILT_MAX = 16;
function swing(t, last = performance.now()) {
  if (thrown !== t) return;
  const now = performance.now();
  t.slow = (t.slow ?? t.px) + (t.px - (t.slow ?? t.px)) * (1 - Math.exp((last - now) / THROW_LAG_MS));
  t.tilt = Math.max(-TILT_MAX, Math.min(TILT_MAX, (t.px - t.slow) * 0.4));
  t.ghost.style.setProperty("--tilt", `${t.tilt.toFixed(2)}deg`);
  requestAnimationFrame(() => swing(t, now));
}
// A thrown play on its way to the server. The stack glides on toward the pile meanwhile; when the play comes back
// (takeThrow) it lands from wherever the stack has got to, so the two are one movement. Refused, or no answer in
// THROW_WAIT_MS: it goes back to the hand (throwBack).
const THROW_WAIT_MS = 1500;
let sent = null; // { ghost, cards, x, y (where it was picked up), tilt, timer }
function sendThrow(t, pile) {
  sent = t;
  buzz("light");
  t.ghost.classList.add("sent");
  const to = pile ? [t.px + (pile.left - t.px) * 0.5, t.py + (pile.top - t.py) * 0.5] : [t.px, t.py - 40];
  t.ghost.animate([{ translate: `${t.px}px ${t.py}px` }, { translate: `${to[0]}px ${to[1]}px` }], { duration: 420, easing: "cubic-bezier(.15, .7, .4, 1)", fill: "forwards" });
  t.timer = setTimeout(throwBack, THROW_WAIT_MS);
  send({ type: "move", action: t.cards });
}
function takeThrow(seat, cards) {
  const t = sent;
  if (!t || seat !== S.joined?.seat || t.cards.join() !== [...cards].sort((a, b) => a - b).join()) return null;
  const pile = screen.querySelector(".ring .pile")?.getBoundingClientRect(), r = t.ghost.firstChild.getBoundingClientRect();
  sent = null;
  clearTimeout(t.timer);
  t.ghost.remove();
  screen.classList.remove("throwing");
  return pile ? { x: r.left + r.width / 2 - pile.left, y: r.top + r.height / 2 - pile.top, r: t.tilt ?? 0 } : null;
}
function throwBack() {
  const t = sent;
  if (!t) return;
  sent = null;
  clearTimeout(t.timer);
  dropBack(t);
}
// Back to the hand, settling where it was picked up; the cards show there again once it has arrived.
function dropBack(t) {
  const here = getComputedStyle(t.ghost).translate;
  t.ghost.animate([{ translate: here }, { translate: `${t.x}px ${t.y}px`, scale: 1.04, offset: 0.7, easing: "ease-in" }, { translate: `${t.x}px ${t.y}px`, scale: 1 }],
    { duration: 300, easing: "cubic-bezier(.2, .8, .3, 1)", fill: "forwards" }).finished.then(() => { t.ghost.remove(); if (!thrown && !sent) screen.classList.remove("throwing"); });
}
// What letting go would do, checked as you move and again on letting go: the turn can change mid-drag.
const throwAct = () => S.st?.turn === S.st?.seat ? (legality().canPlay && !S.pending ? "play" : null) : premoveable().canPremove ? "premove" : null;
function moveThrow(e) {
  const t = thrown, hand = screen.querySelector(".hand")?.getBoundingClientRect();
  t.act = throwAct();
  t.px = e.clientX; t.py = e.clientY;
  t.ghost.style.translate = `${e.clientX}px ${e.clientY}px`;
  t.ready = !!hand && e.clientY < hand.top + 10;
  t.ghost.classList.toggle("ready", t.ready && !!t.act);
  t.ghost.classList.toggle("bad", t.ready && !t.act);
  t.ghost.querySelector("b").textContent = !t.ready ? "" : t.act === "play" ? "Play" : t.act === "premove" ? "Premove" : S.st?.turn === S.st?.seat ? "Can't play that" : "Not a play";
}
function endThrow() {
  const t = thrown;
  thrown = null;
  t.act = throwAct();
  const go = t.ready && t.act && !t.cancel;
  if (t.ready && !t.act && !t.cancel) buzz("bad"); // let go up at the table with cards that can't go
  if (feels() && !go) return dropBack(t);
  if (feels() && t.act === "play") return sendThrow(t, screen.querySelector(".ring .pile")?.getBoundingClientRect());
  screen.classList.remove("throwing");
  const away = (to, frames) => t.ghost.animate(frames, { duration: to, easing: "cubic-bezier(.2, .8, .3, 1)", fill: "forwards" }).finished.then(() => t.ghost.remove());
  if (!go) return void away(220, [{ translate: `${t.px}px ${t.py}px` }, { translate: `${t.x}px ${t.y}px`, opacity: 0.4 }]);
  if (t.act === "play") {
    const disc = screen.querySelector(".ring .pile")?.getBoundingClientRect();
    away(260, [{ translate: `${t.px}px ${t.py}px` }, { translate: disc ? `${disc.left + disc.width / 2}px ${disc.top + disc.height / 2}px` : `${t.px}px ${t.py - 80}px`, scale: 0.8, opacity: 0 }]);
    send({ type: "move", action: t.cards });
  } else {
    S.premoves.push(t.cards);
    buzz("medium");
    S.selected.clear();
    render();
    const row = screen.querySelector(".premoves .pm:last-of-type")?.getBoundingClientRect();
    away(240, [{ translate: `${t.px}px ${t.py}px` }, { translate: row ? `${row.left + row.width / 2}px ${row.top + row.height / 2}px` : `${t.px}px ${t.py}px`, scale: 0.45, opacity: 0 }]);
  }
}

// Hold Pass off your turn: after HOLD_PASS_MS a pass joins the premove queue. Letting go sooner only says to hold.
// The fill starts on the button itself; a redraw mid-hold keeps it going from S.holdAt.
let holdT = null;
function holdPass(e) {
  e.preventDefault();
  S.holdAt = performance.now();
  const b = e.target.closest("[data-hold]");
  b.style.setProperty("--hel", "0ms");
  b.classList.add("holding");
  holdT = setTimeout(() => {
    holdT = null;
    S.holdAt = null;
    if (S.st && S.st.turn !== S.st.seat) S.premoves.push("pass"), buzz("medium");
    render();
  }, HOLD_PASS_MS);
  const stop = (u) => {
    removeEventListener("pointerup", stop); removeEventListener("pointercancel", stop);
    if (!holdT) return;
    clearTimeout(holdT); holdT = null; S.holdAt = null;
    if (u.type === "pointerup") notice("Hold Pass to pass your next turn.", true);
    render();
  };
  addEventListener("pointerup", stop); addEventListener("pointercancel", stop);
}
screen.addEventListener("contextmenu", (e) => e.target.closest(".hand button[data-card]") && e.preventDefault()); // a long press lifts, no menu

// Arranging the hand: hold a card still for LIFT_MS and it lifts; drag it and it takes the nearest card spot while
// the rest slide aside. Spots are layout positions (offsetLeft/Top ignore transforms), so they hold still while cards
// move and a card can't flicker between two spots. The order lives in S.order for this hand; Sort clears it.
const LIFT_MS = 150;
let lift = null; // { id, sx, sy, ox, oy (spot at lift), px, py (pointer now) }
const handCards = () => [...screen.querySelectorAll(".hand button[data-card]")];
function liftCard(id, d) {
  const el = handCards().find((c) => Number(c.dataset.card) === id);
  if (!el || drag !== d) return;
  if (!d.wait) d.on ? S.selected.delete(id) : S.selected.add(id); // the press toggled it; a lift is not a select
  drag = null;
  lift = { id, sx: d.x, sy: d.y, ox: el.offsetLeft, oy: el.offsetTop, px: d.x, py: d.y };
  S.order = handCards().map((c) => Number(c.dataset.card));
  buzz("medium");
  render();
}
function moveLift(e) {
  Object.assign(lift, { px: e.clientX, py: e.clientY });
  // A held card carried up out of the hand is a throw, not a rearrange: it plays with whatever else is picked.
  const top = screen.querySelector(".hand")?.getBoundingClientRect().top;
  if (top != null && e.clientY < top - 24) {
    S.selected.add(lift.id);
    lift = null;
    render();
    return startThrow(e);
  }
  const cards = handCards(), at = cards.findIndex((c) => Number(c.dataset.card) === lift.id);
  if (at < 0) return;
  const x = lift.ox + lift.px - lift.sx, y = lift.oy + lift.py - lift.sy;
  let to = at, best = Infinity;
  cards.forEach((c, k) => { const d = (c.offsetLeft - x) ** 2 + 4 * (c.offsetTop - y) ** 2; if (d < best) (best = d), (to = k); });
  if (to === at) return follow(cards[at]);
  S.order = cards.map((c) => Number(c.dataset.card));
  S.order.splice(to, 0, ...S.order.splice(at, 1));
  render();
}
function follow(el) {
  el.classList.add("lifted");
  el.style.translate = `${lift.ox + lift.px - lift.sx - el.offsetLeft}px ${lift.oy + lift.py - lift.sy - el.offsetTop}px`;
}
// FLIP: note where each card is on screen, redraw, then start each moved card at its old spot and let it slide home.
const cardSpots = () => new Map(handCards().map((c) => [c.dataset.card, c.getBoundingClientRect()]));
// Opening another hand (a watcher, or a player who's out) turns the table so that seat sits at the bottom. The new
// layout is drawn at once; the seats then ride the rim from their old spots the short way round, and what belongs to a
// seat (turn arc, ice, milk) and the clutter turn with them. The cards in the middle stay upright and still. A re-render
// mid-spin can draw fresh elements, so spinTable re-applies the animation at the same point. S.spin: { s: slots turned (signed), me: the seat now at the bottom, n, at }.
const SPIN_MS = 700;
let turned = 0;
function setView(v) {
  if (v === S.view) return;
  const n = S.lobby?.seats.length ?? 0, bottom = (x) => x ?? S.joined?.seat ?? 0;
  const k = n ? (((bottom(S.view) - bottom(v)) % n) + n) % n : 0;
  const s = k > n / 2 ? k - n : k;
  S.view = v;
  if (s) document.documentElement.style.setProperty("--turned", `${(turned += (s * 360) / n)}deg`); // the clutter stays where the turn leaves it
  S.spin = s && !calm.matches ? { s, me: bottom(v), n, at: performance.now() } : null;
  render();
}
function spinTable() {
  const sp = S.spin;
  if (!sp) return;
  const el = performance.now() - sp.at, ring = screen.querySelector(".ring");
  if (el >= SPIN_MS || !ring) { S.spin = null; return; }
  const opts = { duration: SPIN_MS, easing: "cubic-bezier(.5, 0, .2, 1)" };
  const go = (node, frames, more) => {
    for (const a of node.getAnimations()) if (a.id === "spin") a.cancel(); // the one put on before this redraw
    node.animate(frames, { ...opts, ...more, id: "spin" }).currentTime = el;
  };
  for (const pod of ring.querySelectorAll(".pod[data-pod]")) {
    const d = (((Number(pod.dataset.pod) - sp.me) % sp.n) + sp.n) % sp.n;
    // evenly spaced points on the rim; the easing above paces the whole ride
    go(pod, Array.from({ length: 17 }, (_, j) => { const [x, y] = seatSpot(d - sp.s * (1 - j / 16), sp.n); return { left: `${x}%`, top: `${y}%` }; }));
  }
  const turn = `${(-sp.s * 360) / sp.n}deg`;
  // each already sits at its new angle (rotate): add the turn on top of it
  for (const node of ring.querySelectorAll(":scope > .icerim, :scope > .rimarc, .milk, .mess")) go(node, [{ rotate: turn }, { rotate: "0deg" }], { composite: "add" });
}

function slideCards(was) {
  const cards = handCards();
  for (const el of cards) el.style.transition = "none"; // a card may still be sliding: measure where it comes to rest
  const rest = cards.map((el) => el.getBoundingClientRect());
  for (const [i, el] of cards.entries()) {
    if (lift && Number(el.dataset.card) === lift.id) { el.style.transition = ""; follow(el); continue; }
    const a = was.get(el.dataset.card), b = rest[i];
    el.style.transition = "";
    if (!a || calm.matches || (Math.abs(a.left - b.left) < 1 && Math.abs(a.top - b.top) < 1)) continue;
    el.style.transition = "none";
    el.style.translate = `${a.left - b.left}px ${a.top - b.top}px`;
    el.offsetWidth; // commit the start position before the slide
    el.style.transition = "translate .26s cubic-bezier(.2, .8, .25, 1), transform .16s";
    el.style.translate = "";
    setTimeout(() => (el.style.transition = ""), 300);
  }
}

// A seat's avatar is a div acting as a button (it holds the avatar art): Enter or Space presses it.
screen.addEventListener("keydown", (e) => {
  if ((e.key === "Enter" || e.key === " ") && e.target.matches?.('[role="button"][data-act]')) { e.preventDefault(); e.target.click(); }
});
screen.addEventListener("click", (e) => {
  const cardEl = e.target.closest("button[data-card]");
  if (cardEl) {
    if (e.detail !== 0) return; // pointer presses are handled above; this is the keyboard (Enter / Space)
    const id = Number(cardEl.dataset.card);
    S.selected.has(id) ? S.selected.delete(id) : S.selected.add(id);
    flick(S.selected.has(id));
    render();
    return;
  }
  // At a crowded table a neighbour's figure, or the empty part of the top bar, can lie over a name: the name wins.
  const over = e.target.closest(".av[data-act]") ?? (e.target.closest("[data-act], button, a") ? null : e.target.closest(".mbar"));
  const name = over && document.elementsFromPoint(e.clientX, e.clientY).find((el) => el.matches(".nm[data-act]"));
  if (name) { e.stopPropagation(); return name.click(); }
  let act = e.target.closest("[data-act]")?.dataset.act;
  if (!act) return;
  if (onLockerClick(act, e.target.closest("[data-act]"))) return render();
  if (act === "tradesPop") return openTrades();
  if (act === "emote") return emotePicker(emotePop.hidden);
  if (act === "seatMenu" || act === "mute" || act === "report") {
    const seat = Number(e.target.closest("[data-seat]").dataset.seat), k = muteKey(seat);
    if (act === "seatMenu") { S.menu = S.menu === seat ? null : seat; const ask = S.menu === null ? null : seatAsk(S.lobby.seats[seat]); if (ask) net.send({ type: "player", name: ask }); }
    else if (act === "report") net.send({ type: "report", seat }); // the menu stays open to say "Reported"
    else { S.muted.has(k) ? S.muted.delete(k) : S.muted.add(k); pref.set("muted", JSON.stringify([...S.muted])); S.menu = null; }
    return render();
  }
  const val = (id) => $(id)?.value.trim() ?? "";
  if (act === "fold") {
    const to = e.target.closest("[data-fold]").dataset.fold;
    S.fold = S.fold === to ? null : to; S.error = ""; S.errAt = null;
    render();
    if (S.fold === "join") $("code").focus({ preventScroll: true });
    return;
  }
  if (act === "again") {
    // The table that just finished, dealt afresh: same players, target and clocks.
    const { numPlayers, numDecks, target, moveSecs: clock, botWait } = S.lobby, b = e.target.closest("[data-act]");
    Object.assign(S.setup, { numPlayers, numDecks, target, clock, rankedSecs: S.lobby.rankedSecs ?? 30, botWait });
    b.disabled = true; b.textContent = "Dealing…";
    S.again = true; S.quick = "open"; act = "quick";
    leaveTable();
  }
  if (act === "pickName") { S.gate = { kind: "name", retry: null, name: store.get() ?? "", err: "", pending: false }; return render(); }
  if (act === "ranked") { Object.assign(S.setup, { numPlayers: RANKED.numPlayers, target: RANKED.target, clock: S.setup.rankedSecs }); act = "quick"; } // Play, with the one setup that ranks
  if (act === "create" || act === "join" || act === "quick") {
    // No name needed yet: a player without one is asked once, by the server's season-name rule, and that name does for both.
    const typed = val(act === "join" && $("jname") ? "jname" : "name");
    if (typed) store.set(typed);
    const name = typed || S.profile?.name || "Player";
    const code = act === "join" ? val("code").toUpperCase() : null;
    if (act === "join" && !code) { S.error = "Enter the table code from your invite link."; S.errAt = "code"; return render(); }
    if (act === "join") return sitAt(code, name);
    const mine = tableCode();
    if (mine && freeToGo()) dropSeat();
    else if (mine) { S.error = oneTable(mine); S.errAt = "create"; return render(); }
    const { numPlayers, numDecks, target, clock, rankedSecs, botWait } = S.setup;
    S.quick = act === "quick" && quickBot(numPlayers) ? "open" : null;
    send({ type: "create", name, pid, numPlayers, numDecks, target, moveSecs: clock, rankedSecs, botWait });
  } else if (act === "rejoin") rejoin();
  else if (act === "forfeit") {
    // Give the saved seat up for good, so this browser is free to sit at another table. First click arms.
    const b = e.target.closest("[data-act]");
    if (!b.dataset.armed) { b.dataset.armed = "1"; b.textContent = `Tap again to ${b.textContent.trim().toLowerCase()}`; return; }
    const s = loadSession();
    if (s) net.send({ type: "forfeit", code: s.code, token: s.token });
    clearSession();
    Object.assign(S, { seated: null, error: "" });
    render();
  }
  else if (act === "fsheet") setPop(act, !S[act]);
  else if (act === "frow") toggleFriendRow(e.target.closest("[data-act]").dataset.name);
  else if (act === "copy") {
    const link = $(e.target.dataset.src || "sharelink");
    const b = e.target, says = b.dataset.says ??= b.textContent; // kept, so a second tap can't take "Copied" for its name
    const say = (t) => { b.textContent = t; setTimeout(() => (b.textContent = says), 1500); };
    (navigator.clipboard?.writeText(link.value) ?? Promise.reject()).then(() => say("Copied"), () => { link.select(); say("Can't copy"); }); // a phone hides the link itself
  } else if (act === "useCode") {
    // Moving to a new browser (or after clearing site data): adopt the saved code, and with it the name and rating.
    const v = val("usecode");
    if (v.length < 8 || v.length > 64) { S.codeErr = "That doesn't look like a player code. Paste the whole thing."; return render(); }
    pid = v; pref.set("pid", v); S.codeErr = ""; S.linkCode = null; S.board = undefined; lockerOpen((x) => net.send({ ...x, pid }), pid);
    S.profile = undefined; S.friends = undefined; net.send({ type: "profile", pid }); net.send({ type: "friends", pid }); render();
  } else if (act === "rename" || act === "setCode" || act === "setBio") {
    S.error = ""; S.saved = null; S.lastAct = act;
    const msg = act === "rename" ? { type: "rename", name: val("pname"), pid } : act === "setBio" ? { type: "setBio", bio: val("pbio"), pid } : { type: "setCode", code: val("pcode"), pid };
    if (!net.send(msg)) S.error = "Not connected to the server. Wait a moment and try again.";
    render();
  } else if (act === "inviteAll") {
    // Every friend still showing an Invite button gets the same invite message, one each.
    S.error = ""; S.errAt = null; S.lastAct = "invite";
    for (const b of document.querySelectorAll('[data-act="invite"][data-name]'))
      if (!net.send({ type: "invite", name: b.dataset.name, pid })) { S.error = "Not connected to the server. Wait a moment and try again."; break; }
    render();
  } else if (act === "addFriend" || act === "dropFriend" || act === "invite") {
    const name = e.target.closest("[data-name]")?.dataset.name ?? val("fname");
    if (!name) { S.error = "Type their leaderboard name first."; S.errAt = "friend"; return render(); }
    S.error = ""; S.errAt = null; S.lastAct = act;
    if (!net.send({ type: act, name, pid })) S.error = "Not connected to the server. Wait a moment and try again.";
    if (act === "addFriend" && !e.target.dataset.name) S.clearFname = true;
    render();
  } else if (act === "share" || act === "shareApp") {
    const me = S.friends?.name ?? S.profile?.name;
    const code = S.lobby?.code;
    if (act === "share" && code) shareText(`Come play Big Two with me on Stacker! Join my table ${code}:`, `${SITE}/t/${code}`, e.target);
    else shareText(`Play Big Two with me on Stacker!${me ? ` Add me as a friend: ${me}` : ""}`, APP_STORE_WEB, e.target);
  } else if (act === "pastCode") {
    S.pastCode = val("pastcode").toUpperCase();
    if (S.pastCode) net.send({ type: "game", code: S.pastCode, pid });
  } else if (act === "boardPage") {
    const to = Number(e.target.closest("[data-page]").dataset.page), list = screen.querySelector(".boardlist"), dir = Math.sign(to - S.boardPage);
    S.boardPage = to; render();
    list.scrollTop = 0;
    if (!calm.matches) turnPage(list, dir);
  } else if (act === "tab") setTab(e.target.closest("[data-tab]").dataset.tab);
  else if (act === "start") send({ type: "start" });
  else if (act === "nextHand") send({ type: "nextHand" });
  else if (act === "fillSeats") {
    const agent = $("fillagent").value; // read once: each send() re-renders and resets the dropdown
    S.lobby?.seats.forEach((s, i) => s.kind === "open" && send({ type: "setSeat", seat: i, agent }));
  }
  else if (act === "sortHand") { S.order = null; S.combos = { false: "runs", runs: "sets", sets: false }[S.combos]; pref.set("combos", S.combos || "0"); render(); } // rank → runs → sets
  else if (act === "play") send({ type: "move", action: [...S.selected].sort((a, b) => a - b) });
  else if (act === "pass") send({ type: "move", action: "pass" });
  else if (act === "premove") { if (premoveable().canPremove) S.premoves.push([...S.selected].sort((a, b) => a - b)), S.selected.clear(), buzz("medium"); render(); }
  else if (act === "unpremove") { S.premoves = []; render(); }
  else if (act === "sheet") { const k = e.target.closest("[data-sheet]").dataset.sheet || null; if (k !== S.sheet) S.sheetAt = performance.now(); S.sheet = k; render(); }
  else if (act === "setSkin") { setBg(e.target.closest("[data-k]").dataset.k || "patio"); render(); } // your own background, saved to your Locker
  else if (act === "holdHint") { /* handled by holdPass (pointer events) */ }
  else if (act === "howNext" || act === "howBack") { S.howto = Math.max(0, Math.min(GUIDES[route().howto].steps.length - 1, S.howto + (act === "howNext" ? 1 : -1))); render(); }
  else if (act === "review") { S.reviewing = !S.reviewing; S.swingAt = performance.now(); render(); }
  else if (act === "spectate") {
    if (S.joined && matchDone(S.lobby)) dropSeat(); // the server won't let a seated socket watch
    send({ type: "spectate", code: route().lobbyCode, name: store.get(), pid });
  }
  else if (act === "view") { const v = Number(e.target.closest("[data-seat]").dataset.seat); setView(!S.watch && v === S.joined?.seat ? null : v); }
  else if (act === "watchAll") setView(S.view === null ? S.st?.turn ?? 0 : null);
  else if (act === "leave" && S.watch) {
    S.sheet = null;
    net.send({ type: "leave" });
    Object.assign(S, { watch: null, view: null, trayUp: null, lobby: null, st: null, over: null, final: null, reviewing: false });
    location.hash = "";
  }
  else if (act === "leave") leaveTable();
});

// #tutorial: sit down at a tutorial table (engine/tutorial.js) once connected, unless this browser holds a seat.
function startTutorial() {
  if (location.hash !== "#tutorial" || !S.build || S.pending || S.gate?.kind === "invite") return;
  if (S.joined && (!S.lobby || S.lobby.tutorial)) return location.replace(`#lobby=${S.joined.code}`); // the lesson is still on: back to it
  const s = loadSession();
  if (s && freeToGo()) dropSeat();
  // going home clears errors on hashchange, so say why after it
  else if (s) { addEventListener("hashchange", () => { S.error = oneTable(s.code); render(); }, { once: true }); return location.replace("#"); }
  send({ type: "create", tutorial: true, name: store.get() || "You" });
}
// Leave the tutorial (skip or finish): give the seat up for good and go home, then the site tour if tour is set.
function endTutorial(tour) {
  // Leave first, so the forfeit doesn't bounce a "seat gone" notice back to this connection.
  const s = loadSession();
  net.send({ type: "leave" });
  if (s) net.send({ type: "forfeit", code: s.code, token: s.token });
  clearSession();
  Object.assign(S, { joined: null, lobby: null, st: null, over: null, final: null, reviewing: false, error: "", seated: null, tour: tour ? 0 : null });
  location.hash = "";
  setTab("play");
}
// Your scripted step's cards glow.
function hintCards() {
  const { lobby, st } = S;
  const step = lobby?.tutorial && lobby.phase === "hand" && st ? SCRIPTS[lobby.handNumber - 1]?.[st.history.length] : null;
  if (!step || step.seat !== st.seat || step.action === "pass") return;
  for (const id of step.action) screen.querySelector(`.hand button[data-card="${id}"]`)?.classList.add("hint");
}

// The coach (client/coach.js): what it says now, as { key, tips, ... }, or null. key changes when the moment does;
// tips show one at a time (S.tipI). step: your scripted step. tour: a site tour step.
Object.assign(S, { tour: null, tipKey: null, tipI: 0, soloSeen: false });
function coachNow() {
  if (S.tour !== null) {
    if (!route().home || S.joined) return null;
    while (TOUR[S.tour] && !TOUR[S.tour].tap && TOUR[S.tour].tab === S.tab) S.tour++; // you opened the tab it asked for
    const tour = TOUR[S.tour];
    return tour ? { key: `tour${S.tour}`, tips: [tour], tour } : ((S.tour = null), null);
  }
  const { lobby, st, over, joined } = S;
  if (!lobby?.tutorial || !joined || route().lobbyCode !== joined.code) return null; // its tips point at that table
  const h = lobby.handNumber, me = joined.seat;
  if (lobby.phase === "matchOver") return { key: "end", tips: over?.matchWinner === me ? TIPS.won : TIPS.lost, end: true };
  if (lobby.phase === "handOver") return h === 1 ? { key: "h1over", tips: TIPS.hand1Over, press: true } : null;
  if (lobby.phase !== "hand" || !st) return null;
  const n = st.history.length, script = SCRIPTS[h - 1] ?? [], step = script[n];
  if (step?.seat === me && st.turn === me) return { key: `${h}:${n}`, tips: step.tips, step };
  if (h === 1 && n >= script.length) return { key: "out", tips: TIPS.out };
  if (h === 2 && n >= script.length && st.turn === me && !S.soloSeen) return { key: "solo", tips: TIPS.solo, solo: true };
  return null;
}
// Where a tip points: a name below, seatN (that seat's pod), or a CSS selector.
const TARGETS = { cards: ".hand button.hint", play: '[data-act="play"]', pass: '[data-act="pass"]', pile: ".pile > *", scores: ".scores, .scoring, .mlast", /* phones: the stats bar under the gear (the side panel is hidden) */ next: '[data-act="nextHand"]' };
const targets = (at) => (at ? [...document.querySelectorAll(at.startsWith("seat") ? `.pod[data-seat="${at.slice(4)}"]` : TARGETS[at] ?? at)] : []);
function updateCoach() {
  const c = coachNow();
  // A table link or notification tapped under the new-version popup: it goes back to waiting for home.
  if (S.gate?.kind === "store" && !route().home) (S.store ??= S.gate.version), (S.gate = null), drawGate();
  // A waiting gift popup (locker.js) shows on home only, once the tutorial and the tour are over: never over a table or
  // a friend's invite.
  if (!c && S.tour === null && !S.quick && !S.gate && !S.joined && !S.pending && route().home && location.hash !== "#tutorial") {
    if (!S.store) location.hash.startsWith("#stacked") || showStacked(S.profile?.stacked) || showGift(!!S.profile?.played, S.profile?.fix);
    // A newer app is out (storeCheck, below). The gate draws over these popups, so it waits for the first redraw after they close.
    else if (!document.querySelector(".crateview:not([hidden]), #cardinspect:not([hidden])")) (S.gate = { kind: "store", version: S.store }), (S.store = null), drawGate();
  }
  if (!c) return showTip(null);
  if (c.key !== S.tipKey) (S.tipKey = c.key), (S.tipI = 0);
  const i = Math.min(S.tipI, c.tips.length - 1), last = i === c.tips.length - 1;
  if (c.step && performance.now() - S.dealAt < 1800) return showTip(null); // the cards are still flying in (style.css dealin)
  if (c.press && !targets("next").length) return showTip(null); // the hand is still ending: its button isn't there yet
  let { at, say } = c.tips[i];
  // The last tip of your step points at what to do; once the glowing cards are picked, it moves to Play.
  const picked = c.step && c.step.action !== "pass" && S.selected.size === c.step.action.length && c.step.action.every((id) => S.selected.has(id));
  if (last && picked) (at = "play"), (say = "Tap Play");
  else if (last && c.step && c.step.action !== "pass" && [...S.selected].some((id) => !c.step.action.includes(id))) (at = "cards"), (say = "Only the glowing cards. Tap the others to put them back");
  const tap = !last || c.solo || !!c.tour?.tap;
  const press = last && !tap && !!(c.step || c.press || (c.tour && !c.tour.done));
  const html = c.end ? `<div class="tipbtns"><button type="button" data-act="tour">Show me around</button><button type="button" class="ghost" data-act="home">Skip</button></div>`
    : c.tour?.done ? `<div class="tipbtns"><button type="button" data-act="tourEnd">Let's play</button></div>` : "";
  const skip = c.end || c.tour?.done ? null : c.tour ? "Skip tour" : "Skip tutorial";
  showTip({ els: targets(at), say, tap, press, html, skip }, () => {
    if (c.tour) S.tour++;
    else if (last && c.solo) S.soloSeen = true;
    else S.tipI++;
    updateCoach();
  });
}
onTipAct((b) => {
  const act = b.dataset.act;
  if (act === "tourEnd") return (S.tour = null), screen.querySelector('[data-act="quick"]')?.click(), updateCoach(); // "Let's play" deals a game
  if (S.tour !== null) return (S.tour = null), updateCoach();
  endTutorial(act === "tour"); // Skip skips the tour too
});
// Re-place on resize, and every half second so the bubble follows cards that are still flying in.
addEventListener("resize", () => updateCoach());
setInterval(updateCoach, 500); // ponytail: polling; hook animationend if it ever costs anything

// A short message at the bottom of the screen for 5 s, or with `fades` for 2 s and then the same fade as a move error.
function notice(text, fades = false) {
  const n = $("notice");
  n.textContent = text;
  n.classList.toggle("fades", fades);
  n.hidden = false;
  replay(n); // a repeat pops in again
  clearTimeout(n.timer);
  n.timer = setTimeout(() => (n.hidden = true), fades ? 2300 : 5000);
}

document.addEventListener("change", (e) => e.target.closest?.(PICKERS) && glide(e.target.closest(PICKERS).parentNode)); // a radio changes without a redraw
document.addEventListener("touchstart", () => {}, { passive: true }); // iOS shows :active (the pressed look) only on a page that listens for touches

screen.addEventListener("change", (e) => {
  if (e.target.name !== "boardall") return;
  S.boardAll = e.target.value === "all"; S.boardPage = 0;
  screen.querySelector(".boardlist")?.scrollTo(0, 0);
  pref.set("boardAll", S.boardAll ? "1" : "0");
  net.send({ type: "leaderboard", pid, all: S.boardAll });
});
screen.addEventListener("change", (e) => {
  if (e.target.id === "pastpick" && e.target.value) return void net.send({ type: "game", id: e.target.value, pid });
  if (e.target.id === "pasthand") { S.pastHand = Number(e.target.value); return render(); }
  if (e.target.id === "passall") { S.passAll = e.target.checked; S.autoKey = null; autoPass(); return render(); }
  if (e.target.id === "mydeck") { S.myDeck = e.target.checked; pref.set("mydeck", S.myDeck ? "1" : "0"); return render(); }
  if (e.target.id === "hostview") { S.hostView = e.target.checked; pref.set("hostview", S.hostView ? "1" : "0"); return render(); }
  if (e.target.id === "soundpref") { S.sound = e.target.checked; pref.set("sound", S.sound ? "1" : "0"); if (S.sound) chime(); return render(); }
  if (e.target.id === "buzzpref") { S.buzz = e.target.checked; pref.set("buzz", S.buzz ? "1" : "0"); buzz("medium"); return render(); }
  if (e.target.id === "autopass") { S.autoPass = e.target.checked; pref.set("autopass", S.autoPass ? "1" : "0"); S.autoKey = null; autoPass(); return render(); }
  // Only the lobby's seat pickers; the practice editor's inputs carry data-seat too.
  if (e.target.matches(".lobbygrid select[data-seat]")) send({ type: "setSeat", seat: Number(e.target.dataset.seat), agent: e.target.value || null });
  if (e.target.name === "tableSize") send({ type: "setSize", numPlayers: Number(e.target.value) });
  if (e.target.name === "tableDecks") send({ type: "setTable", numDecks: Number(e.target.value) });
  if (e.target.id === "sttarget") {
    // An empty or non-number box sends nothing and goes back to the table's value.
    const t = Math.round(Number(e.target.value));
    if (e.target.value.trim() === "" || !Number.isFinite(t)) e.target.value = S.lobby.target;
    else send({ type: "setTable", target: (e.target.value = Math.min(1000, Math.max(1, t))) }); // the box shows what was sent
  }
  if (e.target.id === "stclock") send({ type: "setTable", moveSecs: Number(e.target.value) });
  if (e.target.id === "stbot") send({ type: "setTable", botWait: e.target.value });
});
addEventListener("keydown", (e) => e.key === "Escape" && S.sheet && ((S.sheet = null), render()));
addEventListener("keydown", (e) => e.key === "Escape" && !S.sheet && S.reviewing && ((S.reviewing = false), (S.swingAt = performance.now()), render())); // Escape = Back
screen.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && e.target.id === "fname") return void screen.querySelector("[data-act=addFriend]:not([data-name])")?.click();
  if (e.key === "Enter" && e.target.id === "pastcode") return void screen.querySelector("[data-act=pastCode]")?.click();
  if (e.key === "Enter" && e.target.matches("input#code, input#name")) e.target.id === "name" ? e.target.blur() : screen.querySelector('[data-act="join"]')?.click();
});
// Leave your table for `to` (home by default). Mid-match your seat is kept (rejoin from home); before the deal or
// after the match you just leave it.
function leaveTable(to = "") {
  if (S.lobby?.tutorial) return endTutorial(false); // a lesson is no game to come back to or forfeit
  S.sheet = null;
  const keep = S.lobby && S.lobby.phase !== "matchOver" && S.lobby.phase !== "lobby";
  net.send({ type: "leave" });
  if (keep) unlive(); else clearSession();
  Object.assign(S, { joined: null, lobby: null, st: null, over: null, final: null, reviewing: false, error: "", seated: null });
  location.hash = to;
  peekAll();
  render();
}
// Android's back button: close what is open, else go back to your table or home, else put the app in the background. Mid-match it takes a
// second press, like Forfeit. Only Android sends it, and older iPhone shells have no App plugin.
let backAt = -Infinity;
function goBack() {
  const layer = [...document.querySelectorAll(".crateview:not([hidden])")].at(-1), inspect = document.querySelector("#cardinspect:not([hidden])");
  const dd = document.querySelector(".dd[data-open] button"), pop = document.querySelector(":popover-open");
  const phase = S.joined && S.lobby?.phase;
  if (S.gate && S.gate.kind !== "update") return S.gate.kind === "invite" ? inviteDone() : ((S.gate = S.quick = null), render()); // as "Not now" does
  if (S.gate) return App.minimizeApp(); // too old to play: nothing behind it to go back to
  if (pop) return pop.hidePopover(); // a "?" sits over everything, the Stacker Pass included
  if (inspect) return inspect.click(); // a tap on the backdrop closes it, and the crate and look popups
  if (layer) return layer.click();
  if (dd) return dd.click();
  if (!emotePop.hidden) return emotePicker(false);
  if (S.menu !== null) return closeMenu();
  if (S.fsheet) return setPop("fsheet", false);
  if (S.sheet) return (S.sheet = null), render();
  if (S.reviewing) return (S.reviewing = false), (S.swingAt = performance.now()), render();
  if (S.joined && !route().home && route().lobbyCode !== S.joined.code) return void (location.hash = `lobby=${S.joined.code}`); // looking at another page mid-game
  if (phase && !route().home && phase !== "lobby" && phase !== "matchOver" && performance.now() - backAt > 3000) return (backAt = performance.now()), notice("Press back again to leave the table.", true);
  if (S.joined && !route().home) return leaveTable();
  if (!route().home || location.hash === "#tutorial") return void (location.hash = route().player && S.back ? S.back[0] : ""); // a player's page: where its own back link goes
  if (S.tab !== "play") return setTab("play");
  App.minimizeApp();
}
const App = window.Capacitor?.Plugins?.App;
App?.addListener?.("backButton", goBack);
window.addEventListener("hashchange", (e) => {
  if (route().player || route().scenario !== undefined) S.back = cameFrom(new URL(e.oldURL).hash, S.tab) ?? S.back;
  if (route().home) S.boardPage = S.boardTop = 0; else S.boardTop = screen.querySelector(".boardlist")?.scrollTop ?? S.boardTop;
  takeCodeLink();
  takeStacked(stackedHost, true);
  // Navigating off a watched table stops watching it.
  if (S.watch && route().lobbyCode !== S.watch) { net.send({ type: "leave" }); Object.assign(S, { watch: null, view: null, trayUp: null, lobby: null, st: null, over: null, final: null }); }
  if (TAB_HASH[location.hash]) S.tab = TAB_HASH[location.hash];
  if (route().locker) fetchLocker(); // crates earned since the last fetch (a match just won) show up
  S.error = ""; S.errAt = null; S.peek = undefined; S.asked = null; if (route().howto) S.howto = 0; peekAll(); startTutorial(); render(); });
render();
whenCalm(() => document.documentElement.classList.remove("boot")); // the sheet over the page as it starts (motion.css)

// The apps: the over-the-air updater rolls a downloaded bundle back if it never reports a good start. Reaching
// the end of this module is that start.
// The iOS app only: html.ios lets CSS lay out for the phone app (e.g. the emote button by your seat).
if (PLATFORM === "ios") document.documentElement.classList.add("ios");
if (window.Capacitor?.isNativePlatform?.()) window.Capacitor.Plugins?.CapacitorUpdater?.notifyAppReady?.();
// The apps: the updater downloads a new bundle on launch but only swaps it in the next time the app goes to the
// background, so the first open after a deploy runs the old client. Swap it in now (set() reloads the page),
// but only from the home screen with no seat or watched table; elsewhere it waits until you're back home.
const ota = window.Capacitor?.isNativePlatform?.() ? window.Capacitor.Plugins?.CapacitorUpdater : null;
let otaNext = null;
let otaSetting = null; // the id set() is applying: updateAvailable and getNextBundle can both report it
const otaApply = () => {
  if (!otaNext || otaSetting === otaNext || !route().home || S.joined || S.watch) return;
  otaSetting = otaNext; ota.set({ id: otaNext }).catch(() => { otaSetting = null; });
};
// A downloaded, queued bundle is "pending" (the plugin marks it "success" only once it has run).
const otaReady = (b) => { if (b?.id && (b.status === "pending" || b.status === "success")) otaNext = b.id, otaApply(); };
ota?.addListener?.("updateAvailable", (e) => otaReady(e?.bundle));
ota?.getNextBundle?.().then(otaReady).catch(() => {}); // downloaded before this listener existed
addEventListener("hashchange", otaApply);
// iOS app: a newer shell on the App Store gets a popup (over-the-air updates cannot change the shell), once per version
// per launch. Checked on launch, on every return to the app (iOS can keep it in memory for days) and every 10 minutes
// while it stays open; updateCoach shows it once home is calm. t= makes each URL new: Apple lets phones
// and its own caches keep an answer for a day.
// Not on Android: the App Store's version number says nothing about the one on Google Play.
let storeSeen = null;
const storeCheck = () => Promise.all([
  window.Capacitor.Plugins?.CapacitorUpdater?.getBuiltinVersion?.().then((r) => r?.version),
  fetch(`https://itunes.apple.com/lookup?bundleId=org.stackerbot.app&country=us&t=${Date.now()}`).then((r) => r.json()).then((d) => d.results?.[0]?.version),
]).then(([mine, store]) => { if (mine && store && newerVersion(store, storeSeen ?? mine)) { S.store = storeSeen = store; updateCoach(); } }).catch(() => {});
if (PLATFORM === "ios") storeCheck(), setInterval(() => document.hidden || storeCheck(), 600000), document.addEventListener("visibilitychange", () => { if (!document.hidden) storeCheck(); });
