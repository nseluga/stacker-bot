// Lockers: each person's crates, unlocks, fragments, Stacker Pass XP and chosen look. An append-only
// JSON-lines file replayed at startup, keyed by the browser id (pid), like the leaderboard. Lines:
//   { type: "crate", id, tier, daily?, t }         a crate earned (tier: a CRATES quality; old "win"/"second"/"pack"
//                                                  = common); daily: the day ("YYYY-MM-DD") when it is that day's
//                                                  daily crate; gift: the key of the one-time gift it came in (see giftDone)
//   { type: "open",  id, tier, items, frags?, t }  one opened; items is what it gave (cosmetics.js rollCrate), frags
//                                                  what a repeat (anything already held) gave. Older lines carry a single item
//   { type: "ref", id, by, t }                     id joined with by's invite, once ever per id; its crates are crate
//                                                  lines with gift "ref" (id's) and "ref:<id>" (by's)
//   { type: "told", id, day, gift?, notice?, t }   a notice sent to their phone that day; gift: the gift it was about;
//                                                  notice: the key of the one-time notice (server/index.js NOTICE) that arrived
//   { type: "keepsake", id, gift, items, t }      items given outright (a KEEPSAKE, server/index.js), once ever per gift
//   { type: "craft", id, item, cost, t }           fragments spent on a missing item (cosmetics.js craftable)
//   { type: "xp",    id, season, xp, firstWin, t } XP earned in a season; firstWin: the day ("YYYY-MM-DD") whose
//                                                  first-win bonus this was
//   { type: "claim", id, season, tier, item, crate, frags, t }  a pass tier's reward taken
//   { type: "look",  id, look, cards, bg, bomb }   the look, deck, background and bomb animation worn (already
//                                                  checked against what id owned)
//   { type: "offer", tid, from, to, give, get, giveFrags, getFrags, t }  a trade offer, pending until an offerEnd:
//                                                  from gives `give` items and giveFrags, and gets `get` and getFrags
//   { type: "offerEnd", tid, how, t }              it ended: "accepted", "declined", "countered", "cancelled", "void"
//   { type: "trade", tid, from, to, give, get, giveFrags, getFrags, t }  an accepted offer: the items and fragments move
// Every roll and check happens here and is written before the client sees it, so the opening animation only shows a
// result that is already yours. Items that no longer exist are skipped on replay, except pieces of the decks from
// before the suit pieces: each one held is worth its fragments, once (cosmetics.js oldPieceFrags).
import { appendFileSync, existsSync, mkdirSync, readFileSync } from "node:fs";
import path from "node:path";

import { CRAFT_COST, CRATES, FRAGMENTS, ITEMS, KEPT, OLD_TIERS, TRADE_ITEMS, cleanBg, cleanBomb, cleanCards, cleanLook, craftable, isTier, oldPieceFrags, owns, rollCrate, tierOf, tradable } from "../client/cosmetics.js";

const OPEN_OFFERS = 10; // the most trade offers one person can have waiting on others
const MAX_FRAGS = 1e7; // a sanity bound on any fragment count in a trade

const QUALITIES = Object.keys(CRATES);
const noCrates = () => Object.fromEntries(QUALITIES.map((q) => [q, 0]));

// kept(id): whether id was an account by the end of KEEP_SEASON, so it also holds what was free before the Locker
// (cosmetics.js KEPT). Derived each time, never written: the leaderboard knows when each id took its first name.
export function openLocker(file, kept = () => false) {
  // id → { crates, owned: Set, frags, old: Set (old deck pieces already paid out), pass: Map season → { xp, claimed: Set },
  // firstWinDay, dailyDay, look, cards, bg, bomb }
  const lockers = new Map();
  const keepsakes = new Set(); // keepsake gifts already given to someone
  const offers = new Map(); // tid → a pending trade offer line
  let lastTid = 0;
  // A crate tier as written, old names mapped; null for anything else (not "constructor" and the like).
  const tierName = (tier) => (typeof tier !== "string" ? null : Object.hasOwn(CRATES, tier) ? tier : Object.hasOwn(OLD_TIERS, tier) ? OLD_TIERS[tier] : null);
  const of = (id) => {
    let l = lockers.get(id);
    if (!l) lockers.set(id, (l = { crates: noCrates(), owned: new Set(), frags: 0, old: new Set(), pass: new Map(), firstWinDay: null, dailyDay: null, gifts: new Set(), notices: new Set(), refBy: null, look: null, cards: null, bg: null, bomb: null }));
    return l;
  };
  const passOf = (l, season) => {
    let p = l.pass.get(season);
    if (!p) l.pass.set(season, (p = { xp: 0, claimed: new Set() }));
    return p;
  };
  const num = (x) => (Number.isFinite(x) ? x : 0);
  // Everything id holds: its own unlocks, plus the kept items for an account from before the Locker.
  const ownedOf = (id, l) => (kept(id) ? new Set([...l.owned, ...KEPT]) : l.owned);

  // An item a line gives: yours, or an old deck piece's fragments the first time it shows up.
  const take = (l, it) => {
    if (typeof it !== "string") return;
    if (ITEMS.has(it)) l.owned.add(it);
    else if (oldPieceFrags(it) && !l.old.has(it)) (l.old.add(it), (l.frags += oldPieceFrags(it)));
  };
  // A trade's items and fragments move; anything either side wears that left them goes back to the default.
  const swap = (line) => {
    const a = of(line.from), b = of(line.to);
    for (const it of line.give) (a.owned.delete(it), b.owned.add(it));
    for (const it of line.get) (b.owned.delete(it), a.owned.add(it));
    a.frags += num(line.getFrags) - num(line.giveFrags);
    b.frags += num(line.giveFrags) - num(line.getFrags);
    for (const [id, l] of [[line.from, a], [line.to, b]]) {
      if (!l.look) continue;
      const owned = ownedOf(id, l);
      Object.assign(l, { look: cleanLook(l.look, owned), cards: cleanCards(l.cards, owned), bg: cleanBg(l.bg, owned), bomb: cleanBomb(l.bomb, owned) });
    }
  };
  const tradeLine = (line) => typeof line.tid === "string" && typeof line.from === "string" && typeof line.to === "string" && Array.isArray(line.give) && Array.isArray(line.get);
  function apply(line) {
    if (line.type === "offer" && tradeLine(line)) {
      offers.set(line.tid, line);
      lastTid = Math.max(lastTid, Number(line.tid.slice(1)) || 0);
      return;
    }
    if (line.type === "offerEnd") return void offers.delete(line.tid);
    if (line.type === "trade" && tradeLine(line)) return void swap(line);
    if (typeof line.id !== "string" || !line.id) return;
    const l = of(line.id);
    const tier = tierName(line.tier);
    if (line.type === "crate" && tier) {
      l.crates[tier]++;
      if (typeof line.daily === "string") l.dailyDay = line.daily;
      if (typeof line.gift === "string") l.gifts.add(line.gift);
    }
    else if (line.type === "open" && tier) {
      l.crates[tier] = Math.max(0, l.crates[tier] - 1);
      for (const it of Array.isArray(line.items) ? line.items : [line.item]) take(l, it);
      l.frags += num(line.frags);
    } else if (line.type === "ref" && typeof line.by === "string") l.refBy = line.by;
    else if (line.type === "keepsake" && typeof line.gift === "string" && Array.isArray(line.items)) {
      l.gifts.add(line.gift);
      keepsakes.add(line.gift);
      for (const it of line.items) take(l, it);
    } else if (line.type === "craft" && typeof line.item === "string") {
      l.frags -= num(line.cost);
      take(l, line.item);
    } else if (line.type === "xp" && typeof line.season === "string") {
      passOf(l, line.season).xp += num(line.xp);
      if (typeof line.firstWin === "string") l.firstWinDay = line.firstWin;
    } else if (line.type === "claim" && typeof line.season === "string") {
      passOf(l, line.season).claimed.add(line.tier);
      take(l, line.item);
      const q = tierName(line.crate);
      if (q) l.crates[q]++;
      l.frags += num(line.frags);
    } else if (line.type === "told") {
      l.toldDay = line.day;
      if (line.gift) l.toldGift = line.gift;
      if (line.notice) l.notices.add(line.notice);
    } else if (line.type === "look") {
      const owned = ownedOf(line.id, l);
      l.look = cleanLook(line.look, owned);
      l.cards = cleanCards(line.cards, owned);
      l.bg = cleanBg(line.bg, owned);
      l.bomb = cleanBomb(line.bomb, owned);
    }
  }
  if (file) {
    mkdirSync(path.dirname(file), { recursive: true });
    if (existsSync(file)) {
      const text = readFileSync(file, "utf8");
      for (const s of text.split("\n"))
        try {
          if (s) apply(JSON.parse(s));
        } catch {} // a torn last line from a crash is skipped
      if (text && !text.endsWith("\n")) appendFileSync(file, "\n"); // so the next line isn't glued onto the torn one
    }
  }
  const write = (line) => {
    apply(line);
    if (file) appendFileSync(file, JSON.stringify(line) + "\n");
  };
  // Why a trade (from gives `give` and giveFrags, to gives `get` and getFrags) can't happen now, or null. Each item must
  // be tradable, held by its giver as an unlock of their own, and missing for the one who gets it.
  const keeps = (id, it) => KEPT.has(it) && kept(id); // held for good, whatever was pulled or unlocked (KEPT)
  const check = (from, to, give, get, giveFrags, getFrags) => {
    const a = of(from), b = of(to), oa = ownedOf(from, a), ob = ownedOf(to, b);
    for (const it of [...give, ...get]) if (!tradable(it)) return "that can't be traded";
    if (give.some((it) => keeps(from, it)) || get.some((it) => keeps(to, it))) return "that can't be traded"; // it would stay theirs too
    for (const it of give) { if (!a.owned.has(it)) return "you don't have that item"; if (ob.has(it)) return "they already have that item"; }
    for (const it of get) { if (!b.owned.has(it)) return "they don't have that item"; if (oa.has(it)) return "you already have that item"; }
    if (a.frags < giveFrags) return "not enough fragments";
    if (b.frags < getFrags) return "they don't have enough fragments";
    return null;
  };
  // An item you get: new, or fragments if you already hold it.
  const gain = (owned, item) => ({ item, frags: owned.has(item) ? FRAGMENTS[ITEMS.get(item).rarity] ?? 0 : 0 });

  return {
    // daily: the day this is the daily crate for (see dailyDone); gift: the one-time gift it belongs to (see giftDone).
    grant: (id, tier, t = Date.now(), daily = null, gift = null) => isTier(tier) &&
      write({ type: "crate", id, tier, ...(daily ? { daily } : {}), ...(gift ? { gift } : {}), t }),
    dailyDone: (id, day) => lockers.get(id)?.dailyDay === day,
    lastDaily: (id) => lockers.get(id)?.dailyDay ?? null,
    // Crate notices sent to a phone: the last day one went out, and the last gift it was about.
    told: (id, day, gift = null, t = Date.now(), notice = null) => write({ type: "told", id, day, ...(gift ? { gift } : {}), ...(notice ? { notice } : {}), t }),
    toldNotice: (id, key) => !!lockers.get(id)?.notices.has(key),
    toldOn: (id, day) => lockers.get(id)?.toldDay === day,
    toldGift: (id, key) => lockers.get(id)?.toldGift === key,
    giftDone: (id, key) => !!lockers.get(id)?.gifts.has(key),
    referredBy: (id) => lockers.get(id)?.refBy ?? null,
    // id joined with by's invite: a Legendary crate for id, and one for by while by has had fewer than cap paid.
    // Returns whether by got one. ponytail: pids are free to make, so the cap is the only farm guard.
    refer(id, by, cap, t = Date.now()) {
      write({ type: "ref", id, by, t });
      write({ type: "crate", id, tier: "legendary", gift: "ref", t });
      if ([...(lockers.get(by)?.gifts ?? [])].filter((g) => g.startsWith("ref:")).length >= cap) return false;
      write({ type: "crate", id: by, tier: "legendary", gift: "ref:" + id, t });
      return true;
    },
    // A keepsake goes to one pid, ever: the first to qualify. Returns whether id got it now.
    keepsake: (id, key, items, t = Date.now()) => !keepsakes.has(key) && (write({ type: "keepsake", id, gift: key, items, t }), true),
    // Opens one crate: { items, frags } or { error }. frags: what the items you already held gave. items is []
    // only when there is nothing it could hold; then nothing is used up.
    open(id, tier, rand = Math.random, t = Date.now()) {
      if (!isTier(tier)) return { error: "no such crate" };
      const l = of(id);
      if (l.crates[tier] < 1) return { error: "no crate to open" };
      const owned = ownedOf(id, l), items = rollCrate(tier, owned, rand);
      const frags = items.reduce((n, it) => n + (owned.has(it) ? FRAGMENTS[ITEMS.get(it).rarity] ?? 0 : 0), 0);
      if (items.length) write(frags ? { type: "open", id, tier, items, frags, t } : { type: "open", id, tier, items, t });
      return { items, frags };
    },
    // Spend fragments on a missing item, anything a crate holds: { item } or { error }.
    craft(id, item, t = Date.now()) {
      if (typeof item !== "string" || !craftable(item)) return { error: "can't be unlocked with fragments" };
      const it = ITEMS.get(item), l = of(id);
      if (ownedOf(id, l).has(item)) return { error: "already yours" };
      const cost = CRAFT_COST[it.rarity];
      if (l.frags < cost) return { error: "not enough fragments" };
      write({ type: "craft", id, item, cost, t });
      return { item };
    },
    // What two people could trade: a's tradable items b lacks (mine), and b's that a lacks (theirs).
    tradeInv(a, b) {
      const la = of(a), lb = of(b), oa = ownedOf(a, la), ob = ownedOf(b, lb);
      return { mine: [...la.owned].filter((it) => tradable(it) && !keeps(a, it) && !ob.has(it)), theirs: [...lb.owned].filter((it) => tradable(it) && !keeps(b, it) && !oa.has(it)) };
    },
    // Offer a trade (from gives `give` and giveFrags, gets `get` and getFrags). counter: the tid of an offer to `from`
    // that this answers (it ends as "countered"). { tid } or { error }. Whether the two are friends is the server's check.
    offer(from, to, { give, get, giveFrags = 0, getFrags = 0 } = {}, counter = null, t = Date.now()) {
      if (from === to) return { error: "you can't trade with yourself" };
      const list = (x) => Array.isArray(x) && x.length <= TRADE_ITEMS && x.every((it) => typeof it === "string") && new Set(x).size === x.length;
      const amount = (n) => Number.isInteger(n) && n >= 0 && n <= MAX_FRAGS;
      if (!list(give) || !list(get) || !amount(giveFrags) || !amount(getFrags)) return { error: "bad trade" };
      if (!give.length && !get.length && !giveFrags && !getFrags) return { error: "a trade needs something in it" };
      const old = counter === null ? null : offers.get(counter);
      if (counter !== null && (!old || old.to !== from || old.from !== to)) return { error: "that offer is gone" };
      const err = check(from, to, give, get, giveFrags, 0);
      if (err) return { error: err };
      if (counter === null && [...offers.values()].filter((o) => o.from === from).length >= OPEN_OFFERS) return { error: "too many open offers" };
      if (old) write({ type: "offerEnd", tid: old.tid, how: "countered", t });
      const tid = `t${++lastTid}`;
      write({ type: "offer", tid, from, to, give, get, giveFrags, getFrags, t });
      return { tid };
    },
    // The recipient answers: { done: offer } or { error }. An offer that can no longer go through (something in it
    // was traded, unlocked or spent since) ends as "void".
    answer(by, tid, accept, t = Date.now()) {
      const o = offers.get(tid);
      if (!o || o.to !== by) return { error: "that offer is gone" };
      if (!accept) return write({ type: "offerEnd", tid, how: "declined", t }), { done: o };
      const err = check(o.from, o.to, o.give, o.get, o.giveFrags, o.getFrags);
      if (err) return write({ type: "offerEnd", tid, how: "void", t }), { error: "that trade can't go through anymore", done: o };
      write({ type: "trade", tid, from: o.from, to: o.to, give: o.give, get: o.get, giveFrags: o.giveFrags, getFrags: o.getFrags, t });
      write({ type: "offerEnd", tid, how: "accepted", t });
      return { done: o };
    },
    // The sender takes an offer back: { done: offer } or { error }.
    cancel(by, tid, t = Date.now()) {
      const o = offers.get(tid);
      if (!o || o.from !== by) return { error: "that offer is gone" };
      write({ type: "offerEnd", tid, how: "cancelled", t });
      return { done: o };
    },
    // Offers waiting: on id's answer (incoming) and on others' (outgoing). Pids; the server shows names.
    offersOf(id) {
      const all = [...offers.values()];
      return { incoming: all.filter((o) => o.to === id), outgoing: all.filter((o) => o.from === id) };
    },
    // XP for a season. firstWin: the day whose first-win bonus this is (see firstWinDone).
    addXp(id, season, xp, { firstWin = null, t = Date.now() } = {}) {
      if (!(xp > 0)) return;
      write(firstWin ? { type: "xp", id, season, xp, firstWin, t } : { type: "xp", id, season, xp, t });
    },
    firstWinDone: (id, day) => lockers.get(id)?.firstWinDay === day,
    // Take pass tier n's reward: { item, frags } or { crate }, or { error }.
    claim(id, season, n, t = Date.now()) {
      const reward = typeof season === "string" && tierOf(season, n);
      if (!reward) return { error: "no such tier" };
      const l = of(id);
      const p = passOf(l, season);
      if (p.claimed.has(n)) return { error: "already claimed" };
      if (p.xp < reward.xp) return { error: "not reached yet" };
      const got = reward.item ? gain(ownedOf(id, l), reward.item) : { crate: reward.crate };
      write({ type: "claim", id, season, tier: n, ...got, t });
      return got;
    },
    // Every reward reached and never claimed in the seasons before this one (claim only takes the current season's):
    // { items, crates }, the new items' ids and the crates' tiers, or null when nothing was left.
    claimRest(id, season, t = Date.now()) {
      const items = [], crates = [];
      let any = false;
      for (const [past, p] of lockers.get(id)?.pass ?? []) {
        if (past >= season) continue;
        for (let n = 1; tierOf(past, n).xp <= p.xp; n++) {
          if (p.claimed.has(n)) continue;
          const got = this.claim(id, past, n, t);
          any = true;
          if (got.crate) crates.push(got.crate); else if (!got.frags) items.push(got.item);
        }
      }
      return any ? { items, crates } : null;
    },
    // Wear a look, a deck, a background and a bomb animation. Anything not owned is dropped back to the default,
    // silently; a field left out keeps what was worn.
    setLook(id, look, cards, bg, bomb) {
      const l = of(id), owned = ownedOf(id, l);
      write({ type: "look", id, look: cleanLook(look ?? l.look, owned), cards: cleanCards(cards ?? l.cards, owned), bg: cleanBg(bg ?? l.bg, owned), bomb: cleanBomb(bomb ?? l.bomb, owned) });
    },
    // What the locker screen shows. pass: XP and claimed tiers in the season asked about.
    get(id, season = null) {
      const l = lockers.get(id);
      const p = season && l?.pass.get(season);
      return { crates: { ...(l?.crates ?? noCrates()) }, owned: [...ownedOf(id, l ?? { owned: new Set() })], frags: l?.frags ?? 0, pass: { season, xp: p?.xp ?? 0, claimed: [...(p?.claimed ?? [])] },
        look: l?.look ?? cleanLook(null), cards: l?.cards ?? cleanCards(null), bg: l?.bg ?? "patio", bomb: l?.bomb ?? "normal", picked: !!l?.look };
    },
    // The deck id plays with (the host's is the table's, for everyone there): its cards map, or null for classic.
    cardsOf(id) {
      const c = typeof id === "string" && lockers.get(id)?.cards;
      return c && Object.values(c).some(Boolean) ? c : null;
    },
    // Whether id may use an item (free ones: everyone).
    has: (id, item) => owns(ownedOf(id, lockers.get(id) ?? { owned: new Set() }), item),
    // The bomb animation id's bombs play with, for everyone at the table ("normal": none of its own).
    bombOf: (id) => (typeof id === "string" && lockers.get(id)?.bomb) || "normal",
    // The background id wears (the table's host's: what "View as host" shows), or null for the default.
    bgOf: (id) => (typeof id === "string" && lockers.get(id)?.bg) || null,
    // The look a seat shows, or null for someone who never picked one (they show the plain default).
    lookOf: (id) => (typeof id === "string" && lockers.get(id)?.look) || null,
  };
}
