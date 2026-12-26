// Trades between friends (PROTOCOL.md, "Trades"): a popup opened from the Locker's Trades button. Its list shows
// offers waiting on your answer (Accept, Counter, Decline) and yours waiting on theirs (Cancel), and a friend to start
// a new one with. A new offer (or a counter) picks items from both inventories, plus fragments either way. The server
// checks and moves everything; this module only draws what it says. app.js routes `trades`, `tradeInv`, `tradeSent`
// and a `locker` reply's `traded` here.
import { ITEMS, TRADE_ITEMS } from "./cosmetics.js";
import { paint } from "./patch.js";
import { bring, itemIcon, layer, lockerFrags, lockerNote, lockerSend } from "./locker.js";

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
// incoming / outgoing / friends: the server's last `trades`; view: "list" or "compose"; c: the offer being made
// ({ to, give, get, giveFrags, getFrags, counter }); inv: what the two of you could trade (`tradeInv`); seen: offer ids
// already announced; loaded: a `trades` has come since the page loaded.
const T = { incoming: [], outgoing: [], friends: [], view: "list", c: null, inv: null, seen: new Set(), loaded: false, sending: false, el: null, answered: null, ids: "", moved: -1e9 };

// Offers waiting on your answer: the count on the Locker's Trades button, and part of the Locker tab's.
export const tradeBadge = () => T.incoming.length;

function overlay() {
  if (T.el) return T.el;
  const v = layer("tradeview", (e) => {
    const b = e.target.closest("[data-act]");
    if (b) act(b.dataset.act, b);
  });
  v.firstChild.className = "cvbox trbox";
  // The fragment boxes update the offer as you type (paint leaves the focused box alone).
  v.addEventListener("input", (e) => {
    if (!T.c || !e.target.matches("[data-frags]")) return;
    T.c[e.target.dataset.frags] = Math.max(0, Math.floor(Number(e.target.value) || 0));
    draw();
  });
  return (T.el = v);
}
const draw = () => { if (T.el && !T.el.hidden) paint(T.el.firstChild, T.view === "compose" ? composeHtml() : listHtml(), T.view === "compose" ? `to ${T.c.to} ${T.c.counter}` : "list"); };
export function openTrades() {
  const v = overlay();
  bring(v);
  if (T.view === "compose" && !T.c) T.view = "list";
  draw();
  lockerSend({ type: "trades" }); // fresh
}

// ---------- drawing ----------
const mini = (id) => { const it = ITEMS.get(id); return it ? `<span class="trmini r-${it.rarity}" title="${esc(it.name)}"><span class="lkic">${itemIcon(id)}</span></span>` : ""; };
const fragsTag = (n) => (n ? `<span class="trfrags">+${n} fragment${n === 1 ? "" : "s"}</span>` : "");
const side = (label, items, frags) => `<div class="trside"><span class="aside">${label}</span><div class="trminis">${items.map(mini).join("") + fragsTag(frags) || `<span class="aside">nothing</span>`}</div></div>`;
function offerHtml(o, incoming) {
  // o.from gives o.give and o.giveFrags. Incoming: that is what you get.
  const get = incoming ? side("You get", o.give, o.giveFrags) : side("You get", o.get, o.getFrags);
  const give = incoming ? side("You give", o.get, o.getFrags) : side("You give", o.give, o.giveFrags);
  const btns = incoming
    ? `<button type="button" class="btn" data-act="trAccept" data-tid="${esc(o.tid)}">Accept</button><button type="button" class="btn ghost" data-act="trCounter" data-tid="${esc(o.tid)}">Counter</button><button type="button" class="btn ghost" data-act="trDecline" data-tid="${esc(o.tid)}">Decline</button>`
    : `<button type="button" class="btn ghost" data-act="trCancel" data-tid="${esc(o.tid)}">Cancel</button>`;
  return `<div class="troffer"><b class="trwho">${incoming ? `From ${esc(o.from)}` : `To ${esc(o.to)} · waiting`}</b>${get}${give}<div class="actions start">${btns}</div></div>`;
}
function listHtml() {
  const friends = T.friends.length
    ? `<div class="trfriends">${T.friends.map((n) => `<button type="button" class="btn ghost chipbtn" data-act="trNew" data-name="${esc(n)}">${esc(n)}</button>`).join("")}</div>`
    : `<p class="aside">Add friends (the Friends tab) to trade with them.</p>`;
  return `<div class="trhd"><h2>Trades</h2><button type="button" class="xbtn" data-act="trClose" aria-label="Close">✕</button></div>
${T.incoming.length ? `<h3>Waiting on you</h3>${T.incoming.map((o) => offerHtml(o, true)).join("")}` : ""}
<h3>New trade</h3><p class="aside">Pick a friend, then items from both your Lockers and any fragments.</p>${friends}
${T.outgoing.length ? `<h3>Your offers</h3>${T.outgoing.map((o) => offerHtml(o, false)).join("")}` : ""}
${!T.loaded ? `<p class="aside">Loading…</p>` : ""}`;
}
const pick = (id, on, actName) => { const it = ITEMS.get(id); return it ? `<button type="button" class="lktile trtile r-${it.rarity}${on ? " on" : ""}" data-act="${actName}" data-item="${esc(id)}" aria-pressed="${on}"><span class="lkic">${itemIcon(id)}</span><span class="lkname">${esc(it.name)}</span></button>` : ""; };
const canSend = () => !!T.c && !T.sending && (T.c.give.length || T.c.get.length || T.c.giveFrags || T.c.getFrags) && T.c.giveFrags <= lockerFrags();
function composeHtml() {
  const c = T.c, inv = T.inv;
  const head = `<div class="trhd"><button type="button" class="backlink" data-act="trBack"><span aria-hidden="true">‹</span>Trades</button><h2>${c.counter ? "Counter" : "Trade with"} ${esc(c.to)}</h2><button type="button" class="xbtn" data-act="trClose" aria-label="Close">✕</button></div>`;
  if (!inv) return `${head}<p class="aside">Loading…</p>`;
  const grid = (ids, chosen, actName, none) => (ids.length ? `<div class="lkgrid small trgrid">${ids.map((id) => pick(id, chosen.includes(id), actName)).join("")}</div>` : `<p class="aside">${none}</p>`);
  const full = (list) => (list.length >= TRADE_ITEMS ? ` <span class="aside">(${TRADE_ITEMS} at most)</span>` : "");
  return `${head}
<div class="trsum">${side("You give", c.give, c.giveFrags)}${side("You get", c.get, c.getFrags)}</div>
<div class="trfragrow"><label class="field"><span>Fragments you add (you have ${lockerFrags()})</span><input type="number" min="0" max="${lockerFrags()}" step="1" inputmode="numeric" data-frags="giveFrags" value="${c.giveFrags || ""}" placeholder="0"></label>
<label class="field"><span>Fragments you ask for</span><input type="number" min="0" step="1" inputmode="numeric" data-frags="getFrags" value="${c.getFrags || ""}" placeholder="0"></label></div>
<h3>Your items${full(c.give)}</h3>${grid(inv.mine, c.give, "trGive", `Nothing of yours that ${esc(c.to)} doesn't have.`)}
<h3>${esc(c.to)}'s items${full(c.get)}</h3>${grid(inv.theirs, c.get, "trGet", `${esc(c.to)} has nothing you don't.`)}
<div class="actions"><button type="button" class="btn" data-act="trSend"${canSend() ? "" : " disabled"}>${c.counter ? "Send counter-offer" : "Send offer"}</button></div>`;
}

// ---------- taps ----------
const toggle = (list, id) => (list.includes(id) ? list.splice(list.indexOf(id), 1) : list.length < TRADE_ITEMS && list.push(id));
// An offer has just come or gone, so another one's buttons may have slid under the finger: a tap now was meant for the last.
// Each tap ignored starts the wait again, so a run of taps answers one offer.
function repeatTap(tid) {
  const now = performance.now();
  if (T.answered === tid || now - T.moved < 700) { T.moved = now; return true; }
  T.answered = tid; clearTimeout(T.unlock); T.unlock = setTimeout(() => (T.answered = null), 1500);
  return false;
}
function act(a, el) {
  const tid = el.dataset.tid;
  if (a === "trClose") T.el.hidden = true;
  else if (a === "trBack") { T.view = "list"; T.c = null; }
  else if (a === "trNew") startOffer({ to: el.dataset.name, give: [], get: [], giveFrags: 0, getFrags: 0, counter: null });
  else if (a === "trCounter") {
    // The same trade the other way round, to change: what they asked of you is what you give.
    const o = T.incoming.find((x) => x.tid === tid);
    if (o) startOffer({ to: o.from, give: [...o.get], get: [...o.give], giveFrags: o.getFrags, getFrags: o.giveFrags, counter: o.tid });
  } else if (a === "trGive") toggle(T.c.give, el.dataset.item);
  else if (a === "trGet") toggle(T.c.get, el.dataset.item);
  else if (a === "trSend") {
    if (!canSend()) return;
    const c = T.c;
    T.sending = true;
    setTimeout(() => { if (T.sending) { T.sending = false; draw(); } }, 5000); // an error reply comes to app.js, not here
    lockerSend({ type: "offerTrade", to: c.to, give: c.give, get: c.get, giveFrags: c.giveFrags, getFrags: c.getFrags, ...(c.counter ? { counter: c.counter } : {}) });
  } else if (a === "trAccept" || a === "trDecline") {
    if (!repeatTap(tid)) lockerSend({ type: "answerTrade", tid, accept: a === "trAccept" });
  } else if (a === "trCancel") { if (!repeatTap(tid)) lockerSend({ type: "cancelTrade", tid }); }
  else return;
  draw();
}
function startOffer(c) {
  T.c = c; T.inv = null; T.view = "compose"; T.sending = false;
  lockerSend({ type: "tradeInv", name: c.to });
}

// ---------- server messages ----------
export function onTrades(m) {
  const fresh = (m.incoming ?? []).filter((o) => !T.seen.has(o.tid));
  const ids = [...(m.incoming ?? []), ...(m.outgoing ?? [])].map((o) => o.tid).join();
  if (T.loaded && ids !== T.ids) T.moved = performance.now();
  T.ids = ids;
  T.incoming = m.incoming ?? []; T.outgoing = m.outgoing ?? []; T.friends = m.friends ?? [];
  for (const o of T.incoming) T.seen.add(o.tid);
  // A new offer while you're on: a toast (none for the ones already waiting when the page loaded).
  if (T.loaded && fresh.length && !(T.el && !T.el.hidden)) lockerNote(`<span><b>${esc(fresh[0].from)}</b> sent you a trade offer. Tap to see it.</span>`, openTrades);
  T.loaded = true;
  if (T.view === "compose" && T.c?.counter && !T.incoming.some((o) => o.tid === T.c.counter)) { T.view = "list"; T.c = null; } // what you were countering is gone
  draw();
}
export function onTradeInv(m) {
  if (!T.c || m.name?.toLowerCase() !== T.c.to.toLowerCase()) return;
  T.inv = m;
  T.c.to = m.name;
  T.c.give = T.c.give.filter((id) => m.mine.includes(id));
  T.c.get = T.c.get.filter((id) => m.theirs.includes(id));
  draw();
}
export function onTradeSent(m) {
  T.sending = false; T.view = "list"; T.c = null;
  draw();
  lockerNote(`<span>Offer sent to <b>${esc(m.to)}</b>. You'll see it here when they answer.</span>`, openTrades);
}
// A trade of yours went through (a `locker` message's `traded`).
export function onTraded(t) {
  const got = t.got.map((id) => ITEMS.get(id)?.name).filter(Boolean);
  const what = [...got, ...(t.gotFrags ? [`${t.gotFrags} fragments`] : [])].join(", ") || "nothing";
  lockerNote(`<span><b>Trade done</b> with ${esc(t.with)}: you got ${esc(what)}.</span>`, () => { location.hash = "#locker"; });
}
