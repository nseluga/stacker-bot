// Stacked: your season as seven cards, dealt one at a time (PROTOCOL.md, "Stacked"). The numbers come from the server
// (server/recap.js); this file draws them. Tap for the next card, the left edge for the one before.
import { avatarSvg } from "./avatars.js";
import { bombFx } from "./bombfx.js";
import { cardBackSvg, cardSvg, setCardThemes } from "./cards-svg.js";
import { DEFAULT_LOOK } from "./cosmetics.js";
import { crateArt } from "./crate-art.js";
import { bring, layer, lockerNote, myCards, openCrates, shut } from "./locker.js";
import { esc } from "./render.js";
import * as sfx from "./sfx.js";

const pref = { get: (k) => { try { return localStorage.getItem(k); } catch { return null; } }, set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* ignore */ } } };
const $ = (s, el = document) => el.querySelector(s), $$ = (s, el = document) => [...el.querySelectorAll(s)];
let view = null, host = null, waiting = false; // the open layer; app.js's { send, share, played }; an answer is on its way
let d, mine, code, claimed, deck, at, timers = [], anims = [], onTap = null;
const guest = () => !mine;
const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const later = (ms, f) => (calm() ? f() : timers.push(setTimeout(f, ms)));
const move = (el, frames, opts) => { if (calm()) return null; const a = el.animate(frames, { fill: "backwards", easing: "cubic-bezier(.2, .8, .2, 1)", ...opts }); anims.push(a); return a; };
const n = (x) => x.toLocaleString("en-US");
const nth = (x) => x + (["th", "st", "nd", "rd"][x % 100 > 10 && x % 100 < 14 ? 0 : x % 10] ?? "th");
const s = (x, w, ws = w + "s") => `${n(x)} ${x === 1 ? w : ws}`;
const word = (x) => ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"][x] ?? x;
const cap = (t) => t[0].toUpperCase() + t.slice(1);
const face = (look) => `<span class="k-face">${avatarSvg(look ?? DEFAULT_LOOK)}</span>`;
const deckBack = () => cardBackSvg(d.cards?.[0] ?? null).replace("viewBox=\"0 0 60 84\"", `viewBox="4 4 52 76" preserveAspectRatio="xMidYMid slice"`).replace("card back", "card back full");
const other = (o, as) => (o.bot ? { name: as[0] === "A" ? "A bot" : "the bot", look: "robot" } : guest() ? { name: as } : o);
const who = () => esc(d.name ?? "A player");
const SEASON = () => d.season - 1; // the server counts the preseason
const RANK = { J: "Jack", Q: "Queen", K: "King", A: "Ace" };

function playName(key) {
  const [kind, x] = key.split(":"), r = RANK[x] ?? x;
  return { bomb: "Bombs", single: `Single ${r}s`, pair: `Pair of ${r}s`, triple: `Triple ${r}s`, quad: `Four ${r}s`, run: `Run of ${x}`, doublerun: `Run of ${x} pairs`, triplerun: `Run of ${x} triples` }[kind] ?? "Big run";
}
const tall = (cards) => { const inch = Math.max(1, Math.round((cards * 0.3) / 25.4)); return inch < 12 ? `${inch} in` : `${Math.floor(inch / 12)} ft${inch % 12 ? ` ${inch % 12} in` : ""}`; }; // a playing card is about 0.3 mm

const STYLES = {
  professor: ["Professor", "Professors", "You find the best move more than most.", (t) => [[t.topPct + "%", "best moves"], [n(t.hands), "hands"], [t.wins, "wins"]]],
  runner: ["Runner", "Runners", "Why play one card when five will go?", (t) => [[t.runPct + "%", "of plays are runs"], [t.longest.length, "longest run"], [n(t.hands), "hands"]]],
  bomber: ["Bomber", "Bombers", "If it can go boom, it does.", (t) => [[t.bombs, "bombs"], [n(t.hands), "hands"], [t.wins, "wins"]]],
  closer: ["Closer", "Closers", "Being behind is just the first half.", (t) => [[t.comebacks, "comebacks"], [t.wins, "wins"], [t.matches, "matches"]]],
  host: ["Host", "Hosts", "The table is better with people at it.", (t) => [[t.peopled, "matches with people"], [n(t.hands), "hands"], [t.wins, "wins"]]],
  grinder: ["Grinder", "Grinders", "One more hand. Then one more.", (t) => [[n(t.hands), "hands"], [t.matches, "matches"], [t.wins, "wins"]]],
  allrounder: ["All-Rounder", "All-Rounders", "No weak side to aim at.", (t) => [[t.matches, "matches"], [n(t.hands), "hands"], [t.wins, "wins"]]],
  newcomer: ["Newcomer", "Newcomers", "You took a seat. The season starts here.", (t) => [[t.matches, "matches"], [t.hands, "hands"], [t.longest.length, "longest run"]]],
};
// Its numbers, without the ones that came to nothing.
const trio = (list) => `<div class="k-trio">${list.filter((x) => x && parseFloat(x[0])).map(([b, t]) => `<div><b>${b}</b><span>${t}</span></div>`).join("")}</div>`;

// ---------- the cards: html, and what happens once each is face up ----------
const CARDS = {
  cover: { html: () => `<div class="k-push"></div>${face(d.look)}<div class="k-lead">${who()}</div><div class="k-push"></div><p class="k-lead">${guest() ? "" : "Your "}Season ${SEASON()},</p><div class="k-mid">Stacked</div><div class="k-push"></div>` },

  volume: {
    html: () => { const v = d.volume, h = Math.min(78, Math.max(2, (v.cards * 0.0003 / 2.6) * 78));
      return `<div class="k-big" data-n="${v.hands}" style="font-size:${v.hands > 999 ? 40 : 48}cqw">${n(v.hands)}</div><div class="k-lead"${v.hands > 999 ? ' style="margin-top:7cqw"' : ""}>hands played</div><div class="k-push"></div>
        <div class="k-words"><p class="k-say"><b>${s(v.matches, "match", "matches")}.</b> ${v.day && v.dayHands < v.hands ? `The busiest day was <b>${new Date(v.day + "T12:00").toLocaleDateString("en-US", { month: "long", day: "numeric" })}</b>, with ${s(v.dayHands, "hand")}.` : ""}</p><br>
        <p class="k-say">Stack up the ${n(v.cards)} cards ${guest() ? "they" : "you"} played and the pile stands <b>${tall(v.cards)}</b> tall.</p></div><div class="k-tower" style="--h:${Math.min(h, 52)}cqh"><i>${tall(v.cards)}</i></div>`; },
    run: (el) => { count($(".k-big", el)); move($(".k-tower", el), [{ transform: "scaleY(0)" }, { transform: "none" }], { duration: 1500, delay: 200 }); },
  },

  climb: {
    // A place in the top half leads the card; below that, wins do, and the place is one of the small numbers.
    html: () => { const c = d.climb, high = c.place && c.place <= c.of / 2, you = guest() ? "They" : "You";
      if (!high) {
        const [big, label] = c.wins ? [c.wins, c.wins === 1 ? "match won" : "matches won"] : c.best ? [c.best, "peak rating"] : [d.volume.matches, "matches played"], pile = Math.min(c.wins, 15);
        return `<div class="k-big" data-n="${big}"${big > 999 ? ' style="font-size:40cqw"' : ""}>${n(big)}</div><div class="k-lead">${label}</div><div class="k-push"></div><div class="k-wins" style="--lap:${pile > 1 ? Math.min(-6, 52 / (pile - 1) - 34) : 0}cqw">${cardBackSvg(d.cards?.[0] ?? null).repeat(pile)}</div><div class="k-push"></div>${trio([c.place && [nth(c.place), `of ${c.of} ranked`], c.wins && c.best && [n(c.best), "peak rating"], c.streak > 1 && [c.streak, "wins in a row"]])}`;
      }
      return `<div class="k-big" style="font-size:40cqw">${nth(c.place)}</div><div class="k-lead">of ${c.of} ranked players</div><div class="k-push"></div>${trio([[n(c.best), "peak rating"], c.streak > 1 && [c.streak, "wins in a row"]])}<br><p class="k-say" style="width:58cqw">${c.wins ? `${you} won <b>${s(c.wins, "match", "matches")}</b>.` : ""}</p>
        <div class="k-rungs">${Array.from({ length: c.of }, (_, i) => `<i${i + 1 === c.place ? ' class="on"' : ""}></i>`).join("")}<span style="position:absolute;right:0;top:${((c.place - 1) / Math.max(1, c.of - 1)) * 100}%">${face(d.look)}</span></div>`; },
    run: (el) => { const b = $(".k-big[data-n]", el); if (b) count(b);
      $$(".k-wins .card", el).forEach((c, i) => move(c, [{ transform: "translateY(60px) rotate(12deg)", opacity: 0 }, { transform: "none", opacity: 1 }], { duration: 400, delay: 300 + i * 90 }));
      const m = $(".k-rungs > span", el); if (m) move(m, [{ top: "100%" }, { top: m.style.top }], { duration: 1700, delay: 150, easing: "cubic-bezier(.3, 0, .1, 1)" }); },
  },

  people: {
    html: () => { const { most, rival } = d.people, you = guest() ? "They" : "You", rows = [];
      if (most) { const o = other(most, "A friend"); rows.push(`<div class="k-duo">${face(o.look)}<div><p class="k-say">Most played with</p><div class="k-mid" style="--fit:${64 / Math.max(...o.name.split(" ").map((w) => w.length))}cqw">${esc(o.name)}</div><p class="k-say"><b>${s(most.n, "match", "matches")}</b> at the same table</p></div></div>`); }
      if (rival) { const o = other(rival, "A rival"); rows.push(`<div class="k-duo">${face(o.look)}<div><p class="k-say">Closest rival</p><div class="k-mid" style="--fit:${64 / Math.max(...o.name.split(" ").map((w) => w.length))}cqw">${esc(o.name)}</div><p class="k-say">${rival.up === rival.down ? `Dead even: <b>${rival.up} to ${rival.down}</b>` : `<b>${Math.max(rival.up, rival.down)} to ${Math.min(rival.up, rival.down)}</b>. It could go either way.`}</p></div></div>`); }
      return rows.join("") || `<div class="k-push"></div><div class="k-mid">${you} took on the bots</div><br><p class="k-say">Next season, bring a friend. The table seats eight.</p><div class="k-push"></div>`; },
    run: (el) => $$(".k-duo", el).forEach((r, i) => move(r, [{ transform: "translateY(40px)", opacity: 0 }, { transform: "none", opacity: 1 }], { duration: 550, delay: 150 + i * 450 })),
  },

  signature: {
    html: () => { const g = d.signature, k = g.cards.length, w = Math.min(50, 84 / (1 + (k - 1) * 0.55)), bar = (cls, who, p) => `<div class="k-rate ${cls}"><span>${who}</span><b>${p}%</b><div><i style="--p:${p}%"></i></div></div>`;
      return `<p class="k-say">${guest() ? "Their" : "Your"} signature play</p><div class="k-mid" style="margin-top:1cqh">${playName(g.key)}</div><div class="k-hand" style="--w:${w}cqw;--lap:${-w * 0.45}cqw">${[...g.cards].sort((a, b) => a - b).map((c) => cardSvg(c)).join("")}</div>
        <p class="k-say">When ${guest() ? "they" : "you"} can play it, how often ${guest() ? "they do" : "you do"}:</p>${bar("k-me", guest() ? who() : "You", g.you)}${bar("", "Everyone else", g.them)}`; },
    run: (el) => { $$(".k-hand .card", el).forEach((c, i) => { move(c, [{ transform: "translateY(-70cqh) rotate(-20deg)" }, { transform: "none" }], { duration: 420, delay: 250 + i * 130 }); later(480 + i * 130, sfx.slap); });
      $$(".k-rate i", el).forEach((b, i) => move(b, [{ transform: "scaleX(0)" }, { transform: "none" }], { duration: 900, delay: 700 + i * 250 })); },
  },

  moment: {
    html: () => { const r = other(d.moment.rival, "A rival");
      return `<p class="k-say" style="min-height:0;margin-bottom:2cqh">${guest() ? "Their" : "Your"} best moment</p><div class="k-score"><div class="k-me">${face(d.look)}<span>${guest() ? who() : "You"}</span><b>0</b></div><div class="k-them">${face(r.look)}<span>${esc(r.name)}</span><b>0</b></div></div><div class="k-act"></div><p class="k-say" aria-live="polite"></p>`; },
    run: playMoment,
  },

  style: {
    html: () => { const [name, many, line, stats] = STYLES[d.style.key], ix = `S${SEASON()}<br>♥`;
      return `<div class="k-ix">${ix}</div><div class="k-ix b" aria-hidden="true">${ix}</div>${face(d.look)}<p class="k-say" style="margin-top:1.4cqh">${guest() ? who() + "'s" : "Your"} style</p><div class="k-mid" style="--fit:${150 / name.length}cqw">${name}</div><p class="k-say">${guest() ? "" : line}</p>${trio(stats(d.style))}
        <p class="k-say"><b>${d.style.count === 1 ? `The only ${name}` : `1 of ${d.style.count} ${many}`}</b> this season</p><div class="k-push"></div><div class="k-acts">${guest() ? `<button type="button" data-do="play">Play Stacker</button>` : `<button type="button" data-do="share">Share</button>${d.crate && !claimed ? `<button type="button" class="k-crate" data-do="crate">${crateArt("epic")} Open your Epic crate</button>` : ""}`}</div><p class="k-site">stackerbot.org</p>`; },
    run: (el) => { later(250, () => sfx.fanfare()); move($(".k-mid", el), [{ transform: "scale(1.6)", opacity: 0 }, { transform: "none", opacity: 1 }], { duration: 450, delay: 250 }); },
  },
};

function count(el) {
  const to = +el.dataset.n;
  if (calm() || !to) return;
  const t0 = performance.now(), ms = Math.min(1500, 300 + to * 12);
  const step = (t) => { const p = Math.min(1, Math.max(0, (t - t0) / ms)); el.textContent = n(Math.round(to * (1 - (1 - p) ** 3))); if (p < 1 && el.isConnected) requestAnimationFrame(step); };
  requestAnimationFrame(step);
}

// Best moment. Beat 1: the score, hand by hand, stopping before the last. Beat 2: the table, then the play that won it.
function playMoment(el) {
  const m = d.moment, act = $(".k-act", el), line = $(".k-say[aria-live]", el), you = guest() ? "they" : "you", rival = other(m.rival, "a rival").name;
  const set = ([a, b]) => { $(".k-me b", el).textContent = a; $(".k-them b", el).textContent = b; };
  const won = m.rule !== 7, shown = won ? m.scores.slice(0, -1) : m.scores, last = m.scores.at(-1);
  const pts = [[0, 0], ...shown], top = Math.max(...m.scores.flat(), 1), X = (i) => (i / Math.max(1, pts.length - 1)) * 100, Y = (v) => 96 - (v / top) * 92;
  const path = (k, upto) => pts.slice(0, upto + 1).map((p, i) => `${X(i)},${Y(p[k])}`).join(" ");
  const draw = (upto) => { act.innerHTML = `<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">${[[1, "#b1a698"], [0, "#e3a854"]].map(([k, c]) => `<polyline points="${path(k, upto)}" fill="none" stroke="${c}" stroke-width="5" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/>`).join("")}</svg>`; };
  line.innerHTML = !won ? `<b>${cap(nth(m.place))} of ${m.of}.</b> ${cap(you)} came this close.` : m.down >= 2 ? `<b>${cap(you)} fell ${word(m.down)} behind.</b>` : `<b>${shown.length ? "Neck and neck." : "One hand to settle it."}</b>`;
  const table = () => {
    timers.forEach(clearTimeout); timers = []; onTap = null;
    if (shown.length) set(shown.at(-1));
    const { play } = m, bomb = play.length >= 4 && play.every((c) => c >> 3 === play[0] >> 3);
    act.innerHTML = `<div class="k-tbl"><div class="disc"></div><div class="k-theirs">${m.near ? cardBackSvg(d.cards?.[0] ?? null).repeat(m.near.cards) : ""}</div><div class="k-play"></div></div>`;
    line.innerHTML = m.near ? `Last hand. <b>${esc(cap(rival))} was ${word(m.near.plays)} ${m.near.plays === 1 ? "play" : "plays"} from winning it all.</b>` : `Last hand.`;
    later(1900, () => {
      const p = $(".k-play", el);
      p.innerHTML = [...play].sort((a, b) => a - b).map((c) => cardSvg(c)).join("");
      move(p, [{ transform: "translateY(-120px) scale(2.2) rotate(-8deg)", opacity: 0 }, { transform: "none", opacity: 1 }], { duration: 230, easing: "cubic-bezier(.6, 0, 1, .8)" });
      if (bomb) { sfx.boom(); if (!calm() && ["nuke", "crack"].includes(d.bomb)) bombFx(d.bomb, { ring: $(".k-tbl", el), cards: play }); } else later(200, sfx.slap);
      later(bomb && d.bomb !== "normal" ? 1500 : 450, () => {
        set(last);
        line.innerHTML = `<b>${cap(you)} got there first.</b> ${m.down >= 2 ? `From ${word(m.down)} down to a ${last[0]} to ${last[1]} win.` : `Final score, ${last[0]} to ${last[1]}.`}`;
      });
    });
  };
  if (calm()) { set(shown.at(-1) ?? [0, 0]); draw(pts.length - 1); if (won) table(); return; }
  draw(0);
  const each = Math.min(550, 3600 / Math.max(1, shown.length));
  shown.forEach((sc, i) => later(400 + (i + 1) * each, () => { set(sc); draw(i + 1); sfx.tick(); }));
  if (won) { onTap = table; later(400 + (shown.length + 1) * each + 900, table); }
}

// ---------- the deck ----------
const still = () => { // stop whatever the card on top was doing
  timers.forEach(clearTimeout); timers = []; anims.forEach((a) => a.cancel()); anims = []; onTap = null;
  $$(".bombfx").forEach((x) => x.remove());
  document.documentElement.classList.remove("fx-table-gone", "fx-table-back");
};
function show(i, back = false) {
  still();
  at = i;
  const stack = $(".k-deck", view), old = $(".k-flip", view), key = deck[i], card = document.createElement("div");
  card.className = "k-flip";
  card.innerHTML = `<div class="k-fr k-${key}${key === "climb" && !(d.climb.place && d.climb.place <= d.climb.of / 2) ? " k-low" : ""}">${CARDS[key].html()}</div><div class="k-bk">${deckBack()}</div>`;
  stack.innerHTML = i < deck.length - 1 ? `<div class="k-under">${deckBack()}</div><div class="k-under">${deckBack()}</div>` : "";
  stack.append(card);
  $(".k-pips", view).innerHTML = deck.map((_, k) => `<i${k <= i ? ' class="on"' : ""}></i>`).join("");
  $(".k-skip", view).textContent = i === deck.length - 1 ? "Close" : "Skip";
  const ready = () => CARDS[key].run?.($(".k-fr", card));
  if (calm() || back) return ready();
  if (old) { // the last card is flicked off the top while the next turns over
    stack.append(old); old.style.pointerEvents = "none";
    old.animate([{ transform: "none" }, { transform: "translate(-130%, -8%) rotate(-18deg)" }], { duration: 380, easing: "cubic-bezier(.5, 0, .9, .6)", fill: "forwards" }).onfinish = () => old.remove();
  }
  sfx.flick();
  const turn = { duration: 620, delay: old ? 130 : 500, easing: "cubic-bezier(.4, 0, .2, 1)", fill: "backwards" };
  card.animate([{ transform: "rotateY(180deg)" }, { transform: "rotateY(90deg) scale(1.04)", offset: 0.5 }, { transform: "rotateY(0)" }], turn);
  // The back is hidden by hand once edge-on: Safari's engine ignores backface-visibility here and left it on top.
  $(".k-bk", card).animate([{ opacity: 1, easing: "step-end" }, { opacity: 0, offset: 0.5 }, { opacity: 0 }], turn);
  later(old ? 560 : 930, ready);
}
const next = () => (onTap ? onTap() : at < deck.length - 1 && show(at + 1)), prev = () => at > 0 && show(at - 1, true);

// ---------- opening and closing ----------
const LINK = /^#stacked(?:=(.*))?$/;
const top = () => [...document.querySelectorAll(".crateview:not([hidden])")].at(-1) === view;
function onKey(e) {
  if (!view || !top() || ([" ", "Enter"].includes(e.key) && e.target.closest?.("button"))) return; // those two press the button
  if (e.key === "ArrowLeft") prev(); else if (["ArrowRight", " ", "Enter"].includes(e.key)) next(); else return;
  e.preventDefault();
}
function close(clear = true) { // clear: the address stops pointing here
  if (!view) return;
  still();
  removeEventListener("keydown", onKey);
  shut(view);
  view = null;
  setCardThemes(myCards()); // the cards wore the recap's own deck
  if (clear === true && LINK.test(location.hash)) history.replaceState(null, "", location.pathname + location.search);
  dispatchEvent(new Event("lockerchange")); // app.js redraws, and shows the next popup that waits
}
function onClick(e) {
  if (e.target.closest(".k-skip")) return at === deck.length - 1 ? close() : show(deck.length - 1);
  const b = e.target.closest("[data-do]"), stack = e.target.closest(".k-deck");
  if (b?.dataset.do === "share") return host.share(`My Season ${SEASON()}, Stacked`, code, b);
  if (b?.dataset.do === "crate") return (b.disabled = true), void host.send({ type: "claimStacked" }); // stackedClaimed() has the answer
  if (b?.dataset.do === "play") { if (!host.played()) location.hash = "tutorial"; return close(); } // the address first: closing shows whatever popup waits for home
  if (!stack) return;
  const r = stack.getBoundingClientRect();
  (e.clientX - r.left) / r.width < 0.25 ? prev() : next();
}

const ask = (code) => { waiting = true; host.send({ type: "stacked", ...(code && { code }) }); };
// app.js, on every connection and when the address changes (moved): #stacked is your own recap, #stacked=CODE a shared one.
export function takeStacked(h, moved = false) {
  host = h;
  waiting = false;
  const link = LINK.exec(location.hash)?.[1], open = LINK.test(location.hash);
  if (view && !moved) return; // a new connection under an open recap changes nothing
  if (view) close(!open);
  if (open) ask(link);
}
// Home, on your first visit of a new season: last season's recap opens by itself, once per browser, and nowhere once its crate is taken. p: profile.stacked.
// True while it is on its way or open, so no other popup starts.
export function showStacked(p) {
  if (view || waiting) return true;
  if (!host || !p || p.claimed || pref.get("stackedSeen") === String(p.season) || document.querySelector(".crateview:not([hidden])")) return false;
  ask();
  return true;
}
// The server's answer. free: you are on home, with nothing else going on.
export function onStacked(m, free) {
  const link = LINK.exec(location.hash);
  waiting = false;
  if (view || (!link && !free)) return;
  if (!m.recap) {
    if (!link) return;
    history.replaceState(null, "", location.pathname + location.search);
    return lockerNote(link[1] ? "That recap is not here any more." : "Your recap is not ready yet.");
  }
  ({ recap: d, mine, code, claimed } = m);
  if (mine) pref.set("stackedSeen", String(d.season));
  deck = Object.keys(CARDS).filter((k) => k === "cover" || d[k]);
  view = layer("stacked", onClick, () => close());
  view.firstChild.className = "k-stage";
  Object.assign(view.firstChild, { tabIndex: -1, innerHTML: `<div class="k-top"><div class="k-pips" aria-hidden="true"></div><button type="button" class="k-skip">Skip</button></div><div class="k-deck" aria-live="polite"></div>` });
  view.setAttribute("role", "dialog");
  view.setAttribute("aria-modal", "true");
  view.setAttribute("aria-label", `Season ${SEASON()}, Stacked`);
  addEventListener("keydown", onKey);
  setCardThemes(d.cards);
  bring(view);
  view.firstChild.focus({ preventScroll: true });
  show(0);
}
// The crate button's answer (a `locker` message with stacked): paid now, or it already was.
export function stackedClaimed(paid) {
  close();
  if (paid) openCrates("epic");
}
