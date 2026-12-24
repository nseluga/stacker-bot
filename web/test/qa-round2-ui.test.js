// QA for round-2 UI fixes: card-count pill (.cnt / .low), move clock inside .handtop, hand-over "Starting hands" slot (#hostr)
// and mountStartingHands, and the CSS rules the desktop / phone layouts rely on. Layout itself is checked in a browser.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";
import { test } from "node:test";

register("./qa-ui-hooks.mjs", import.meta.url);
const { tableHtml, handOverHtml, keepReview } = await import("../client/render.js");
const { mountStartingHands } = await import("../client/review.js");

const css = (f) => readFileSync(new URL(`../client/${f}`, import.meta.url), "utf8");
const mobile = css("mobile.css"), extras = css("extras.css"), camera = css("camera.css");

const lobbyOf = (n, extra = {}) => ({ code: "ABCD", phase: "play", host: 0, numPlayers: n, numDecks: 1, target: 6, moveSecs: 30, botWait: "3-5", rated: false, scores: Array(n).fill(0),
  seats: Array.from({ length: n }, (_, i) => ({ kind: i === 0 ? "human" : "bot", name: i === 0 ? "Host" : `Bot${i}`, connected: true, agent: null })), ...extra });
const stOf = (n, cardsLeft, extra = {}) => ({ seat: 0, turn: 0, hand: ["3c", "4d"], hands: null, table: null, tableSeat: null, finishOrder: [], passed: Array(n).fill(false), cardsLeft, history: [], timeLeft: null, ...extra });
const table = (n, cardsLeft, extra = {}, st = {}) => tableHtml({ lobby: lobbyOf(n), st: stOf(n, cardsLeft, st), selected: new Set(), canPlay: true, canPass: false, ...extra });

// ---- card-count badge ----
test("cnt pill: .low only at 1 or 2 cards; none at 0 / when out", () => {
  const html = table(4, [13, 2, 1, 3]);
  const cnts = [...html.matchAll(/<span class="cnt( low)?" title="(\d+) cards? left"><i class="cb"[^>]*>[\s\S]*?<\/i>(\d+)<\/span>/g)].map((m) => [m[3], !!m[1], m[2]]);
  assert.deepEqual(cnts, [["13", false, "13"], ["2", true, "2"], ["1", true, "1"], ["3", false, "3"]]);
  assert.match(html, /title="1 card left"/, "singular title");
  const out = table(4, [13, 0, 5, 5], {}, { finishOrder: [1] });
  assert.doesNotMatch(out, /class="cnt[^"]*">0</, "a seat that is out shows no 0 badge");
});

test("cnt css: dark pill, readable size, low state, phone override, no old red card chip", () => {
  assert.match(camera, /\.pod \.cnt \{[^}]*border-radius: 999px;[^}]*background: rgb\(18, 18, 24\)/);
  assert.match(camera, /\.pod \.cnt \{[^}]*font: 800 1rem\//);
  assert.match(camera, /\.pod \.cnt\.low \{/);
  assert.match(camera, /@media[^{]*\{[^@]*\.pod \.cnt \{ height: 24px;[^}]*font-size: \.95rem/s, "phone-size pill still >= 15px");
  assert.doesNotMatch(camera, /\.pod \.cnt \{[^}]*width: 20px; height: 28px/);
});

// ---- move clock sits in the row above the hand ----
test("turnbar renders inside .handtop, before premoves and the chat button, not as a tablecol child", () => {
  const html = table(4, [13, 13, 13, 13], { clockLeft: 20000, premoves: [] });
  const ht = html.match(/<div class="handtop">(.*?)<\/div><div class="hand/s);
  assert.ok(ht, "handtop present");
  const i = ht[1].indexOf('class="turnbar'), j = ht[1].indexOf('class="mchat"');
  assert.ok(i >= 0 && j > i, "turnbar then chat button inside handtop");
  assert.equal((html.match(/id="turnclock"/g) ?? []).length, 1);
  assert.doesNotMatch(html.replace(ht[0], ""), /turnclock/, "no second clock outside handtop");
});

test("turnbar absent when not my turn, untimed, or no handtop clock leak; chat button stays", () => {
  assert.doesNotMatch(table(4, [13, 13, 13, 13], {}, { turn: 1 }), /turnclock/);
  const untimed = tableHtml({ lobby: lobbyOf(4, { moveSecs: 0 }), st: stOf(4, [13, 13, 13, 13]), selected: new Set(), canPlay: true, canPass: false });
  assert.doesNotMatch(untimed, /turnclock/);
  assert.match(untimed, /<div class="handtop"><button type="button" data-act="emote" class="mchat"/);
});

test("turnbar with premoves queued: clock, premoves, chat all in handtop in that order", () => {
  const html = table(4, [13, 13, 13, 13], { clockLeft: 10000, premoves: ["pass"], canPremove: true });
  const ht = html.match(/<div class="handtop">(.*?)<\/div><div class="hand/s)[1];
  const a = ht.indexOf("turnbar"), b = ht.indexOf('class="premoves"'), c = ht.indexOf("mchat");
  assert.ok(a >= 0 && b > a && c > b, `${a} ${b} ${c}`);
});

test("css: handtop turnbar is flexible and centered; old tablecol turnbar rules gone", () => {
  assert.match(mobile, /\.handtop \{ display: flex; align-items: center;/);
  assert.match(mobile, /\.handtop > \.turnbar \{[^}]*flex: 1 1 auto; min-width: 0/);
  assert.doesNotMatch(mobile, /\.tablecol > \.turnbar/);
  assert.doesNotMatch(mobile, /\.tablecol:has\(> \.turnbar\)/);
});

test("css: desktop top bar is gated to wide, tall windows only; wordmark first, Exit beside it", () => {
  const m = mobile.match(/@media \(min-width: 961px\) and \(min-height: 501px\) \{(.*?)\n\}/s);
  assert.ok(m, "desktop media block");
  assert.match(m[1], /\.mbrand \{[^}]*order: -1/);
  assert.match(m[1], /\.mbar \{ justify-content: flex-start/);
  assert.match(m[1], /\.mright \{ margin-left: auto/);
  assert.doesNotMatch(mobile.slice(0, mobile.indexOf("@media (min-width: 961px)")), /\.mbrand \{[^}]*order: -1/, "not applied outside the block");
});

// ---- hand-over screen ----
const over = { record: { hands: [["3c"], ["4d"], ["5h"]], numPlayers: 3 }, points: [2, 1, 0], scores: [2, 1, 0], matchWinner: null };
const handOver = (extra = {}, o = over) => handOverHtml({ lobby: { code: "ABCD", target: 6, seats: [0, 1, 2].map((i) => ({ kind: "human", name: `p${i}` })), ready: [], readyNeeded: 1 }, over: o, seat: 0, ...extra });

test("hand over: #hostr slot sits in the panel between standings and the buttons, once, with and without review", () => {
  for (const reviewing of [false, true]) {
    const h = handOver({ reviewing });
    assert.equal((h.match(/id="hostr"/g) ?? []).length, 1);
    const [a, b, c] = [h.indexOf("</table>"), h.indexOf('id="hostr"'), h.indexOf('class="actions start"')];
    assert.ok(a < b && b < c, "order: standings, hostr, actions");
    assert.ok(b < h.indexOf("</section>"), "inside the panel section");
  }
  assert.match(handOver({ reviewing: true }), /<section class="panel" inert>/, "panel is inert only while the phone popup covers it");
  assert.match(handOver({ reviewing: true }), /class="rvscreen"/);
  assert.doesNotMatch(handOver({ reviewing: false }), /rvscreen|inert/);
});

test("match over also carries #hostr and the review buttons", () => {
  const h = handOver({}, { ...over, matchWinner: 0 });
  assert.match(h, /id="hostr"/);
  assert.match(h, /data-act="review"/);
});

// minimal element stub for showTableStrength
const stubEl = () => {
  const cells = new Map();
  const el = { innerHTML: "", querySelector: (sel) => { if (!cells.has(sel)) cells.set(sel, { classList: { toggle() {} }, innerHTML: "", textContent: "" }); return cells.get(sel); } };
  return el;
};
const hands3 = [["3c", "4c"], ["5c", "6c"], ["7c", "8c"]];
const strengthOpts = (extra = {}) => { const calls = []; return { calls, opts: { agents: ["bot-a"], askStrength: async (n, h) => (calls.push(h), { score: 50, points: 1 }), askControl: async () => ({ score: 10 }), names: ["Ann", "Bo", "Cy"], me: 1, ...extra } }; };

test("mountStartingHands: fresh deal -> a row per seat, mine first and marked (you), one strength ask per seat", async () => {
  // CONFIGS[3].handSize rows; use real deal so 'fresh' holds
  const { deal } = await import("../engine/cards.js");
  const hands = deal(3, Math.random, 1).hands;
  const { calls, opts } = strengthOpts();
  const el = stubEl();
  mountStartingHands(el, { ...opts, record: { numPlayers: 3, hands, start: {} } });
  const rows = [...el.innerHTML.matchAll(/<tr( class="me")?><th scope="row">([^<]*)<\/th>/g)].map((m) => [m[2], !!m[1]]);
  assert.deepEqual(rows, [["Bo (you)", true], ["Ann", false], ["Cy", false]]);
  assert.equal(calls.length, 3);
  assert.doesNotMatch(el.innerHTML, /Control/, "control column only for 4 players");
  await new Promise((r) => setTimeout(r, 0));
});

test("mountStartingHands: 4 players adds Control column; missing record.start does not throw", async () => {
  const { deal } = await import("../engine/cards.js");
  const hands = deal(4, Math.random, 1).hands;
  const { opts } = strengthOpts({ names: ["A", "B", "C", "D"], me: 0 });
  const el = stubEl();
  mountStartingHands(el, { ...opts, record: { numPlayers: 4, hands } }); // no .start
  assert.match(el.innerHTML, /<th scope="col">Control<\/th>/);
  await new Promise((r) => setTimeout(r, 0));
});

test("mountStartingHands: blank for a practice position, no agent, or no askStrength; unnamed seat falls back to Seat N", async () => {
  const { deal } = await import("../engine/cards.js");
  const hands = deal(3, Math.random, 1).hands;
  for (const [rec, ex] of [
    [{ numPlayers: 3, hands, start: { table: { cards: [] } } }, {}],
    [{ numPlayers: 3, hands, start: { finishOrder: [1] } }, {}],
    [{ numPlayers: 3, hands: hands.map((h) => h.slice(1)), start: {} }, {}],
    [{ numPlayers: 3, hands, start: {} }, { agents: [] }],
    [{ numPlayers: 3, hands, start: {} }, { askStrength: undefined }],
  ]) {
    const el = stubEl(); el.innerHTML = "stale";
    mountStartingHands(el, { ...strengthOpts(ex).opts, record: rec });
    assert.equal(el.innerHTML, "", JSON.stringify(ex) + JSON.stringify(rec.start));
  }
  const el = stubEl();
  mountStartingHands(el, { ...strengthOpts({ names: [] }).opts, record: { numPlayers: 3, hands, start: {} } });
  assert.match(el.innerHTML, /Seat 0/);
  await new Promise((r) => setTimeout(r, 0));
});

test("review.js: mountReview no longer renders .rv-str; strength table moved out", () => {
  const src = css("review.js");
  assert.doesNotMatch(src, /rv-str"/);
  assert.match(src, /export function mountStartingHands/);
});

test("keepReview: same key keeps the mounted node (no re-ask), a new key remounts", () => {
  let mounts = 0;
  const mk = () => ({ replaceWith(n) { this.replaced = n; } });
  const old = mk(); old.reviewKey = "k1";
  const fresh = mk();
  keepReview(old, fresh, "k1", () => mounts++);
  assert.equal(mounts, 0); assert.equal(fresh.replaced, old);
  const f2 = mk(); keepReview(old, f2, "k2", () => mounts++);
  assert.equal(mounts, 1); assert.equal(f2.reviewKey, "k2");
  const f3 = mk(); keepReview(undefined, f3, "k1", () => mounts++);
  assert.equal(mounts, 2);
});

// ---- review: its own screen at every width (the laptop uses the width) ----
test("css: the review screen is fixed and hides the site header at every width; >=1100 only widens it", () => {
  assert.match(mobile, /\nbody:has\(\.rvscreen:not\(\.out\)\) header\.top, #screen:has\(\.rvscreen:not\(\.out\)\) > \.topmeta \{ opacity: 0; visibility: hidden;/);
  const m = mobile.match(/@media \(min-width: 1100px\) \{(.*?)\n\}/s);
  assert.ok(m);
  assert.doesNotMatch(m[1], /position: static|\.rvbar \{ display: none|overflow: visible|animation: none/);
  assert.match(m[1], /\.rvbody #review \{ max-width: 110rem; \}/);
  assert.match(mobile, /\.rvscreen \{ position: fixed; inset: 0;/, "popup rule kept");
});

// catches: a player's page losing its two columns on a laptop, or phones getting them.
test("css: a player's page sets stats and matches side by side (>=861px only)", () => {
  const m = extras.match(/@media \(min-width: 861px\) \{\n  \.narrow\.profilepage.*?\n\}/s)[0];
  assert.match(m, /\.profilepage \.pgrid \{ display: grid; grid-template-columns: minmax\(0, 1fr\) minmax\(0, 1fr\);/);
  assert.doesNotMatch(extras.replace(m, ""), /\.pgrid \{[^}]*grid-template-columns/, "no columns outside the laptop rule");
});

// catches: the summary under the review screen staying clickable at some width (the review covers it everywhere now).
test("hand over while reviewing: the panel is inert at every width", () => {
  assert.match(handOver({ reviewing: true }), /<section class="panel" inert>/);
});

test("phone hand over: the page is locked to the screen; only the tables between the heading and the buttons may scroll", () => {
  assert.match(mobile, /body:has\(\.overgrid\.reveal\) \{[^}]*height: 100svh;[^}]*overflow: hidden;/);
  assert.match(mobile, /\.overbody \{[^}]*min-height: 0;[^}]*overflow-y: auto;/);
  const h = handOver();
  assert.match(h, /<div class="overhead">.*class="winner".*<\/div>\n<div class="overbody"><table class="standings">.*id="hostr" class="hostr"><\/div><\/div>\n<div class="actions start">/s);
});

// catches: "stackerbot" split mid-word beside the rating stamp, or a long unbroken name running off a phone.
test("hand over title: only a 13+ letter word may break, and it gets the smaller size", () => {
  const title = (name) => handOverHtml({ lobby: { code: "AAAA", target: 10, seats: [name, "b"].map((n) => ({ kind: "human", name: n })) }, over: { points: [1, 0], scores: [1, 0], matchWinner: null }, seat: 1 }).match(/<p class="winner.*?<\/p>/)[0];
  assert.equal(title("stackerbot v0.1"), '<p class="winner">stackerbot v0.1 takes the hand</p>');
  assert.equal(title("Maximilianthe"), '<p class="winner">Maximi\u200blianth\u200be takes the hand</p>');
  assert.ok(title("<b>aaaaaaaaaaaaaaa").includes("&lt;b&gt;"));
});

test("match over edge: seal and rating stamp sit in the fixed heading, never in the scrolling tables; buttons stay outside too", () => {
  const h = handOver({}, { ...over, matchWinner: 1, ratings: { 0: { change: -14, rating: 1486 } }, perfect: [{ seat: 1, moves: 7 }] });
  const [head, rest] = h.split('<div class="overbody">');
  assert.match(head, /class="overhead"><div class="perfseal".*class="elostamp down".*class="winner">p1 wins the match</s);
  assert.doesNotMatch(rest, /perfseal|elostamp/);
  assert.match(rest, /<\/div><\/div>\n<div class="actions start"><button[^>]*data-act="nextHand"/);
});

// catches: Ready or Review ending up inside the scrolling tables (or lost) in the states the happy path skips.
test("hand over edge: watcher, already ready and pending keep one heading, one scroll area, buttons outside it", () => {
  const states = [handOver({ seat: null }), handOver({ pending: "nextHand" }), handOverHtml({ lobby: { ...lobbyOf(4), ready: [0], readyNeeded: 3 }, over, seat: 0 })];
  for (const h of states) {
    for (const c of ['class="overhead"', 'class="overbody"', 'class="actions start"']) assert.equal(h.split(c).length, 2, c);
    const [, tail] = h.split('<div class="actions start">');
    assert.match(tail, /data-act="review"[^]*<\/section>/);
    assert.doesNotMatch(h.slice(h.indexOf('<div class="overgrid')).split('<div class="actions start">')[0], /data-act="(nextHand|review|leave)"/); // Exit sits above, in the top row
  }
});

// catches: the phone title not shrinking for a wide name or tall tables, .tight rows used when the title alone is
// enough, or a table that can't fit anyway (8 players) being left tiny.
test("fitTitle: shrinks the title until it fits, then tightens the rows, else leaves the normal size to scroll", async () => {
  const { fitTitle } = await import("../client/render.js");
  const fit = ({ wideAt = 99, tableH = 0, phone = true }) => { // a title 1em tall over tables that lose 40px when tight, in a 300px panel
    const cls = new Set(), title = { style: { fontSize: "" }, clientWidth: 200, get scrollWidth() { return px() > wideAt ? 201 : 200; } };
    const px = () => parseFloat(title.style.fontSize || "30px");
    const hostr = { getBoundingClientRect: () => ({ bottom: px() + tableH - (cls.has("tight") ? 40 : 0) }) };
    const body = { scrollTop: 0, querySelector: () => hostr, getBoundingClientRect: () => ({ bottom: 300 }) };
    const head = { offsetTop: 0, clientHeight: 50, children: [{ offsetTop: 0, offsetHeight: 50 }], querySelector: () => title, closest: () => ({ classList: { add: (c) => cls.add(c), remove: (c) => cls.delete(c) } }) };
    const old = [globalThis.matchMedia, globalThis.getComputedStyle];
    globalThis.matchMedia = (q) => ({ matches: phone && !q.startsWith("(orientation: landscape)") });
    globalThis.getComputedStyle = () => ({ fontSize: `${px()}px` });
    try { fitTitle({ querySelector: (s) => (s === ".overbody" ? body : head) }); } finally { [globalThis.matchMedia, globalThis.getComputedStyle] = old; }
    return [px(), cls.has("tight")];
  };
  assert.deepEqual(fit({}), [30, false]);
  assert.deepEqual(fit({ wideAt: 20 }), [20, false]);
  assert.deepEqual(fit({ tableH: 280 }), [20, false]);
  assert.deepEqual(fit({ tableH: 320 }), [20, true]);
  assert.deepEqual(fit({ tableH: 500, wideAt: 25 }), [25, false]);
  assert.deepEqual(fit({ tableH: 500, wideAt: 20, phone: false }), [30, false]);
});

// catches: the tables jumping to the top on a redraw (measuring the .tight rows shortens them and clamps the scroll), and
// the title stuck tiny on a phone on its side because the stamp's entry animation inflates the heading's scrollHeight.
test("fitTitle edge: puts the tables' scroll back after measuring; a landing stamp does not shrink a sideways title", async () => {
  const { fitTitle } = await import("../client/render.js");
  const fit = ({ side = false, tableH = 0, scroll = 0, childH = () => 40 }) => {
    const title = { style: { fontSize: "" }, clientWidth: 200, scrollWidth: 200 };
    const px = () => parseFloat(title.style.fontSize || "30px");
    const body = { scrollTop: scroll, querySelector: () => hostr, getBoundingClientRect: () => ({ bottom: 300 }) };
    const hostr = { getBoundingClientRect: () => ({ bottom: px() + tableH - body.scrollTop }) };
    const classList = { add: () => { body.scrollTop = Math.min(body.scrollTop, 10); }, remove: () => {} };
    const head = { offsetTop: 0, clientHeight: 50, scrollHeight: 90, children: [{ offsetTop: 0, get offsetHeight() { return childH(px()); } }], querySelector: () => title, closest: () => ({ classList }) };
    const old = [globalThis.matchMedia, globalThis.getComputedStyle];
    globalThis.matchMedia = (q) => ({ matches: side || !q.startsWith("(orientation: landscape)") });
    globalThis.getComputedStyle = () => ({ fontSize: `${px()}px` });
    try { fitTitle({ querySelector: (s) => (s === ".overbody" ? body : head) }); } finally { [globalThis.matchMedia, globalThis.getComputedStyle] = old; }
    return [px(), body.scrollTop];
  };
  assert.deepEqual(fit({ tableH: 500, scroll: 180 }), [30, 180]);
  assert.deepEqual(fit({ side: true }), [30, 0]);
  assert.deepEqual(fit({ side: true, childH: (px) => px + 20 }), [25, 0]);
});

// catches: the table-code row, pulled up over the header on phones, eating taps on the logo; and the results' tables
// arriving late (review.js still downloading), which resizes the title in front of the player.
test("phone results: taps reach the logo through the table-code row, and review.js loads during the hand", () => {
  assert.match(mobile, /#screen:has\(> \.overgrid\.reveal\) > \.topmeta \{[^}]*pointer-events: none/);
  assert.match(css("app.js"), /\} else if \(st\) \{\s*import\("\.\/review\.js"\)\.catch/);
});
