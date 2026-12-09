// QA edges for: 2-deck copy tint (cards-svg / skins / how-to), leave-then-create when alone, friend added back,
// iOS emote button CSS. Client view code is DOM-free here; the app.js flows are driven in a real browser.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";
import { after, test } from "node:test";
import WebSocket from "ws";

register("./qa-ui-hooks.mjs", import.meta.url);
const { cardSvg, cardsSvg, CARD_CSS } = await import("../client/cards-svg.js");
const { HOWTO } = await import("../client/render.js");
const { startServer } = await import("../server/index.js");

const read = (f) => readFileSync(new URL(`../client/${f}`, import.meta.url), "utf8");
const skins = read("skins.css"), appJs = read("app.js"), reviewJs = read("review.js"), editorJs = read("scenario-editor.js");
const c = (rank, suit, deck = 1) => rank * 8 + suit * 2 + deck;

test("tint: no bad-copy corner tab anywhere (svg, CSS, skins)", () => {
  for (let id = 0; id < 104; id++) assert.ok(!/class="tab"/.test(cardSvg(id)) && !/class="tab"/.test(cardSvg(id, { small: true })), `card ${id}`);
  assert.ok(!/\.tab\b/.test(CARD_CSS) && !/\.tab\b/.test(skins), "no .tab rule left");
  assert.ok(!/bad-copy g text/.test(CARD_CSS + skins), "no reversed-text rule left");
});

test("tint: every card carries exactly one tint rect and exactly one of good-copy / bad-copy; deck 0 is bad", () => {
  for (let id = 0; id < 104; id++) for (const small of [false, true]) {
    const s = cardSvg(id, { small, selected: id % 3 === 0, dim: id % 5 === 0 });
    assert.equal((s.match(/class="tint"/g) ?? []).length, 1, `card ${id} tint count`);
    assert.equal((s.match(/\bgood-copy\b/g) ?? []).length + (s.match(/\bbad-copy\b/g) ?? []).length, 1, `card ${id} copy class`);
    assert.equal(/\bbad-copy\b/.test(s), id % 2 === 0, `card ${id}: deck bit 0 is the bad copy`);
    // The tint sits above the face and below the index text, so the text stays untinted.
    assert.ok(s.indexOf('class="cf"') < s.indexOf('class="tint"') && s.indexOf('class="tint"') < s.indexOf('class="rk"'), `card ${id} order`);
  }
  assert.ok(cardsSvg([c(6, 3, 0), c(6, 3, 1)]).match(/good-copy/) && cardsSvg([c(6, 3, 0), c(6, 3, 1)]).match(/bad-copy/));
});

test("tint: CSS hidden by default, shown only under .decks2, red for good copy, black for bad, same for both suit colours", () => {
  assert.match(CARD_CSS, /\.card \.tint \{ opacity: 0;/);
  assert.match(CARD_CSS, /\.decks2 \.card \.tint \{ opacity: \.12; \}/);
  assert.match(CARD_CSS, /\.card\.good-copy \.tint \{ fill: #c0392b; \} \.card\.bad-copy \.tint \{ fill: #111; \}/);
  // No suit-keyed or skin-keyed override of the tint.
  assert.ok(!/\.card\.(red|black)[^{]*\.tint/.test(CARD_CSS + skins));
  assert.ok(!/skin[^{]*\.tint/.test(skins), "no skin rewrites the tint");
});

// WCAG contrast of an index colour against the card face under the 12% wash.
const rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const lum = (c3) => { const [r, g, b] = c3.map((v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
const ratio = (a, b) => { const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p); return (x + 0.05) / (y + 0.05); };
const mix = (face, tint, a) => face.map((v, i) => v * (1 - a) + tint[i] * a);
const SK = {
  default: { face: "#ece3d1", red: "#a63a30", black: "#262833" },
  beach: { face: "#fffaf0", red: "#e2483d", black: "#1f3b57" },
  alpine: { face: "#fbf7ee", red: "#b2392e", black: "#1f3a2d" },
  rooftop: { face: "#f7f3ff", red: "#e0217f", black: "#1a1238" },
  notebook: { face: "#fffdf7", red: "#d42f35", black: "#1d1b19" },
};
test("tint: index text keeps its contrast vs the washed face in every skin (still >= 3:1; the table is printed)", () => {
  // The CSS the test relies on really holds these values.
  for (const [skin, v] of Object.entries(SK)) if (skin !== "default") {
    const block = skins.split("\n").filter((l) => l.includes(`data-skin="${skin}"] .card`)).join("\n");
    for (const [ink, h] of Object.entries(v)) if (ink !== "face" && !(skin === "notebook" && ink === "red")) assert.ok(block.toLowerCase().includes(h), `${skin} uses ${h}`);
    if (skin === "notebook") assert.match(skins, /\[data-skin="notebook"\] \{[^}]*--amber: #d42f35/, "notebook red text is var(--amber) = #d42f35");
  }
  const out = [];
  for (const [skin, v] of Object.entries(SK)) for (const tint of ["#c0392b", "#111111"]) for (const ink of ["red", "black"]) {
    const base = ratio(rgb(v[ink]), rgb(v.face)), washed = ratio(rgb(v[ink]), mix(rgb(v.face), rgb(tint), 0.12));
    out.push(`${skin} ${ink} text on ${tint === "#111111" ? "bad(black)" : "good(red)"}: ${base.toFixed(2)} -> ${washed.toFixed(2)}`);
    out.push(washed >= 3 ? "" : `  ^ BELOW 3:1 (finding: legibility judged on screenshots)`);
    assert.ok(washed >= 2.95, `${skin} ${ink} on ${tint}: ${washed.toFixed(2)}`); // floor; beach red on the black wash is 3.00 (was 3.86 unwashed)
  }
  console.log(out.filter(Boolean).join("\n"));
});

test("tint: how-to Card order shows both copies inside a .decks2 wrapper and the text matches the new look", () => {
  const html = HOWTO.find(([t]) => t === "Card order")[1];
  const wrapped = html.match(/<div class="decks2">([\s\S]*?)<\/div><\/figure><\/div>|<div class="decks2">([\s\S]*)$/)[0];
  assert.ok(/good-copy/.test(wrapped) && /bad-copy/.test(wrapped), "both tinted copies inside .decks2");
  assert.equal((wrapped.match(/data-card=/g) ?? []).length, 2);
  // The 1-deck sample row above it is outside .decks2 (no tint).
  const before = html.slice(0, html.indexOf('<div class="decks2">'));
  assert.ok(/<svg/.test(before) && !/decks2/.test(before));
  assert.ok(!/corner|reverse|tab/i.test(html), "old corner-tab wording gone");
  assert.match(html, /light black tint/); assert.match(html, /light red tint/);
});

test("tint: .decks2 is set from the right place in every surface", () => {
  assert.match(appJs, /classList\.toggle\("decks2", .*numDecks : null\) === 2\)/);
  assert.match(reviewJs, /container\.classList\.toggle\("decks2", \(record\.numDecks \?\? CONFIGS\[n\]\.numDecks\) === 2\)/);
  assert.match(editorJs, /container\.classList\.toggle\("decks2", cfg\.numDecks === 2\)/);
});

test("iOS emote css: lobby pins to the top right at -48px, in-hand bottom right of own seat", () => {
  const x = read("extras.css");
  assert.match(x, /\.ios \.lobbygrid \.emotebtn, \.ios \.lobbygrid \.ring\[data-n\] \.emotebtn \{ top: -48px; right: 0; left: auto; translate: none; \}/);
  assert.match(x, /\.ios \.emotebtn \{ top: 94%; right: auto; left: calc\(50% \+ 50px\); translate: 0 -50%; \}/);
});

// ---- server side of the alone-leave flow: the client sends `leave` (or `forfeit`) then create/join on the same socket.
const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
const boot = async () => { const s = await startServer({ botDelayMs: 0, resultsFile: null, gamesFile: null, models: [], rulers: {} }); servers.push(s); return s; };
class Client {
  static async make(server) {
    const k = new Client(); k.msgs = []; k.waiters = [];
    k.ws = new WebSocket(`ws://localhost:${server.port}/ws`);
    k.ws.on("message", (d) => { const m = JSON.parse(d); k.msgs.push(m); k.waiters = k.waiters.filter((w) => !w(m)); });
    await new Promise((r) => k.ws.once("open", r));
    return k;
  }
  send(m) { this.ws.send(JSON.stringify(m)); }
  next(pred, ms = 3000) {
    return new Promise((res, rej) => { const t = setTimeout(() => rej(new Error(`timeout; last ${JSON.stringify(this.msgs.slice(-3))}`)), ms); this.waiters.push((m) => (pred(m) ? (clearTimeout(t), res(m), true) : false)); });
  }
  async ask(m, type) { const r = this.next((x) => x.type === type || x.type === "error"); this.send(m); return r; }
}
const named = async (k, pid, name) => k.ask({ type: "rename", pid, name }, "profile");

test("alone flow (server): leave then create / join on the same socket seats at the new table; the old one is gone", async () => {
  const s = await boot();
  const [a, host] = await Promise.all([Client.make(s), Client.make(s)]);
  await named(a, "pid-aaaaaaaa-1", "Aly"); await named(host, "pid-hhhhhhhh-1", "Hal");
  const j1 = await a.ask({ type: "create", name: "Aly", pid: "pid-aaaaaaaa-1", numPlayers: 4 }, "joined");
  const old = j1.code;
  // leave + create back to back, like the client does
  a.send({ type: "leave" });
  const j2p = a.next((m) => m.type === "joined" || m.type === "error");
  a.send({ type: "create", name: "Aly", pid: "pid-aaaaaaaa-1", numPlayers: 4 });
  const j2 = await j2p;
  assert.equal(j2.type, "joined"); // hosts reopen at their personal code, so the code may repeat: the new table is fresh and has one human
  const peek = await a.ask({ type: "peek", code: old }, "peek");
  assert.equal(peek.lobby.seats.filter((x) => x.kind === "human").length, 1);
  // join by code another table: leave then join
  const h = await host.ask({ type: "create", name: "Hal", pid: "pid-hhhhhhhh-1", numPlayers: 3 }, "joined");
  a.send({ type: "leave" });
  const j3p = a.next((m) => m.type === "joined" || m.type === "error");
  a.send({ type: "join", code: h.code, name: "Aly", pid: "pid-aaaaaaaa-1" });
  assert.equal((await j3p).code, h.code);
  assert.equal((await a.ask({ type: "peek", code: j2.code }, "peek")).lobby, null, "second table closed too");
  assert.equal((await a.ask({ type: "peek", code: old }, "peek")).lobby?.seats.filter((x) => x.kind === "human").length ?? 0, 0, "old code holds no human");
});

test("alone flow (server): forfeit from a socket that is not seated, then create on it", async () => {
  const s = await boot();
  const [a, other] = await Promise.all([Client.make(s), Client.make(s)]);
  await named(a, "pid-aaaaaaaa-2", "Aly");
  const j = await a.ask({ type: "create", name: "Aly", pid: "pid-aaaaaaaa-2", numPlayers: 4 }, "joined");
  // the "other tab": same player, no seat on its socket, holds the saved token
  other.send({ type: "forfeit", code: j.code, token: j.token });
  const sent = other.next((m) => m.type === "joined" || m.type === "error");
  other.send({ type: "create", name: "Aly", pid: "pid-aaaaaaaa-2", numPlayers: 4 });
  const j2 = await sent;
  assert.equal(j2.type, "joined");
  assert.equal((await other.ask({ type: "peek", code: j.code }, "peek")).lobby.seats.filter((x) => x.kind === "human").length, 1, "one human at the (reopened) table, not two");
  assert.ok(a.msgs.some((m) => m.type === "rejoinFailed"), "the old tab is told it lost the seat");
});

test("alone flow (server): a forfeit with another human present leaves them the table and a new host", async () => {
  const s = await boot();
  const [a, b, other] = await Promise.all([Client.make(s), Client.make(s), Client.make(s)]);
  await named(a, "pid-aaaaaaaa-3", "Aly"); await named(b, "pid-bbbbbbbb-3", "Bea");
  const j = await a.ask({ type: "create", name: "Aly", pid: "pid-aaaaaaaa-3", numPlayers: 4 }, "joined");
  await b.ask({ type: "join", code: j.code, name: "Bea", pid: "pid-bbbbbbbb-3" }, "joined");
  other.send({ type: "forfeit", code: j.code, token: j.token });
  await other.next((m) => m.type === "forfeited");
  const p = await other.ask({ type: "peek", code: j.code }, "peek");
  assert.equal(p.lobby.seats.filter((x) => x.kind === "human").length, 1);
  assert.equal(p.lobby.seats[p.lobby.host].name, "Bea");
});
