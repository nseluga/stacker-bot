// PR #6 follow-up: prototype-key crate tiers, the "?" help popover, the last-5 move log, the own-turn-only timer bar,
// top-down-only camera, the bot label, and the narrow review order. Edge cases around each change.
import assert from "node:assert/strict";
import { existsSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { register } from "node:module";
import { test } from "node:test";
import { openLocker } from "../server/locker.js";

register("./qa-ui-hooks.mjs", import.meta.url);
const { tableHtml, CAMS, profileHtml } = await import("../client/render.js");
const { helpTip } = await import("../client/help.js");

const read = (f) => readFileSync(new URL(`../client/${f}`, import.meta.url), "utf8");

// ---- server/locker.js ----
const BAD = ["constructor", "__proto__", "toString", "hasOwnProperty", "valueOf", "isPrototypeOf", "", " common", "COMMON", "common ", "win", "second", null, undefined, 0, 1, {}, ["common"], ["rare"]];

test("locker: no non-tier value is accepted by open or grant, and nothing is written", () => {
  const dir = mkdtempSync(join(tmpdir(), "lk-"));
  const file = join(dir, "lockers.jsonl");
  const lk = openLocker(file);
  for (const tier of BAD) {
    assert.deepEqual(lk.open("pid-12345678", tier), { error: "no such crate" }, String(tier));
    assert.ok(!lk.grant("pid-12345678", tier), String(tier));
  }
  assert.deepEqual(lk.get("pid-12345678").crates, { common: 0, rare: 0, epic: 0, legendary: 0 });
  assert.equal(Object.keys(Object.prototype).length, 0, "Object.prototype untouched");
  assert.equal({}.win, undefined);
  assert.ok(!existsSync(file) || readFileSync(file, "utf8").trim() === "", "nothing written");
});

test("locker: a real tier still grants and opens after refused ones", () => {
  const lk = openLocker(join(mkdtempSync(join(tmpdir(), "lk-")), "l.jsonl"));
  lk.grant("pid-12345678", "constructor");
  lk.grant("pid-12345678", "common");
  lk.grant("pid-12345678", "rare");
  assert.deepEqual(lk.get("pid-12345678").crates, { common: 1, rare: 1, epic: 0, legendary: 0 });
  const r = lk.open("pid-12345678", "common", () => 0.5);
  assert.ok(Array.isArray(r.items) && r.items.length === 1);
  assert.equal(lk.get("pid-12345678").crates.common, 0);
});

test("locker: a log that already holds prototype-key crate/open lines replays without NaN, throw or pollution", () => {
  const file = join(mkdtempSync(join(tmpdir(), "lk-")), "l.jsonl");
  const lines = [
    { type: "crate", id: "pid-12345678", tier: "constructor", t: 1 },
    { type: "crate", id: "pid-12345678", tier: "__proto__", t: 2 },
    { type: "open", id: "pid-12345678", tier: "toString", item: "base:doctor", t: 3 },
    { type: "crate", id: "pid-12345678", tier: "win", t: 4 },
  ];
  writeFileSync(file, lines.map((l) => JSON.stringify(l)).join("\n") + "\n");
  const lk = openLocker(file);
  const g = lk.get("pid-12345678");
  assert.deepEqual(g.crates, { common: 1, rare: 0, epic: 0, legendary: 0 }, "an old win crate replays as common");
  assert.ok(!g.owned.includes("base:doctor"), "the refused open's item is not granted");
  assert.equal({}.constructor, Object);
});

// ---- web/models.json ----
test("models.json: the bot label is exactly 'Specialist v1.0', newest first", () => {
  const m = JSON.parse(readFileSync(new URL("../models.json", import.meta.url), "utf8"));
  assert.deepEqual(m.map((x) => x.label), ["Specialist v1.0", "Specialist v0.1"]);
  assert.ok(!/early training/i.test(JSON.stringify(m)));
});

// ---- render.js table ----
const n = 4;
const mk = (turn, moveSecs = 30, historyLen = 0) => ({
  lobby: { code: "ABCD", phase: "hand", host: 0, numPlayers: n, numDecks: 1, target: 6, moveSecs, botWait: "1", rated: false, scores: Array(n).fill(0),
    seats: [{ kind: "human", name: "Me" }, { kind: "bot", name: "B1" }, { kind: "bot", name: "B2" }, { kind: "bot", name: "B3" }].map((s) => ({ connected: true, agent: null, deck: null, ...s })) },
  st: { seat: 0, turn, hand: [5, 7], hands: null, table: null, tableSeat: null, finishOrder: [], passed: Array(n).fill(false), cardsLeft: [2, 13, 13, 13], numDecks: 1,
    history: Array.from({ length: historyLen }, (_, i) => ({ seat: i % n, action: i % 3 === 0 ? "pass" : [i + 4] })), timeLeft: null },
});
const base = { selected: new Set(), canPlay: true, canPass: false, pile: [] };

test("turn bar: only on your own turn, never on a bot's, never ended or untimed", () => {
  const { lobby, st } = mk(0);
  assert.match(tableHtml({ ...base, lobby, st, clockLeft: 20000 }), /id="turnclock"/);
  const bot = mk(2);
  assert.doesNotMatch(tableHtml({ ...base, lobby: bot.lobby, st: bot.st, clockLeft: 20000 }), /turnclock|class="turnbar/);
  assert.doesNotMatch(tableHtml({ ...base, lobby: bot.lobby, st: bot.st, clockLeft: null }), /turnclock/);
  const untimed = mk(0, 0);
  assert.doesNotMatch(tableHtml({ ...base, lobby: untimed.lobby, st: untimed.st, clockLeft: null }), /turnclock/);
  assert.doesNotMatch(tableHtml({ ...base, lobby, st, clockLeft: 5000, ending: 100 }), /turnclock/);
  const none = mk(null);
  assert.doesNotMatch(tableHtml({ ...base, lobby: none.lobby, st: none.st }), /turnclock/);
});

test("turn bar edge: clockLeft beyond total or negative clamps to 0..1; mine class and seconds shown", () => {
  const { lobby, st } = mk(0);
  const hi = tableHtml({ ...base, lobby, st, clockLeft: 999999 });
  assert.match(hi, /--l0:1\.0000/);
  const lo = tableHtml({ ...base, lobby, st, clockLeft: -50 });
  assert.match(lo, /--l0:0\.0000/);
  assert.match(hi, /class="turnbar mine run"/);
  const six = tableHtml({ ...base, lobby, st, clockLeft: 5100 });
  assert.match(six, /<b>6<\/b>/);
  const nul = tableHtml({ ...base, lobby, st, clockLeft: null });
  assert.match(nul, /class="turnbar mine"/); // clock not started yet: bar shown, no run, no seconds
  assert.match(nul, /<b><\/b>/);
});

test("turn bar: auto-pass about to pass for you shows the full gray bar (no mine class, no seconds)", () => {
  const { lobby, st } = mk(0);
  const h = tableHtml({ ...base, lobby, st, clockLeft: 20000, autoPass: true, stuck: true, canPass: true });
  assert.match(h, /class="turnbar"/);
  assert.doesNotMatch(h, /class="turnbar mine/);
  assert.match(h, /<b><\/b>/);
});

// every <ol class="log"> on the screen (the wide side panel and the phone sheet), each as its list of move numbers
const logItems = (h) => h.split('<ol class="log">').slice(1).map((b) => [...b.slice(0, b.indexOf("</ol>")).matchAll(/<li value="(\d+)"/g)].map((m) => +m[1]));

test("recent plays: only the last 5, numbered by their true move number, newest first", () => {
  const { lobby, st } = mk(2, 30, 12);
  const h = tableHtml({ ...base, lobby, st, sheet: "stats" });
  const lists = logItems(h);
  assert.ok(lists.length >= 1);
  for (const l of lists) assert.deepEqual(l, [12, 11, 10, 9, 8]);
});

test("recent plays edge: 0, 1, 5, 6 moves", () => {
  for (const [len, want] of [[0, []], [1, [1]], [5, [5, 4, 3, 2, 1]], [6, [6, 5, 4, 3, 2]]]) {
    const { lobby, st } = mk(2, 30, len);
    const h = tableHtml({ ...base, lobby, st, sheet: "stats" });
    for (const l of logItems(h)) assert.deepEqual(l, want, `len ${len}`);
    if (!len) assert.match(h, /No plays yet/);
  }
});

test("camera: top-down only, the settings sheet has no camera choice", () => {
  assert.deepEqual(CAMS.map((c) => c[0]), [""]);
  const { lobby, st } = mk(0);
  const h = tableHtml({ ...base, lobby, st, sheet: "settings", prefs: { skins: [["", "Patio"]], skin: "", sound: false } });
  assert.doesNotMatch(h, /camera|seated|setCam/i);
  assert.match(h, /Theme/);
  assert.doesNotMatch(read("index.html"), /dataset\.cam|"cam"|\?cam/);
  assert.doesNotMatch(read("app.js"), /setCam/);
});

// ---- help.js ----
test("helpTip: a labelled '?' trigger and a popover with a 'Got it' close, both pointed at the same id; text escaped", () => {
  const [b, p] = helpTip("help-x", `A <b>"title"</b>`, [`one & <i>two</i>`, "three"]);
  assert.match(b, /^<button class="vq" type="button" popovertarget="help-x" aria-label="About a &#60;b&#62;/);
  assert.match(b, />\?<\/button>$/);
  assert.match(p, /^<div id="help-x" class="panel vpop" popover>/);
  assert.match(p, /popovertarget="help-x" popovertargetaction="hide">Got it<\/button><\/div>$/);
  assert.doesNotMatch(p, /<b>|<i>/);
  assert.equal([...p.matchAll(/<p>/g)].length, 2);
  assert.doesNotMatch(b + p, /&#60;b&#62;"/, "quotes encoded");
});

test("helpTip: ids unique across the pages that use them", () => {
  const ids = [];
  for (const f of ["render.js", "review.js", "scenario-editor.js"]) for (const m of read(f).matchAll(/helpTip\("([\w-]+)"/g)) ids.push(m[1]);
  assert.ok(ids.length >= 10, ids.join());
  assert.equal(new Set(ids).size, ids.length, `duplicate help ids: ${ids}`);
});

test("profile: Wins gets a '?' once there are matches; its popover sits outside .pstats; none before any match", () => {
  const prof = (o) => ({ name: "Me", named: true, season: 2, seasonEnds: 1e12, rating: 1100, best: 1100, rank: 1, ranked: 3, rated: { matches: 6, wins: 3 }, played: 6, won: 3, matches: 6, chance: 0.3, recent: [], picks: { moves: 0, best: 0 }, finish: null, streak: 2, ...o });
  const a = profileHtml(prof(), "pid-12345678");
  assert.match(a, /popovertarget="help-wins"/);
  const stats = a.slice(a.indexOf('class="pstats'), a.indexOf("</div>", a.indexOf("Best streak")) + 6);
  assert.doesNotMatch(stats, /class="panel vpop"/);
  assert.match(a, /Even players at the same tables would win about 30%/);
  const none = profileHtml(prof({ played: 0, won: 0, matches: 0, chance: null }), "pid-12345678");
  assert.doesNotMatch(none, /help-wins/);
  const seats = profileHtml(prof({ bot: true, played: 9, matches: 4 }), "pid-12345678");
  assert.match(seats, /Counted per seat: 9 seats over 4 matches/);
});

// ---- css: narrow review order, phone table ----
test("extras.css: narrow review order is controls, bot's view, then the position; wide layout untouched", () => {
  const css = read("extras.css");
  assert.match(css, /\.rv-controls \{ order: 0; \} \.rv-net \{ order: 1; \} \.rv-main > \* \{ order: 2; \}/);
  assert.doesNotMatch(css, /\.rv-net \{ order: 3; \}/);
});

test("review.js: Starting hands is a 4-column header (Player, Strength, Expects, Control) for 4 players, 3 otherwise", () => {
  const js = read("review.js");
  assert.match(js, /<th scope="col">Player<\/th><th scope="col">Strength<\/th><th scope="col">Expects<\/th>\$\{withControl \? `<th scope="col">Control<\/th>` : ""\}/);
  assert.match(js, /data-e="\$\{s\}"/);
});

test("locker client: the crate overlay carries a Close until it opens, dropped on reveal", () => {
  const js = read("locker.js");
  assert.match(js, /Tap the chest to open it\."\}<\/p><div class="actions cvwait"><button type="button" class="btn ghost" data-act="cvClose">Close<\/button>/);
  assert.match(js, /querySelector\("\.cvwait"\)\?\.remove\(\)/);
  // the reveal removes it before anything else, so an error/no-item reply never leaves two Close buttons
  assert.ok(js.indexOf('.cvwait")?.remove()') < js.indexOf("You already own everything"));
});
