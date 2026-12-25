// A page change: the browser takes its picture of the old screen a moment after render() asks for it. A message from the
// server in that moment must not redraw, or the picture is of the new screen, which then flashes up before it fades in
// (the "rattle" on every page change). app.js render(), run here with a browser that waits before it takes the picture.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const src = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
const a = src.indexOf("const DEPTH ="), b = src.indexOf("function draw() {", a);
assert.ok(a >= 0 && b > a, "app.js no longer has DEPTH ... draw");

function app({ transitions = true, calm = false, slow = false } = {}) {
  const log = [], at = { kind: "home", route: {}, now: 0 }, classes = new Set(), S = {}, timers = [];
  let take; // asking again while one is pending makes the browser give up the first and run its change at once
  const document = {
    hidden: false,
    documentElement: { classList: { add: (c) => classes.add(c), remove: (c) => classes.delete(c), toggle: (c, on) => classes[on ? "add" : "delete"](c) }, dataset: {} },
    ...(transitions && { startViewTransition: (f) => { log.push("picture asked for"); take?.(); take = f; return { ready: Promise.resolve() }; } }),
  };
  const render = new Function("S", "document", "matchMedia", "screenKind", "screen", "draw", "drawGate", "arrive", "settle", "route", "setTimeout", "clearTimeout", "homeParts", "NAV", "newSkin", "root", "whenCalm", `${src.slice(a, b)}; return render;`)(
    S, document, () => ({ matches: calm }), () => at.kind, { querySelector: () => null }, () => log.push(`draw ${at.kind}`), () => {}, (_s, way, seen) => { log.push(`arrive ${way}`); if (slow) at.seen = seen; else seen(); }, (_s, dir, way) => log.push(`settle ${dir || way}`), () => at.route, (f, ms) => timers.push([at.now + ms, f]), () => { timers.length = 0; }, () => new Set(), ["locker", "friends", "play", "ranks", "profile"], () => !!at.scene, document.documentElement, (f) => { at.painted = f; });
  return { log, at, S, classes, render, picture: () => { const f = take; take = null; f(); },
    go: (kind, route = {}) => { Object.assign(at, { kind, route }); render(); }, // the address changed
    later: (ms) => { at.now += ms; for (const t of timers.splice(0)) t[0] <= at.now ? t[1]() : timers.push(t); } };
}

test("nothing redraws until the old screen's picture is taken", () => {
  const p = app();
  p.render();
  p.at.kind = "lobby"; p.render();
  p.render(); p.render(); // messages from the server
  assert.deepEqual(p.log, ["draw home", "picture asked for"]);
  p.picture();
  assert.deepEqual(p.log, ["draw home", "picture asked for", "draw lobby", "arrive in"]);
  assert.equal(p.classes.has("leaving"), false);
  p.render(); // and updates draw again from then on
  assert.equal(p.log.at(-1), "draw lobby");
});

test("a second change before the picture is taken lands on the last page asked for", () => {
  const p = app();
  p.render();
  p.at.kind = "lobby"; p.render();
  p.at.kind = "table"; p.render();
  p.picture();
  assert.deepEqual(p.log, ["draw home", "picture asked for", "draw table", "arrive in"]);
  p.render();
  assert.equal(p.log.length, 5, "no second change to a page that is already up");
});

// Out of a page 70 ms after it opened: the second picture was of a page at 1% opacity, and the floor stood empty for 0.2 s.
test("a change while the last page is still fading in waits for it, then goes to the last page asked for", () => {
  const p = app({ slow: true });
  p.render();
  p.go("lobby"); p.picture();
  const n = p.log.length;
  p.go("table"); p.go("home");
  assert.equal(p.log.length, n, "no picture of a page that can't be seen yet");
  p.go("lobby"); // an update of the page that is up still draws
  assert.equal(p.log.at(-1), "draw lobby");
  p.go("home");
  p.at.seen(); p.picture();
  assert.deepEqual(p.log.slice(-3), ["picture asked for", "draw home", "arrive back"]);
  p.at.seen();
  assert.equal(p.log.at(-1), "arrive back", "nothing more to do");
});

// The picture took 0.1 to 0.2 s before anything moved, and the Locker's page hid the bar while it faded.
test("the menu's pages change at once, with no picture, and settle in from the side their tab is on", () => {
  const p = app({ slow: true });
  p.S.tab = "play"; p.render();
  const tab = (t) => { p.S.tab = t; p.go("home"); }, last = () => p.log.slice(-2);
  tab("ranks"); assert.deepEqual(last(), ["draw home", "settle 1"]);
  tab("friends"); assert.deepEqual(last(), ["draw home", "settle -1"], "a quick tap waits for nothing");
  p.go("locker", { locker: true }); assert.deepEqual(last(), ["draw locker", "settle -1"]);
  tab("ranks"); assert.deepEqual(last(), ["draw home", "settle 1"]);
  p.S.board = []; p.go("board", { board: true }); assert.deepEqual(last(), ["draw board", "settle in"], "under the same tab it comes from in front");
  p.S.player = { ask: "Ann" }; p.go("player", { player: "Ann" }); assert.deepEqual(last(), ["draw player", "settle in"]);
  p.go("board", { board: true }); assert.deepEqual(last(), ["draw board", "settle back"]);
  p.render(); assert.equal(p.log.at(-1), "draw board", "an update of the open page moves nothing");
  assert.ok(!p.log.includes("picture asked for"));
});

test("a menu page asked for while home is still fading in opens at once", () => {
  const p = app({ slow: true });
  p.S.tab = "play"; p.go("table"); p.go("home"); p.picture(); // home, not yet to be seen
  p.go("locker", { locker: true });
  assert.deepEqual(p.log.slice(-2), ["draw locker", "settle -1"]);
  const n = p.log.length;
  p.at.seen(); assert.equal(p.log.length, n, "and stays");
});

test("reduced motion and browsers without screen pictures change at once", () => {
  for (const o of [{ calm: true }, { transitions: false }]) {
    const p = app(o);
    p.render(); p.at.kind = "locker"; p.render();
    assert.ok(p.log.includes("draw locker"), JSON.stringify(o));
  }
});

// A page opened before the server has answered was one line of text, which then jumped to full size.
test("the old page stays up until the new one's data is here", () => {
  for (const calm of [false, true]) {
    const p = app({ transitions: false, calm });
    p.render();
    p.go("player", { player: "Marlowe" });
    p.S.player = { ask: "Tabb" }; p.render(); // someone else's answer, and any other message
    assert.deepEqual(p.log, ["draw home"]);
    p.S.player = { ask: "Marlowe" }; p.render();
    assert.equal(p.log[1], "draw player");
  }
});

test("a server that doesn't answer gets the page anyway, after a moment", () => {
  const p = app({ transitions: false });
  p.render(); p.go("board", { board: true });
  p.later(299); assert.equal(p.log.length, 1);
  p.later(1); assert.equal(p.log[1], "draw board");
});

test("leaving while a page waits goes straight to where you tapped", () => {
  const p = app({ transitions: false });
  p.render(); p.go("games", { games: true });
  p.later(100); p.go("lobby");
  assert.deepEqual(p.log, ["draw home", "draw lobby", "arrive in"]);
  p.later(300);
  assert.ok(!p.log.includes("draw games"));
});

// Continue on home: home, one line of text, "Loading the table…", then the table, each for a few frames.
test("home stays up until your seat and its cards are back", () => {
  const p = app({ transitions: false });
  p.render();
  p.later(5000); // the wait counts from the tap, however long you were on home
  p.S.rejoining = true; p.go("wait");
  Object.assign(p.S, { rejoining: false, joined: { code: "VECA" } }); p.go("join", { lobbyCode: "VECA" });
  p.S.lobby = { phase: "hand" }; p.go("table", { lobbyCode: "VECA" });
  assert.deepEqual(p.log, ["draw home"]);
  p.S.st = {}; p.render();
  assert.equal(p.log[1], "draw table");
});

// Results and the table were one screen to render(), so the next deal replaced the results in a single frame.
test("the results are their own screen: they fade in after the last play's moment, and the next deal fades in over them", () => {
  const k = src.indexOf("const resultsUp ="), S = { joined: { code: "VECA" }, lobby: { phase: "handOver" }, over: {}, final: {}, revealAt: 1000 }, at = { now: 1100 };
  assert.ok(k >= 0 && k < a, "app.js no longer has resultsUp before DEPTH");
  const kind = new Function("S", "route", "tableCode", "performance", "HOLD_MS", `${src.slice(k, a)}; return screenKind;`)(S, () => ({ lobbyCode: "VECA" }), () => "VECA", { now: () => at.now }, 1600);
  assert.equal(kind(), "table"); // the last play is still on the table
  at.now = 2700; assert.equal(kind(), "results");
  S.lobby.phase = "matchOver"; assert.equal(kind(), "results");
  S.lobby.phase = "hand"; S.over = null; assert.equal(kind(), "table");
});

test("a loading panel settles into its page instead of being swapped for it", () => {
  const p = app({ transitions: false });
  p.render(); p.go("player", { player: "Marlowe" }); p.later(300);
  assert.deepEqual(p.log, ["draw home", "draw player", "settle in"], "the loading panel");
  p.render(); assert.equal(p.log.at(-1), "draw player", "still waiting: another message fades nothing");
  p.S.player = { ask: "Marlowe" }; p.render();
  assert.deepEqual(p.log.slice(-2), ["draw player", "settle in"], "the page");
  p.render(); assert.equal(p.log.at(-1), "draw player");
});

// Choosing another scene in the Locker was a cut: every colour on the page changed in one frame.
test("another scene on the same page fades, and the page can be used while it does", () => {
  const p = app();
  p.at.scene = true; p.render(); // the first draw is not a change
  assert.deepEqual(p.log, ["draw home"]);
  p.render(); p.render(); // the change, then a message from the server before the picture is taken
  assert.deepEqual(p.log, ["draw home", "picture asked for"]);
  assert.ok(p.classes.has("rescene"));
  p.at.scene = false; p.picture();
  assert.deepEqual(p.log.slice(2), ["draw home"], "no page change: nothing arrives");
  assert.ok(!p.classes.has("rescene") && p.classes.has("held"), "only the old colours are a picture, held until the new ones are painted");
  p.at.painted();
  assert.equal(p.classes.has("held"), false);
  p.at.scene = true; p.go("lobby"); p.picture();
  assert.deepEqual(p.log.slice(3), ["picture asked for", "draw lobby", "arrive in"], "with a page change it is one fade, the page's");
});

test("another scene changes at once with reduced motion, or without screen pictures", () => {
  for (const o of [{ calm: true }, { transitions: false }]) {
    const p = app(o);
    p.render(); p.at.scene = true; p.render();
    assert.deepEqual(p.log, ["draw home", "draw home"]);
  }
});
