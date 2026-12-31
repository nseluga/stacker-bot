// QA edge cases for the premove give-back and the fading illegal-move toast. The logic lives in client/app.js,
// which needs a browser, so blocks are cut out of the source and run against stubs and the real engine.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";
import test from "node:test";

register("./qa-ui-hooks.mjs", import.meta.url);
const { legalPlays } = await import("../engine/moves.js");
const { classify } = await import("../engine/patterns.js");
const { card } = await import("../engine/cards.js");
const { tableHtml } = await import("../client/render.js");

const src = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
const cut = (from, to) => {
  const a = src.indexOf(from), b = src.indexOf(to, a);
  assert.ok(a >= 0 && b > a, `block cut failed: ${from}`);
  return src.slice(a, b);
};
const block = cut("// Legal plays for the selection", "let shown = null;");

const c = (rank, suit = 0) => card(rank, suit);
const pair4 = [c(1, 0), c(1, 1)];
const hand = [c(2, 0), c(3, 1), c(6, 0), c(6, 1), c(10, 0)];
const tableOf = (cards) => ({ cards, pattern: classify(cards, 1, true) });
const mk = (over = {}, st = {}) => {
  const sent = [];
  const S = {
    joined: { code: "ABCD" }, lobby: { handNumber: 1 }, premoves: [], selected: new Set(), error: "", passAll: false, autoPass: false, autoKey: null,
    st: { seat: 0, turn: 0, hand, numDecks: 1, openingCard: null, finishOrder: [], history: [{}], sweep: false, table: tableOf(pair4), ...st },
    ...over,
  };
  const run = new Function("S", "send", "render", "legalPlays", "classify", "setTimeout", `const buzz = () => {}; ${block}; return autoPass;`)(
    S, (m) => sent.push(m), () => {}, legalPlays, classify, () => {});
  return { S, sent, run };
};

test("a queued pass on a live table passes and keeps the rest queued", () => {
  const { S, sent, run } = mk({ premoves: ["pass", [c(10, 0)], "pass"] });
  run();
  assert.deepEqual(sent, [{ type: "move", action: "pass" }]);
  assert.deepEqual(S.premoves, [[c(10, 0)], "pass"]);
  assert.equal(S.error, "");
});

test("a failed head clears queued passes too", () => {
  const { S, sent, run } = mk({ premoves: [[c(2, 0)], "pass", [c(10, 0)]] });
  run();
  assert.deepEqual(sent, []);
  assert.deepEqual(S.premoves, []);
});

test("after the give-back a re-sent state of the same turn sends nothing, auto-pass on", () => {
  const { S, sent, run } = mk({ premoves: [[c(2, 0)], [c(10, 0)]], autoPass: true });
  run();
  run();
  assert.deepEqual(sent, []);
  assert.deepEqual([...S.selected], [c(2, 0)]);
});

test("after the give-back the table view shows every card and no premove row", () => {
  const { S, run } = mk({ premoves: [[c(2, 0)], [c(10, 0)]] });
  const lobby = { code: "ABCD", phase: "hand", host: 0, numPlayers: 4, numDecks: 1, target: 6, moveSecs: 30, botWait: "3-5", rated: false, scores: [0, 0, 0, 0],
    seats: [0, 1, 2, 3].map((i) => ({ kind: "human", name: `p${i}`, connected: true })) };
  const view = () => tableHtml({ lobby, selected: S.selected, premoves: S.premoves, canPlay: false, canPass: false, canPremove: true,
    st: { ...S.st, hands: null, tableSeat: 1, passed: [false, false, false, false], cardsLeft: [5, 5, 5, 5], history: [{ seat: 1, action: pair4 }], timeLeft: null } });
  const shownCards = (html) => [...html.matchAll(/class="cbtn[^"]*"[^>]*data-card="(\d+)"/g)].map((m) => +m[1]);
  assert.equal(shownCards(view()).length, hand.length - 2, "queued cards are out of the hand first");
  run();
  assert.deepEqual(shownCards(view()).sort((a, b) => a - b), [...hand].sort((a, b) => a - b));
  assert.doesNotMatch(view(), /class="pm"/);
});

test("moveError cancels the earlier timer so a repeat gets its full time", () => {
  const cleared = [], S = {};
  let id = 0;
  const moveError = new Function("S", "setTimeout", "clearTimeout", "bar", `const buzz = () => {}; ${block}; return moveError;`)(
    S, () => ++id, (t) => cleared.push(t), () => {});
  moveError("no");
  moveError("no");
  assert.deepEqual(cleared, [undefined, 1]);
});

test("bar(): only a move error gets the fading class", () => {
  const classes = new Set();
  const el = () => ({ hidden: false, textContent: "", classList: { toggle: (k, on) => (on ? classes.add(k) : classes.delete(k)) } });
  const els = { status: el(), error: el() };
  const S = { status: "", error: "x", moveErr: "x" };
  const bar = new Function("S", "$", "onForm", `${cut("function bar() {", "\n}\n")}\n}; return bar;`)(S, (i) => els[i], () => false);
  bar();
  assert.ok(classes.has("fades"));
  S.error = "Not connected to the server. Wait a moment and try again.";
  bar();
  assert.ok(!classes.has("fades"));
});

// The socket's error branch, run as a function of the incoming message.
const onError = new Function("m", "S", "friendly", "moveError", "peekAll", "location", "throwBack",
  `if (false) {\n${cut('} else if (m.type === "error") {\n      S.quick = null', '} else if (m.type === "friends")')}}`);
const errorAfter = (lastAct, message) => {
  const faded = [], S = { lastAct };
  onError({ type: "error", message }, S, (x) => x, (t) => faded.push(t), () => {}, {}, () => {});
  return faded;
};

test("a server move error fades", () => {
  for (const message of ["illegal move", "not your turn"]) assert.deepEqual(errorAfter("move", message), [message]);
});

// Report and emote are sent with net.send, which leaves lastAct at "move" from the last turn.
test("an error that isn't about a move does not fade, even when a move was the last tracked action", () => {
  for (const message of ["wait a few seconds before you report again", "unlock that emote in your Locker first"])
    assert.deepEqual(errorAfter("move", message), [], message);
});

test("notice(): the hold-Pass hint fades and hides at 2.3 s, any other notice stays 5 s", () => {
  const classes = new Set(), timers = [];
  const n = { classList: { toggle: (k, on) => (on ? classes.add(k) : classes.delete(k)) } };
  const notice = new Function("$", "setTimeout", "clearTimeout", "replay", `${cut("function notice(", "\n}\n")}\n}; return notice;`)(
    () => n, (fn, ms) => timers.push({ fn, ms }), () => {}, () => {});
  notice("hold", true);
  assert.ok(classes.has("fades"));
  assert.equal(n.hidden, false);
  assert.equal(timers[0].ms, 2300);
  timers[0].fn();
  assert.equal(n.hidden, true);
  notice("ranked");
  assert.ok(!classes.has("fades"));
  assert.equal(timers[1].ms, 5000);
  assert.match(src, /notice\("Hold Pass to pass your next turn\.", true\)/);
});
