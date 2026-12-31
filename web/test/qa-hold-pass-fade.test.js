// QA edge cases for the fading "Hold Pass" notice. Like qa-premove-giveback.test.js, blocks are cut out of
// client/app.js and run against stubs.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { replay } from "../client/motion.js";

const read = (f) => readFileSync(new URL(`../client/${f}`, import.meta.url), "utf8");
const src = read("app.js"), css = read("style.css");
const cut = (from, to) => {
  const a = src.indexOf(from), b = src.indexOf(to, a);
  assert.ok(a >= 0 && b > a, `block cut failed: ${from}`);
  return src.slice(a, b);
};

// notice() on a fake clock. `log` records every change to hidden and every forced layout, in order.
const mkNotice = () => {
  const log = [], classes = new Set(), timers = new Map();
  let now = 0, id = 0, hidden = true;
  const n = {
    classList: { toggle: (k, on) => (on ? classes.add(k) : classes.delete(k)) },
    get hidden() { return hidden; },
    set hidden(v) { hidden = v; log.push(v ? "hide" : "show"); },
    style: { set animation(v) { log.push(v ? "stop" : "play"); } },
    get offsetWidth() { log.push("layout"); return 1; },
  };
  const notice = new Function("$", "setTimeout", "clearTimeout", "replay", `${cut("function notice(", "\n}\n")}\n}; return notice;`)(
    () => n, (fn, ms) => (timers.set(++id, { fn, at: now + ms }), id), (t) => timers.delete(t), replay);
  const to = (t) => {
    now = t;
    for (const [k, x] of timers) if (x.at <= now) timers.delete(k), x.fn();
  };
  return { n, notice, to, log, classes, timers };
};

test("a repeat tap restarts: animation off, laid out, on again, and the old timer cannot hide it early", () => {
  for (const again of [500, 2100, 2299]) { // up, fading, about to go
    const { n, notice, to, log, timers } = mkNotice();
    notice("hold", true);
    to(again);
    log.length = 0;
    notice("hold", true);
    assert.deepEqual(log, ["show", "stop", "layout", "play"]);
    assert.equal(timers.size, 1);
    to(again + 2299);
    assert.equal(n.hidden, false, `still up 2299 ms after a repeat at ${again}`);
    to(again + 2300);
    assert.equal(n.hidden, true);
  }
});

test("a plain notice right after the hold-Pass one drops the fade and lasts the full 5 s", () => {
  const { n, notice, to, classes } = mkNotice();
  notice("hold", true);
  to(2100);
  notice("ranked");
  assert.ok(!classes.has("fades"));
  to(2100 + 4999);
  assert.equal(n.hidden, false);
  to(2100 + 5000);
  assert.equal(n.hidden, true);
});

test("the hold-Pass notice after a plain one hides at its own 2.3 s", () => {
  const { n, notice, to, classes } = mkNotice();
  notice("ranked");
  to(1000);
  notice("hold", true);
  assert.ok(classes.has("fades"));
  to(3300);
  assert.equal(n.hidden, true);
});

test("style.css: the fade ends when app.js hides the notice, and outranks the plain #notice animation", () => {
  const rule = css.match(/#error\.fades, #notice\.fades \{ animation: ([^;]+);/);
  assert.ok(rule, "#notice.fades rule");
  const out = rule[1].match(/toastout ([\d.]+)s \S+ ([\d.]+)s forwards/);
  assert.equal(Math.round((+out[1] + +out[2]) * 1000), 2300);
  assert.equal(+out[2], 2, "fully visible for 2 s");
});

// holdPass() with stubbed window listeners and hold timer.
const mkHold = (turn = 1) => {
  const said = [], on = {}, S = { st: { seat: 0, turn }, premoves: [] };
  let fire = null;
  const holdPass = new Function("S", "notice", "render", "setTimeout", "clearTimeout", "addEventListener", "removeEventListener", "HOLD_PASS_MS", "buzz", "performance",
    `${cut("let holdT = null;", 'screen.addEventListener("contextmenu"')}; return holdPass;`)(
    S, (...a) => said.push(a), () => {}, (fn) => ((fire = fn), 1), () => (fire = null),
    (k, fn) => (on[k] = fn), (k) => delete on[k], 650, () => {}, { now: () => 0 });
  holdPass({ preventDefault() {}, target: { closest: () => ({ style: { setProperty() {} }, classList: { add() {} } }) } });
  return { S, said, up: (type = "pointerup") => on[type]?.({ type }), timeout: () => fire?.() };
};

test("holdPass: a short tap asks for the fading notice and queues nothing", () => {
  const h = mkHold();
  h.up();
  assert.deepEqual(h.said, [["Hold Pass to pass your next turn.", true]]);
  assert.deepEqual(h.S.premoves, []);
});

test("holdPass: the full hold queues a pass and shows no notice, also on release", () => {
  const h = mkHold();
  h.timeout();
  h.up();
  assert.deepEqual(h.S.premoves, ["pass"]);
  assert.deepEqual(h.said, []);
});

test("holdPass: a cancelled pointer shows nothing", () => {
  const h = mkHold();
  h.up("pointercancel");
  assert.deepEqual(h.said, []);
  assert.deepEqual(h.S.premoves, []);
});
