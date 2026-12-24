// The crate toast (#cratenote, note() in client/locker.js), shown away from home when a crate lands: untapped it goes
// after 5 s; a tap hides it at once and brings up that crate. (XP has no toast: the results screen shows it.)
// locker.js runs in node here against a small fake page, with mock timers standing in for the 5 seconds.
import assert from "node:assert/strict";
import { register } from "node:module";
import { beforeEach, mock, test } from "node:test";

register("./qa-ui-hooks.mjs", import.meta.url);

// A fake element that takes any property and method locker.js reaches for; clicks reach the handlers added to it.
function fakeEl(depth = 0) {
  const handlers = {};
  let inner;
  const el = {
    setAttribute() {}, prepend() {},
    hidden: false, innerHTML: "", className: "", id: "", style: {}, dataset: {}, children: [],
    addEventListener(type, fn) { (handlers[type] ??= []).push(fn); },
    click() { for (const fn of handlers.click ?? []) fn({ target: el }); },
    append(...kids) { el.children.push(...kids); },
    closest: () => null, querySelector: () => (el.depth < 3 ? fakeEl(el.depth + 1) : null), depth, scrollTop: 0, offsetTop: 0, offsetHeight: 0, clientHeight: 0,
    get lastElementChild() { return fakeEl(el.depth + 1); }, querySelectorAll: () => [],
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    get firstChild() { return (inner ??= fakeEl()); },
  };
  return el;
}
const byId = new Map();
globalThis.document = {
  getElementById: (id) => byId.get(id) ?? null,
  createElement: () => fakeEl(),
  createElementNS: () => fakeEl(),
  body: { append(el) { byId.set(el.id, el); } },
  querySelector: () => null,
};
globalThis.location = { hash: "" };
globalThis.addEventListener = () => {};
globalThis.dispatchEvent = () => {};
globalThis.matchMedia = () => ({ matches: true });
globalThis.requestAnimationFrame = (fn) => { fn(); };
globalThis.localStorage = { getItem: () => null, setItem() {} };

const { crateNote, lockerOpen, onLocker } = await import("../client/locker.js");
const toast = () => byId.get("cratenote");
const sent = [];
lockerOpen((m) => sent.push(m), "pid-test");

// enabled once for the file: each note() clears the previous toast's timer, so no test inherits another's clock
mock.timers.enable({ apis: ["setTimeout"] });
beforeEach(() => { location.hash = ""; });

test("crate toast: shown, still up at 4.999 s, gone at 5 s untapped", () => {
  crateNote("rare");
  assert.equal(toast().hidden, false);
  mock.timers.tick(4999);
  assert.equal(toast().hidden, false);
  mock.timers.tick(1);
  assert.equal(toast().hidden, true);
});

test("crate toast: a tap before 5 s hides it and brings up that crate, not the best one, without opening it", () => {
  onLocker({ look: {}, owned: [], bg: "patio", pass: { season: "2026-12", xp: 0, claimed: [] }, cards: null, bomb: null, crates: { common: 1, rare: 0, epic: 1, legendary: 0 } });
  sent.length = 0;
  crateNote("common");
  mock.timers.tick(2000);
  toast().click();
  assert.equal(toast().hidden, true);
  assert.equal(byId.get("crateview").hidden, false);
  assert.equal(byId.get("crateview").dataset.tier, "common");
  assert.deepEqual(sent, [], "the crate waits for its own tap");
});

test("a newer toast restarts the 5 s clock instead of inheriting the old one", () => {
  crateNote("common");
  mock.timers.tick(4000);
  crateNote("rare");
  mock.timers.tick(4000); // 8 s after the first, 4 s after the second
  assert.equal(toast().hidden, false, "the second toast has had only 4 s");
  mock.timers.tick(1000);
  assert.equal(toast().hidden, true);
});
