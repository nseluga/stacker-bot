// Claiming a crate tier on the season pass opens that crate at once, on top of the pass (client/locker.js claimed()),
// instead of a toast that leads to the Locker's Crates tab. Same fake page as qa-toast-5s.test.js.
import assert from "node:assert/strict";
import { register } from "node:module";
import { mock, test } from "node:test";

register("./qa-ui-hooks.mjs", import.meta.url);

function fakeEl(depth = 0) {
  const handlers = {};
  let inner;
  const el = {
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
const byId = new Map(), order = []; // order: the page's children, last = on top
globalThis.document = {
  getElementById: (id) => byId.get(id) ?? null,
  createElement: () => fakeEl(),
  body: { append(el) { byId.set(el.id, el); const i = order.indexOf(el); if (i >= 0) order.splice(i, 1); order.push(el); } },
  querySelector: () => null,
};
globalThis.location = { hash: "" };
globalThis.addEventListener = () => {};
globalThis.dispatchEvent = () => {};
globalThis.matchMedia = () => ({ matches: true });
globalThis.localStorage = { getItem: () => null, setItem() {} };

const { lockerOpen, onLocker, xpNote } = await import("../client/locker.js");
const sent = [];
lockerOpen((m) => sent.push(m), "pid-test");
mock.timers.enable({ apis: ["setTimeout"] });

const lk = (extra) => ({ look: {}, owned: [], bg: "patio", pass: { season: "2026-12", xp: 500, claimed: [] }, cards: null, bomb: null,
  crates: { common: 1, rare: 0, epic: 0, legendary: 0 }, frags: 0, ...extra });

test("claiming a crate tier opens the crate straight away, above the pass, with no toast", () => {
  onLocker(lk());
  xpNote({ xp: 1 }); // makes the pass popup exist, as it does when the player opens the pass
  byId.get("cratenote").click();
  const pass = byId.get("passview");
  assert.equal(pass.hidden, false);
  sent.length = 0;
  onLocker(lk({ crates: { common: 1, rare: 0, epic: 0, legendary: 0 }, claimed: { tier: 1, crate: "common" } }));
  const crate = byId.get("crateview");
  assert.equal(crate.hidden, false, "the crate popup is up");
  assert.equal(crate.dataset.state, "rolling", "and already opening");
  assert.deepEqual(sent.filter((m) => m.type === "openCrate"), [{ type: "openCrate", tier: "common" }]);
  assert.equal(order.at(-1), crate, "it sits above the pass");
  assert.equal(pass.hidden, false, "the pass is still underneath");
  assert.equal(byId.get("cratenote").hidden, true, "no toast leading to the Locker");
  assert.equal(location.hash, "");
});

test("a claimed crate that is not there to open (count 0) falls back to the toast", () => {
  onLocker(lk({ crates: { common: 0, rare: 0, epic: 0, legendary: 0 }, claimed: { tier: 2, crate: "rare" } }));
  assert.equal(byId.get("cratenote").hidden, false);
  assert.match(byId.get("cratenote").innerHTML, /Claimed from your pass/);
});

test("claiming an item tier still shows the item toast and opens no crate", () => {
  const crate = byId.get("crateview");
  crate.hidden = true;
  sent.length = 0;
  onLocker(lk({ claimed: { tier: 2, item: "hat:party" } }));
  assert.equal(crate.hidden, true, "no crate popup");
  assert.deepEqual(sent.filter((m) => m.type === "openCrate"), []);
  assert.equal(byId.get("cratenote").hidden, false);
  assert.match(byId.get("cratenote").innerHTML, /is yours/);
});

test("an unknown crate tier opens nothing and does not throw", () => {
  const crate = byId.get("crateview");
  crate.hidden = true;
  sent.length = 0;
  assert.doesNotThrow(() => onLocker(lk({ claimed: { tier: 1, crate: "mythic" } })));
  assert.equal(crate.hidden, true);
  assert.deepEqual(sent.filter((m) => m.type === "openCrate"), []);
});
