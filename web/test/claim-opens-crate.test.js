// Rewards on the Stacker Pass (client/locker.js): one claimed crate opens at once, on top of the pass; an item, or Claim
// all, lists what came. And the crate popup: which crate it shows, and what a crate closed while opening leaves behind. Same fake page as qa-toast-5s.test.js.
import assert from "node:assert/strict";
import { register } from "node:module";
import { beforeEach, mock, test } from "node:test";

register("./qa-ui-hooks.mjs", import.meta.url);

function fakeEl(depth = 0) {
  const handlers = {};
  let inner;
  const el = {
    setAttribute() {}, prepend() {}, insertAdjacentHTML() {}, remove() {}, childNodes: [], get content() { return el; }, // paint() finds nothing to patch
    hidden: false, innerHTML: "", className: "", id: "", style: {}, dataset: {}, children: [],
    addEventListener(type, fn) { (handlers[type] ??= []).push(fn); },
    click(e) { for (const fn of handlers.click ?? []) fn(e ?? { target: el }); },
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
  createElementNS: () => fakeEl(),
  body: { append(el) { byId.set(el.id, el); const i = order.indexOf(el); if (i >= 0) order.splice(i, 1); order.push(el); } },
  querySelector: () => null,
  querySelectorAll: () => order.filter((v) => !v.hidden), // only asked for the popups that are up
};
globalThis.location = { hash: "" };
globalThis.addEventListener = () => {};
const events = [];
globalThis.dispatchEvent = (e) => { events.push(e.type); };
globalThis.matchMedia = () => ({ matches: true });
globalThis.requestAnimationFrame = (fn) => { fn(); };
globalThis.localStorage = { getItem: () => null, setItem() {} };

const { earned, earnedHtml, lockerOpen, onLocker, onLockerClick } = await import("../client/locker.js");
const sent = [], opened = () => sent.filter((m) => m.type === "openCrate").map((m) => m.tier);
lockerOpen((m) => sent.push(m), "pid-test");
mock.timers.enable({ apis: ["setTimeout"] });

const NONE = { common: 0, rare: 0, epic: 0, legendary: 0 };
const lk = (extra) => ({ look: {}, owned: [], bg: "patio", pass: { season: "2026-12", xp: 500, claimed: [] }, cards: null, bomb: null,
  crates: { ...NONE, common: 1 }, frags: 0, ...extra });
const tap = (id, act, data) => byId.get(id).click({ target: { closest: () => ({ dataset: { act, ...data } }) } });
const box = (id) => byId.get(id).firstChild.innerHTML;
const up = (id) => byId.has(id) && !byId.get(id).hidden;
beforeEach(() => { for (const v of byId.values()) v.hidden = true; sent.length = events.length = 0; });

test("claiming one crate tier opens the crate straight away, above the pass, with no toast", () => {
  onLocker(lk());
  onLockerClick("passPop", {});
  assert.ok(up("passview"));
  tap("passview", "pvClaim", { tier: "1" });
  onLocker(lk({ claimed: { tier: 1, crate: "common" } }));
  assert.ok(up("crateview"), "the crate popup is up");
  assert.equal(byId.get("crateview").dataset.state, "rolling", "and already opening");
  assert.deepEqual(opened(), ["common"]);
  assert.equal(order.at(-1), byId.get("crateview"), "it sits above the pass");
  assert.ok(up("passview"), "the pass is still underneath");
  assert.ok(!up("cratenote"), "no toast leading to the Locker");
});

test("a claimed item, or a crate that is not there to open, shows what came and opens nothing", () => {
  onLocker(lk({ crates: NONE, claimed: { tier: 2, crate: "rare" } }));
  assert.match(box("haulview"), /Reward claimed[^]*Rare crate/);
  onLocker(lk({ claimed: { tier: 2, item: "hat:party" } }));
  assert.match(box("haulview"), /Reward claimed[^]*Party hat/i);
  assert.ok(up("haulview") && !up("crateview"));
  assert.deepEqual(opened(), []);
});

test("an unknown crate tier opens nothing and does not throw", () => {
  assert.doesNotThrow(() => onLocker(lk({ claimed: { tier: 1, crate: "mythic" } })));
  assert.ok(!up("crateview") && !up("haulview"));
  assert.deepEqual(opened(), []);
});

// catches: each answer opening its own crate on top of the last, and an answer that never comes hiding the rest
test("Claim all asks for every tier that is ready, waits for the answers, and lists them once", () => {
  onLocker(lk());
  onLockerClick("passPop", {});
  tap("passview", "pvAll");
  tap("passview", "pvAll"); // a second tap while claiming asks for nothing more
  const tiers = sent.filter((m) => m.type === "claimTier").map((m) => m.tier);
  assert.ok(tiers.length > 1);
  assert.equal(new Set(tiers).size, tiers.length, "each tier once");
  onLocker(lk({ claimed: { tier: 1, crate: "common" } }));
  assert.ok(!up("haulview") && !up("crateview"), "still waiting for the rest");
  mock.timers.tick(10_000);
  assert.match(box("haulview"), /Reward claimed/, "what did come is shown after 10 s");
  // catches: an answer later than that being taken for a tier tapped by itself, and spending a crate nobody asked to open
  onLocker(lk({ claimed: { tier: 2, crate: "common" } }));
  onLocker(lk({ claimed: { tier: 3, crate: "common" } }));
  assert.deepEqual(opened(), [], "nothing opens by itself");
  assert.ok(up("haulview") && !up("crateview"));
});

// catches: "Open" still offered on the results for a crate already opened, because an older one like it is waiting
test("the results' crate reads as opened once it is, even with another of its kind left", () => {
  onLocker(lk());
  earned({ matchXp: 50 }, { tier: "epic" });
  onLocker(lk({ crates: { ...NONE, epic: 2 } }));
  assert.match(earnedHtml(), /Epic crate: open it/);
  onLocker(lk({ crates: { ...NONE, epic: 1 }, opened: { tier: "epic", items: ["hat:party"] } }));
  assert.match(earnedHtml(), /Epic crate: opened/);
});

test("the Crates tile shows the best crate you have; with none it says how to get one", () => {
  onLocker(lk({ crates: { ...NONE, common: 3, epic: 1 } }));
  onLockerClick("cratePop", { dataset: {} });
  assert.equal(byId.get("crateview").dataset.tier, "epic");
  onLocker(lk({ crates: NONE }));
  onLockerClick("cratePop", { dataset: {} });
  assert.match(box("crateview"), /No crates right now[^]*Win a match/);
  assert.deepEqual(opened(), []);
});

// catches: an Epic (its result comes seconds after the server takes it) closed while opening still being counted, so
// a second tap answers "no crate to open", and its prize never being named
test("an Epic closed while it opens is off the count at once, and a note says what it held", () => {
  onLocker(lk({ crates: { ...NONE, epic: 1 } }));
  onLockerClick("cratePop", { dataset: {} });
  tap("crateview", "cvTap");
  assert.deepEqual(opened(), ["epic"]);
  assert.ok(events.includes("lockerchange"), "home is redrawn with the new count");
  tap("crateview", "cvClose");
  onLockerClick("cratePop", { dataset: {} });
  assert.match(box("crateview"), /No crates right now/);
  tap("crateview", "cvClose");
  onLocker(lk({ crates: NONE, opened: { tier: "epic", items: ["hat:party"] } }));
  assert.ok(!up("crateview"));
  assert.match(byId.get("cratenote").innerHTML, /Epic crate held <b>Party hat/i);
});

// catches: two taps in a row on "Open next" spending two crates, and the screen moved in the page (which flashes home)
test("a double tap on Open next opens one crate, and the crate screen stays where it is", async () => {
  onLocker(lk({ crates: { ...NONE, common: 3 } }));
  onLockerClick("cratePop", { dataset: {} });
  const append = document.body.append;
  let moved = 0;
  document.body.append = (el) => { moved++; append(el); };
  tap("crateview", "cvAgain");
  tap("crateview", "cvAgain");
  await new Promise(setImmediate);
  document.body.append = append;
  assert.deepEqual(opened(), ["common"]);
  assert.equal(moved, 0);
});

test("a tap beside the crate never loses its prize: closed before the first tap, kept while it opens", () => {
  onLocker(lk());
  onLockerClick("cratePop", { dataset: {} });
  const v = byId.get("crateview"), beside = () => v.click({ target: v });
  assert.ok(up("crateview"));
  v.dataset.state = "rolling"; beside();
  assert.ok(up("crateview"), "still up while it opens");
  v.dataset.state = "closed"; beside();
  assert.ok(!up("crateview"), "an unopened crate can be put away");
});
