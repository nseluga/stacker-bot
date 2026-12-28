// Every Locker grid runs from free to legendary.
import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

import { ITEMS, RARITIES, SLOTS } from "../client/cosmetics.js";

register("./qa-ui-hooks.mjs", import.meta.url);
globalThis.location = { hash: "" };
globalThis.dispatchEvent ??= () => {};
const { lockerHtml, onLocker, onLockerClick } = await import("../client/locker.js");

test("every Locker grid is sorted by rarity and keeps all its items", () => {
  onLocker({ type: "locker", day: "2027-02-01", crates: {}, owned: [], frags: 0, pass: { season: "2026-12", xp: 0, claimed: [] }, look: null, cards: null, picked: false });
  const grids = (what) => {
    const all = lockerHtml().split('class="lkgrid').slice(1).map((g) => [...g.matchAll(/data-item="([^"]+)" aria-pressed/g)].map((m) => ITEMS.get(m[1])));
    assert.ok(all.length, what);
    for (const g of all) {
      const ranks = g.map((it) => RARITIES.indexOf(it.rarity));
      assert.deepEqual(ranks, [...ranks].sort((a, b) => a - b), `${what}: ${g.map((it) => it.id)}`);
    }
    return all[0];
  };
  const open = (act, dataset) => onLockerClick(act, { dataset });
  open("lkTab", { tab: "build" });
  for (const slot of SLOTS) {
    open("lkSlot", { slot });
    assert.equal(grids(slot).length, [...ITEMS.values()].filter((it) => it.slot === slot && !it.personal).length, slot);
  }
  for (const [tab, kind] of [["skins", "base"], ["scenes", "bg"], ["emotes", "emote"], ["bombs", "bomb"]]) {
    open("lkTab", { tab });
    assert.equal(grids(tab).length, [...ITEMS.values()].filter((it) => it.kind === kind && !it.personal).length, tab);
  }
});
