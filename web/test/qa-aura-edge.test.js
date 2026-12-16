// QA edge cases for auras: odd looks never throw or fake an aura.
import { test } from "node:test";
import assert from "node:assert/strict";
import { auraOf } from "../client/cosmetics.js";

test("auraOf: odd looks give no aura and never throw", () => {
  for (const l of [undefined, "", {}, [], 0, { hat: "frostcrown" }, { base: "custom", hat: "frostcrownX" }, { base: "custom", glasses: "frostcrown" },
    "constructor", "__proto__", { base: "__proto__", hat: "toString" }, { hat: null }]) {
    const r = auraOf(l);
    // { hat: "frostcrown" } with no base still wears the hat; everything else is none
    assert.equal(r, l && l.hat === "frostcrown" && !l.base ? "frost" : null, JSON.stringify(l));
  }
});

