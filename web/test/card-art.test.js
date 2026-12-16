// Full-art decks: every themed 2 says what its art does (the Locker's inspect view shows it), and a card whose art
// covers the diagonal drops it rather than letting it peek out from behind.
import assert from "node:assert/strict";
import { test } from "node:test";

import { THEMES } from "../client/cosmetics.js";
import { fullFace } from "../client/card-full.js";

test("every themed 2 has a short description, and every description names a card the deck has", () => {
  for (const t of THEMES) {
    for (let s = 0; s < 4; s++) {
      const about = t.about?.[`${s}:2`];
      assert.ok(typeof about === "string" && about.length > 20 && about.length < 140, `${t.key} ${s}:2`);
    }
    for (const ck of Object.keys(t.about ?? {})) assert.ok(t.cards[ck], `${t.key} ${ck} has no card`);
  }
});

test("the diagonal: drawn on most cards, gone where the art covers it, over the art on the Javelin 2", () => {
  const diag = (theme, rank, suit) => fullFace(theme, rank, suit).match(/<path class="dg"[^>]*>/g) ?? [];
  assert.equal(diag("cms", 10, 0).length, 1); // Lifeguard: the line runs behind the ring
  assert.equal(diag("animals", 12, 2).length, 0); // Whale: the sea covers it
  assert.equal(diag("places", 9, 1).length, 0); // Nile: the river covers it
  const jav = fullFace("cms", 12, 1);
  assert.ok(jav.indexOf('class="dg"') > jav.indexOf("fx2-full"), "the Javelin's ground is drawn over the art");
  let kept = 0;
  for (const t of THEMES) for (let s = 0; s < 4; s++) for (let r = 8; r <= 12; r++) kept += diag(t.key, r, s).length;
  assert.equal(kept, 80 - 26 - 10); // mudd's art covers it on 10 cards
});
