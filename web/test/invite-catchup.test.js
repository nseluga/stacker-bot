// app.js is browser-only, so these read it as source (like app-client.test.js does for render.js). The live behaviour was
// driven in a browser; these pin the guards of the invite-screen catch-up in the `profile` reply handler.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const src = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
const line = src.split("\n").find((l) => l.includes('kind: "invite"') && l.includes("m.played"));

test("invite catch-up: only a profile with played 0, no invAsked, no gate, not at a table", () => {
  assert.ok(line, "catch-up line missing from the profile handler");
  for (const g of ["!m.played", '!pref.get("invAsked")', "!S.gate", "!S.joined", "!loadSession()"]) assert.ok(line.includes(g), `guard ${g}`);
  assert.match(line, /pref\.set\("invAsked", "1"\)/);
});

test("invite catch-up: first-visit gate and #ref= link both set invAsked", () => {
  assert.match(src, /pref\.set\("ref", [^;]+; pref\.set\("invAsked", "1"\)/);
  const first = src.split("\n").find((l) => l.startsWith("if (!pref.get(\"pid\") && !pref.get(\"ref\")"));
  assert.match(first, /kind: "invite"[^;]*pref\.set\("invAsked", "1"\)/);
});

test("invite catch-up: the profile reply runs before the gate-clearing name branch and after S.profile is set", () => {
  const a = src.indexOf("S.profile = m;"), b = src.indexOf(line), c = src.indexOf('S.gate?.kind === "name" && m.named');
  assert.ok(a > 0 && a < b && b < c);
});

// Criterion 5: never over the tutorial. S.pending is cleared at the top of onMessage, so it never guards here; a
// `#tutorial` load (profile is asked for on every home route, and #tutorial counts as home) can get the profile reply
// before the tutorial's `joined`. Observed in a browser: the screen opens over the tutorial table.
test("invite catch-up: does not open while the route is #tutorial", () => {
  assert.match(line, /#tutorial/, "guard missing: the screen can open over the tutorial table");
});
