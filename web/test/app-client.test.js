// Checks for the iOS app's bundled copy of the client (web/app): where it dials, and that a rules
// change cannot ship without someone deciding whether old phones still work.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync, readdirSync } from "node:fs";
import test from "node:test";
import { CLIENT_VERSION, newerVersion, serverOrigin, wsUrl } from "../client/net.js";

const at = (href) => { const u = new URL(href); return { protocol: u.protocol, origin: u.origin }; };

test("app: a browser tab dials the host that served it; the bundled app dials the live site", () => {
  assert.equal(wsUrl(at("https://stackerbot.org/")), `wss://stackerbot.org/ws?v=${CLIENT_VERSION}`);
  assert.equal(wsUrl(at("http://localhost:8080/#lobby=ABC")), `ws://localhost:8080/ws?v=${CLIENT_VERSION}`);
  assert.equal(wsUrl({ protocol: "capacitor:", origin: "capacitor://localhost" }), `wss://stackerbot.org/ws?v=${CLIENT_VERSION}`);
  assert.equal(serverOrigin(at("http://localhost:8080/")), "http://localhost:8080");
  assert.equal(serverOrigin({ protocol: "capacitor:", origin: "capacitor://localhost" }), "https://stackerbot.org");
  // The Android app's pages are https://localhost; a dev browser on https://localhost:PORT is still a browser.
  assert.equal(wsUrl(at("https://localhost/")), `wss://stackerbot.org/ws?v=${CLIENT_VERSION}`);
  assert.equal(serverOrigin(at("https://localhost:8443/")), "https://localhost:8443");
});

// Phones run the engine that was inside the app when it was approved. Recorded for CLIENT_VERSION 1.
const ENGINE_HASH = "85698b4b89b0108a"; // CLIENT_VERSION 3: two decks score 3-2-1 (old engines end a 2-deck replay at two out)
test("app: web/engine has not changed since its hash was recorded", () => {
  const dir = new URL("../engine/", import.meta.url);
  const hash = createHash("sha256");
  for (const f of readdirSync(dir).sort()) hash.update(f).update(readFileSync(new URL(f, dir)));
  assert.equal(hash.digest("hex").slice(0, 16), ENGINE_HASH,
    "web/engine changed. Would a phone still running the old engine now offer or refuse the wrong plays? " +
    "If yes, bump CLIENT_VERSION in client/net.js and follow README \"Releasing the app\". Then record the new hash here.");
});

test("newerVersion: the App Store popup shows only for a newer store version", () => {
  assert.equal(newerVersion("1.4", "1.3"), true);
  assert.equal(newerVersion("1.10", "1.9"), true);
  assert.equal(newerVersion("1.4", "1.4"), false);
  assert.equal(newerVersion("1.4", "1.4.0"), false);
  assert.equal(newerVersion("1.3", "1.4"), false);
  assert.equal(newerVersion("2", "1.9.9"), true);
});

test("newerVersion edge cases: padding, leading zeros, junk, missing values never count as newer", async () => {
  assert.equal(newerVersion("1.3.1", "1.3"), true);
  assert.equal(newerVersion("1.3", "1.3.1"), false);
  assert.equal(newerVersion("1.04", "1.4"), false);
  assert.equal(newerVersion("10", "9"), true);
  for (const bad of [undefined, null, "", "abc"]) assert.equal(newerVersion(bad, "1.3"), false, `store ${bad}`);
  assert.equal(newerVersion("1.4", undefined), true); // app.js guards: it never calls with a missing builtin version
});

test("storeUpdateHtml (render.js is browser-only, so read as source): Update link to the App Store closes the gate, Later closes it, version is escaped", () => {
  const src = readFileSync(new URL("../client/render.js", import.meta.url), "utf8");
  const fn = src.slice(src.indexOf("export const storeUpdateHtml"), src.indexOf("export const seasonNameHtml"));
  assert.match(src, /export const APP_STORE = "itms-apps:\/\/apps\.apple\.com\/app\/id6843182837"/);
  assert.match(fn, /\$\{esc\(version\)\}/);
  assert.match(fn, /<a class="btn" href="\$\{STORE_LINK\}" data-act="gateBack">Update<\/a>/);
  assert.match(fn, /btn\("gateBack", "Later"/);
});

test("extras.css: no fixed body::before band over content", () => {
  assert.ok(!/body::before/.test(readFileSync(new URL("../client/extras.css", import.meta.url), "utf8")));
});
