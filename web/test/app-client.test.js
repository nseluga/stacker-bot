// Checks for the iOS app's bundled copy of the client (web/app): where it dials, and that a rules
// change cannot ship without someone deciding whether old phones still work.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync, readdirSync } from "node:fs";
import test from "node:test";
import { CLIENT_VERSION, serverOrigin, wsUrl } from "../client/net.js";

const at = (href) => { const u = new URL(href); return { protocol: u.protocol, origin: u.origin }; };

test("app: a browser tab dials the host that served it; the bundled app dials the live site", () => {
  assert.equal(wsUrl(at("https://stackerbot.org/")), `wss://stackerbot.org/ws?v=${CLIENT_VERSION}`);
  assert.equal(wsUrl(at("http://localhost:8080/#lobby=ABC")), `ws://localhost:8080/ws?v=${CLIENT_VERSION}`);
  assert.equal(wsUrl({ protocol: "capacitor:", origin: "capacitor://localhost" }), `wss://stackerbot.org/ws?v=${CLIENT_VERSION}`);
  assert.equal(serverOrigin(at("http://localhost:8080/")), "http://localhost:8080");
  assert.equal(serverOrigin({ protocol: "capacitor:", origin: "capacitor://localhost" }), "https://stackerbot.org");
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
