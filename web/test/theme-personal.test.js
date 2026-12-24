// The background ("Theme") is yours alone: a table never shows the host's, there is no header button for it, and the
// in-game settings' Theme row sets your own (saved to your Locker) from the ones you own.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const read = (f) => readFileSync(new URL(`../${f}`, import.meta.url), "utf8");

// catches: the header theme button coming back, on any page.
test("theme: no header button for it", () => {
  const html = read("client/index.html");
  assert.doesNotMatch(html, /id="skin"|skinbtn/);
  for (const f of ["skins.css", "mobile.css", "camera.css"]) assert.doesNotMatch(read(`client/${f}`), /skinbtn/, f);
  assert.doesNotMatch(read("client/app.js"), /\$\("skin"\)/);
});

// catches: a table showing the host's background to everyone again (only "View as host" shows it: host-view.test.js).
test("theme: the lobby carries no background, and the page shows your own", () => {
  const server = read("server/index.js");
  assert.doesNotMatch(server, /\bbg:\s*\(/);
  assert.equal(server.match(/bgOf\(/g)?.length, 1); // hostBg only, never a seat's
  const app = read("client/app.js");
  assert.doesNotMatch(app, /lobby\.bg/);
  assert.match(app, /const ownSkin = \(\) => \{ const bg = myBg\(\)/);
  assert.match(app, /const host = hostSkin\(\), k = host \?\? ownSkin\(\);/);
});

// catches: the settings Theme row calling a function that is gone, or offering backgrounds you don't own.
test("theme: the in-game settings row sets your own background from the ones you own", () => {
  const app = read("client/app.js");
  assert.match(app, /act === "setSkin"\) \{ setBg\(/);
  assert.match(app, /skins: ownedSkins\(\)/);
  assert.doesNotMatch(app, /\bsetSkin\(/);
});
