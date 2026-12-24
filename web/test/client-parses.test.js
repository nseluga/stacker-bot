// Every script the browser loads can be read by it. app.js can't be imported here and the tests that use it run pieces of
// it, so a name declared twice passed them all while the app stayed on its start-up sheet.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { readFileSync, readdirSync } from "node:fs";
import { test } from "node:test";

const dir = new URL("../client/", import.meta.url);

test("every client script parses", () => {
  for (const f of readdirSync(dir).filter((f) => f.endsWith(".js"))) {
    const r = spawnSync(process.execPath, ["--input-type=module", "--check"], { input: readFileSync(new URL(f, dir)) });
    assert.equal(r.status, 0, `${f}: ${r.stderr}`);
  }
});

test("the start-up sheet lifts by itself when the script never runs", () => {
  const css = readFileSync(new URL("motion.css", dir), "utf8"), html = readFileSync(new URL("index.html", dir), "utf8");
  assert.match(html, /<html[^>]* class="boot">/);
  assert.match(css, /html\.boot::before \{[^}]*animation: lift [^}]*forwards/);
  assert.match(css, /@keyframes lift \{ to \{ opacity: 0; \} \}/);
});
