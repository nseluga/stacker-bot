// The 3D crate's library is served to be kept (its name carries the version); the app's own files are not.
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { request } from "node:http";
import { test } from "node:test";
import { startServer } from "../server/index.js";

test("server: /vendor/ files are cached for good, client files are not", async (t) => {
  const s = await startServer({ port: 0, resultsFile: null });
  t.after(() => s.close());
  const lib = /"\.(\/vendor\/[^"]+)"/.exec(readFileSync(new URL("../client/chest3d.js", import.meta.url), "utf8"))[1];
  assert.ok(existsSync(new URL("../client" + lib, import.meta.url)));
  const get = (p) => fetch(`http://localhost:${s.port}${p}`);
  const r = await get(lib);
  assert.equal(r.status, 200);
  assert.match(r.headers.get("cache-control"), /immutable/);
  assert.equal((await get("/crate3d.js")).headers.get("cache-control"), null);
  const gone = await get("/vendor/nope.js");
  assert.equal(gone.status, 404);
  assert.equal(gone.headers.get("cache-control"), null);
  // fetch tidies ".." away, so ask by hand: a path that leaves vendor/ is not a vendor file.
  const out = await new Promise((ok, no) => request({ port: s.port, path: "/vendor/..%2findex.html" }, (x) => { x.resume(); ok(x); }).on("error", no).end());
  assert.equal(out.headers["cache-control"], undefined);
});

// catches: the flat crate painted as a stand-in while the 3D one loads, a crate left invisible when 3D fails, or an
// opened crate still hidden. Node has no canvas, so the 3D chest always fails to mount here: the no-3D phone's path.
test("client: a crate waiting for its 3D code shows nothing, and falls back to the flat one if 3D fails", async () => {
  const { loadCrate, openCrate, showCrate } = await import("../client/crate3d.js");
  const box = () => { const c = new Set(); return { innerHTML: "", isConnected: true, closest: () => null, classList: { add: (...k) => k.forEach((x) => c.add(x)), remove: (...k) => k.forEach((x) => c.delete(x)), contains: (k) => c.has(k) } }; };
  const css = readFileSync(new URL("../client/locker.css", import.meta.url), "utf8");
  assert.match(css, /\.cvcrate:is\(\.in3d, \.wait3d\) > svg \{ visibility: hidden; \}/);
  const a = box(), early = box();
  showCrate(a, "epic"); showCrate(early, "epic");
  assert.ok(a.classList.contains("wait3d"), "not the flat drawing first");
  openCrate(early, "epic");
  assert.ok(!early.classList.contains("wait3d"), "opened before it loaded: it still shows");
  await loadCrate();
  await new Promise((r) => setTimeout(r));
  assert.ok(!a.classList.contains("wait3d"), "no 3D: the flat crate comes back");
  const b = box();
  showCrate(b, "epic");
  assert.ok(!b.classList.contains("wait3d"), "loaded already: no wait");
});
