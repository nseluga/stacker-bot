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
