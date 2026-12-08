// The iOS app's over-the-air update: bundle.sh builds web/bundle, the server answers POST /app/update with it
// and serves the zip, and the zip's sha256 matches the checksum the app verifies before installing.
import { test } from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { fileURLToPath } from "node:url";
import { startServer } from "../server/index.js";

const BUNDLE_SH = fileURLToPath(new URL("../app/bundle.sh", import.meta.url));

test("POST /app/update returns the latest bundle, and its zip matches the checksum", async (t) => {
  const server = await startServer();
  t.after(() => server.close());
  const site = `http://localhost:${server.port}`;
  execFileSync("sh", [BUNDLE_SH], { env: { ...process.env, BUNDLE_SITE: site }, stdio: "ignore" });

  const res = await fetch(`${site}/app/update`, { method: "POST", body: JSON.stringify({ version_name: "builtin" }) });
  const latest = await res.json();
  assert.match(latest.version, /^[0-9a-f]{12}$/);
  assert.equal(latest.url, `${site}/app/${latest.version}.zip`);

  const zip = await fetch(latest.url);
  assert.equal(zip.status, 200);
  assert.equal(zip.headers.get("content-type"), "application/zip");
  const bytes = Buffer.from(await zip.arrayBuffer());
  assert.equal(createHash("sha256").update(bytes).digest("hex"), latest.checksum);

  // The same files give the same version, so a deploy with no client change offers nothing new.
  execFileSync("sh", [BUNDLE_SH], { env: { ...process.env, BUNDLE_SITE: site }, stdio: "ignore" });
  const again = await (await fetch(`${site}/app/update`, { method: "POST" })).json();
  assert.equal(again.version, latest.version);

  // A GET of the update URL is not the update check, and /app/ never reaches outside web/bundle.
  assert.equal((await fetch(`${site}/app/update`)).status, 404);
  assert.notEqual((await fetch(`${site}/app/..%2Fserver%2Findex.js`)).status, 200);
});
