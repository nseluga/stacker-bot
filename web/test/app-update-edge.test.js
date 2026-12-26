// Edge cases for the over-the-air update. Runs against a throwaway copy of web/ so it never touches (or races
// with other tests over) the real web/bundle.
import { test } from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFileSync, cpSync, existsSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const WEB = fileURLToPath(new URL("..", import.meta.url));

async function copyOfWeb(t) {
  const dir = mkdtempSync(path.join(os.tmpdir(), "app-update-"));
  for (const d of ["server", "client", "engine", "app/bundle.sh", "package.json", "models.json"]) {
    if (existsSync(path.join(WEB, d))) cpSync(path.join(WEB, d), path.join(dir, d), { recursive: true });
  }
  symlinkSync(path.join(WEB, "node_modules"), path.join(dir, "node_modules"));
  writeFileSync(path.join(dir, "secret.txt"), "SECRET-OUTSIDE-BUNDLE");
  const { startServer } = await import(path.join(dir, "server/index.js"));
  const server = await startServer();
  t.after(() => { server.close(); rmSync(dir, { recursive: true, force: true }); });
  return { dir, server, site: `http://localhost:${server.port}` };
}
const raw = (port, method, p) => new Promise((resolve, reject) => {
  // http.request keeps the path as given (fetch would normalise ../ away).
  const req = http.request({ port, method, path: p }, (res) => {
    let body = ""; res.on("data", (c) => (body += c)); res.on("end", () => resolve({ status: res.statusCode, body }));
  });
  req.on("error", reject); req.end();
});

test("no web/bundle: POST /app/update returns the no-update error, GETs under /app/ are 404, site still serves", async (t) => {
  const { server } = await copyOfWeb(t);
  const r = await raw(server.port, "POST", "/app/update");
  assert.equal(r.status, 200);
  assert.equal(JSON.parse(r.body).error, "no_new_version_available");
  assert.equal((await raw(server.port, "GET", "/app/whatever.zip")).status, 404);
  assert.equal((await raw(server.port, "GET", "/")).status, 200);
});

test("/app/ path traversal, encoded and not, never reads outside web/bundle", async (t) => {
  const { dir, server, site } = await copyOfWeb(t);
  execFileSync("sh", [path.join(dir, "app/bundle.sh")], { env: { ...process.env, BUNDLE_SITE: site }, stdio: "ignore" });
  const paths = [
    "/app/../secret.txt", "/app/../../secret.txt", "/app/%2e%2e/secret.txt", "/app/..%2fsecret.txt", "/app/%2e%2e%2fsecret.txt",
    "/app/%252e%252e/secret.txt", "/app/..%5csecret.txt", "/app/..%2f..%2fserver%2findex.js", "/app/....//secret.txt",
    "/app//etc/passwd", "/app/%2fetc%2fpasswd", "/app/latest.json%00.zip", "/app/%00", "/app/%ZZ",
    "/app/", "/app", "/app/bundle/latest.json", "/engine/%2e%2e/secret.txt", "/engine/..%2fserver%2findex.js",
  ];
  for (const p of paths) {
    const r = await raw(server.port, "GET", p);
    assert.notEqual(r.status, 200, `${p} -> 200`);
    assert.ok(!r.body.includes("SECRET-OUTSIDE-BUNDLE") && !r.body.includes("startServer"), `${p} leaked`);
  }
  // the legit files still come out
  assert.equal((await raw(server.port, "GET", "/app/latest.json")).status, 200);
});

test("/app/update: only exactly POST; other methods and forms do not return the bundle; static routes unchanged", async (t) => {
  const { dir, server, site } = await copyOfWeb(t);
  execFileSync("sh", [path.join(dir, "app/bundle.sh")], { env: { ...process.env, BUNDLE_SITE: site }, stdio: "ignore" });
  for (const [m, p] of [["GET", "/app/update"], ["PUT", "/app/update"], ["POST", "/app/latest.json"], ["POST", "/APP/update"]]) {
    assert.ok(!(await raw(server.port, m, p)).body.includes("checksum"), `${m} ${p}`);
  }
  for (const p of ["/", "/index.html", "/app.js", "/engine/game.js", "/status", "/models.json"]) {
    assert.equal((await raw(server.port, "GET", p)).status, 200, p);
  }
  assert.equal((await raw(server.port, "GET", "/nope")).status, 404);
  assert.equal((await raw(server.port, "POST", "/")).status, 405);
});

test("bundle.sh: zip is index.html at root + engine/, identical to the sync.sh www layout; version tracks content only", async (t) => {
  const { dir, site } = await copyOfWeb(t);
  const sh = path.join(dir, "app/bundle.sh");
  const build = () => JSON.parse(execFileSync("sh", [sh], { env: { ...process.env, BUNDLE_SITE: site } }).toString());
  const a = build();
  const unz = path.join(dir, "unz");
  execFileSync("unzip", ["-q", path.join(dir, "bundle", `${a.version}.zip`), "-d", unz]);
  const www = path.join(dir, "www");
  cpSync(path.join(dir, "client"), www, { recursive: true });
  cpSync(path.join(dir, "engine"), path.join(www, "engine"), { recursive: true });
  execFileSync("diff", ["-r", www, unz]); // throws on any difference
  assert.ok(existsSync(path.join(unz, "index.html")) && existsSync(path.join(unz, "engine/game.js")));
  assert.equal(createHash("sha256").update(readFileSync(path.join(dir, "bundle", `${a.version}.zip`))).digest("hex"), a.checksum);
  assert.equal(a.url, `${site}/app/${a.version}.zip`);
  assert.equal(build().version, a.version, "rebuild, same files");
  execFileSync("touch", [path.join(dir, "client/app.js")]);
  assert.equal(build().version, a.version, "mtime change only");
  writeFileSync(path.join(dir, "client/app.js"), "// changed\n", { flag: "a" });
  assert.notEqual(build().version, a.version, "content change");
  // exactly one zip left in bundle/ (old versions are not served)
  assert.equal(execFileSync("ls", [path.join(dir, "bundle")]).toString().trim().split("\n").length, 2);
});
