// QA: short video address /N edge cases (server/index.js serveStatic).
import assert from "node:assert/strict";
import { test, after } from "node:test";
import { request } from "node:http";
import { startServer } from "../server/index.js";

const server = await startServer({ port: 0, agents: {}, models: [] });
after(() => server.close());
const req = (path, method = "GET") =>
  new Promise((resolve) => request({ port: server.port, path, method }, (res) => (res.resume(), res.on("end", () => resolve(res)))).end());

test("1-4 digit paths redirect to /?src=vN", async () => {
  for (const [p, n] of [["/1", "1"], ["/12", "12"], ["/1234", "1234"], ["/0", "0"], ["/0007", "0007"], ["/%31%32", "12"], ["/12?x=1", "12"]]) {
    const r = await req(p);
    assert.equal(r.statusCode, 302, p);
    assert.equal(r.headers.location, `/?src=v${n}`, p);
  }
  assert.equal((await req("/12", "HEAD")).statusCode, 302);
});

test("everything else is unchanged", async () => {
  assert.equal((await req("/12", "POST")).statusCode, 405);
  for (const [p, code] of [["/12345", 404], ["/12a", 404], ["/12/", 404], ["/-1", 404], ["/abc", 404], ["/", 200], ["/index.html", 200], ["/app.js", 200], ["/engine/agents.js", 200], ["/engine/", 403], ["/models.json", 200], ["/%E0%A4%A", 400]]) {
    const r = await req(p);
    assert.equal(r.statusCode, code, p);
    assert.equal(r.headers.location, undefined, p);
  }
});
