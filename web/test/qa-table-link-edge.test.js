// Edge cases for table links: route shapes, methods, the association file, the join flow behind a link, and the
// app's appUrlOpen block run against a fake Capacitor.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";
import { after, test } from "node:test";
import WebSocket from "ws";
import { startServer } from "../server/index.js";

const server = await startServer({ port: 0, agents: {}, models: [] });
const sockets = [];
after(() => { sockets.forEach((s) => s.terminate()); return server.close(); });
const get = (p, o) => fetch(`http://localhost:${server.port}${p}`, { redirect: "manual", ...o });

const client = async () => {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws?v=3`), got = [], waiting = [];
  sockets.push(ws);
  ws.on("message", (d) => { got.push(JSON.parse(d)); waiting.splice(0).forEach((f) => f()); });
  await new Promise((r, j) => (ws.once("open", r), ws.once("error", j)));
  return {
    send: (m) => ws.send(JSON.stringify(m)),
    async next(type) {
      for (;;) {
        const i = got.findIndex((m) => m.type === type);
        if (i >= 0) return got.splice(i, 1)[0];
        await new Promise((r) => waiting.push(r));
      }
    },
  };
};

test("/t/: every code shape a table can have redirects, upper-cased, for GET and HEAD, with any query", async () => {
  for (const [p, code] of [["/t/abc", "ABC"], ["/t/a1b2c3d4", "A1B2C3D4"], ["/t/GgHh?x=1", "GGHH"], ["/t/GGHH/?utm=a#frag", "GGHH"], ["/t/1234", "1234"]])
    for (const method of ["GET", "HEAD"]) {
      const r = await get(p, { method });
      assert.equal(r.status, 302, `${method} ${p}`);
      assert.equal(r.headers.get("location"), `/#lobby=${code}`, p);
    }
});

test("/t/: invalid codes and near-miss paths 404, and nothing reaches the Location header", async () => {
  for (const p of ["/t", "/t/", "/t//", "/t/a", "/t/ab", "/t/abcdefghi", "/t/ab-cd", "/t/ab_cd", "/t/abcd//", "/t/abcd/x", "/t/abc%20", "/t/abcd%0aSet-Cookie:x", "/t/abcd%23x", "/t/%C3%A9%C3%A9%C3%A9", "/T/ABCD", "/tt/ABCD"]) {
    const r = await get(p);
    assert.equal(r.status, 404, p);
    assert.equal(r.headers.get("location"), null, p);
  }
  assert.equal((await get("/t/%00abc")).status, 400);
  assert.equal((await get("/t/ABCD", { method: "POST" })).status, 405);
});

test("association file: GET, HEAD and ?query are 200 JSON with no redirect; other .well-known paths 404", async () => {
  for (const [p, method] of [["/.well-known/apple-app-site-association", "GET"], ["/.well-known/apple-app-site-association", "HEAD"], ["/.well-known/apple-app-site-association?mode=developer", "GET"]]) {
    const r = await get(p, { method });
    assert.equal(r.status, 200, p);
    assert.equal(r.headers.get("content-type"), "application/json");
    assert.equal(r.headers.get("location"), null);
    const body = await r.text();
    if (method === "GET") assert.ok(JSON.parse(body).applinks); else assert.equal(body, "");
  }
  for (const p of ["/.well-known/", "/.well-known/other", "/apple-app-site-association"]) assert.equal((await get(p)).status, 404, p);
});

test("a lower-case link leads to the real table and a second player can sit down", async () => {
  const host = await client(), guest = await client();
  for (const [c, name, pid] of [[host, "Hosty", "qa-host-pid-1"], [guest, "Guesty", "qa-guest-pid-1"]]) {
    c.send({ type: "rename", pid, name });
    await c.next("profile");
  }
  host.send({ type: "create", name: "Hosty", numPlayers: 4, target: 6, pid: "qa-host-pid-1" });
  const { code } = await host.next("joined");
  const loc = (await get(`/t/${code.toLowerCase()}`)).headers.get("location");
  assert.equal(loc, `/#lobby=${code}`);
  const linked = loc.split("=")[1];
  guest.send({ type: "peek", code: linked, pid: "qa-guest-pid-1" });
  const peek = await guest.next("peek");
  assert.equal(peek.lobby.phase, "lobby");
  assert.equal(peek.yours, -1);
  guest.send({ type: "join", code: linked, name: "Guesty", pid: "qa-guest-pid-1" });
  assert.equal((await guest.next("joined")).code, code);
});

test("appUrlOpen block: nothing in a browser or an old shell; opens our table links in the app", () => {
  const src = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
  const block = /^if \(window\.Capacitor\?\.isPluginAvailable\?\.\("App"\)\)[\s\S]*?^\}\);$/m.exec(src)[0];
  const run = (Capacitor) => { const location = { hash: "#friends" }; new Function("window", "location", block)({ Capacitor }, location); return location; };
  run(undefined); // a plain browser
  run({}); // a Capacitor with no isPluginAvailable
  const App = (heard) => ({ addListener: (name, f) => heard.push([name, f]) });
  const old = [];
  run({ isPluginAvailable: () => false, Plugins: { App: App(old) } });
  assert.equal(old.length, 0);
  const heard = [];
  const location = run({ isPluginAvailable: (n) => n === "App", Plugins: { App: App(heard) } });
  assert.equal(heard[0][0], "appUrlOpen");
  const open = (url) => { location.hash = "#friends"; heard[0][1]({ url }); return location.hash; };
  assert.equal(open("https://stackerbot.org/t/gghh"), "#lobby=GGHH");
  assert.equal(open("https://www.stackerbot.org/t/AB12CD34/"), "#lobby=AB12CD34");
  assert.equal(open("https://stackerbot.org/t/GGHH#x"), "#lobby=GGHH");
  for (const url of ["http://stackerbot.org/t/GGHH", "https://stackerbot.org:444/t/GGHH", "https://x@stackerbot.org/t/GGHH", "https://stackerbot.org/t/AB", "https://stackerbot.org/t/ABCDEFGHI", "https://stackerbot.org/t/GGHH/x", "https://stackerbot.org/?u=https://stackerbot.org/t/GGHH", "capacitor://localhost/t/GGHH", ""])
    assert.equal(open(url), "#friends", url);
});

test("join page: the app panel appears for open, full and started tables, and never for a held seat or no table", async () => {
  register("./qa-ui-hooks.mjs", import.meta.url);
  const { joinHtml } = await import("../client/render.js");
  const open = { phase: "lobby", numPlayers: 3, target: 6, seats: [{ kind: "human", name: "Al" }, { kind: "open" }, { kind: "open" }] };
  const full = { ...open, seats: open.seats.map((_, i) => ({ kind: "human", name: `p${i}` })) };
  const started = { ...full, phase: "playing" };
  const html = (peek, o = {}) => joinHtml({ code: "GGHH", name: "", peek, mine: false, getApp: true, ...o });
  for (const peek of [open, full, started]) {
    assert.match(html(peek), /Play in the Stacker app/);
    assert.doesNotMatch(html(peek, { mine: true }), /Play in the Stacker app/);
    assert.doesNotMatch(html(peek, { getApp: false }), /Play in the Stacker app/);
  }
  assert.doesNotMatch(html(null), /Play in the Stacker app/);
  assert.match(html(open), /data-act="join"/); // joining here still works under the panel
  assert.doesNotMatch(joinHtml({ code: "<b>", name: "", peek: undefined, getApp: true }), /<b><\/b>|table <b><b>/);
});
