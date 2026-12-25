// Home's Play bots button: one tap opens a table, seats a bot in every chair and deals (app.js quickStep, run here against the
// real server). With a game still going, the same button goes back to it instead.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { after, test } from "node:test";
import { register } from "node:module";
import WebSocket from "ws";
import { greedyAgent } from "../engine/agents.js";
import { startServer } from "../server/index.js";

register("./qa-ui-hooks.mjs", import.meta.url);
const { homeHtml, handOverHtml } = await import("../client/render.js");
const { offeredBots } = await import("../client/bots.js");

const src = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
const a = src.indexOf("const quickBot ="), b = src.indexOf("function send(msg)", a);
assert.ok(a >= 0 && b > a, "app.js no longer has quickBot ... send");
const chain = (S, send) => new Function("S", "send", "offeredBots", `${src.slice(a, b)}; return { quickBot, quickStep };`)(S, send, offeredBots);

const server = await startServer({ port: 0, botDelayMs: 0, agents: { greedy: greedyAgent } });
after(() => server.close());

// Runs the chain for one table and says what it sent. meanwhile(lobby): something else that happens on the first lobby.
function play(numPlayers, meanwhile) {
  return new Promise((done, fail) => {
    const ws = new WebSocket(`ws://localhost:${server.port}/ws`), sent = [], S = { quick: "open", agents: ["greedy"], models: [], lobby: null };
    const send = (m) => { sent.push(m.type); ws.send(JSON.stringify(m)); };
    const { quickStep } = chain(S, send);
    const end = (how) => { clearTimeout(late); ws.close(); done({ how, sent, S }); };
    const late = setTimeout(() => fail(new Error(`stuck: ${sent} ${S.quick}`)), 5000);
    ws.on("open", () => send({ type: "create", name: "me", numPlayers }));
    ws.on("message", (d) => {
      const m = JSON.parse(d);
      if (m.type === "lobby") { S.lobby = m.lobby ?? m; meanwhile?.(S); quickStep(); if (S.quick === null && S.lobby.phase === "lobby") end("stopped"); }
      if (m.type === "state") end("dealt");
      if (m.type === "error") fail(new Error(m.message));
    });
  });
}

test("one tap: create, a bot in every open chair, deal, each sent once", async () => {
  for (const n of [3, 4, 5]) {
    const { how, sent } = await play(n);
    assert.equal(how, "dealt");
    assert.deepEqual(sent, ["create", ...Array(n - 1).fill("setSeat"), "start"]);
  }
});

test("a chain called off (an error, a lost connection) sends nothing more", async () => {
  const { how, sent } = await play(4, (S) => (S.quick = null));
  assert.equal(how, "stopped");
  assert.deepEqual(sent, ["create"]);
});

test("home: Play with friends is the big button, Play bots the one under it, and Continue takes its place while a game is going", () => {
  const form = { err: {}, numPlayers: 4, target: 6, clock: 30, bots: true };
  const h = homeHtml(form);
  assert.match(h, /data-act="create" class="btn bigplay long"><b>Play with friends<\/b>/);
  assert.match(h, /class="ptile" data-act="quick">.*?<b>Play bots<\/b>/);
  assert.equal(h.match(/data-act="(create|quick)"/g).length, 2);
  assert.ok(h.indexOf('data-act="create"') < h.indexOf('data-act="quick"'));
  assert.match(homeHtml({ ...form, bots: false }), /class="ptile" data-act="quick" data-why disabled>.*?<small>None play 4 players yet/); // friends can still sit at that table
  assert.match(homeHtml({ ...form, dealing: true, pending: true }), /data-act="quick" disabled>.*?Dealing…/);
  const lobby = { phase: "hand", handNumber: 2 }, banner = '<div class="seatbanner"></div>';
  const here = homeHtml({ ...form, banner, seat: { code: "ABCD", here: true, lobby } });
  assert.match(here, /href="#lobby=ABCD"><b>Continue<\/b><small>Table ABCD · hand 2, in progress/);
  assert.doesNotMatch(here, /data-act="(quick|create|forfeit)"|seatbanner/);
  const away = homeHtml({ ...form, banner, seat: { code: "ABCD", here: false, lobby } });
  assert.match(away, /data-act="rejoin"[^>]*><b>Continue/);
  assert.match(away, /data-act="forfeit"/);
  assert.match(homeHtml({ ...form, tab: "ranks", banner, seat: { code: "ABCD", here: false, lobby } }), /class="tabs nav"[^]*seatbanner[^]*class="panes"/); // the other tabs keep the note, under the bar
});

test("results against bots: Next hand and Exit between hands, Play again after the match", () => {
  const seat = (kind, name) => ({ kind, name }), bots = [seat("human", "me"), seat("bot", "b"), seat("bot", "b")];
  const screen = (seats, matchWinner, at = 0) => handOverHtml({ lobby: { code: "ABCD", target: 6, readyNeeded: 1, seats }, over: { points: [1, 0, 0], scores: [1, 0, 0], matchWinner }, seat: at });
  const acts = (h) => [...h.matchAll(/data-act="(\w+)"/g)].map((m) => m[1]);
  assert.deepEqual(acts(screen(bots, null)), ["leave", "nextHand", "review"]);
  assert.match(screen(bots, null), />Next hand</);
  assert.deepEqual(acts(screen(bots, 0)), ["again", "leave", "review"]);
  const people = [seat("human", "me"), seat("human", "you"), seat("bot", "b")];
  assert.match(screen(people, null), /Ready for next hand \(0\/1 ready\)/); // with people the count means something
  assert.deepEqual(acts(screen(people, 0)), ["nextHand", "leave", "review"]); // the same table again, once everyone says so
  const said = (seats, ready, readyNeeded, at = 0) => handOverHtml({ lobby: { code: "ABCD", target: 6, ready, readyNeeded, seats }, over: { points: [1, 0, 0], scores: [6, 0, 0], matchWinner: 0 }, seat: at, reviewing: true });
  assert.match(said(people, [1], 2), />Play again \(1\/2\)</);
  assert.match(said(people, [0], 2), /You're in\. Waiting for others: 1\/2 ready\./);
  assert.equal(said(people, [1], 2).match(/data-act="nextHand"/g).length, 2, "the review bar offers it too");
  assert.equal(said(bots, [], 1).match(/data-act="again"/g).length, 2);
  assert.doesNotMatch(said(people, [1], 2, null), /Play again|nextHand/, "someone watching has no say");
  assert.deepEqual(acts(screen(bots, null, null)), ["leave", "review"]); // watching: Stop watching is the way out
});

test("every message the server sends back reads as a sentence, and none shows its workings", () => {
  const from = src.indexOf("const FRIENDLY = {"), to = src.indexOf("const oneTable", from);
  const friendly = new Function("console", `${src.slice(from, to)}; return friendly;`)({ warn() {} });
  const server = readFileSync(new URL("../server/index.js", import.meta.url), "utf8");
  const all = [...server.matchAll(/fail\(ws, "([^"]+)"\)/g)].map((m) => m[1]);
  assert.ok(all.length > 40);
  for (const m of all) {
    assert.match(friendly(m), /^[A-Z].*[.!?]$/, m);
    assert.doesNotMatch(friendly(m), /[a-z][A-Z]|JSON|pid|token|Something went wrong \(/, m);
  }
});

test("a lesson never holds you: Play, Exit and a daily crate all treat it as no game", () => {
  const app = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
  const line = (start) => app.split("\n").find((l) => l.startsWith(start));
  const free = new Function("S", `${line("const aloneAt")}\n${line("const matchDone")}\n${line("const freeToGo")}\nreturn freeToGo();`);
  const seats = [{ kind: "human" }, { kind: "bot" }];
  const at = (lobby) => [free({ joined: { code: "A" }, lobby }), free({ joined: null, seated: lobby })];
  assert.deepEqual(at({ phase: "hand", seats, tutorial: true }), [true, true], "seated, and after the app was closed");
  assert.deepEqual(at({ phase: "hand", seats, tutorial: false }), [false, false], "a real hand still holds you");
  assert.match(app, /function leaveTable\(to = ""\) \{\n  if \(S\.lobby\?\.tutorial\) return endTutorial\(false\)/);
  assert.match(app, /tutorial"? \|\| S\.lobby\?\.tutorial \|\| \(route\(\)\.lobbyCode && !S\.joined\)\) delete m\.daily/);
});
