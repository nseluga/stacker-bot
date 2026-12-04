// Lobby bot pod: status line is the short name (text before " · "); <select> options keep the full label.
import assert from "node:assert/strict";
import { test } from "node:test";
import { readFileSync } from "node:fs";
import { register } from "node:module";

register("./qa-ui-hooks.mjs", import.meta.url);

const { lobbyHtml } = await import("../client/render.js");
const models = JSON.parse(readFileSync(new URL("../models.json", import.meta.url), "utf8"));
const FULL = models[0].label;
const bot = (agent) => ({ kind: "bot", name: "Bot", connected: true, agent });
const lobby = (seats) => ({ code: "ABCD", phase: "lobby", host: 0, numPlayers: 4, numDecks: 1, target: 6, moveSecs: 30, botWait: "3-5", rated: false, scores: [0, 0, 0, 0], seats });
const human = (n, i) => ({ kind: "human", name: n, connected: true, agent: null, i });
const render = (seats, ms = models, agents = ["specialist-v0.1", "greedy"]) => lobbyHtml({ lobby: lobby(seats), seat: 0, agents, models: ms, link: "x", pending: false });
const stLines = (html) => [...html.matchAll(/<span class="st">([^<]*)<\/span>/g)].map((m) => m[1]);
const seats = [human("Host"), human("Pal"), bot("specialist-v0.1"), bot("specialist-v0.1")];

test("bot pod status is the short name; full label never appears in a .st line", () => {
  const st = stLines(render(seats));
  assert.deepEqual(st, ["host", "joined", "Specialist v0.1", "Specialist v0.1"]);
  assert.ok(!st.some((s) => s.includes("·") || s.includes("early training")));
});

test("seat <select> options keep the full label (host view)", () => {
  const html = render(seats);
  const sels = [...html.matchAll(/<select[^>]*data-seat[\s\S]*?<\/select>/g)].map((m) => m[0]);
  assert.equal(sels.length, 2); // the two bots; humans get none
  for (const s of sels) assert.ok(s.includes(`>${FULL}</option>`), "full label in option");
  assert.match(sels[0], /value="specialist-v0.1" selected>/);
});

test("edge: label without ' · ' is shown whole; unknown agent falls back to 'bot'; scripted bot too", () => {
  const plain = [{ ...models[0], label: "Plain" }];
  assert.ok(stLines(render(seats, plain)).includes("Plain"));
  assert.ok(stLines(render([human("Host"), human("P"), bot("mystery"), bot("greedy")], models, ["greedy", "mystery"])).slice(2).every((s) => s === "bot"));
});

test("edge: the label ' · ' split is HTML-escaped in the status line", () => {
  const st = stLines(render(seats, [{ ...models[0], label: "A<b>x</b> · tail" }]));
  assert.ok(!st.some((s) => s.includes("<b>")));
  assert.ok(st.includes("A&lt;b&gt;x&lt;/b&gt;"));
});

test("css: lobby ring has a top margin of 48px", () => {
  const css = readFileSync(new URL("../client/style.css", import.meta.url), "utf8");
  assert.match(css, /\.lobbygrid \.ring \{[^}]*margin-top: 48px/);
});
