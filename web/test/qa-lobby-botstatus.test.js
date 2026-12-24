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
const render = (seats, ms = models, agents = ["specialist-v1.0", "greedy"], seat = 0) => lobbyHtml({ lobby: lobby(seats), seat, agents, models: ms, link: "x", pending: false });
const guest = (seats, ms, agents) => render(seats, ms, agents, 1); // has no picker, so the line under a bot names it
const stLines = (html) => [...html.matchAll(/<span class="st">([^<]*)<\/span>/g)].map((m) => m[1]);
const seats = [human("Host"), human("Pal"), bot("specialist-v1.0"), bot("specialist-v1.0")];

test("bot pod status is the short name; full label never appears in a .st line", () => {
  const st = stLines(guest(seats));
  assert.deepEqual(st, ["host", "joined", "Specialist v1.0", "Specialist v1.0"]);
  assert.deepEqual(stLines(render(seats)), ["host", "joined", "", ""], "the host's picker already names the bot");
  assert.ok(!st.some((s) => s.includes("·") || s.includes("early training")));
});

test("seat <select> options keep the full label (host view)", () => {
  const html = render(seats);
  const sels = [...html.matchAll(/<select[^>]*data-seat[\s\S]*?<\/select>/g)].map((m) => m[0]);
  assert.equal(sels.length, 2); // the two bots; humans get none
  for (const s of sels) assert.ok(s.includes(`>${FULL}</option>`), "full label in option");
  assert.match(sels[0], /value="specialist-v1.0" selected>/);
});

test("edge: label without ' · ' is shown whole; unknown agent falls back to 'bot'; scripted bot too", () => {
  const plain = [{ ...models[0], label: "Plain" }];
  assert.ok(stLines(guest(seats, plain)).includes("Plain"));
  assert.ok(stLines(guest([human("Host"), human("P"), bot("mystery"), bot("greedy")], models, ["greedy", "mystery"])).slice(2).every((s) => s === "bot"));
});

test("edge: the label ' · ' split is HTML-escaped in the status line", () => {
  const st = stLines(guest(seats, [{ ...models[0], label: "A<b>x</b> · tail" }]));
  assert.ok(!st.some((s) => s.includes("<b>")));
  assert.ok(st.includes("A&lt;b&gt;x&lt;/b&gt;"));
});

test("css: the lobby's options start clear of your seat under the table", () => {
  const css = readFileSync(new URL("../client/style.css", import.meta.url), "utf8");
  assert.match(css, /\.lobbygrid \.tablecol > \.ring \{[^}]*margin-bottom: 52px/);
});

// catches: a ranked table naming a version before the server deals it, or a casual / single-version table losing its names.
test("two versions at a ranked table: one 'stackerbot' choice and no version named until the deal", () => {
  const nets = ["specialist-v1.0", "specialist-v0.1"].map((agent) => ({ agent, label: agent.replace("s", "S").replace("-", " "), numPlayers: [4] }));
  const table = (over) => lobbyHtml({ lobby: { ...lobby([human("Host"), human("Pal"), bot("specialist-v0.1"), bot("specialist-v0.1")]), numPlayers: 4, target: 6, moveSecs: 30, bots: nets.map((n) => n.agent), ...over }, seat: 0, agents: [], models: nets, link: "x", pending: false });
  const ranked = table({});
  assert.match(ranked, /<option value="specialist-v1\.0" selected>stackerbot<\/option>/);
  assert.match(ranked, /<p class="aside split">Each stackerbot is v1\.0 or v0\.1, dealt so both play equally\./);
  assert.doesNotMatch(ranked, /Specialist v/);
  const waiting = table({ seats: [human("Host"), { kind: "open", name: "" }, bot("specialist-v0.1"), bot("specialist-v0.1")] });
  assert.doesNotMatch(waiting, /Each stackerbot/, "open chairs: no room for the line, it would push Deal off a laptop screen");
  for (const casual of [{ target: 3 }, { bots: ["specialist-v0.1"] }]) {
    const html = table(casual);
    assert.match(html, /<option value="specialist-v0\.1" selected>Specialist v0\.1<\/option>/);
    assert.doesNotMatch(html, /dealt so both/);
  }
});
