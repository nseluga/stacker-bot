// QA re-verify of 7caead0: lobby-drop away, per-match away reset, match-over ordering/title, iOS lobby emote CSS.
import assert from "node:assert/strict";
import { after, test } from "node:test";
import { readFileSync, writeFileSync, rmSync } from "node:fs";
import { register } from "node:module";
import WebSocket from "ws";

import { AGENTS } from "../engine/agents.js";
import { PASS, legalActions } from "../engine/game.js";

register("./qa-ui-hooks.mjs", import.meta.url);
const { handOverHtml } = await import("../client/render.js");

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---- server: a copy of index.js with a test-only `rematch` message (phase matchOver is terminal in the real protocol) ----
const COPY = new URL("../server/qa-rematch-copy.js", import.meta.url);
const src = readFileSync(new URL("../server/index.js", import.meta.url), "utf8");
const marker = "    start(ws, m, { l, seat }) {";
assert.ok(src.includes(marker));
const reset = "if (matchWinner !== null) for (const s of l.seats) (s.dq = false), (s.awayFrom = 0);";
assert.ok(src.includes(reset));
writeFileSync(COPY, (process.env.QA_MUTATE ? src.replace(reset, "") : src).replace(marker, `    rematch(ws, m, { l }) { l.phase = "lobby"; l.scores = l.scores.fill(0); l.handNumber = 0; l.lastOver = null; sendLobby(l); },\n${marker}`));
const { startServer: startPatched } = await import(COPY.href);
const { startServer } = await import("../server/index.js");
after(() => rmSync(COPY, { force: true }));

const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
function client(port) {
  const ws = new WebSocket(`ws://localhost:${port}/ws`), msgs = [];
  ws.on("message", (d) => msgs.push(JSON.parse(d)));
  const until = (pred, ms = 20000) => new Promise((res, rej) => {
    const t0 = Date.now(), tick = () => { const m = msgs.find(pred); if (m) return res(m); if (Date.now() - t0 > ms) return rej(new Error(`timeout; got ${JSON.stringify(msgs.slice(-2))}`)); setTimeout(tick, 5); };
    tick();
  });
  return { ws, msgs, until, send: (m) => ws.send(JSON.stringify(m)), open: new Promise((r) => ws.once("open", r)) };
}
// 3 seats: host, guest(s), greedy bot. Host auto-plays while gate.open.
async function table({ start = startServer, awayLossMs = 300, target = 1, numPlayers = 3, guests = 1 } = {}) {
  const net = { act: (obs, actions) => actions.find((a) => a !== PASS) ?? PASS };
  const server = await start({ botDelayMs: 0, agents: { net, greedy: AGENTS.greedy }, models: [], rankedBots: { net: "stackerbot" }, awayLossMs });
  servers.push(server);
  const host = client(server.port), gs = Array.from({ length: guests }, () => client(server.port));
  await Promise.all([host.open, ...gs.map((g) => g.open)]);
  host.send({ type: "create", name: "host", numPlayers, target });
  const { code } = await host.until((m) => m.type === "joined");
  for (let s = 1 + guests; s < numPlayers; s++) host.send({ type: "setSeat", seat: s, agent: "greedy" });
  const tokens = [];
  for (const [i, g] of gs.entries()) { g.send({ type: "join", code, name: "guest" + i }); tokens.push((await g.until((m) => m.type === "joined")).token); }
  await host.until((m) => m.type === "lobby" && m.seats.every((s) => s.kind !== "open"));
  const gate = { open: false, last: null };
  const react = (m) => {
    if (m.type === "state" && m.turn === m.seat && !m.sweep && gate.open) {
      const hands = m.cardsLeft.map(() => []); hands[m.seat] = m.hand;
      const [first] = legalActions({ hands, numDecks: m.numDecks, table: m.table, turn: m.turn, openingCard: m.openingCard });
      host.send({ type: "move", action: first === PASS ? PASS : first.cards });
    } else if (m.type === "handOver" && m.matchWinner === null) host.send({ type: "nextHand" });
  };
  host.ws.on("message", (d) => { const m = JSON.parse(d); if (m.type === "state") gate.last = m; react(m); });
  return { server, host, gs, code, tokens, gate, react };
}
const autoplay = (c) => c.ws.on("message", (d) => {
  const m = JSON.parse(d);
  if (m.type !== "state" || m.turn !== m.seat || m.sweep) return;
  const hands = m.cardsLeft.map(() => []); hands[m.seat] = m.hand;
  const [first] = legalActions({ hands, numDecks: m.numDecks, table: m.table, turn: m.turn, openingCard: m.openingCard });
  c.send({ type: "move", action: first === PASS ? PASS : first.cards });
});
const rejoin = async (t, i) => { const c = client(t.server.port); await c.open; c.send({ type: "rejoin", code: t.code, token: t.tokens[i] }); await c.until((m) => m.type === "joined"); autoplay(c); return c; };

// catches: only one of several lobby-dropped guests counted; a guest back before the deal wrongly lost.
test("criterion 1 variants: two guests dropped in the lobby are both lost; a guest who returns before the deal is not", async () => {
  const t = await table({ numPlayers: 4, guests: 2, awayLossMs: 1 });
  t.gs[0].ws.terminate(); t.gs[1].ws.terminate();
  await sleep(80);
  const back = await rejoin(t, 1); // guest1 returns in the lobby, before the deal
  t.gate.open = true;
  t.host.send({ type: "start" });
  const over = await t.host.until((m) => m.type === "handOver" && m.matchWinner !== null, 60000);
  assert.deepEqual(over.lost, [1], "only the guest still gone at the deal");
  void back;
});

// catches: second match reachable in the real protocol by accident (reset then moot); documents that it is not.
test("real protocol: after a match ends, start and nextHand are refused (no second match in a lobby)", async () => {
  const t = await table({ awayLossMs: 1 });
  t.gs[0].ws.terminate(); await sleep(50);
  t.gate.open = true;
  t.host.send({ type: "start" });
  await t.host.until((m) => m.type === "handOver" && m.matchWinner !== null, 60000);
  t.host.send({ type: "start" });
  assert.equal((await t.host.until((m) => m.type === "error")).message ?? "already started", "already started");
  t.host.msgs.length = 0;
  t.host.send({ type: "nextHand" });
  await t.host.until((m) => m.type === "error");
});

// catches: away total from match 1 carried into match 2 (criterion 2). Needs the patched copy's `rematch`.
test("criterion 2 (patched copy with rematch): lost in match 1 via lobby drop, present throughout match 2: no lost", async () => {
  const t = await table({ start: startPatched, awayLossMs: 1 });
  t.gs[0].ws.terminate(); await sleep(50);
  t.gate.open = true;
  t.host.send({ type: "start" });
  const over1 = await t.host.until((m) => m.type === "handOver" && m.matchWinner !== null, 60000);
  assert.deepEqual(over1.lost, [1], "match 1: guest lost");
  const g2 = await rejoin(t, 0);
  t.host.msgs.length = 0;
  t.host.send({ type: "rematch" });
  await t.host.until((m) => m.type === "lobby" && m.phase === "lobby");
  t.gate.open = false;
  t.host.send({ type: "start" });
  await t.host.until((m) => m.type === "state");
  await sleep(50);
  t.gate.open = true; if (t.gate.last) t.react(t.gate.last);
  const over2 = await t.host.until((m) => m.type === "handOver" && m.matchWinner !== null, 60000);
  assert.equal(over2.lost, undefined, JSON.stringify(over2.lost));
});

// observation: leaving on the match-over screen stamps awayFrom (phase != lobby), so that gap counts in the NEXT match.
test("edge (patched copy): guest present in match 1 leaves at the match-over screen, returns before match 2 -> is that gap held against them?", { todo: "finding: awayFrom is stamped in phase matchOver, so the gap between matches counts toward match 2; unreachable today (no second match in a lobby)" }, async () => {
  const t = await table({ start: startPatched, awayLossMs: 300 });
  autoplay(t.gs[0]);
  t.gate.open = true;
  t.host.send({ type: "start" });
  await t.host.until((m) => m.type === "handOver" && m.matchWinner !== null, 60000);
  t.gs[0].send({ type: "leave" });
  await sleep(500); // gap between matches, > awayLossMs
  const g2 = await rejoin(t, 0);
  t.host.msgs.length = 0;
  t.host.send({ type: "rematch" });
  await t.host.until((m) => m.type === "lobby" && m.phase === "lobby");
  t.gate.open = false;
  t.host.send({ type: "start" });
  await t.host.until((m) => m.type === "state");
  t.gate.open = true; if (t.gate.last) t.react(t.gate.last);
  const over2 = await t.host.until((m) => m.type === "handOver" && m.matchWinner !== null, 60000);
  assert.equal(over2.lost, undefined, "away time BETWEEN matches was charged to match 2: " + JSON.stringify(over2.lost));
});

// ---- render: match-over ordering and title ----
const seats = [0, 1, 2, 3].map((i) => ({ kind: i === 3 ? "bot" : "human", name: `p${i}` }));
const lobby = { code: "ABCD", target: 6, seats, ready: [], readyNeeded: 1 };
const rows = (html) => [...html.matchAll(/<tr[^>]*><td class="num">(\d)<\/td><td><span class="nm">(p\d|You)/g)].map((m) => m[2]);
const title = (html) => html.match(/<h2[^>]*>([^<]*)</)?.[1] ?? html.match(/(p\d|You) (wins?) the match/)?.[0];
const over = (o) => ({ record: {}, points: [0, 0, 0, 0], scores: [7, 5, 3, 1], matchWinner: 0, ratings: null, ...o });

// catches: lost leader still ranked first / still named champion; lost seat above a lower-scoring present one.
test("match over: lost seats sort last; title names the top non-lost seat when the leader is lost", () => {
  const h = handOverHtml({ lobby, over: over({ lost: [0] }), seat: null });
  assert.deepEqual(rows(h), ["p1", "p2", "p3", "p0"]);
  assert.match(h, /p1 wins the match/);
  assert.doesNotMatch(h, /p0 wins/);
});
test("match over: several lost seats keep score order among themselves; viewer who inherits the title sees 'You win'", () => {
  const h = handOverHtml({ lobby, over: over({ lost: [0, 2] }), seat: null });
  assert.deepEqual(rows(h), ["p1", "p3", "p0", "p2"]);
  assert.match(h, /p1 wins the match/);
  const me = handOverHtml({ lobby, over: over({ lost: [0] }), seat: 1 });
  assert.match(me, /You win the match/);
  assert.deepEqual(rows(me), ["You", "p2", "p3", "p0"]);
});
test("match over: all seats lost keeps plain score order and the leader's title; none lost unchanged; non-lost winner unchanged", () => {
  assert.deepEqual(rows(handOverHtml({ lobby, over: over({ lost: [0, 1, 2, 3] }), seat: null })), ["p0", "p1", "p2", "p3"]);
  assert.match(handOverHtml({ lobby, over: over({ lost: [0, 1, 2, 3] }), seat: null }), /p0 wins the match/);
  assert.deepEqual(rows(handOverHtml({ lobby, over: over({}), seat: null })), ["p0", "p1", "p2", "p3"]);
  const h = handOverHtml({ lobby, over: over({ lost: [2] }), seat: null });
  assert.match(h, /p0 wins the match/);
  assert.deepEqual(rows(h), ["p0", "p1", "p3", "p2"]);
  assert.match(h, /away · counts as a loss/);
});
test("match over: lost seat tied on score with a present seat still sorts below it", () => {
  const h = handOverHtml({ lobby, over: over({ scores: [7, 7, 3, 1], lost: [0] }), seat: null });
  assert.deepEqual(rows(h), ["p1", "p2", "p3", "p0"]);
  assert.match(h, /p1 wins the match/);
});
test("hand over (no match winner): lost list absent, title is plain best-of-hand", () => {
  const h = handOverHtml({ lobby, over: over({ matchWinner: null, points: [0, 2, 1, 0], scores: [3, 2, 1, 0] }), seat: null });
  assert.match(h, /p1 takes the hand/);
});

// ---- css ----
test("css: lobby override comes after the in-hand rule, is more specific, and covers every property the in-hand rule moves", () => {
  const css = readFileSync(new URL("../client/extras.css", import.meta.url), "utf8");
  const a = css.indexOf(".ios .emotebtn {"), b = css.indexOf(".ios .lobbygrid .emotebtn,"); // the lobby rule also outranks the 7-8 seat rule (.ring[data-n])
  assert.ok(a > 0 && b > a);
  const decl = (i) => css.slice(css.indexOf("{", i) + 1, css.indexOf("}", i));
  const props = (s) => s.split(";").map((x) => x.split(":")[0].trim()).filter(Boolean);
  for (const p of props(decl(a))) assert.ok(props(decl(b)).includes(p), `override resets ${p}`);
});
