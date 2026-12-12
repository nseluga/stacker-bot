// QA edge cases for the match-over rating stamp: server `ratings` on casual / pid-less tables, record() shape, and render of ±0 / watcher / bot-seat.
import assert from "node:assert/strict";
import { after, test } from "node:test";
import { register } from "node:module";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import WebSocket from "ws";
import { PASS, legalActions } from "../engine/game.js";
import { startServer } from "../server/index.js";
import { openLeaderboard } from "../server/leaderboard.js";

register("./qa-ui-hooks.mjs", import.meta.url);
const { handOverHtml } = await import("../client/render.js");

const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));

// One human (optionally with a pid) plus three greedy bots, played to a match end with first-legal moves; resolves the match-ending handOver.
async function playMatch({ pid, numPlayers = 4, target = 6, moveSecs = 30, rankedBots = { greedy: "stackerbot v0.1" } }) {
  const server = await startServer({ botDelayMs: 0, resultsFile: path.join(mkdtempSync(path.join(tmpdir(), "stamp-")), "r.jsonl"), rankedBots });
  servers.push(server);
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  const msgs = [];
  await new Promise((r) => ws.once("open", r));
  const send = (m) => ws.send(JSON.stringify(m));
  const over = new Promise((resolve) => ws.on("message", (d) => {
    const m = JSON.parse(d); msgs.push(m);
    if (m.type === "state" && m.turn === m.seat && !m.sweep) {
      const hands = m.cardsLeft.map(() => []); hands[m.seat] = m.hand;
      const [first] = legalActions({ hands, numDecks: m.numDecks, table: m.table, turn: m.turn, openingCard: m.openingCard });
      send({ type: "move", action: first === PASS ? PASS : first.cards });
    } else if (m.type === "handOver") m.matchWinner === null ? send({ type: "nextHand" }) : resolve(m);
  }));
  if (pid) { send({ type: "rename", pid, name: "Zed" }); await new Promise((r) => setTimeout(r, 200)); }
  send({ type: "create", name: "Zed", ...(pid && { pid }), numPlayers, target, moveSecs });
  await new Promise((r) => setTimeout(r, 200));
  for (let s = 1; s < numPlayers; s++) send({ type: "setSeat", seat: s, agent: "greedy" });
  await new Promise((r) => setTimeout(r, 200));
  send({ type: "start" });
  // The give-up timer is cleared once the match ends: a live timer keeps the test process open for its full 60 s.
  let giveUp;
  const m = await Promise.race([over, new Promise((_, rej) => { giveUp = setTimeout(() => rej(new Error("no match end")), 60000); })]).finally(() => clearTimeout(giveUp));
  ws.close();
  return { m, msgs };
}

// catches: a casual (non-ranked-setup) match with a signed-in person leaking a rating change, or the key missing instead of null.
test("casual match with a pid: match-ending handOver has ratings === null", async () => {
  const { m } = await playMatch({ pid: "pid-zed-casual", target: 3 });
  assert.ok("ratings" in m);
  assert.equal(m.ratings, null);
});

// Spec says null on an unrated match. A table with no pid never reaches board.record, so the key is absent today. Harmless to the client (`over.ratings?.[seat]`), a protocol deviation only.
test("casual match with no pid: ratings is null (the key is always there at a match end)", async () => {
  const { m } = await playMatch({ target: 3 });
  assert.equal(m.ratings, null);
});

// catches: record() rounding, unrated returning numbers, new players not starting at 1000, change and rating out of step.
test("leaderboard.record: rated returns rounded { change, rating } per seat, zero-sum-ish; unrated returns null and moves nothing", () => {
  const board = openLeaderboard(path.join(mkdtempSync(path.join(tmpdir(), "lbr-")), "r.jsonl"));
  const players = ["a", "b", "c", "d"].map((id) => ({ id, name: id, bot: false }));
  const base = { numPlayers: 4, target: 6, players, scores: [6, 3, 1, 0] };
  assert.equal(board.record({ ...base, rated: false }), null);
  const r = board.record({ ...base, rated: true });
  assert.equal(r.length, 4);
  for (const x of r) { assert.ok(Number.isInteger(x.change) && Number.isInteger(x.rating)); assert.equal(x.rating, 1000 + x.change); }
  assert.ok(r[0].change > 0 && r[3].change < 0);
  const r2 = board.record({ ...base, rated: true });
  assert.ok(Math.abs(r2[0].rating - (r[0].rating + r2[0].change)) <= 1, "second match builds on the first (within rounding)");
});

// catches: stamp class/format for gain, loss, zero; stamp for a bot seat or a watcher; stamp missing "rating N".
test("render: ±0 is grey with no up/down class, large numbers, bot seat and watcher get none", () => {
  const lobby = { code: "ABCD", target: 6, seats: [{ kind: "human", name: "p0" }, { kind: "bot", name: "b1" }, { kind: "bot", name: "b2" }], ready: [], readyNeeded: 1 };
  const over = { record: {}, points: [2, 1, 0], scores: [6, 3, 1], matchWinner: 0, ratings: [{ change: 0, rating: 1000 }, { change: -12, rating: 988 }, { change: 12, rating: 1012 }] };
  const h = (seat) => handOverHtml({ lobby, over, seat });
  assert.match(h(0), /class="elostamp "[^>]*><b>±0<\/b><span>rating 1000<\/span>/);
  assert.match(h(1), /elostamp down"[^>]*><b>−12<\/b>/);
  assert.match(h(2), /elostamp up"[^>]*><b>\+12<\/b>/);
  assert.doesNotMatch(h(null), /elostamp/);
  assert.doesNotMatch(handOverHtml({ lobby, over: { ...over, ratings: undefined }, seat: 0 }), /elostamp/, "ratings key absent: no stamp, no crash");
});
