// The first-visit tutorial (engine/tutorial.js): a guest table, 4 players, first to 3, three easy bots. Hand 1
// follows the script move by move and the server refuses an off-script move; hand 2 deals the fixed strong hand.
import assert from "node:assert/strict";
import { after, test } from "node:test";
import WebSocket from "ws";

import { PASS, applyAction, legalActions } from "../engine/game.js";
import { scenarioState, validateScenario } from "../engine/scenario.js";
import { DEALS, SCRIPTS } from "../client/tutorial.js";
import { startServer } from "../server/index.js";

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
const key = (a) => (a === PASS ? PASS : a.join(","));

// catches: a deal edit that breaks the rules (wrong count, a card twice) or a script step the engine won't take.
test("tutorial deals are valid and each hand's script plays legally", () => {
  for (const d of DEALS) assert.deepEqual(validateScenario(d), []);
  const states = DEALS.map((d, h) => {
    const s = scenarioState(d);
    for (const [i, step] of SCRIPTS[h].entries()) {
      assert.equal(s.turn, step.seat, `hand ${h + 1} step ${i}: turn`);
      const a = legalActions(s).find((x) => key(x === PASS ? PASS : x.cards) === key(step.action));
      assert.ok(a, `hand ${h + 1} step ${i}: ${key(step.action)} is legal`);
      applyAction(s, a);
    }
    return s;
  });
  assert.deepEqual(states[0].finishOrder, [0], "hand 1 ends with you out first");
  // Hand 2: the 6-7 lead (only legal as a lead) is on the table, and it was a bot's.
  const h2 = SCRIPTS[1], lead = h2.at(-2);
  assert.equal(lead.seat, 3);
  assert.equal(lead.action.length, 2);
  for (const s of SCRIPTS) assert.equal(s.at(-1).seat, 0, "each script ends on your step");
  // K♣ answers K♠: same rank, the suit decides.
  const k = SCRIPTS[0].findIndex((st) => st.seat === 0 && st.tips.some((t) => t.say.includes("K♣")));
  assert.equal(key(SCRIPTS[0][k - 1].action), key(DEALS[0].hands[3].filter((c) => c === SCRIPTS[0][k - 1].action[0])));
});

// catches: bots straying from the script, an off-script move getting through, the tutorial being rated or
// trash-talking, and hand 2 not dealing the fixed strong hand. No greedy agent is served (like production).
test("tutorial table: scripted hand 1, off-script move refused, +2 for going out, fixed hand 2", async () => {
  const server = await startServer({ botDelayMs: 0, agents: {}, models: [] });
  servers.push(server);
  const me = client(server.port); await me.open;
  me.send({ type: "create", name: "newbie", tutorial: true, numPlayers: 7, target: 50 });
  const joined = await me.until((m) => m.type === "joined");
  assert.equal(joined.seat, 0);
  const lobby = await me.until((m) => m.type === "lobby" && m.phase === "hand");
  assert.equal(lobby.tutorial, true);
  assert.equal(lobby.rated, false);
  assert.equal(lobby.target, 3);
  assert.equal(lobby.numPlayers, 4);
  assert.deepEqual(lobby.seats.map((s) => s.kind), ["human", "bot", "bot", "bot"]);

  // Off script: 3♠ alone is legal (it holds the opening card) but not the scripted run.
  await me.until((m) => m.type === "state" && m.turn === 0);
  me.send({ type: "move", action: [DEALS[0].openingCard] });
  const err = await me.until((m) => m.type === "error");
  assert.equal(err.message, "tutorial: play the highlighted cards");

  let handled = 1, hand = 0;
  me.send({ type: "move", action: SCRIPTS[0][0].action });
  me.ws.on("message", (d) => {
    const m = JSON.parse(d);
    if (m.type !== "state" || m.turn !== 0 || m.seat !== 0) return;
    const n = m.history.length;
    if (n < handled) return; // a stale state
    handled = n + 1;
    const step = SCRIPTS[hand][n];
    if (step) return me.send({ type: "move", action: step.action });
    // Hand 2 on: lowest legal move.
    const hands = m.cardsLeft.map(() => []); hands[0] = m.hand;
    const [first] = legalActions({ hands, numDecks: m.numDecks, table: m.table, turn: 0, openingCard: m.openingCard });
    me.send({ type: "move", action: first === PASS ? PASS : first.cards });
  });
  const over = await me.until((m) => m.type === "handOver");
  assert.deepEqual(over.record.history.slice(0, SCRIPTS[0].length).map((h) => [h.seat, key(h.action)]), SCRIPTS[0].map((s) => [s.seat, key(s.action)]));
  assert.equal(over.points[0], 2);
  assert.equal(over.matchWinner, null);

  handled = 0; hand = 1;
  me.send({ type: "nextHand" });
  const hand2 = await me.until((m) => m.type === "state" && m.history.length === 0 && m !== me.msgs.find((x) => x.type === "state"));
  assert.deepEqual(hand2.hand, DEALS[1].hands[0]);
  // Hand 2's scripted opening: the bots follow it up to the 6-7 lead, which waits on you.
  const h2 = SCRIPTS[1];
  const atLead = await me.until((m) => m.type === "state" && m.history.length >= h2.length - 1 && key(m.history[0].action) === key(h2[0].action));
  assert.deepEqual(atLead.history.slice(0, h2.length - 1).map((h) => [h.seat, key(h.action)]), h2.slice(0, -1).map((s) => [s.seat, key(s.action)]));
  assert.equal(me.msgs.filter((m) => m.type === "emote").length, 0, "no banter at the tutorial");
  me.ws.close();
});
