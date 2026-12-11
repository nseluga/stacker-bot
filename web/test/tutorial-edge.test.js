// Edge cases of the tutorial redesign: hand 2's script is enforced too, and once it ends the bots and you are free.
import assert from "node:assert/strict";
import { after, test } from "node:test";
import WebSocket from "ws";

import { PASS, legalActions } from "../engine/game.js";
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

// catches: hand 2 steps not enforced (off-script play or a wrong pass accepted), or the script blocking free play after it ends.
test("tutorial hand 2: scripted steps refused off-script, free play after the script", async () => {
  const server = await startServer({ botDelayMs: 0, agents: {}, models: [] });
  servers.push(server);
  const me = client(server.port); await me.open;
  // Play hand 1 by script (listener first, so the opening state is seen).
  let n1 = 0;
  me.ws.on("message", (d) => {
    const m = JSON.parse(d);
    if (m.type !== "state" || m.turn !== 0 || m.seat !== 0 || false) return;
    const step = SCRIPTS[0][m.history.length];
    if (step && m.history.length >= n1) { n1 = m.history.length + 1; me.send({ type: "move", action: step.action }); }
  });
  me.send({ type: "create", name: "edge", tutorial: true });
  await me.until((m) => m.type === "handOver");
  me.ws.removeAllListeners("message"); me.ws.on("message", (d) => me.msgs.push(JSON.parse(d)));
  me.send({ type: "nextHand" });
  // Hand 2, your first step: a legal play that is not the scripted run is refused; passing cannot (nothing to pass on).
  const first = await me.until((m) => m.type === "state" && m.history.length === 0 && m.hand.length === 13 && m.hand.join() === DEALS[1].hands[0].join());
  me.msgs.length = 0;
  me.send({ type: "move", action: [DEALS[1].openingCard] });
  assert.equal((await me.until((m) => m.type === "error")).message, "tutorial: play the highlighted cards");
  // Play the scripted run, then wait for the bots to reach the 6-7 lead on your turn.
  me.send({ type: "move", action: SCRIPTS[1][0].action });
  await me.until((m) => m.type === "state" && m.turn === 0 && m.history.length === 4);
  me.send({ type: "move", action: PASS }); // "Save your bomb. Pass"
  const atLead = await me.until((m) => m.type === "state" && m.turn === 0 && m.history.length === SCRIPTS[1].length - 1);
  assert.equal(atLead.history.at(-1).seat, 3);
  me.msgs.length = 0;
  // A legal non-pass play is refused where the script says pass... only if one exists; the script step is the pass.
  const hands = atLead.cardsLeft.map(() => []); hands[0] = atLead.hand;
  const acts = legalActions({ hands, numDecks: atLead.numDecks, table: atLead.table, turn: 0, openingCard: atLead.openingCard });
  const other = acts.find((a) => a !== PASS);
  if (other) { me.send({ type: "move", action: other.cards }); assert.equal((await me.until((m) => m.type === "error")).message, "tutorial: play the highlighted cards"); me.msgs.length = 0; }
  // The scripted pass is accepted; the bots then play on their own (history grows past the script, no error).
  me.send({ type: "move", action: PASS });
  const after = await me.until((m) => m.type === "state" && m.history.length >= SCRIPTS[1].length && m.seat === 0);
  assert.ok(after.history.length >= SCRIPTS[1].length);
  assert.equal(me.msgs.filter((m) => m.type === "error").length, 0);
  // Once it is your turn again, any legal move is accepted (no script).
  const mine = await me.until((m) => m.type === "state" && m.turn === 0 && m.history.length >= SCRIPTS[1].length);
  const hs = mine.cardsLeft.map(() => []); hs[0] = mine.hand;
  const [free] = legalActions({ hands: hs, numDecks: mine.numDecks, table: mine.table, turn: 0, openingCard: mine.openingCard });
  me.msgs.length = 0;
  me.send({ type: "move", action: free === PASS ? PASS : free.cards });
  await new Promise((r) => setTimeout(r, 300));
  assert.equal(me.msgs.filter((m) => m.type === "error").length, 0, "free play accepted after the script");
  me.ws.close();
});
