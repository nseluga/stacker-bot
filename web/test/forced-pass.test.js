import assert from "node:assert/strict";
import { after, test } from "node:test";
import WebSocket from "ws";

import { card } from "../engine/cards.js";
import { classify, mustPass } from "../engine/patterns.js";
import { startServer } from "../server/index.js";

const table = (cards, numDecks = 1) => ({ cards, pattern: classify(cards, numDecks, true) });
const pair = table([card(4, 0), card(4, 1)]);
const run5 = table([card(0, 0), card(1, 0), card(2, 0), card(3, 0), card(4, 0)]);
const quad = table([card(6, 0), card(6, 1), card(6, 2), card(6, 3)]);

test("mustPass: card count alone, with bombs in mind", () => {
  assert.equal(mustPass(1, pair, 1), true); // 1 card can't answer a pair
  assert.equal(mustPass(2, pair, 1), false); // might hold a higher pair
  assert.equal(mustPass(5, null, 1), false); // leading
  assert.equal(mustPass(3, run5, 1), true); // too few for the run or a bomb
  assert.equal(mustPass(4, run5, 1), false); // 1 deck: 4 cards could be a bomb
  assert.equal(mustPass(4, table(run5.cards, 2), 2), true); // 2 decks: a bomb needs 5
  assert.equal(mustPass(3, quad, 1), true); // a bomb only falls to a bomb at least as big
  assert.equal(mustPass(4, quad, 1), false); // a higher quad
});

const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
const connect = async (port) => {
  const ws = new WebSocket(`ws://localhost:${port}/ws`);
  const msgs = [];
  ws.on("message", (d) => msgs.push(JSON.parse(d)));
  await new Promise((r) => ws.once("open", r));
  const waitFor = async (pred, ms) => {
    for (const end = Date.now() + ms; Date.now() < end; await new Promise((r) => setTimeout(r, 20))) {
      const hit = msgs.find(pred);
      if (hit) return hit;
    }
    throw new Error(`timeout; last: ${JSON.stringify(msgs.slice(-2))}`);
  };
  return { send: (m) => ws.send(JSON.stringify(m)), msgs, waitFor };
};

test("a person and a bot holding one card pass a pair at once", async () => {
  const server = await startServer({ port: 0, botDelayMs: 1000 }); // a bot that thought would take 3 to 5 s
  servers.push(server);
  const scenario = {
    numPlayers: 3,
    hands: [[card(4, 0), card(4, 1), card(9, 0)], [card(2, 0)], [card(3, 0)]],
    turn: 0, table: null, tableSeat: null, passed: [false, false, false], finishOrder: [], openingCard: null,
  };
  const host = await connect(server.port);
  host.send({ type: "create", name: "host", target: 6, scenario });
  const { code } = await host.waitFor((m) => m.type === "joined", 5000);
  host.send({ type: "setSeat", seat: 2, agent: "greedy" });
  const other = await connect(server.port); // never sends a move: only the server can pass for it
  other.send({ type: "join", code, name: "other" });
  await other.waitFor((m) => m.type === "joined", 5000);
  host.send({ type: "start" });
  await host.waitFor((m) => m.type === "state" && m.turn === 0, 5000);
  const from = host.msgs.length;
  host.send({ type: "move", action: [card(4, 0), card(4, 1)] });
  const t0 = Date.now();
  // The pair lands first, so everyone sees it...
  await host.waitFor((m) => host.msgs.indexOf(m) >= from && m.type === "state" && m.table?.cards.length === 2, 1000);
  // ...then, after one hold, both pass together: the host leads again on an empty table, long before a bot would act.
  await host.waitFor((m) => host.msgs.indexOf(m) >= from && m.type === "state" && m.turn === 0 && m.table === null, 2500);
  const took = Date.now() - t0;
  assert.ok(took >= 1400 && took < 2500, `round ended after ${took} ms`);
});
