import assert from "node:assert/strict";
import { test } from "node:test";
import WebSocket from "ws";

import { startServer } from "../server/index.js";

// A bot dealt a hand scoring under 10 (hand-score ruler) emotes "im chopped" at the deal.
// rank: every move worth 0, so the ruler alone sets the score: [1] puts every hand at 0, [-1] at 100.
const fake = { act: (obs, actions) => actions[0], rank: (obs, actions) => actions.map((action) => ({ action, value: 0 })) };

async function deal(rulerValue) {
  const server = await startServer({ botDelayMs: 0, agents: { fake }, models: [{ agent: "fake", numPlayers: [4] }], rulers: { "fake-4p": { samples: 2, values: [rulerValue] } } });
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  const msgs = [];
  ws.on("message", (d) => msgs.push(JSON.parse(d)));
  await new Promise((r) => ws.once("open", r));
  const send = (m) => ws.send(JSON.stringify(m));
  send({ type: "create", name: "host", numPlayers: 4, target: 6 });
  while (!msgs.some((m) => m.type === "joined")) await new Promise((r) => setTimeout(r, 10));
  for (const seat of [1, 2, 3]) send({ type: "setSeat", seat, agent: "fake" });
  await new Promise((r) => setTimeout(r, 100));
  send({ type: "start" });
  await new Promise((r) => setTimeout(r, 800));
  ws.close();
  await server.close();
  return msgs.filter((m) => m.type === "emote" && m.emoji === "im chopped").map((m) => m.seat).sort();
}

// catches: no emote on a bad hand, one on a good hand, the human seat speaking, a bot saying it twice.
test("im chopped: bots with a hand under 10 say it once, bots over it stay quiet", async () => {
  assert.deepEqual(await deal(1), [1, 2, 3], "score 0: every bot");
  assert.deepEqual(await deal(-1), [], "score 100: none");
});
