// The lobby offers a served net only at the table sizes its manifest entry lists, under its label
// (stage plan `dashboard`, piece 6).
import assert from "node:assert/strict";
import { test } from "node:test";

import { botLabel, offeredBots } from "../client/bots.js";

const NET_MODEL = { agent: "specialist-v0.1", label: "Specialist v0.1 · test", numPlayers: [4], model: "x.onnx" };
const SCRIPTED = "greedy";

// catches: the size filter missing or inverted, an unlisted agent dropped, the label not used.
test("lobby: the net is offered at 4 players only, under its label", () => {
  assert.deepEqual(offeredBots([NET_MODEL.agent, SCRIPTED], [NET_MODEL], 4), [NET_MODEL.agent, SCRIPTED]);
  assert.deepEqual(offeredBots([NET_MODEL.agent, SCRIPTED], [NET_MODEL], 3), [SCRIPTED]);
  assert.equal(botLabel([NET_MODEL], NET_MODEL.agent, "bot"), NET_MODEL.label);
});
