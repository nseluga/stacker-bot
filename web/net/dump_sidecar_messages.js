// Prints the sidecar message the server would send at every decision of the 4-player fixture hands
// (web/fixtures/hands_4p.json), one JSON line per decision, in hand and step order. test_adapter.py
// runs this and checks each line, once adapted, against Python's own replay of the same hands
// (stage plan `dashboard`, piece 3).
// The hands replay exactly as web/test/parity.test.js replays them: deal from the stored deck
// order, then at each step take the fixture's pick from the engine's legal actions.
// Run from web/:  node net/dump_sidecar_messages.js

import { readFileSync } from "node:fs";

import { CONFIGS, dealFromOrder } from "../engine/cards.js";
import { applyAction, legalActions, makeState, observe } from "../engine/game.js";
import { sidecarMessage, wireAction } from "../server/netBot.js";

// The site offers nets at 4-player tables only, so only that config's hands are dumped.
const NUM_PLAYERS = 4;
const FIXTURE = new URL(`../fixtures/hands_${NUM_PLAYERS}p.json`, import.meta.url);

const { hands } = JSON.parse(readFileSync(FIXTURE));

const lines = [];
for (const hand of hands) {
  const dealt = dealFromOrder(hand.deck_order, NUM_PLAYERS);
  const state = makeState({ ...dealt, numDecks: CONFIGS[NUM_PLAYERS].numDecks });

  // The message is built before the move, as the server would build it for the seat to act. The
  // history is kept as the server keeps it (server/index.js play()): each move in wire form.
  const history = [];
  for (const step of hand.steps) {
    const actions = legalActions(state);
    lines.push(JSON.stringify(sidecarMessage(observe(state, history), actions)));
    history.push({ seat: step.seat, action: wireAction(actions[step.pick]) });
    applyAction(state, actions[step.pick]);
  }
}

// One write, so the whole output reaches a pipe before Node exits.
process.stdout.write(lines.join("\n") + "\n");
