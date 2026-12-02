// The server's side of the net bot (stage plan `dashboard`, pieces 3 and 5). A net seat's move is
// chosen by a Python sidecar (web/net/net_bot.py); this file turns a position into the message the
// sidecar reads. Plays travel as card ids only (decision log 2026-12-01): Python re-derives each
// pattern itself, so a JS pattern object never crosses the boundary.

import { PASS } from "../engine/game.js";

// One action in wire form (web/PROTOCOL.md): "pass", or the play's card ids, which the engine
// keeps lowest first.
function wireAction(action) {
  if (action === PASS) {
    return PASS;
  }
  return action.cards;
}

/**
 * Builds the sidecar message for one decision.
 * observation: what observe() in engine/game.js returns for the seat to act.
 * actions: legalActions(state), in the engine's order; the sidecar answers with an index into it.
 * Returns { observation, actions }: the observation's fields unchanged except that the table and
 * every history entry carry wire actions, and the actions as a list of wire actions.
 */
export function sidecarMessage(observation, actions) {
  // An empty table stays null; a play on the table becomes its card ids.
  let table = null;
  if (observation.table !== null) {
    table = wireAction(observation.table);
  }

  const history = [];
  for (const entry of observation.history) {
    history.push({ seat: entry.seat, action: wireAction(entry.action) });
  }

  const wireActions = [];
  for (const action of actions) {
    wireActions.push(wireAction(action));
  }

  return {
    observation: { ...observation, table, history },
    actions: wireActions,
  };
}
