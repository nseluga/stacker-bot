// Which bots a lobby offers, and what to call them (stage plan `dashboard`, piece 6). Kept apart from
// render.js, which imports browser-only paths, so node --test can load it.

// A bot's web/models.json entry, or undefined for an agent the manifest does not list.
function modelOf(models, agent) {
  return models.find((entry) => entry.agent === agent);
}

// The bots a table of numPlayers can seat: a manifest bot only at the sizes it lists (the server
// refuses it elsewhere); any other agent at every size.
export function offeredBots(agents, models, numPlayers) {
  const offered = [];
  for (const agent of agents) {
    const entry = modelOf(models, agent);
    if (entry === undefined || entry.numPlayers.includes(numPlayers)) {
      offered.push(agent);
    }
  }
  return offered;
}

// What the lobby shows for a bot: its manifest label, else the fallback.
export function botLabel(models, agent, fallback) {
  const entry = modelOf(models, agent);
  if (entry === undefined) {
    return fallback;
  }
  return entry.label;
}
