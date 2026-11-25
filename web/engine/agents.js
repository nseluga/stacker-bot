// The agent slot, and the two placeholder bots. Port of src/stacker/agents.py.
//
// An agent is an object:
//   name: string
//   act(observation, actions, random) -> one of actions            (may return a Promise)
//   rank?(observation, actions) -> [{ action, value }], best first  (may return a Promise)
// observation comes from game.observe: only what that seat may see. Callers always `await` both
// calls, so an agent may be slow or live in another process (a net, a search) with no changes
// to the game loop. A net later registers here through the model manifest (web/models.json).

import { PASS } from "./game.js";
import { BOMB } from "./patterns.js";

// greedy's ordering of plays, lowest first: (bomb or not, top card, card count, the cards).
function greedyCompare(a, b) {
  const bombA = a.pattern.kind === BOMB ? 1 : 0;
  const bombB = b.pattern.kind === BOMB ? 1 : 0;
  if (bombA !== bombB) return bombA - bombB;
  if (a.pattern.topCard !== b.pattern.topCard) return a.pattern.topCard - b.pattern.topCard;
  if (a.cards.length !== b.cards.length) return a.cards.length - b.cards.length;
  for (let i = 0; i < a.cards.length; i++) if (a.cards[i] !== b.cards[i]) return a.cards[i] - b.cards[i];
  return 0;
}

export const randomAgent = {
  name: "random",
  act: (observation, actions, random = Math.random) => actions[Math.floor(random() * actions.length)],
};

// "Lowest legal": plays the lowest play it has, passes only when PASS is its only action.
export const greedyAgent = {
  name: "greedy",
  act(observation, actions) {
    let best = null;
    for (const action of actions) if (action !== PASS && (best === null || greedyCompare(action, best) < 0)) best = action;
    return best ?? PASS;
  },
};

export const AGENTS = { random: randomAgent, greedy: greedyAgent };
