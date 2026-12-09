// Hand control: how much your play is expected to matter on one known 4-player, 1-deck deal.
// A linear model (web/control/control-4p.json, fit in research on 100,000 deals) predicts the per-game
// points gap between a strong net and a simple heuristic playing your seat, from your hand's blind
// strength (strength.js points), seven card facts, and the net's opening Q at each opponent's seat.
// percentile() from strength.js places the prediction on the model's ruler.

import { RANK_NAMES, card, findOpening, rankOf } from "../engine/cards.js";
import { PASS, applyAction, legalActions, makeState, observe } from "../engine/game.js";

const TWO = RANK_NAMES.indexOf("2");
const ACE = RANK_NAMES.indexOf("A");
const LOWEST = card(0, 0); // 3♠

// The seven card facts, as hand_features in the research script defines them.
export function handFacts(hand) {
  const count = RANK_NAMES.map(() => 0);
  for (const c of hand) count[rankOf(c)]++;
  let run = 0;
  let longest_run = 0;
  for (const n of count) longest_run = Math.max(longest_run, (run = n > 0 ? run + 1 : 0));
  return {
    bombs: count.filter((n) => n === 4).length,
    triples: count.filter((n) => n === 3).length,
    pairs: count.filter((n) => n === 2).length,
    twos: count[TWO],
    aces: count[ACE],
    longest_run,
    leads_first: hand.includes(LOWEST) ? 1 : 0,
  };
}

// Σ weight × input, inputs looked up by term name.
export const controlPrediction = (inputs, model) => model.terms.reduce((s, t, i) => s + model.weights[i] * inputs[t], 0);

const wire = (action) => (action === PASS ? PASS : action.cards);

/**
 * The net's best Q at each opponent's first decision of this deal, agent playing every seat from the
 * start. hands: the 4 dealt hands; seat: yours. Returns { left_q, across_q, right_q } (left acts next
 * after you). The deal is turned so your seat is 0, as in the research games.
 * deadline: a Date.now() time; past it, the next net call throws instead of running.
 */
export async function opponentQs(agent, hands, seat, { deadline = Infinity } = {}) {
  const turned = hands.map((_, i) => hands[(seat + i) % hands.length]);
  const state = makeState({ hands: turned, numDecks: 1, ...findOpening(turned) });
  const history = [];
  const q = {};
  while (Object.keys(q).length < 3) {
    if (Date.now() > deadline) throw new Error("control timed out");
    const s = state.turn;
    const obs = observe(state, history, s);
    const actions = legalActions(state);
    if (s !== 0 && !(s in q)) q[s] = (await agent.rank(obs, actions))[0].value;
    const action = await agent.act(obs, actions);
    history.push({ seat: s, action: wire(action) });
    applyAction(state, action);
  }
  return { left_q: q[1], across_q: q[2], right_q: q[3] };
}
