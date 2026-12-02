// Blind hand strength: how good a freshly dealt hand is, seen only from its own seat.
// The net's Q is its expected points for the rest of the hand after a move, so the best Q at the
// seat's first decision is the hand's value. The net only sees that seat's observation, so the one
// thing to sample is the 0-3 moves other seats make before that first turn: deal the unseen cards
// at random, let the agent play the other seats until it is our turn, take the best Q, average.
// percentile() then places the value on a ruler of random hands (web/strength/*.json).

import { CONFIGS, buildDeck, dealFromOrder } from "../engine/cards.js";
import { PASS, applyAction, legalActions, makeState, observe } from "../engine/game.js";

// From a probe (2026-12-02, 50 non-leader 4p hands x 200 openings): K=32 puts a score within ~1.6
// percentile points of the many-sample answer (worst hand ~2.9), about 0.2 s on the laptop.
export const DEFAULT_SAMPLES = 32;

// mulberry32: a small seeded generator returning floats in [0, 1), like Math.random.
export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// FNV-1a over the sorted card ids, so the same hand always seeds the same openings.
export function handSeed(hand) {
  let h = 0x811c9dc5;
  for (const c of [...hand].sort((a, b) => a - b)) h = Math.imul(h ^ c, 0x01000193) >>> 0;
  return h;
}

const wire = (action) => (action === PASS ? PASS : action.cards);

// One sampled opening: the unseen cards dealt at random, seat 0 holding hand.
function sampleState(numPlayers, hand, random) {
  const mine = new Set(hand);
  const rest = buildDeck(CONFIGS[numPlayers].numDecks).filter((c) => !mine.has(c));
  for (let i = rest.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [rest[i], rest[j]] = [rest[j], rest[i]];
  }
  return makeState({ ...dealFromOrder([...hand, ...rest], numPlayers), numDecks: CONFIGS[numPlayers].numDecks });
}

// Plays the other seats with agent until seat 0 is to act; returns the best Q there.
async function firstDecisionValue(agent, state) {
  const history = [];
  while (state.turn !== 0) {
    const seat = state.turn;
    const action = await agent.act(observe(state, history, seat), legalActions(state));
    history.push({ seat, action: wire(action) });
    applyAction(state, action);
  }
  const ranked = await agent.rank(observe(state, history, 0), legalActions(state));
  return ranked[0].value;
}

/**
 * The hand's expected points, blind to the other seats, before anything is played.
 * agent: { act, rank } (engine/agents.js interface). hand: card ids, a full hand for numPlayers.
 * deadline: a Date.now() time; past it, the next sample throws instead of running.
 * Returns { points, values }: the mean best Q at seat 0's first decision, and each sample's value.
 */
export async function handStrength(agent, numPlayers, hand, { samples = DEFAULT_SAMPLES, random = mulberry32(handSeed(hand)), deadline = Infinity } = {}) {
  const values = [];
  for (let k = 0; k < samples; k++) {
    if (Date.now() > deadline) throw new Error("strength timed out");
    const state = sampleState(numPlayers, hand, random);
    // Holding the lowest card means seat 0 leads in every sample: one position, one net call.
    const leads = state.turn === 0;
    values.push(await firstDecisionValue(agent, state));
    if (leads) break;
  }
  return { points: values.reduce((s, v) => s + v, 0) / values.length, values };
}

// Share of the ruler's values below points, as a whole number 0-100. sorted: ascending.
export function percentile(points, sorted) {
  let lo = 0;
  let hi = sorted.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sorted[mid] < points) lo = mid + 1;
    else hi = mid;
  }
  return Math.round((100 * lo) / sorted.length);
}
