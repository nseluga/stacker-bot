// Pattern recognition and beat comparison. Port of src/stacker/patterns.py.

import { RANK_NAMES, card, rankOf } from "./cards.js";

export const SET = "set"; // one rank: single, pair, triple, or (2 decks) quad
export const RUN = "run"; // 3+ consecutive ranks, same count of each
export const BOMB = "bomb"; // 1 deck: a quad. 2 decks: 5 to 8 of a kind.

export const BOMB_MIN_SIZE = { 1: 4, 2: 5 };
export const MIN_RUN_RANKS = 3;
export const SIX = RANK_NAMES.indexOf("6");
export const SEVEN = RANK_NAMES.indexOf("7");

// The single good-copy 2♥, the top card. Web house rule, enforced by the server (not the engine, so parity with the
// Python engine holds): every seat without a bomb passes at once; a seat holding a bomb may still play it.
export const TOP_CARD = card(RANK_NAMES.length - 1, 3);
export const isTopSingle = (p) => p.kind === SET && p.groupSize === 1 && p.topCard === TOP_CARD;

// Web house rule, enforced by the server: a seat passes at once when its card COUNT alone proves it can't beat
// the table, so the pass gives nothing away. Fewer cards than the table rules out the same shape; a bomb needs
// BOMB_MIN_SIZE cards, and on a bomb even a bomb needs at least as many cards as the table.
export const mustPass = (handSize, table, numDecks) =>
  table !== null && handSize < table.cards.length && (table.pattern.kind === BOMB || handSize < BOMB_MIN_SIZE[numDecks]);

// Returns { kind, groupSize, numRanks, topCard } for a play, or null if it is not a legal play.
// leading is true when the play opens a round; only then is 6-7 allowed.
export function classify(cards, numDecks, leading) {
  if (cards.length === 0) return null;
  const topCard = Math.max(...cards);

  const countByRank = new Map();
  for (const c of cards) countByRank.set(rankOf(c), (countByRank.get(rankOf(c)) ?? 0) + 1);
  const ranks = [...countByRank.keys()].sort((a, b) => a - b);

  if (ranks.length === 1) {
    const kind = cards.length >= BOMB_MIN_SIZE[numDecks] ? BOMB : SET;
    return { kind, groupSize: cards.length, numRanks: 1, topCard };
  }

  // Several ranks: must be a run with the same number of cards at every rank.
  const groupSize = countByRank.get(ranks[0]);
  for (const rank of ranks) if (countByRank.get(rank) !== groupSize) return null;
  // Consecutive, no wrap: A-2-3 is ranks 11, 12, 0 and fails here.
  for (let i = 1; i < ranks.length; i++) if (ranks[i] !== ranks[i - 1] + 1) return null;

  if (ranks.length >= MIN_RUN_RANKS) return { kind: RUN, groupSize, numRanks: ranks.length, topCard };
  if (leading && ranks[0] === SIX && ranks[1] === SEVEN) return { kind: RUN, groupSize, numRanks: MIN_RUN_RANKS, topCard };
  return null;
}

// True if pattern `next` beats pattern `previous`.
export function beats(next, previous) {
  if (next.kind === BOMB && previous.kind !== BOMB) return true;
  if (previous.kind === BOMB && next.kind !== BOMB) return false;
  if (next.kind === BOMB && previous.kind === BOMB) {
    if (next.groupSize !== previous.groupSize) return next.groupSize > previous.groupSize;
    return next.topCard > previous.topCard;
  }
  if (next.kind !== previous.kind) return false;
  if (next.groupSize !== previous.groupSize) return false;
  if (next.numRanks !== previous.numRanks) return false;
  return next.topCard > previous.topCard;
}
