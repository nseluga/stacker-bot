// Legal-move enumeration. Port of src/stacker/moves.py. The ORDER of the returned plays matches
// Python exactly (the parity test checks it), so a recorded action index replays in both.

import { byCard, rankOf } from "./cards.js";
import { MIN_RUN_RANKS, SEVEN, SIX, beats, classify } from "./patterns.js";

// Map from rank to that rank's cards, lowest first; keys in ascending rank order.
function cardsByRank(hand) {
  const groups = new Map();
  for (const c of [...hand].sort(byCard)) {
    if (!groups.has(rankOf(c))) groups.set(rankOf(c), []);
    groups.get(rankOf(c)).push(c);
  }
  return groups;
}

// Every pick of `size` items, in the same order as Python's itertools.combinations.
function combinations(items, size) {
  const out = [];
  const pick = [];
  const walk = (start) => {
    if (pick.length === size) return void out.push([...pick]);
    for (let i = start; i <= items.length - (size - pick.length); i++) {
      pick.push(items[i]);
      walk(i + 1);
      pick.pop();
    }
  };
  walk(0);
  return out;
}

function oneRankPlays(groups) {
  const plays = [];
  for (const rankCards of groups.values())
    for (let size = 1; size <= rankCards.length; size++) plays.push(...combinations(rankCards, size));
  return plays;
}

// Every way to take groupSize cards from each rank; last rank varies fastest (itertools.product).
function picksAcrossRanks(groups, ranks, groupSize) {
  let plays = [[]];
  for (const rank of ranks) {
    const next = [];
    for (const head of plays) for (const pick of combinations(groups.get(rank), groupSize)) next.push([...head, ...pick]);
    plays = next;
  }
  return plays;
}

function runPlays(groups, leading) {
  let maxGroupSize = 0;
  for (const rankCards of groups.values()) maxGroupSize = Math.max(maxGroupSize, rankCards.length);
  const has = (rank, groupSize) => groups.has(rank) && groups.get(rank).length >= groupSize;

  const plays = [];
  for (let groupSize = 1; groupSize <= maxGroupSize; groupSize++) {
    // From each start rank, extend upward while the next rank has enough copies.
    for (const start of groups.keys()) {
      const stretch = [];
      for (let rank = start; has(rank, groupSize); rank++) {
        stretch.push(rank);
        if (stretch.length >= MIN_RUN_RANKS) plays.push(...picksAcrossRanks(groups, stretch, groupSize));
      }
    }
    // The 6-7 lead counts as a 3-rank run at the same group size.
    if (leading && has(SIX, groupSize) && has(SEVEN, groupSize)) plays.push(...picksAcrossRanks(groups, [SIX, SEVEN], groupSize));
  }
  return plays;
}

// Every legal play from a hand, as [{ cards, pattern }]. Passing is added by the game loop.
// previous: pattern on the table, or null when leading. openingCard: card the hand's first play
// must include, or null.
export function legalPlays(hand, numDecks, previous, openingCard) {
  const leading = previous === null;
  const groups = cardsByRank(hand);
  const plays = [];
  for (const cards of [...oneRankPlays(groups), ...runPlays(groups, leading)]) {
    const pattern = classify(cards, numDecks, leading);
    if (pattern === null) continue;
    if (openingCard !== null && !cards.includes(openingCard)) continue;
    if (previous !== null && !beats(pattern, previous)) continue;
    plays.push({ cards, pattern });
  }
  return plays;
}
