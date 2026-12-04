// Display-only hand order: "combos" groups the hand into runs, then pairs, triples, bigger sets, then singles.
// Game state is untouched; this only changes the order cards are drawn in.
import { rankOf } from "../engine/cards.js";
import { MIN_RUN_RANKS } from "../engine/patterns.js";

// ponytail: greedy (longest run first, one card per rank), so a run can split a pair; a best-partition search
// is only worth it if players ask for it.
export function groupHand(cards) {
  const left = new Map();
  for (const c of [...cards].sort((a, b) => a - b)) left.set(rankOf(c), [...(left.get(rankOf(c)) ?? []), c]);
  const groups = [];
  for (;;) {
    let best = null;
    for (let r = 0, start = 0; r <= 13; r++) {
      if (left.get(r)?.length) continue;
      if (r - start >= MIN_RUN_RANKS && (!best || r - start > best[1] - best[0])) best = [start, r];
      start = r + 1;
    }
    if (!best) break;
    const run = [];
    for (let r = best[0]; r < best[1]; r++) run.push(left.get(r).shift());
    groups.push(run);
  }
  const sets = [...left.values()].filter((g) => g.length);
  const bySize = (n) => sets.filter((g) => (n === 1 ? g.length === 1 : n === 4 ? g.length >= 4 : g.length === n));
  return [...groups, ...bySize(2), ...bySize(3), ...bySize(4), ...bySize(1)];
}
