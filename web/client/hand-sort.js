// Display-only hand orders. Game state is untouched; this only changes the order cards are drawn in.
//   "runs": runs, then pairs, triples, bigger sets, then singles.
//   "sets": pairs, triples, bigger sets, then runs from the cards left over, then singles.
// Neither is "better": they are two ways to look at the same hand.
import { rankOf } from "../engine/cards.js";
import { MIN_RUN_RANKS } from "../engine/patterns.js";

// ponytail: greedy (longest run first, one card per rank); a best-partition search is only worth it if players ask.
function takeRuns(left) {
  const runs = [];
  for (;;) {
    let best = null;
    for (let r = 0, start = 0; r <= 13; r++) {
      if (left.get(r)?.length) continue;
      if (r - start >= MIN_RUN_RANKS && (!best || r - start > best[1] - best[0])) best = [start, r];
      start = r + 1;
    }
    if (!best) return runs;
    const run = [];
    for (let r = best[0]; r < best[1]; r++) run.push(left.get(r).shift());
    runs.push(run);
  }
}

export function groupHand(cards, prefer = "runs") {
  const left = new Map();
  for (const c of [...cards].sort((a, b) => a - b)) left.set(rankOf(c), [...(left.get(rankOf(c)) ?? []), c]);
  const bySize = (gs, n) => gs.filter((g) => (n === 4 ? g.length >= 4 : g.length === n));
  const setsOf = (gs) => [2, 3, 4].flatMap((n) => bySize(gs, n));
  if (prefer === "sets") {
    const sets = setsOf([...left.values()]);
    for (const g of sets) left.delete(rankOf(g[0]));
    const runs = takeRuns(left);
    return [...sets, ...runs, ...bySize([...left.values()], 1)];
  }
  const runs = takeRuns(left);
  const rest = [...left.values()];
  return [...runs, ...setsOf(rest), ...bySize(rest, 1)];
}
