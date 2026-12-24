// Value-score backfill: grades every person's past choices in games.jsonl with the net models.json names, and prints
// one leaderboard line per person:
//   { type: "value", id, agent, moves, lost, range }   (sums: Q given up against the top move; top Q − worst Q)
// Run it when a new net is served: the score counts only the served net's grades (server/leaderboard.js), so past
// hands need regrading. The cutoff is when the new net went live; its own pick lines cover every hand after that.
// Append the output to results.jsonl; the server adds it into the value score at its next start.
// Usage: node web/scripts/backfill-value.js <games.jsonl> <cutoff epoch ms> > value-backfill.jsonl
// Limits: a record does not say who made a move, so timeouts and away auto-passes count as the person's own.
// Hands that did not start from a fresh deal (scenario tables) are skipped, as live scoring skips them.
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { PASS, legalActions, observe } from "../engine/game.js";
import { handSize } from "../engine/cards.js";
import { scenarioState } from "../engine/scenario.js";
import { positionScenario, replay } from "../client/review.js";
import { netAgentsFromManifest } from "../server/netBot.js";

const WEB = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const key = (a) => JSON.stringify(a === PASS ? PASS : [...a.cards].sort((x, y) => x - y));

const [gamesFile, cutoffArg] = process.argv.slice(2);
const cutoff = Number(cutoffArg);
if (!gamesFile || !Number.isFinite(cutoff)) throw new Error("usage: backfill-value.js <games.jsonl> <cutoff epoch ms>");

const models = JSON.parse(readFileSync(path.join(WEB, "models.json"), "utf8"));
const agents = netAgentsFromManifest(models, path.resolve(WEB, ".."));
const grader = (n) => models.find((e) => agents[e.agent] && e.numPlayers.includes(n))?.agent;

const totals = new Map(); // agent + id → { agent, id, moves, lost, range }
let hands = 0;
for (const text of readFileSync(gamesFile, "utf8").split("\n")) {
  let line;
  try {
    line = JSON.parse(text);
  } catch {
    continue; // blank or torn line
  }
  const { record, pids } = line;
  const by = grader(line.numPlayers);
  if (!by || !(line.t < cutoff) || !pids?.some(Boolean)) continue;
  const fresh = record.start.table == null && !record.start.finishOrder?.length &&
    record.hands.every((h) => h.length === handSize(record.numPlayers, record.numDecks));
  if (!fresh) continue;
  hands++;
  // One hand's choices go to the sidecar together; it answers each by id.
  const graded = replay(record).map(async (pos) => {
    const id = pids[pos.seat];
    if (!id || pos.legal.length < 2) return;
    const state = scenarioState(positionScenario(pos, record.numPlayers));
    const ranked = await agents[by].rank(observe(state, pos.history, pos.seat), legalActions(state));
    const taken = ranked.find((r) => key(r.action) === JSON.stringify(pos.action));
    if (!taken) throw new Error(`hand ${line.id}: played move not among the ranked ones`);
    const e = totals.get(by + id) ?? { agent: by, id, moves: 0, lost: 0, range: 0 };
    e.moves++;
    e.lost += Math.max(0, ranked[0].value - taken.value);
    e.range += ranked[0].value - ranked.at(-1).value;
    totals.set(by + id, e);
  });
  await Promise.all(graded);
}
for (const e of totals.values()) console.log(JSON.stringify({ type: "value", id: e.id, agent: e.agent, moves: e.moves, lost: Math.round(e.lost * 1e6) / 1e6, range: Math.round(e.range * 1e6) / 1e6 }));
console.error(`backfill: ${hands} hands, ${totals.size} lines, ${[...totals.values()].reduce((n, e) => n + e.moves, 0)} choices`);
for (const a of Object.values(agents)) a.close();
