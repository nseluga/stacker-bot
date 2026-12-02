// Builds the hand-strength rulers: for each served net and table size, N random hands scored with
// handStrength, sorted, written to web/strength/<agent>-<n>p.json. The server ranks a hand's score
// against these (server/strength.js percentile). Rerun whenever models.json names a new checkpoint.
// Seeded, so a rerun with the same net writes the same file. From the repo root:
//   node web/scripts/calibrate-strength.js [N]

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { deal } from "../engine/cards.js";
import { netAgentsFromManifest } from "../server/netBot.js";
import { DEFAULT_SAMPLES, handStrength, mulberry32 } from "../server/strength.js";

const WEB = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const N = Number(process.argv[2]) || 1000;
const DEAL_SEED = 1;

const models = JSON.parse(readFileSync(path.join(WEB, "models.json"), "utf8"));
const agents = netAgentsFromManifest(models, path.resolve(WEB, ".."));
mkdirSync(path.join(WEB, "strength"), { recursive: true });

for (const entry of models) {
  const agent = agents[entry.agent];
  if (!agent) continue;
  for (const numPlayers of entry.numPlayers) {
    const random = mulberry32(DEAL_SEED);
    const values = [];
    const t0 = Date.now();
    for (let i = 0; i < N; i++) {
      values.push((await handStrength(agent, numPlayers, deal(numPlayers, random).hands[0], { samples: DEFAULT_SAMPLES })).points);
      if ((i + 1) % 100 === 0) console.error(`${entry.agent} ${numPlayers}p: ${i + 1}/${N}`);
    }
    values.sort((a, b) => a - b);
    const file = path.join(WEB, "strength", `${entry.agent}-${numPlayers}p.json`);
    writeFileSync(file, JSON.stringify({ agent: entry.agent, numPlayers, model: entry.model, samples: DEFAULT_SAMPLES, n: N, dealSeed: DEAL_SEED, values: values.map((v) => +v.toFixed(5)) }) + "\n");
    console.error(`wrote ${file} in ${((Date.now() - t0) / 1000).toFixed(0)} s; median ${values[N >> 1].toFixed(3)}`);
  }
}
for (const a of Object.values(agents)) a.close();
