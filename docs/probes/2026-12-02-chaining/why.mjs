import { readFileSync } from "node:fs";
const W = "/Users/nateseluga/stacker-bot-web-review/web";
const { buildDeck, rankOf, suitOf, dealFromOrder, cardText } = await import(`${W}/engine/cards.js`);
const { PASS, makeState, legalActions, applyAction, observe } = await import(`${W}/engine/game.js`);
const { netAgentsFromManifest } = await import(`${W}/server/netBot.js`);
const { mulberry32, handSeed } = await import(`${W}/server/strength.js`);
const agent = netAgentsFromManifest(JSON.parse(readFileSync(`${W}/models.json`, "utf8")), `${W}/..`)["specialist-v0.1"];
const deck = buildDeck(1);
const want = [[0,1],[0,2],[0,3],[1,0],[1,1],[1,2],[2,0],[2,1],[2,2],[3,0],[3,1],[3,2],[12,3]];
const hand = want.map(([r, s]) => deck.find((c) => rankOf(c) === r && suitOf(c) === s));
const txt = (a) => (a === PASS ? "pass" : a.cards.map(cardText).join(" "));
const random = mulberry32(handSeed(hand)); // the exact openings the score used
const rows = [];
for (let k = 0; k < 32; k++) {
  const rest = deck.filter((c) => !hand.includes(c));
  for (let i = rest.length - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [rest[i], rest[j]] = [rest[j], rest[i]]; }
  const state = makeState({ ...dealFromOrder([...hand, ...rest], 4), numDecks: 1 });
  const history = [];
  while (state.turn !== 0) { const s = state.turn; const a = await agent.act(observe(state, history, s), legalActions(state)); history.push({ seat: s, action: a === PASS ? PASS : a.cards }); applyAction(state, a); }
  const ranked = await agent.rank(observe(state, history, 0), legalActions(state));
  const two = ranked.find((r) => r.action !== PASS && r.action.cards.length === 1 && rankOf(r.action.cards[0]) === 12);
  const pass = ranked.find((r) => r.action === PASS);
  rows.push({ table: state.table ? txt(state.table) : "(you lead)", best: txt(ranked[0].action), v: ranked[0].value, two: two?.value, pass: pass?.value, n: ranked.length });
}
for (const r of rows) console.log(`${r.table.padEnd(22)} best=${r.best.padEnd(10)} ${r.v.toFixed(2)}  2h=${r.two?.toFixed(2) ?? "  - "}  pass=${r.pass?.toFixed(2) ?? "  - "}  moves=${r.n}`);
const by = {}; for (const r of rows) { const k = r.best === "pass" ? "pass" : r.best; (by[k] ??= []).push(r.v); }
console.log(Object.entries(by).map(([k, v]) => `${k}: ${v.length}x mean ${(v.reduce((a, b) => a + b) / v.length).toFixed(2)}`).join(" | "));
console.log("mean best", (rows.reduce((a, r) => a + r.v, 0) / 32).toFixed(3));
agent.close();
