import { readFileSync } from "node:fs";
const W = "/Users/nateseluga/stacker-bot-web-review/web";
const { buildDeck, rankOf, suitOf, dealFromOrder } = await import(`${W}/engine/cards.js`);
const { PASS, makeState, legalActions, applyAction, observe, points } = await import(`${W}/engine/game.js`);
const { netAgentsFromManifest } = await import(`${W}/server/netBot.js`);
const { mulberry32 } = await import(`${W}/server/strength.js`);
const agent = netAgentsFromManifest(JSON.parse(readFileSync(`${W}/models.json`, "utf8")), `${W}/..`)["specialist-v0.1"];
const deck = buildDeck(1);
const want = [[0,1],[0,2],[0,3],[1,0],[1,1],[1,2],[2,0],[2,1],[2,2],[3,0],[3,1],[3,2],[12,3]];
const hand = want.map(([r, s]) => deck.find((c) => rankOf(c) === r && suitOf(c) === s));
const clone = (s) => structuredClone(s);
const wire = (a) => (a === PASS ? PASS : a.cards);
async function finish(state, history) { // the net plays every seat to the end
  while (state.turn !== null) { const s = state.turn; const a = await agent.act(observe(state, history, s), legalActions(state)); history.push({ seat: s, action: wire(a) }); applyAction(state, a); }
  return points(state)[0];
}
const random = mulberry32(11);
const acc = { q2: 0, r2: 0, qBest: 0, rBest: 0, n: 0, picks2: 0 };
for (let k = 0; acc.n < 200 && k < 2000; k++) {
  const rest = deck.filter((c) => !hand.includes(c));
  for (let i = rest.length - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [rest[i], rest[j]] = [rest[j], rest[i]]; }
  const state = makeState({ ...dealFromOrder([...hand, ...rest], 4), numDecks: 1 });
  const history = [];
  while (state.turn !== 0) { const s = state.turn; const a = await agent.act(observe(state, history, s), legalActions(state)); history.push({ seat: s, action: wire(a) }); applyAction(state, a); }
  const ranked = await agent.rank(observe(state, history, 0), legalActions(state));
  const two = ranked.find((r) => r.action !== PASS && r.action.cards.length === 1 && rankOf(r.action.cards[0]) === 12);
  if (!two) continue; // only spots where a single was led
  const best = ranked[0];
  const run = async (action) => { const s = clone(state), h = [...history]; h.push({ seat: 0, action: wire(action) }); applyAction(s, action); return finish(s, h); };
  acc.q2 += two.value; acc.r2 += await run(two.action); acc.qBest += best.value; acc.rBest += await run(best.action); acc.n++; acc.picks2 += best === two;
}
const f = (x) => (x / acc.n).toFixed(2);
console.log(`${acc.n} openings where a single was led; net picks 2h in ${acc.picks2}`);
console.log(`2h:            net says ${f(acc.q2)}   rollout gives ${f(acc.r2)}`);
console.log(`net's choice:  net says ${f(acc.qBest)}   rollout gives ${f(acc.rBest)}`);
agent.close();
