import { readFileSync } from "node:fs";
const W = "/Users/nateseluga/stacker-bot-web-review/web";
const { buildDeck, rankOf, suitOf, dealFromOrder, CONFIGS } = await import(`${W}/engine/cards.js`);
const { PASS, makeState, legalActions, applyAction, observe, points } = await import(`${W}/engine/game.js`);
const { netAgentsFromManifest } = await import(`${W}/server/netBot.js`);
const { mulberry32 } = await import(`${W}/server/strength.js`);
const models = JSON.parse(readFileSync(`${W}/models.json`, "utf8"));
const agent = netAgentsFromManifest(models, `${W}/..`)["specialist-v0.1"];
const deck = buildDeck(1);
const want = [[0,1],[0,2],[0,3],[1,0],[1,1],[1,2],[2,0],[2,1],[2,2],[3,0],[3,1],[3,2],[12,3]];
const hand = want.map(([r, s]) => deck.find((c) => rankOf(c) === r && suitOf(c) === s));
const wire = (a) => (a === PASS ? PASS : a.cards);
const script = (state, actions) => {
  const plays = actions.filter((a) => a !== PASS);
  const out = plays.find((a) => a.cards.length === state.hands[0].length);
  if (out) return out;
  const leading = !actions.includes(PASS);
  if (leading) return plays.find((a) => a.cards.length === 12) ?? plays.reduce((b, a) => (a.cards.length > b.cards.length ? a : b));
  return plays.find((a) => a.cards.length === 1 && rankOf(a.cards[0]) === 12) ?? PASS;
};
async function play(random, mine) {
  const rest = deck.filter((c) => !hand.includes(c));
  for (let i = rest.length - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [rest[i], rest[j]] = [rest[j], rest[i]]; }
  const state = makeState({ ...dealFromOrder([...hand, ...rest], 4), numDecks: 1 });
  const history = [];
  let bombed = false;
  while (state.turn !== null) {
    const seat = state.turn, actions = legalActions(state);
    const a = seat === 0 && mine === "script" ? script(state, actions) : await agent.act(observe(state, history, seat), actions);
    history.push({ seat, action: wire(a) });
    applyAction(state, a);
  }
  return { pts: points(state)[0], first: state.finishOrder[0] === 0 };
}
const N = Number(process.argv[2]) || 300;
for (const mine of ["net", "script"]) {
  const random = mulberry32(7); let pts = 0, first = 0;
  for (let i = 0; i < N; i++) { const r = await play(random, mine); pts += r.pts; first += r.first; }
  console.log(`${mine}: mean points ${(pts / N).toFixed(2)}, first out ${(100 * first / N).toFixed(0)}%`);
}
const r = await agent.rank(observe(makeState({ ...dealFromOrder([...hand, ...deck.filter((c) => !hand.includes(c))], 4), numDecks: 1 }), [], 0), []).catch(() => null);
agent.close();
