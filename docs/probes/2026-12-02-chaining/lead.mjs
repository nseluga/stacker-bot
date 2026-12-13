import { readFileSync } from "node:fs";
const W = "/Users/nateseluga/stacker-bot-web-review/web";
const { buildDeck, rankOf, suitOf, cardText } = await import(`${W}/engine/cards.js`);
const { PASS, makeState, legalActions, observe } = await import(`${W}/engine/game.js`);
const { netAgentsFromManifest } = await import(`${W}/server/netBot.js`);
const { mulberry32 } = await import(`${W}/server/strength.js`);
const agent = netAgentsFromManifest(JSON.parse(readFileSync(`${W}/models.json`, "utf8")), `${W}/..`)["specialist-v0.1"];
const deck = buildDeck(1);
const want = [[0,1],[0,2],[0,3],[1,0],[1,1],[1,2],[2,0],[2,1],[2,2],[3,0],[3,1],[3,2],[12,3]];
const hand = want.map(([r, s]) => deck.find((c) => rankOf(c) === r && suitOf(c) === s));
const random = mulberry32(3);
const rest = deck.filter((c) => !hand.includes(c));
for (let i = rest.length - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [rest[i], rest[j]] = [rest[j], rest[i]]; }
// You hold the lead (as if your 2h just won a round); nothing else has been played.
const state = makeState({ hands: [hand, rest.slice(0, 13), rest.slice(13, 26), rest.slice(26)], numDecks: 1, leaderSeat: 0, openingCard: null });
const ranked = await agent.rank(observe(state, [], 0), legalActions(state));
const txt = (a) => (a === PASS ? "pass" : a.cards.map(cardText).join(" "));
console.log(ranked.length, "moves; top 5:"); for (const r of ranked.slice(0, 5)) console.log(r.value.toFixed(2), txt(r.action));
const run = ranked.find((r) => r.action !== PASS && r.action.cards.length === 12);
console.log("12-card run:", run.value.toFixed(2), "rank", ranked.indexOf(run) + 1, "of", ranked.length);
agent.close();
