// Set-up positions. A scenario is a plain object a person builds in the editor, shares as a URL,
// and the server turns into a hand state:
//   numPlayers: 3 to 8 (sets the deck count)
//   hands: card list per seat (may be shorter than a dealt hand; an empty hand = that seat is out)
//   turn: seat to act
//   table: cards on the table, or null when `turn` leads
//   tableSeat: who played `table` (null when table is null)
//   passed: bool per seat
//   finishOrder: seats already out, first out first
//   openingCard: card the next play must include, or null
// Cards not placed anywhere are simply out of play.

import { CONFIGS, buildDeck } from "./cards.js";
import { placePoints } from "./game.js";
import { classify } from "./patterns.js";

// Returns a list of problems in plain words; an empty list means the scenario is playable.
export function validateScenario(scenario) {
  const config = CONFIGS[scenario?.numPlayers];
  if (!config) return ["player count must be 3 to 8"];
  const { numPlayers, hands, turn, table = null, tableSeat = null, passed, finishOrder = [], openingCard = null } = scenario;
  const isSeat = (seat) => Number.isInteger(seat) && seat >= 0 && seat < numPlayers;
  if (!Array.isArray(hands) || hands.length !== numPlayers || !hands.every(Array.isArray)) return [`need ${numPlayers} hands`];

  const problems = [];
  const deck = new Set(buildDeck(config.numDecks));
  const seen = new Set();
  for (const c of [...hands.flat(), ...(table ?? [])]) {
    if (!deck.has(c)) problems.push(`card ${c} is not in a ${config.numDecks}-deck game`);
    else if (seen.has(c)) problems.push(`card ${c} is placed twice`);
    seen.add(c);
  }
  hands.forEach((hand, seat) => {
    if (hand.length > config.handSize) problems.push(`seat ${seat} holds ${hand.length} cards, the most is ${config.handSize}`);
    if (hand.length === 0 && !finishOrder.includes(seat)) problems.push(`seat ${seat} has no cards and is not marked as out`);
    if (hand.length > 0 && finishOrder.includes(seat)) problems.push(`seat ${seat} is marked as out but holds cards`);
  });
  if (!finishOrder.every(isSeat) || new Set(finishOrder).size !== finishOrder.length) problems.push("finish order must list different seats");
  if (finishOrder.length >= placePoints(config).length) problems.push("the hand is already over");
  if (!isSeat(turn)) problems.push("pick the seat to act");
  else if (hands[turn].length === 0) problems.push("the seat to act has no cards");
  else if (passed?.[turn]) problems.push("the seat to act has already passed");
  if (!Array.isArray(passed) || passed.length !== numPlayers) problems.push(`need ${numPlayers} passed flags`);

  if (table === null) {
    if (tableSeat !== null) problems.push("no table play, so no table seat");
    if (Array.isArray(passed) && passed.some(Boolean)) problems.push("nobody can have passed before a play is on the table");
  } else {
    // leading = true: the table play was led or followed; 6-7 can only have been led, and is allowed.
    if (classify(table, config.numDecks, true) === null) problems.push("the table cards are not a legal play");
    if (!isSeat(tableSeat)) problems.push("pick who played the table cards");
    else if (tableSeat === turn) problems.push("the table player cannot be the seat to act");
    else if (passed?.[tableSeat]) problems.push("the table player cannot have passed");
  }
  if (openingCard !== null && (table !== null || !isSeat(turn) || !hands[turn].includes(openingCard)))
    problems.push("the opening card must be in the leading seat's hand, with nothing on the table");
  return problems;
}

// The hand state for a valid scenario (same shape as game.makeState). Throws on an invalid one.
export function scenarioState(scenario) {
  const problems = validateScenario(scenario);
  if (problems.length > 0) throw new Error(`invalid scenario: ${problems.join("; ")}`);
  const { numDecks } = CONFIGS[scenario.numPlayers];
  const table = scenario.table ?? null;
  const sorted = (cards) => [...cards].sort((a, b) => a - b);
  return {
    hands: scenario.hands.map(sorted),
    numDecks,
    aside: [],
    turn: scenario.turn,
    table: table === null ? null : { cards: sorted(table), pattern: classify(table, numDecks, true) },
    tableSeat: scenario.tableSeat ?? null,
    passed: [...scenario.passed],
    finishOrder: [...(scenario.finishOrder ?? [])],
    openingCard: scenario.openingCard ?? null,
  };
}

// Scenario ↔ the text after `#scenario=` in a URL.
export const encodeScenario = (scenario) => encodeURIComponent(JSON.stringify(scenario));
export const decodeScenario = (text) => JSON.parse(decodeURIComponent(text));
