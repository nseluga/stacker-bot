// The hand loop. Port of src/stacker/game.py.
//
// A hand state is a plain JSON-safe object (no methods), so the server can store it, send parts
// of it, and a scenario can be written as a URL:
//   hands: card list per seat          numDecks: 1 or 2          aside: undealt cards
//   turn: seat to act, or null once the hand is over
//   table: { cards, pattern } on the table, or null when the seat to act leads
//   tableSeat: who made the table play, or null
//   passed: bool per seat, reset each round      finishOrder: seats out, first out first
//   openingCard: card the first play must include; null after that play

import { CONFIGS, deal } from "./cards.js";
import { legalPlays } from "./moves.js";

export const PASS = "pass";
export const POINTS_BY_PLACE = [2, 1];

export function makeState({ hands, numDecks, leaderSeat, openingCard, aside = [] }) {
  return {
    hands: hands.map((hand) => [...hand]),
    numDecks,
    aside: [...aside],
    turn: leaderSeat,
    table: null,
    tableSeat: null,
    passed: hands.map(() => false),
    finishOrder: [],
    openingCard,
  };
}

export function newHand(numPlayers, random = Math.random, numDecks = CONFIGS[numPlayers].numDecks) {
  return makeState({ ...deal(numPlayers, random, numDecks), numDecks });
}

// Every action the seat to act may take: each legal play, then PASS if a play is on the table.
export function legalActions(state) {
  const previous = state.table === null ? null : state.table.pattern;
  const actions = legalPlays(state.hands[state.turn], state.numDecks, previous, state.openingCard);
  if (state.table !== null) actions.push(PASS);
  return actions;
}

// Next seat after afterSeat that holds cards and has not passed; afterSeat itself is checked last.
function nextSeat(state, afterSeat) {
  const numSeats = state.hands.length;
  for (let step = 1; step <= numSeats; step++) {
    const seat = (afterSeat + step) % numSeats;
    if (state.hands[seat].length > 0 && !state.passed[seat]) return seat;
  }
  return null;
}

// Applies one action by the seat to act, in place. The action is trusted (callers check it
// against legalActions first; the server does this for every client move).
export function applyAction(state, action) {
  const actingSeat = state.turn;

  if (action === PASS) {
    // The pass lock: this seat sits out the rest of the round, even holding a bomb.
    state.passed[actingSeat] = true;
  } else {
    state.hands[actingSeat] = state.hands[actingSeat].filter((c) => !action.cards.includes(c));
    state.table = action;
    state.tableSeat = actingSeat;
    state.openingCard = null;
    if (state.hands[actingSeat].length === 0) {
      state.finishOrder.push(actingSeat);
      if (state.finishOrder.length === POINTS_BY_PLACE.length) {
        state.turn = null;
        return;
      }
    }
  }

  // If the next seat able to act is the table seat itself, or no one, the round is over.
  const followingSeat = nextSeat(state, actingSeat);
  if (followingSeat === null || followingSeat === state.tableSeat) {
    state.passed.fill(false);
    state.table = null;
    const winner = state.tableSeat;
    state.turn = state.hands[winner].length > 0 ? winner : nextSeat(state, winner);
    state.tableSeat = null;
  } else {
    state.turn = followingSeat;
  }
}

// One score per seat: 2 for 1st out, 1 for 2nd out, 0 for the rest.
export function points(state) {
  const scores = state.hands.map(() => 0);
  state.finishOrder.forEach((seat, place) => (scores[seat] = POINTS_BY_PLACE[place]));
  return scores;
}

// What one seat may see: everything public plus its own hand. Never other hands or the aside.
// history is the full list of { seat, action } so far this hand, so any history window works.
export function observe(state, history, seat = state.turn) {
  return {
    seat,
    hand: [...state.hands[seat]],
    numDecks: state.numDecks,
    table: state.table,
    tableSeat: state.tableSeat,
    passed: [...state.passed],
    cardsLeft: state.hands.map((hand) => hand.length),
    finishOrder: [...state.finishOrder],
    openingCard: state.openingCard,
    history: [...history],
  };
}
