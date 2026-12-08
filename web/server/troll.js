// Bot banter: the emoji and lines a bot seat sends over the table when something happens. Pure: the server
// (index.js) decides who sends, the 40% chance, the one-per-hand cap and the delay. Each rule returns
// [who, emote, kind]: who is a seat or ANY_BOT (one random bot at the table); kind is "always" (skips chance and cap),
// "end" (hand or match over: its own cap) or "once" (the usual one per hand).

import { RANK_NAMES, rankOf } from "../engine/cards.js";
import { PASS } from "../engine/game.js";
import { BOMB, BOMB_MIN_SIZE, SET } from "../engine/patterns.js";

export const ANY_BOT = "any";
export const SLOW_MS = 20000; // a person thinking longer than this gets a yawn
export const DROP_SACK_RANKS = 5; // a bot beating the table by more than this many ranks drops sack
const TWO = RANK_NAMES.indexOf("2");
const LOW = RANK_NAMES.indexOf("7"); // a trick won with a 7 or lower is a clown win
const EARLY_CARDS = 8; // leading a 2 with this many cards or more is early
const SALTY_CARDS = 10; // still holding this many at the end of a hand
const PASS_RUN = 3; // passes in a row by one person
const TRICK_RUN = 2; // tricks in a row won by one bot
const BIG_LEAD = 3; // a won lead of at least this many cards is a lock

const isTwo = (p) => p.kind === SET && rankOf(p.topCard) === TWO;

// One move. m: { seat, action, table (pattern on the table before, or null), tableSeat, handBefore, handAfter,
// trickOver (the move ended the trick), winner (who won it), trick [{ seat, action }] (this trick's moves, this one
// last), isBot(seat), passRun (this seat's passes in a row, this one counted), trickRun (winner's tricks in a row) }.
export function onMove(m) {
  const out = [];
  const { seat, action, table } = m;
  const bot = m.isBot(seat);
  if (action !== PASS) {
    const p = action.pattern;
    if (bot) {
      if (p.kind === BOMB) out.push([seat, "💣", "once"]);
      if (table && rankOf(p.topCard) - rankOf(table.topCard) > DROP_SACK_RANKS) out.push([seat, "drop-sack", "always"]);
      if (table && !m.isBot(m.tableSeat) && table.kind === BOMB) out.push([seat, "💀", "once"]);
      if (table && !m.isBot(m.tableSeat) && isTwo(table)) out.push([seat, "thank you for your service", "once"]);
      if (m.handAfter === 0) out.push([seat, "👋", "once"]);
      if (m.handAfter === 1) out.push([seat, "1 card. No pressure.", "once"]);
    } else if (isTwo(p)) {
      out.push([ANY_BOT, "🫡", "once"]);
      if (!table && m.handBefore >= EARLY_CARDS) out.push([ANY_BOT, "was that the plan?", "once"]);
    }
  } else {
    if (!bot && m.passRun >= PASS_RUN) out.push([ANY_BOT, "you can pass, it's allowed", "once"]);
    // A bot sitting out while two others trade plays.
    const plays = m.trick.filter((t) => t.action !== PASS);
    const [a, b] = plays.slice(-2);
    if (bot && b && a.seat !== b.seat && a.seat !== seat && b.seat !== seat) out.push([seat, "🍿", "once"]);
  }
  if (m.trickOver && m.isBot(m.winner)) {
    const w = m.winner;
    const plays = m.trick.filter((t) => t.action !== PASS);
    const won = plays.at(-1).action.pattern;
    if (!m.isBot(m.trick[0].seat)) out.push([w, "that was a test. you failed", "once"]);
    if (rankOf(won.topCard) <= LOW && m.trick.some((t) => t.action === PASS && !m.isBot(t.seat))) out.push([w, "🤡", "once"]);
    if (plays.length === 1 && plays[0].seat === w && plays[0].action.cards.length >= BIG_LEAD) out.push([w, "🔒", "once"]);
    if (m.trickRun >= TRICK_RUN) out.push([w, "😴", "once"]);
  }
  return out;
}

// Hand start: the bot leading the first trick.
export const onDeal = (leader, isBot) => (isBot(leader) ? [[leader, "I've seen this hand before. It ends badly for you", "once"]] : []);

// Hand over. hands: cards left per seat; numDecks; matchWinner (seat or null); scores after the hand.
export function onHandOver({ hands, numDecks, isBot, matchWinner, scores }) {
  const out = [];
  hands.forEach((h, s) => {
    if (isBot(s)) return;
    if (h.length >= SALTY_CARDS) out.push([ANY_BOT, "🧂", "end"]);
    const counts = new Map();
    for (const c of h) counts.set(rankOf(c), (counts.get(rankOf(c)) ?? 0) + 1);
    if (counts.has(TWO) || [...counts.values()].some((n) => n >= BOMB_MIN_SIZE[numDecks])) out.push([ANY_BOT, "bold of you to hold that", "end"]);
  });
  if (matchWinner !== null) {
    const last = Math.min(...scores);
    scores.forEach((sc, s) => {
      if (!isBot(s)) return;
      if (s === matchWinner) out.push([s, "gg ez", "end"]);
      else if (sc > last) out.push([s, "rematch? I need the practice (I don't)", "end"]);
    });
  }
  return out;
}

// A person thought too long, or their move was not the net's top pick (worst: the net's last pick of 3 or more).
export const onSlow = () => [[ANY_BOT, "🥱", "once"]];
export const onMistake = (worst = false) => (worst ? [[ANY_BOT, "nice one, idiot", "once"]] : [[ANY_BOT, "statistically, that was a mistake", "once"]]);
