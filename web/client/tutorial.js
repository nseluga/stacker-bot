// The first-visit tutorial: a 4-player table, first to 3, the player at seat 0 against three bots.
// Hand 1 is a fixed deal played from SCRIPT, every move, until the player goes out first (+2); the coach
// shows each step's `say`. Hand 2 is a fixed strong hand with no coaching; the bots play for real.
// Shared by the server (deals, bot moves, the move check) and the browser (coach text, hinted cards). It lives in
// client/, not engine/: it changes no rules, so the app's engine hash (test/app-client.test.js) stays put.

import { RANK_NAMES, SUIT_SYMBOLS, buildDeck, card } from "../engine/cards.js";

// "10♥" → card id (one deck).
const c = (name) => card(RANK_NAMES.indexOf(name.slice(0, -1)), SUIT_SYMBOLS.indexOf(name.slice(-1)));
const cs = (names) => names.split(" ").map(c).sort((a, b) => a - b);

export const BOT_NAMES = ["Ava", "Ben", "Cal"]; // seats 1, 2, 3, in play order after you

const you1 = cs("3♠ 4♦ 5♣ 7♠ 7♣ 7♦ 7♥ 9♠ 9♥ J♦ J♥ K♣ 2♥");
const DEAL1 = {
  numPlayers: 4,
  hands: [you1, cs("3♦ 4♠ 5♠ 6♠ 8♠ 8♣ 9♣ 10♣ 10♠ 10♦ K♥ A♠ 2♣"), cs("3♣ 3♥ 4♣ 5♦ 6♣ 8♦ 9♦ 10♥ J♣ Q♥ K♦ A♣ 2♠"), cs("4♥ 5♥ 6♦ 6♥ 8♥ J♠ Q♠ K♠ Q♣ Q♦ A♦ A♥ 2♦")],
  turn: 0,
  table: null,
  tableSeat: null,
  passed: [false, false, false, false],
  finishOrder: [],
  openingCard: c("3♠"),
};

// Hand 2: a strong hand for you (a 5-card run from the opening 3♠, a bomb, two aces, two 2s incl. the 2♥);
// the rest dealt round-robin, lowest first, so no bot gets a bomb.
const you2 = cs("3♠ 4♣ 5♦ 6♥ 7♠ 9♠ 9♣ 9♦ 9♥ A♦ A♥ 2♠ 2♥");
const rest = buildDeck(1).filter((x) => !you2.includes(x));
const DEAL2 = {
  numPlayers: 4,
  hands: [you2, ...[0, 1, 2].map((k) => rest.filter((_, i) => i % 3 === k))],
  turn: 0,
  table: null,
  tableSeat: null,
  passed: [false, false, false, false],
  finishOrder: [],
  openingCard: c("3♠"),
};

export const DEALS = [DEAL1, DEAL2]; // hand 1, hand 2; random deals after

// Hand 1, one entry per action in order (passes the server makes by itself included), until you go out.
// action: "pass" or card names. say: the coach's line from this step on, until the next step with one (null keeps
// the last), so it stays up while the bots play fast.
const step = (seat, action, say = null) => ({ seat, action: action === "pass" ? "pass" : cs(action), say });
export const SCRIPT = [
  step(0, "3♠ 4♦ 5♣", "Welcome! Get rid of all your cards before anyone else. You hold the lowest card, 3♠, so you go first, and your play must include it. Play the run 3-4-5 (three ranks in a row): tap the glowing cards, then Play."),
  step(1, "8♣ 9♣ 10♣", "To beat a play, match its shape (here a 3-card run) with a higher top card, or pass. Watch the bots."),
  step(2, "pass"),
  step(3, "J♠ Q♠ K♠"),
  step(0, "pass", "Ava beat your run with 8-9-10, Ben passed, and Cal beat Ava with J-Q-K. Only your bomb (four 7s) beats that, and it's worth saving. Press Pass. A pass sits you out until the round ends."),
  step(1, "pass", "When everyone else passes, the last player to play wins the round and leads the next one."),
  step(3, "6♥"),
  step(0, "K♣", "Cal won the round and led a single 6♥. Beat a single with any higher card: 3 is lowest, 2 is highest, and on a tie the suit decides (♠ < ♣ < ♦ < ♥). Play K♣."),
  step(1, "A♠", "Watch the bots."),
  step(2, "pass"),
  step(3, "pass"),
  step(0, "2♥", "Ava topped you with an ace; Ben and Cal passed. The 2♥ is the highest card in the game: only a bomb can beat it. Play 2♥."),
  step(1, "pass", "Nobody can beat the 2♥ without a bomb, so everyone passes at once. You won the round: you lead next."),
  step(0, "9♠ 9♥", "Your lead: you can play anything. Get rid of your low pair first: play the 9s."),
  step(1, "10♠ 10♦", "Pairs beat lower pairs. Watch."),
  step(2, "pass"),
  step(3, "Q♣ Q♦"),
  step(0, "7♠ 7♣ 7♦ 7♥", "Ava played 10s, Ben passed, Cal played Queens. Your Jacks can't beat Queens, but a bomb (four of a kind) beats anything that isn't a bomb. Bomb them!"),
  step(1, "pass", "Nobody can answer a bomb."),
  step(3, "pass"),
  step(0, "J♦ J♥", "Your round again, and you have just one pair left. Play your Jacks to go out first!"),
];

// Coach lines outside the script.
// The coach's line with `played` actions done this hand (hand 1): the last `say` up to that step, else SAY.out.
export const coachLine = (played) => (played >= SCRIPT.length ? SAY.out : SCRIPT.slice(0, played + 1).findLast((s) => s.say).say);

export const SAY = {
  out: "You went out first: +2 points! The hand ends once a second player is out; watch the bots finish.",
  hand1Over: "First out scores 2 and second out scores 1. First to 3 wins, so you need one more point. Next hand you're on your own, with a strong hand.",
  hand2: "Your turn to play it yourself. Tip: lead low cards early, keep your 2s and your bomb for when you need them.",
  won: "You won the match! You're ready for a real table.",
  lost: "Match over. You're ready for a real table.",
};
