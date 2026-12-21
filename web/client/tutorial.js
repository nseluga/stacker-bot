// The first-visit tutorial: a 4-player table, first to 3, the player at seat 0 against three bots.
// Hand 1 is a fixed deal played from SCRIPTS[0], every move, until the player goes out first (+2). Hand 2 is a
// fixed strong hand whose opening follows SCRIPTS[1] (a bot leads 6-7, the game waits on your turn); after that
// the bots play for real. The coach (client/coach.js) shows each of your steps' tips, one short bubble at a time.
// Shared by the server (deals, bot moves, the move check) and the browser (tips, hinted cards). It lives in
// client/, not engine/: it changes no rules, so the app's engine hash (test/app-client.test.js) stays put.

import { RANK_NAMES, SUIT_SYMBOLS, card } from "../engine/cards.js";

// "10♥" → card id (one deck).
const c = (name) => card(RANK_NAMES.indexOf(name.slice(0, -1)), SUIT_SYMBOLS.indexOf(name.slice(-1)));
const cs = (names) => names.split(" ").map(c).sort((a, b) => a - b);

export const BOT_NAMES = ["Ava", "Ben", "Cal"]; // seats 1, 2, 3, in play order after you

const deal = (hands) => ({
  numPlayers: 4,
  hands: hands.map(cs),
  turn: 0,
  table: null,
  tableSeat: null,
  passed: [false, false, false, false],
  finishOrder: [],
  openingCard: c("3♠"),
});

const DEAL1 = deal([
  "3♠ 4♦ 5♣ 7♠ 7♣ 7♦ 7♥ 9♠ 9♥ J♦ J♥ K♣ 2♥",
  "3♦ 4♠ 5♠ 6♠ 8♠ 8♣ 9♣ 10♣ 10♠ 10♦ K♥ A♠ 2♣",
  "3♣ 3♥ 4♣ 5♦ 6♣ 6♦ 8♦ 9♦ 10♥ J♣ Q♥ A♣ 2♠",
  "4♥ 5♥ 6♥ 8♥ J♠ Q♠ K♠ K♦ Q♣ Q♦ A♦ A♥ 2♦",
]);
// Hand 2: a strong hand for you (a 5-card run from the opening 3♠, a bomb of 9s, two aces, two 2s). Cal holds the
// only run that beats yours and a 6-7 to lead after; no bot holds a bomb or another 5-card run.
const DEAL2 = deal([
  "3♠ 4♣ 5♦ 6♥ 7♠ 9♠ 9♣ 9♦ 9♥ A♦ A♥ 2♠ 2♥",
  "4♦ 5♣ 7♥ 8♣ 10♣ 10♦ J♣ Q♠ Q♦ Q♥ K♠ K♥ 2♣",
  "3♦ 3♥ 4♥ 5♥ 6♦ 8♦ 8♥ 10♥ J♦ J♥ K♣ A♠ 2♦",
  "3♣ 4♠ 5♠ 6♠ 6♣ 7♣ 7♦ 8♠ 10♠ J♠ Q♣ K♦ A♣",
]);

export const DEALS = [DEAL1, DEAL2]; // hand 1, hand 2; random deals after

// A tip: where the bubble points (a target name, see TARGETS in app.js; null: mid-screen) and what it says.
const t = (at, say) => ({ at, say });
// One action in order (passes the server makes by itself included). action: "pass" or card names. tips, on your
// steps: shown one at a time while the game waits on you; all but the last wait for a tap, the last points at
// what to do (the glowing cards, then Play; or Pass).
const step = (seat, action, ...tips) => ({ seat, action: action === "pass" ? "pass" : cs(action), tips });
export const SCRIPTS = [
  [
    step(0, "3♠ 4♦ 5♣", t(null, "Empty your hand first to win!"), t("cards", "3♠ goes first. Play 3-4-5")),
    step(1, "8♣ 9♣ 10♣"),
    step(2, "pass"),
    step(3, "J♠ Q♠ K♦"),
    step(0, "pass", t("pile", "Same shape, higher card wins"), t("pile", "Runs rank by their highest card: K♦ beats 10♣"), t("pass", "Can't beat it? Pass")),
    step(1, "pass"),
    step(3, "K♠"),
    step(0, "K♣", t("seat3", "Everyone passed. Cal leads"), t("pile", "Same rank? Suit wins: ♠ ♣ ♦ ♥"), t("cards", "K♣ beats K♠")),
    step(1, "A♠"),
    step(2, "pass"),
    step(3, "pass"),
    step(0, "2♥", t("cards", "2s are highest. Play 2♥")),
    step(1, "pass"),
    step(0, "9♠ 9♥", t("pile", "You won the round. Lead anything"), t("cards", "Play your pair")),
    step(1, "10♠ 10♦"),
    step(2, "pass"),
    step(3, "Q♣ Q♦"),
    step(0, "7♠ 7♣ 7♦ 7♥", t("cards", "Four of a kind: a bomb! It beats anything")),
    step(1, "pass"),
    step(3, "pass"),
    step(0, "J♦ J♥", t("cards", "Last pair. Go out!")),
  ],
  [
    step(0, "3♠ 4♣ 5♦ 6♥ 7♠", t("cards", "Runs can be longer. Play all 5")),
    step(1, "pass"),
    step(2, "pass"),
    step(3, "4♠ 5♠ 6♠ 7♣ 8♠"),
    step(0, "pass", t("pass", "Save your bomb. Pass")),
    // Round 2: a bot leads 6-7; the game waits on your turn while the coach explains it.
    step(3, "6♣ 7♦"),
    step(0, "pass", t("pile", "6-7 counts as a run: 5-6-7!"), t("pile", "Only when leading a round"), t("pile", "To beat it, play a run of 3"), t("pass", "You have no run. Pass")),
  ],
];

// Tips outside the script.
export const TIPS = {
  out: [t("scores", "+2 for going out first!")],
  hand1Over: [t("scores", "First to 3 wins"), t("next", "Tap Ready")],
  solo: [t(null, "Your turn. You're on your own now!")],
  won: [t(null, "You won! 🎉")],
  lost: [t(null, "Good game!")],
};

// The site tour on the home screen: each step points at a tab and waits for you to open it.
// tab: the step is done once that tab is open. tap: the step waits for a tap instead.
export const TOUR = [
  { at: '[data-act="create"]', say: "Start a game here", tab: "play", tap: true },
  { at: ".joinbox", say: "Got a table code? Join here", tab: "play", tap: true },
  { at: "#tab-friends", say: "Tap Friends to play together", tab: "friends" },
  { at: "#tab-ranks", say: "Tap Ranks for the leaderboard", tab: "ranks" },
  { at: "#tab-profile", say: "Tap Profile for your stats", tab: "profile" },
  { at: '.pdoor[href="#locker"]', say: "Your Locker: avatar, decks and crates", tab: "profile", tap: true },
  { at: "#tab-learn", say: "Tap Learn for rules and practice", tab: "learn" },
  { at: null, say: "You're all set!", done: true },
];
