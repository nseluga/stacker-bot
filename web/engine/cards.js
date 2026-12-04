// Cards and dealing. Port of src/stacker/cards.py; the Python engine wins on any difference.
//
// A card is one integer: rank * 8 + suit * 2 + deck. Integer order is the game's card order:
// rank first (3 lowest, 2 highest), then suit (♠ < ♣ < ♦ < ♥), then deck (bad copy just below
// the good copy). With one deck every card is a good copy.

export const RANK_NAMES = ["3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2"];
export const SUIT_SYMBOLS = ["♠", "♣", "♦", "♥"];
export const SUIT_LETTERS = ["s", "c", "d", "h"];
export const BAD_DECK = 0;
export const GOOD_DECK = 1;

export const card = (rank, suit, deck = GOOD_DECK) => rank * 8 + suit * 2 + deck;
export const rankOf = (c) => c >> 3;
export const suitOf = (c) => (c >> 1) & 3;
export const deckOf = (c) => c & 1;

export const byCard = (a, b) => a - b;

export function cardText(c) {
  return RANK_NAMES[rankOf(c)] + SUIT_SYMBOLS[suitOf(c)] + (deckOf(c) === BAD_DECK ? "'" : "");
}

// Player count → table setup. Cards left after dealing go aside.
export const CONFIGS = {
  3: { numDecks: 1, handSize: 17 },
  4: { numDecks: 1, handSize: 13 },
  5: { numDecks: 1, handSize: 10 },
  6: { numDecks: 2, handSize: 17 },
  7: { numDecks: 2, handSize: 14 },
  8: { numDecks: 2, handSize: 13 },
};

// Every card in play, lowest to highest: 52 for 1 deck, 104 for 2.
export function buildDeck(numDecks) {
  if (numDecks !== 1 && numDecks !== 2) throw new Error(`numDecks must be 1 or 2, got ${numDecks}`);
  const decks = numDecks === 1 ? [GOOD_DECK] : [BAD_DECK, GOOD_DECK];
  const cards = [];
  for (let rank = 0; rank < RANK_NAMES.length; rank++)
    for (let suit = 0; suit < SUIT_SYMBOLS.length; suit++) for (const deck of decks) cards.push(card(rank, suit, deck));
  return cards;
}

// Who leads the first round, and the card their opening play must include: the lowest dealt card.
export function findOpening(hands) {
  let leaderSeat = null;
  let openingCard = null;
  hands.forEach((hand, seat) => {
    for (const c of hand)
      if (openingCard === null || c < openingCard) {
        leaderSeat = seat;
        openingCard = c;
      }
  });
  if (openingCard === null) throw new Error("no cards were dealt");
  return { leaderSeat, openingCard };
}

// Web-only: 5 to 8 players may pick the other deck count. Hand size follows the home rules' pattern,
// floor(cards / players), which every CONFIGS row already matches (e.g. 8 players, 1 deck: 6 cards each).
export const DECK_CHOICE = [5, 6, 7, 8];
export const handSize = (numPlayers, numDecks) => Math.floor((52 * numDecks) / numPlayers);

// Deals a deck already in a fixed order: seats take consecutive blocks, the rest goes aside.
export function dealFromOrder(deckOrder, numPlayers, numDecks = CONFIGS[numPlayers]?.numDecks) {
  const config = CONFIGS[numPlayers];
  if (!config) throw new Error(`numPlayers must be 3 to 8, got ${numPlayers}`);
  const size = numDecks === config.numDecks ? config.handSize : handSize(numPlayers, numDecks);
  const deckSize = 52 * numDecks;
  if (deckOrder.length !== deckSize) throw new Error(`${numPlayers} players need ${deckSize} cards, got ${deckOrder.length}`);
  const hands = [];
  for (let seat = 0; seat < numPlayers; seat++) hands.push(deckOrder.slice(seat * size, (seat + 1) * size).sort(byCard));
  const aside = deckOrder.slice(numPlayers * size);
  return { hands, aside, ...findOpening(hands) };
}

// Shuffle and deal. random() returns a float in [0, 1), like Math.random.
export function deal(numPlayers, random = Math.random, numDecks = CONFIGS[numPlayers]?.numDecks) {
  if (!CONFIGS[numPlayers]) throw new Error(`numPlayers must be 3 to 8, got ${numPlayers}`);
  const deck = buildDeck(numDecks);
  for (let i = deck.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [deck[i], deck[j]] = [deck[j], deck[i]];
  }
  return dealFromOrder(deck, numPlayers, numDecks);
}
