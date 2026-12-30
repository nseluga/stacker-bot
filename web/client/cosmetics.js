// Cosmetics catalog: every avatar part, premade skin, deck, background and picture emote, their rarity, what is free,
// and how crates and the Stacker Pass give them. Data only, no drawing (avatars.js and card-art.js draw). Shared: the
// server imports it to check looks and roll crates, so what one gives and what you may wear are decided there.
//
// Item ids: "<slot>:<key>" for a part (e.g. "hat:crown"), "base:<key>" for a premade skin, "bg:<key>" for a
// background, "emote:<token>" for a picture emote, and "deck:<theme>:<suit>" for one suit of a deck (suit 0-3 is
// ♠ ♣ ♦ ♥, engine/cards.js order). A deck comes in four pieces, its suits, each with its suit's rarity (SUIT_RARITY:
// ♠ common, ♣ rare, ♦ epic, ♥ legendary). Crates give suits like any other item. Anything can come again: a repeat
// turns into fragments, and fragments unlock anything missing that a crate holds (CRAFT_COST by its rarity).
//
// A look is { base, skin, eyes, mouth, face, hair, hairColor, outfit, hat, glasses }. base "custom" builds the bust
// from the parts; any other base is a premade skin, and of the parts only hat and glasses apply (no hat on a skin
// that already wears one). Cards are { 0: theme | null, 1: …, 2: …, 3: … }: one deck on all four suits, or none
// (classic), and only a deck you hold all four suits of. The host's deck is the table's: everyone there plays with it.

export const RARITIES = ["common", "rare", "epic", "legendary"];
export const RARITY_NAME = { common: "Common", rare: "Rare", epic: "Epic", legendary: "Legendary" };

// The creator's tabs, in order. Every slot but skin and hairColor has a "none".
export const SLOTS = ["skin", "eyes", "mouth", "face", "hair", "hairColor", "outfit", "hat", "glasses"];
export const SLOT_NAME = { skin: "Skin", eyes: "Eyes", mouth: "Mouth", face: "Face", hair: "Hair", hairColor: "Hair color", outfit: "Outfit", hat: "Hat", glasses: "Glasses" };

// [key, name, rarity]; rarity "free" is unlocked for everyone.
const PARTS = {
  skin: [["porcelain", "Porcelain", "free"], ["light", "Light", "free"], ["tan", "Tan", "free"], ["golden", "Golden", "free"], ["brown", "Brown", "free"], ["deep", "Deep", "free"],
    ["lime", "Lime", "rare"], ["sky", "Sky", "rare"], ["lilac", "Lilac", "rare"], ["undead", "Undead", "epic"], ["gilded", "Gilded", "legendary"]],
  eyes: [["none", "None", "free"], ["dots", "Dots", "free"], ["happy", "Happy", "free"], ["wide", "Wide", "common"],
    ["sleepy", "Sleepy", "common"], ["wink", "Wink", "rare"], ["angry", "Angry", "rare"], ["dizzy", "Dizzy", "rare"], ["hearts", "Hearts", "epic"], ["stars", "Starry", "epic"], ["laser", "Laser", "legendary"], ["tired", "Tired", "legendary"]],
  mouth: [["none", "None", "free"], ["smile", "Smile", "free"], ["flat", "Flat", "free"], ["grin", "Grin", "common"],
    ["o", "Surprised", "common"], ["smirk", "Smirk", "common"], ["frown", "Frown", "common"], ["tongue", "Tongue", "rare"], ["teeth", "Toothy", "rare"], ["fangs", "Fangs", "epic"]],
  face: [["none", "None", "free"], ["blush", "Blush", "common"],
    ["freckles", "Freckles", "common"], ["bandaid", "Band-aid", "common"], ["mustache", "Mustache", "rare"], ["beard", "Beard", "rare"], ["scar", "Scar", "rare"], ["paint", "War paint", "epic"],
    ["sunscreen", "Sunscreen nose", "rare"], ["hibiscus", "Hibiscus", "epic"]],
  hair: [["none", "None", "free"], ["short", "Short", "free"], ["part", "Side part", "common"],
    ["long", "Long", "free"], ["buzz", "Buzz", "common"], ["bun", "Bun", "rare"], ["mohawk", "Mohawk", "rare"], ["afro", "Afro", "rare"], ["pigtails", "Pigtails", "rare"], ["spiky", "Spiky", "epic"], ["flame", "Flame", "legendary"]],
  hairColor: [["black", "Black", "free"], ["brown", "Brown", "free"], ["blonde", "Blonde", "free"], ["ginger", "Ginger", "free"], ["grey", "Grey", "free"],
    ["pink", "Pink", "rare"], ["blue", "Blue", "rare"], ["green", "Green", "rare"], ["violet", "Violet", "epic"],
    ["sunset", "Sunset", "rare"]],
  outfit: [["plain", "Plain", "free"], ["redtee", "Red tee", "free"], ["bluetee", "Blue tee", "free"], ["hoodie", "Hoodie", "free"],
    ["stripes", "Sailor", "common"], ["overalls", "Overalls", "common"], ["hawaiian", "Hawaiian", "rare"], ["jersey", "Jersey", "rare"], ["suit", "Suit", "rare"], ["labcoat", "Lab coat", "epic"], ["tux", "Tuxedo", "epic"], ["armor", "Armor", "epic"], ["floatie", "Pool floatie", "epic"], ["robe", "Royal robe", "legendary"],
    ["lei", "Flower lei", "rare"]],
  hat: [["none", "None", "free"],
    ["beanie", "Beanie", "common"], ["cap", "Cap", "common"], ["backcap", "Backwards cap", "common"], ["party", "Party hat", "common"], ["chef", "Chef", "rare"], ["cowboy", "Cowboy", "rare"], ["tophat", "Top hat", "rare"], ["propeller", "Propeller", "rare"], ["tricorn", "Tricorn", "epic"], ["horns", "Horns", "epic"], ["halo", "Halo", "epic"], ["crown", "Crown", "legendary"], ["frostcrown", "Frost crown", "legendary"], ["sharkcap", "North Shore cap", "legendary"],
    ["straw", "Straw hat", "common"], ["visor", "Sun visor", "common"], ["palm", "Palm tree", "rare"], ["sunflower", "Sunflower bucket", "epic"]],
  glasses: [["none", "None", "free"],
    ["round", "Round", "common"], ["shades", "Shades", "common"], ["eyepatch", "Eye patch", "rare"], ["goggles", "Goggles", "rare"], ["3d", "3D glasses", "rare"], ["starry", "Star shades", "epic"], ["monocle", "Monocle", "epic"], ["pixel", "Pixel shades", "legendary"],
    ["snorkel", "Snorkel", "common"], ["plumeria", "Plumeria shades", "rare"]],
};

// Premade skins: [key, name, rarity, hat?]. hat false: it already wears one, so the hat slot is off.
const BASES = [["plain", "Default", "free", true], ["plainlong", "Default (long hair)", "free", true], ["custom", "Your own", "free", true],
  ["frog", "Frog", "rare", true], ["cat", "Cat", "rare", true], ["duck", "Duck", "rare", true], ["ghost", "Ghost", "rare", true], ["doctor", "Doctor", "rare", true],
  ["zombie", "Zombie", "epic", true], ["skeleton", "Skeleton", "epic", true], ["alien", "Alien", "epic", true], ["shark", "Shark", "epic", true], ["cowboy", "Cowboy", "epic", false], ["wizard", "Wizard", "epic", false], ["princess", "Princess", "epic", false], ["witch", "Witch", "epic", false],
  ["vampire", "Vampire", "legendary", true], ["robot", "Robot", "legendary", true], ["athena", "Athena", "legendary", false],
  ["bug", "Bug", "legendary", true], ["myco", "Myco", "legendary", false], ["cinnamon", "Cinnamon Roll", "legendary", true],
  ["surfer", "Surfer", "epic", true], ["pineapple", "Pineapple", "epic", false], ["volcano", "Volcano", "legendary", false], ["luau", "Luau", "legendary", false]];

// Decks. Each themes the face cards (J Q K A 2) of all four suits; you unlock it a suit at a time.
// { key, name, blurb, suits?, cards?, about? }: suits names the deck's take on ♠ ♣ ♦ ♥ (default: the suit names);
// cards names single cards by "<suit>:<rank>"; about is a line or two on what a card's art shows, by the same key (every
// 2 has one: it says what its landing animation does), shown when you inspect the card in the Locker. The art is
// card-full.js; a card with no art yet draws the classic face.
export const THEMES = [
  { key: "cms", name: "Sports", blurb: "Stags and Athenas: swim and dive, baseball, track, and the strangest intramurals",
    suits: ["Swim & Dive", "Track & Field", "Baseball", "Intramurals"],
    cards: { "0:J": "Freestyle", "0:Q": "Butterfly", "0:K": "Lifeguard", "0:A": "Anchor Leg", "0:2": "High Dive",
      "1:J": "Hurdler", "1:Q": "Relay", "1:K": "Shot Put", "1:A": "Long Jump", "1:2": "Javelin",
      "2:J": "Catcher", "2:Q": "Pitcher", "2:K": "Slugger", "2:A": "Grand Slam", "2:2": "Home Run",
      "3:J": "Dodgeball", "3:Q": "Cornhole", "3:K": "Trivia Night", "3:A": "Bowling", "3:2": "Innertube Polo" },
    about: { "0:2": "Off the top board: a spring, a swan through the air, and in head first with a splash.",
      "1:2": "Wind up, let it fly, and it comes down point first and sticks, still quivering.",
      "2:2": "The bat meets the pitch dead centre, and the ball is gone.",
      "3:2": "A lob from the inner tube, up over the water and down with a splash in the middle of the pool." } },
  { key: "animals", name: "Animals", blurb: "Birds, mammals, sea life and reptiles",
    suits: ["Birds", "Mammals", "Sea Life", "Reptiles"],
    cards: { "0:J": "Toucan", "0:Q": "Peacock", "0:K": "Eagle", "0:A": "Owl", "0:2": "Hummingbird",
      "1:J": "Fox", "1:Q": "Panda", "1:K": "Lion", "1:A": "Elephant", "1:2": "Wolf",
      "2:J": "Octopus", "2:Q": "Jellyfish", "2:K": "Shark", "2:A": "Sea Turtle", "2:2": "Whale",
      "3:J": "Gecko", "3:Q": "Tortoise", "3:K": "Crocodile", "3:A": "Cobra", "3:2": "Chameleon" },
    about: { "0:2": "A hummingbird darts in and hovers at the blossom for a sip.",
      "1:2": "A wolf on the ridge howls as the full moon swells between the hills.",
      "2:2": "A whale breaches over the waves and blows its spout sky high.",
      "3:2": "A fly buzzes a little too close, and the chameleon's tongue is faster." } },
  { key: "places", name: "Places", blurb: "Mountains, rivers, islands and cities",
    suits: ["Mountains", "Rivers", "Islands", "Cities"],
    cards: { "0:J": "Matterhorn", "0:Q": "Fuji", "0:K": "Everest", "0:A": "Kilimanjaro", "0:2": "Vesuvius",
      "1:J": "Mississippi", "1:Q": "Nile", "1:K": "Amazon", "1:A": "Colorado", "1:2": "Niagara",
      "2:J": "Easter Island", "2:Q": "Santorini", "2:K": "Hawaii", "2:A": "Madagascar", "2:2": "Bermuda",
      "3:J": "New York", "3:Q": "London", "3:K": "Rome", "3:A": "Sydney", "3:2": "Paris" },
    about: { "0:2": "The mountain rumbles, then blows: smoke billows from the crater and lava bombs fly.",
      "1:2": "The falls thunder down, the mist rolls up and a rainbow breaks through it.",
      "2:2": "A ship and a plane lost in the Triangle, and the whirlpool spinning up between them.",
      "3:2": "The Eiffel Tower over the tricolour, sparkling as the lights come on." } },
  // Nate's own (PERSONAL below): never dropped, crafted or listed for anyone else; others see it on his table.
  { key: "mudd", name: "Seed 0", blurb: "Four years at Harvey Mudd: the diamond, the books, the hangs and the people", suits: ["Baseball", "Books", "Hanging", "People"],
    cards: { "0:J": "Glove", "0:Q": "Bat", "0:K": "Cap", "0:A": "Jersey", "0:2": "The Diamond", "1:J": "Problem Set", "1:Q": "Core", "1:K": "Late Nights", "1:A": "Exams", "1:2": "Teapot", "2:J": "Table", "2:Q": "Yard", "2:K": "Speaker", "2:A": "Blue Mountains", "2:2": "Patio", "3:J": "Dorm", "3:Q": "Eats", "3:K": "Mountains", "3:A": "Beach", "3:2": "People" },
    about: { "0:2": "A bat pops up and swings: BOOM, and the ball is gone, out of the park.",
      "1:2": "Teapot hums on its rack, electrified, as if it were training something.",
      "2:2": "Caps, dice and ping-pong balls fly everywhere; when it settles only a few are left on the ground.",
      "3:2": "The people themselves." } },
];
export const SUIT_NAMES = ["Spades", "Clubs", "Diamonds", "Hearts"];
export const SUIT_SYMS = ["♠", "♣", "♦", "♥"];
// The themed ranks, low to high.
export const CARD_RANKS = ["J", "Q", "K", "A", "2"];
// Each suit's rarity as a deck piece: spades are the common pull, hearts the legendary one.
export const SUIT_RARITY = ["common", "rare", "epic", "legendary"];
export const RANK_WORD = { J: "Jack", Q: "Queen", K: "King", A: "Ace", 2: "Two" };
export const themeOf = (key) => THEMES.find((t) => t.key === key) ?? null;
export const themeSuitName = (t, s) => t?.suits?.[s] ?? SUIT_NAMES[s];
export const RANK_NAMES = ["3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2"];

// Backgrounds: whole scenes (client/skins.css). Yours alone: nobody else sees it, at a table either.
// [key, name, rarity]; "patio" is the default (no data-skin attribute). Light and Dark are the plain ones: no scene, free to all.
export const BACKGROUNDS = [["patio", "Patio", "free"], ["light", "Light", "free"], ["dark", "Dark", "free"], ["notebook", "Notebook", "common"],
  ["beach", "Beach Sunset", "epic"], ["alpine", "Alpine", "epic"], ["rooftop", "Rooftop", "rare"], ["moon", "Moon", "rare"], ["pool", "Pool Float", "epic"],
  ["casino", "Casino", "legendary"], ["falls", "Hidden Falls", "epic"]];
// Emotes: [token, name, rarity]. The token is what goes on the wire: a picture (client/emote.js CUSTOM draws it) or
// a phrase (client/emote.js PHRASES). Typed emoji and messages are not items: always free.
export const EMOTES = [["Keep it calm", "Keep it calm", "free"], ["Lay it down", "Lay it down", "free"], ["not calm enough", "not calm enough", "free"],
  ["beech", "beech", "rare"], ["chajo", "chajo", "epic"], ["cyp", "cyp", "rare"], ["water", "water", "epic"], ["nudie watch", "nudie watch", "rare"],
  ["drop-sack", "Drop sack", "rare"], ["yes king", "yes king", "epic"], ["guau", "guau", "epic"],
  ["shave ice", "Shave ice", "common"], ["shaka", "Shaka", "rare"], ["cold brew", "Cold brew", "legendary"],
  ["I hate you stackerbot", "I hate you stackerbot", "common"]];
// TODO: more picture emotes (Mic drop, Salty and Big brain were cut; new ones to come).

// Bomb animations: what everyone at the table sees when you play a bomb (client/bombfx.js; milk is
// client/milkfx.js). [key, name, rarity, blurb]; "normal" is everyone's default: the bomb drops onto
// the pile with a shake and its Bomb tag (extras.css .fx-bomb), nothing more.
export const BOMBS = [["normal", "Normal", "free", "The bomb drops onto the pile with a shake and its Bomb tag. Everyone has it."],
  ["crack", "Shatter", "rare", "It slams down and the table cracks apart."],
  ["nuke", "Nuke", "epic", "A drop, a flash and a mushroom cloud."],
  ["milk", "Milk", "legendary", "A milk carton falls on the table and bursts, right onto the screen."],
  ["coconut", "Coconut", "rare", "A coconut drops onto the pile and cracks open."]];

// Kept from before the Locker: what was free to everyone before it (the four scenes, the phrases, Drop sack, yes king and
// the Wide eyes, Grin, Blush and Side part) stays
// with every account named by the end of server season KEEP_SEASON (shown as Season 1). Anyone after unlocks them.
export const KEEP_SEASON = 2;
export const KEPT = new Set(["bg:notebook", "bg:beach", "bg:alpine", "bg:rooftop",
  "emote:beech", "emote:chajo", "emote:cyp", "emote:water", "emote:nudie watch", "emote:drop-sack",
  "emote:yes king", "eyes:wide", "mouth:grin", "face:blush", "hair:part"]);

// Stacker Pass items: only from that season's pass, never from a crate. id → season ("YYYY-MM").
export const EXCLUSIVE = { "hat:frostcrown": "2026-12", "base:luau": "2027-01" };

// New items with a date: the Pacific day crates start to hold each one (and fragments and trades with them: LOOT). A
// pass item listed here is on its season's pass first and joins the crates when that season is over.
const CRATES_FROM = {
  "2027-01-01": ["emote:I hate you stackerbot"],
  "2027-01-15": ["hat:straw", "hat:visor", "glasses:snorkel", "emote:shave ice", "hat:palm", "bomb:coconut", "base:pineapple", "base:volcano"],
  "2027-02-01": ["emote:shaka", "hairColor:sunset", "face:sunscreen", "glasses:plumeria", "outfit:lei", "hat:sunflower", "face:hibiscus", "base:surfer", "bg:falls", "emote:cold brew"],
};

// Auras: an item that changes the table around whoever wears it, in the lobby and in game, for everyone there
// (render.js; style.css "Frost aura"). Some legendaries get one; every Stacker Pass's last tier item always does
// (test/aura.test.js holds that). id → aura key. "frost": the wearer's quarter of the table ices over with icicles; they stand on ice, snow on their shoulders.
// "bloom": the same quarter in flowers and leaves, petals drifting off it.
export const AURAS = { "hat:frostcrown": "frost", "base:luau": "bloom" };
// The aura a look (render.js avatar: a look object, a premade skin key, or null) wears, or null.
export function auraOf(look) {
  if (!look) return null;
  if (typeof look === "string") return AURAS[`base:${look}`] ?? null;
  const ids = [`base:${look.base}`, ...["hat", "glasses", "outfit", "hair", "eyes", "mouth", "face", "skin"].map((s) => `${s}:${look[s]}`)];
  for (const id of ids) if (AURAS[id]) return AURAS[id];
  return null;
}

// Given to one person, never dropped or listed for anyone else (server/index.js KEEPSAKES hands it out).
export const PERSONAL = new Set(["base:bug", "base:myco", "base:cinnamon", "hat:sharkcap", "deck:mudd:0", "deck:mudd:1", "deck:mudd:2", "deck:mudd:3"]);

// id → { id, kind: "part" | "base" | "deck" | "bg" | "emote" | "bomb", slot?, key, name, rarity, exclusive?, from?, shows? }; a deck piece also
// has theme and suit. from: the day crates start to hold it (CRATES_FROM); shows: the day the Locker starts to list it.
export const ITEMS = new Map();
for (const [slot, list] of Object.entries(PARTS)) for (const [key, name, rarity] of list) ITEMS.set(`${slot}:${key}`, { id: `${slot}:${key}`, kind: "part", slot, key, name, rarity });
for (const [key, name, rarity, hat] of BASES) ITEMS.set(`base:${key}`, { id: `base:${key}`, kind: "base", key, name, rarity, hat });
for (const t of THEMES)
  for (const suit of [0, 1, 2, 3]) {
    const id = `deck:${t.key}:${suit}`;
    ITEMS.set(id, { id, kind: "deck", key: t.key, theme: t.key, suit, rarity: SUIT_RARITY[suit], name: `${t.name}: ${themeSuitName(t, suit)} ${SUIT_SYMS[suit]}` });
  }
for (const [key, name, rarity] of BACKGROUNDS) ITEMS.set(`bg:${key}`, { id: `bg:${key}`, kind: "bg", key, name, rarity });
for (const [key, name, rarity] of EMOTES) ITEMS.set(`emote:${key}`, { id: `emote:${key}`, kind: "emote", key, name, rarity });
for (const [key, name, rarity, blurb] of BOMBS) ITEMS.set(`bomb:${key}`, { id: `bomb:${key}`, kind: "bomb", key, name, rarity, blurb });
for (const [id, season] of Object.entries(EXCLUSIVE)) ITEMS.get(id).exclusive = season;
for (const id of PERSONAL) ITEMS.get(id).personal = true;
for (const [day, ids] of Object.entries(CRATES_FROM)) for (const id of ids) ITEMS.get(id).from = ITEMS.get(id).shows = day;
export const deckId = (theme, suit) => `deck:${theme}:${suit}`;
// A deck's four pieces, which of them you hold, and whether you hold them all (then you can play with it).
export const deckPieces = (theme) => [0, 1, 2, 3].map((s) => deckId(theme, s));
export const deckHave = (owned, theme) => deckPieces(theme).filter((id) => owned.has(id)).length;
export const deckComplete = (owned, theme) => !!themeOf(theme) && deckHave(owned, theme) === 4;
// The one deck a cards map wears (null: classic).
export const deckOf = (cards) => (cards && typeof cards === "object" ? [0, 1, 2, 3].map((s) => cards[s]).find((t) => typeof t === "string" && themeOf(t)) ?? null : null);
export const deckCards = (theme) => Object.fromEntries([0, 1, 2, 3].map((s) => [s, theme || null]));

// Decks from before the suit pieces (PR 6's Locker): their pieces no longer exist. Each one a player held is
// replayed as fragments, what a repeat of it was worth (the deck's rarity then), so nothing earned is lost.
const OLD_DECKS = { garden: "common", pirates: "rare", jungle: "rare", spooky: "epic", space: "epic", royal: "legendary" };
export function oldPieceFrags(id) {
  const m = typeof id === "string" && !ITEMS.has(id) && /^deck:([a-z]+)(?::|$)/.exec(id);
  return m && Object.hasOwn(OLD_DECKS, m[1]) ? FRAGMENTS[OLD_DECKS[m[1]]] : 0;
}

export const partsOf = (slot) => PARTS[slot].map(([key]) => ITEMS.get(`${slot}:${key}`));
export const bases = () => BASES.map(([key]) => ITEMS.get(`base:${key}`));
export const isFree = (id) => ITEMS.get(id)?.rarity === "free";
export const owns = (owned, id) => isFree(id) || owned.has(id);

// What a new custom bust starts as; and the look everyone has until they pick one (the plain white bust).
export const CUSTOM_START = { skin: "light", eyes: "dots", mouth: "smile", face: "none", hair: "short", hairColor: "brown", outfit: "bluetee", hat: "none", glasses: "none" };
export const DEFAULT_LOOK = { base: "plain", ...CUSTOM_START };

// Anything unknown or not owned falls back to the default for that slot. Always returns a full look.
export function cleanLook(look, owned = new Set()) {
  const l = look && typeof look === "object" ? look : {};
  const out = { base: typeof l.base === "string" && ITEMS.has(`base:${l.base}`) && owns(owned, `base:${l.base}`) ? l.base : "plain" };
  for (const slot of SLOTS) {
    const k = l[slot];
    out[slot] = typeof k === "string" && ITEMS.has(`${slot}:${k}`) && owns(owned, `${slot}:${k}`) ? k : CUSTOM_START[slot];
  }
  return out;
}
// The whole deck wears one theme: the first deck named in cards that you hold all four suits of, else classic.
export function cleanCards(cards, owned = new Set()) {
  const c = cards && typeof cards === "object" ? cards : {};
  return deckCards([0, 1, 2, 3].map((s) => c[s]).find((t) => typeof t === "string" && deckComplete(owned, t)) ?? null);
}
// The background worn: an owned one, else the default.
export const cleanBg = (bg, owned = new Set()) => (typeof bg === "string" && ITEMS.has(`bg:${bg}`) && owns(owned, `bg:${bg}`) ? bg : "patio");
// The bomb animation played: an owned one, else the normal landing.
export const cleanBomb = (bomb, owned = new Set()) => (typeof bomb === "string" && ITEMS.has(`bomb:${bomb}`) && owns(owned, `bomb:${bomb}`) ? bomb : "normal");
// Whether a look shows a hat: not on a premade skin that already wears one.
export const hatAllowed = (look) => ITEMS.get(`base:${look.base}`)?.hat !== false;
// ---- crates ----
// Crates come in four qualities and hold avatar items (parts, skins), scenes, picture emotes and deck suits. Winning
// a match, and the first Locker visit each day, give a crate of a quality rolled by DROP_ODDS; the Stacker Pass gives
// more. Opening one picks a rarity by the crate's odds (percent, shown to players as is), then any item of it, owned or
// not: a repeat gives fragments.
export const CRATES = {
  common: { name: "Common crate", odds: { common: 70, rare: 24, epic: 5, legendary: 1 } },
  rare: { name: "Rare crate", odds: { common: 40, rare: 42, epic: 15, legendary: 3 } },
  epic: { name: "Epic crate", odds: { common: 15, rare: 45, epic: 32, legendary: 8 } },
  legendary: { name: "Legendary crate", odds: { common: 0, rare: 30, epic: 45, legendary: 25 } },
};
// An earned crate's quality (match win, daily crate), in percent.
export const DROP_ODDS = { common: 80, rare: 15, epic: 4, legendary: 1 };
// Crate tiers from before the four qualities (PR 6), and the card pack of a build that never shipped: replayed as
// Common crates.
export const OLD_TIERS = { win: "common", second: "common", pack: "common" };
// A real tier name (not "constructor" or anything else off Object.prototype).
export const isTier = (tier) => typeof tier === "string" && Object.hasOwn(CRATES, tier);
// What a crate can hold: every item that isn't free, a Stacker Pass exclusive or personal.
// It grows by itself: stockCrates(day) adds the dated items (CRATES_FROM) that are out by that Pacific day. The server
// calls it before it answers a Locker or trade message, the page when its locker comes (`day`); until then, undated only.
export const LOOT = [];
let today = "";
export function stockCrates(day = "") {
  if (day === today && LOOT.length) return;
  today = day;
  LOOT.splice(0, LOOT.length, ...[...ITEMS.values()].filter((it) => it.rarity !== "free" && !it.exclusive && !it.personal && (!it.from || day >= it.from)));
}
stockCrates();
// Whether the Locker may list an item yet: a new one stays a secret until its day.
export const isOut = (it) => !it.shows || today >= it.shows;
export const DECK_LOOT = LOOT.filter((it) => it.kind === "deck");
// Whether fragments can unlock an item: anything a crate can hold.
export const craftable = (id) => LOOT.includes(ITEMS.get(id));

// Fragments: an item from a crate or the pass that you already hold gives FRAGMENTS[rarity]; unlocking a missing item
// (anything a crate holds: suits, parts, skins, scenes, emotes, bombs) costs CRAFT_COST[rarity], four repeats' worth.
// Stacker Pass exclusives can't be unlocked this way.
export const FRAGMENTS = { common: 5, rare: 10, epic: 25, legendary: 60 };
export const CRAFT_COST = { common: 20, rare: 40, epic: 100, legendary: 240 };

const pickRarity = (odds, rand) => {
  let x = rand() * 100;
  for (const r of RARITIES) { if (x < odds[r]) return r; x -= odds[r]; }
  return "common";
};
export const rollDrop = (rand = Math.random) => pickRarity(DROP_ODDS, rand);
// Open one crate: a list of item ids, one long (a list so a bigger crate could hold more). Any item of the rolled
// rarity, owned or not (owned is kept for callers; a repeat is paid in fragments by the locker). A rarity with no loot
// moves to the next one down, then up.
export function rollCrate(tier, owned, rand = Math.random) {
  if (!isTier(tier)) return [];
  const i = RARITIES.indexOf(pickRarity(CRATES[tier].odds, rand));
  const order = [...RARITIES.slice(0, i + 1).reverse(), ...RARITIES.slice(i + 1)];
  for (const r of order) {
    const pool = LOOT.filter((it) => it.rarity === r);
    if (pool.length) return [pool[Math.floor(rand() * pool.length)].id];
  }
  return [];
}
// Whether a crate would give you anything (false only with no loot at all).
export const canGive = (tier, owned) => isTier(tier) && LOOT.length > 0;
// Filler for the crate's opening reel: n items at the crate's odds (owned or not; it is only the show), no item twice
// and never skip (the prize, placed by the caller). A rarity whose items are used up gives way to the nearest one left.
export function reelItems(tier, n, rand = Math.random, skip = null) {
  const left = new Map(RARITIES.map((r) => [r, LOOT.filter((it) => it.rarity === r && it.id !== skip)]));
  const out = [];
  for (let k = 0; k < n; k++) {
    const i = RARITIES.indexOf(pickRarity(CRATES[tier].odds, rand));
    const r = [...RARITIES.slice(0, i + 1).reverse(), ...RARITIES.slice(i + 1)].find((q) => left.get(q).length);
    if (!r) break; // fewer items than tiles: the reel is shorter
    const pool = left.get(r);
    out.push(pool.splice(Math.floor(rand() * pool.length), 1)[0].id);
  }
  return out;
}

// Watched openings: an Epic or Legendary crate is announced to everyone online, and its spin waits WATCH_MS so they
// can tap to watch. The server sends the opener and the watchers the same seed, so every screen rolls the same reel.
export const WATCHED = new Set(["epic", "legendary"]);
export const WATCH_MS = 3000;
// A small seeded random (mulberry32): the same seed gives the same numbers on every device.
export function seeded(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---- Stacker Pass ----
// Seasons are calendar months in Pacific time, "YYYY-MM"; the same month is the leaderboard season. XP comes from
// play: XP.hand per hand played, XP.place[i] for finishing a match in place i (1st first), XP.firstWin for the first
// match won each day. Every XP_PER_TIER XP reaches the next tier; each tier holds one reward to claim. Past the last
// tier, every XP_PER_TIER * 2 XP gives a Common crate until the season ends.
export const XP = { hand: 10, place: [40, 20, 10], firstWin: 100 };
export const XP_PER_TIER = 250;
const TZ = "America/Los_Angeles";
export const dayOf = (t) => new Date(t).toLocaleDateString("en-CA", { timeZone: TZ }); // "YYYY-MM-DD"
export const hourOf = (t) => Number(new Date(t).toLocaleString("en-US", { timeZone: TZ, hour: "numeric", hourCycle: "h23" })); // 0 to 23
export const seasonOf = (t) => dayOf(t).slice(0, 7);
// When the season holding time t ends: midnight Pacific on the 1st of the next month.
export function seasonEndAfter(t) {
  const [y, m] = seasonOf(t).split("-").map(Number);
  // Midnight Pacific is 08:00 UTC in winter (PST) and 07:00 in summer (PDT); take the one that is the 1st locally.
  for (const h of [7, 8]) { const c = Date.UTC(y, m, 1, h); if (dayOf(c).endsWith("-01") && !dayOf(c - 1).endsWith("-01")) return c; }
  return Date.UTC(y, m, 1, 8);
}

// Each season's track, tier 1 first: { crate: quality } or { item: id }. A month with no entry gets the plain
// crates-only track.
export const PASSES = {
  "2026-12": { tiers: [
    { crate: "common" }, { item: "hat:party" }, { item: "mouth:smirk" }, { crate: "rare" }, { item: "base:ghost" },
    { item: "outfit:hawaiian" }, { crate: "common" }, { item: "hat:tophat" }, { crate: "rare" }, { item: "base:alien" },
    { item: "eyes:hearts" }, { crate: "epic" }, { item: "glasses:monocle" }, { crate: "legendary" }, { item: "hat:frostcrown" },
  ] },
  // Season 2: flowers and the outdoors in Hawaii.
  "2027-01": { tiers: [
    { item: "emote:shaka" }, { crate: "common" }, { item: "hairColor:sunset" }, { crate: "common" }, { item: "face:sunscreen" },
    { crate: "rare" }, { crate: "common" }, { item: "glasses:plumeria" }, { crate: "rare" }, { crate: "epic" },
    { crate: "common" }, { item: "outfit:lei" }, { crate: "rare" }, { crate: "common" }, { item: "hat:sunflower" },
    { crate: "common" }, { crate: "rare" }, { item: "face:hibiscus" }, { crate: "common" }, { item: "base:surfer" },
    { crate: "rare" }, { crate: "common" }, { crate: "epic" }, { crate: "rare" }, { item: "bg:falls" },
    { crate: "common" }, { crate: "rare" }, { item: "emote:cold brew" }, { crate: "legendary" }, { item: "base:luau" },
  ] },
};
// A pass's own items show from its first day.
for (const [season, { tiers }] of Object.entries(PASSES)) for (const { item } of tiers) if (ITEMS.get(item)?.from || ITEMS.get(item)?.exclusive) ITEMS.get(item).shows = `${season}-01`;
const PLAIN_TRACK = Array.from({ length: 30 }, (_, i) => ({ crate: (i + 1) % 10 === 0 ? "epic" : (i + 1) % 3 === 0 ? "rare" : "common" }));
// The number players see: December 2026 is Season 1 (the ladder's season line, render.js sn, counts the same way).
export function seasonNo(season) { const [y, m] = season.split("-").map(Number); return (y - 2026) * 12 + m - 11; }
// Seconds a move at a ranked table, by the server's season number: 20 from season 3 (shown as Season 2), 30 before.
export const rankedSecs = (season) => (season >= 3 ? 20 : 30);
export const passFor = (season) => ({ name: `Season ${seasonNo(season)}`, tiers: PASSES[season]?.tiers ?? PLAIN_TRACK });
// Tier n's reward and the XP it needs; past the track, the repeating Common crate. null for n < 1.
export function tierOf(season, n) {
  const { tiers } = passFor(season);
  if (!Number.isInteger(n) || n < 1) return null;
  if (n <= tiers.length) return { ...tiers[n - 1], xp: n * XP_PER_TIER };
  return { crate: "common", xp: tiers.length * XP_PER_TIER + (n - tiers.length) * XP_PER_TIER * 2 };
}

// The one-time apology for season 2's uncounted solo quits (scripts/backfill-quits.js gives the crate): the same words in
// the popup (client/locker.js, showFix) and on phones (server/index.js, NOTICE). fix: { quits, before, after }, each side
// { rating, rank }, before null with no rated match then; or {} for someone who was not on the season's board.
export const SORRY = { key: "solo-quit", tier: "epic", title: "We're sorry, we got the ratings wrong",
  bug: "If you quit a ranked match against 3 bots after the first game, it should have counted as last place. Because of a bug it didn't count at all, and our own help page told you so.",
  count: ({ quits }) => (quits === undefined ? "" : quits === 0 ? "You never did this." : `You did this ${quits === 1 ? "once" : `${quits} times`} this season.`),
  effect: ({ quits }) => (quits === undefined ? "We've now added those matches to this season's ratings." : quits ? "We've now added those matches, which changed your rating:" : "Your rating is the same, but adding other people's could move your place:"),
  moves: ({ before, after }) => (after ? [["Rating", before && `${before.rating}`, `${after.rating}`], ["Leaderboard place", before && `#${before.rank}`, `#${after.rank}`]] : []),
  close: "It's fixed from now on. Leaving before the first game ends still costs nothing. We're sorry for the mistake, and for changing ratings partway through the season.",
  crate: "To say sorry, we've put an Epic crate in your locker." };

// ---------- trades ----------
// Friends trade items a crate can hold (craftable: not free, not season-exclusive, not personal) and fragments. An
// offer names what each side gives; the other side accepts, declines or counters (which ends it and makes the
// counter-offer the other way). TRADE_ITEMS: the most items one side can put in.
export const TRADE_ITEMS = 8;
export const tradable = (id) => typeof id === "string" && craftable(id);
