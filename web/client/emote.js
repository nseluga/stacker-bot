// Emotes: one emoji (or a fixed phrase, picture or short typed message, below), anything the phone's emoji keyboard can type (skin tones, families, flags).
// Shared by the server (validates what it relays) and the browser (picks the emoji out of the input).
const PICTO = /\p{Extended_Pictographic}|\p{Regional_Indicator}{2}|⃣/u; // keycaps (#️⃣ 1️⃣): a plain character + U+20E3
const ONLY = /^[\p{Extended_Pictographic}\p{Emoji_Component}‍️⃣]+$/u;
const graphemes = (s) => [...new Intl.Segmenter("en", { granularity: "grapheme" }).segment(s)].map((g) => g.segment);

export const isEmote = (s) =>
  typeof s === "string" && s.length > 0 && s.length <= 32 && ONLY.test(s) && PICTO.test(s) && graphemes(s).length === 1;

// The last emoji typed into a text field, or null (letters, or nothing yet).
export const lastEmote = (text) => { const g = graphemes(String(text ?? "")).pop(); return isEmote(g) ? g : null; };

// Fixed phrases sent the same way as an emoji, shown as a speech bubble. The picker shows each as a button.
// Which ones a player may send is the Locker's, as for pictures (cosmetics.js EMOTES; the server checks).
export const PHRASES = ["Keep it calm", "Lay it down", "beech", "nudie watch", "not calm enough", "chajo", "cyp", "water", "yes king", "guau", "cold brew", "I hate you stackerbot"];
// Renamed phrases: what an older client may still send → its name now.
export const RENAMED = { "Go high": "Lay it down" };
export const isPhrase = (s) => PHRASES.includes(s);
// Emoji every picker offers as a button, before your recent ones. 🥜 is the opposite of "Keep it calm" (server/index.js).
export const NUTS = "🥜";
export const DEFAULT_EMOJI = [NUTS];

// Picture emotes: a token on the wire, an image (under client/) on screen. A client from before a token shows its text.
// Which ones a player may send is the Locker's (cosmetics.js EMOTES; the server checks).
// TODO: more picture emotes (Mic drop, Salty and Big brain were cut; new ones to come).
export const CUSTOM = { "drop-sack": "emotes/drop-sack.svg", shaka: "emotes/shaka.svg", "shave ice": "emotes/shave-ice.svg" };
// Phrases that also animate the sender's avatar while the bubble is up: phrase → [camera.css `.pod.emo-<key>`, an
// optional glyph floated over the face]. A new phrase gets one too, prototyped first (web/README.md, "Emotes").
export const ANIMS = {
  "yes king": ["bounce"], beech: ["rage", "💢"], "Keep it calm": ["zen"], "Lay it down": ["slam"], "nudie watch": ["peek"],
  "not calm enough": ["rattle"], chajo: ["spin"], cyp: ["nod"], water: ["jelly", "💧"], guau: ["reel", "⭐"], "I hate you stackerbot": ["huff", "💔"], "cold brew": ["brew"], // the can and the rest are brew.js, drawn by render.js
};
export const isCustom = (s) => typeof s === "string" && Object.hasOwn(CUSTOM, s);

// Favorites (pref `emoteFav`, client only): a JSON array of emoji, phrases and picture tokens. Anything else is dropped.
const isFav = (s) => isEmote(s) || isPhrase(s) || isCustom(s);
export const parseFavs = (raw) => { try { const a = JSON.parse(raw); return Array.isArray(a) ? [...new Set(a.filter(isFav))] : []; } catch { return []; } };
export const toggleFav = (favs, e) => (favs.includes(e) ? favs.filter((f) => f !== e) : isFav(e) ? [...favs, e] : favs);
export const serializeFavs = (favs) => JSON.stringify(favs.filter(isFav));

// A typed message: 1 to 60 characters after trimming, one line, no control characters. Shown as a speech bubble.
export const TEXT_MAX = 60;
export const isText = (s) => typeof s === "string" && !/[\p{Cc}\p{Zl}\p{Zp}\u202A-\u202E\u2066-\u2069]/u.test(s) && s.trim().length >= 1 && [...s.trim()].length <= TEXT_MAX;
// Anything that shows as a speech bubble, not a floating emoji or picture.
export const isSaid = (s) => !isEmote(s) && !isCustom(s);
// How long one floats over the seat: a typed message stays longer, there is more to read.
export const emoteMs = (s) => (isSaid(s) && !isPhrase(s) ? 4000 : 2500);
