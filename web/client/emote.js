// Emotes: one emoji (or a fixed phrase, below), anything the phone's emoji keyboard can type (skin tones, families, flags).
// Shared by the server (validates what it relays) and the browser (picks the emoji out of the input).
const PICTO = /\p{Extended_Pictographic}|\p{Regional_Indicator}{2}|⃣/u; // keycaps (#️⃣ 1️⃣): a plain character + U+20E3
const ONLY = /^[\p{Extended_Pictographic}\p{Emoji_Component}‍️⃣]+$/u;
const graphemes = (s) => [...new Intl.Segmenter("en", { granularity: "grapheme" }).segment(s)].map((g) => g.segment);

export const isEmote = (s) =>
  typeof s === "string" && s.length > 0 && s.length <= 32 && ONLY.test(s) && PICTO.test(s) && graphemes(s).length === 1;

// The last emoji typed into a text field, or null (letters, or nothing yet).
export const lastEmote = (text) => { const g = graphemes(String(text ?? "")).pop(); return isEmote(g) ? g : null; };

// Fixed phrases sent the same way as an emoji, shown as a speech bubble. The picker shows each as a button.
export const PHRASES = ["Keep it calm"];
export const isPhrase = (s) => PHRASES.includes(s);
