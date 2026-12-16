// Card drawing. Pure: card id in, SVG markup out. No game or network state lives here.
// Stacker face: cream stock, a tinted suit band down the left edge, condensed corner index
// (so a fanned or overlapped card still shows its rank), center pip or face letter.

import { BAD_DECK, RANK_NAMES, SUIT_SYMBOLS, cardText, deckOf, rankOf, suitOf } from "/engine/cards.js";
import { CARD_ART_CSS, fullBack, isFullArt, themedCenter } from "./card-art.js";

// The deck you play with, as a cards map { 0..3: theme | null } (cosmetics.js cleanCards): it draws cards off the
// table (reviews, the tutorial). At a table every card is drawn in the table's deck, the host's (render.js passes
// lobby.deck). setCardThemes() is called when your locker loads or changes.
let THEMED = { 0: null, 1: null, 2: null, 3: null };
export const setCardThemes = (t) => { THEMED = { 0: null, 1: null, 2: null, 3: null, ...(t && typeof t === "object" ? t : {}) }; };
// Whether a theme has art for this card yet (a theme can ship before its art: its cards draw the classic face).
export const hasArt = (theme, id) => themedCenter(theme, rankOf(id), suitOf(id)) !== "";

const rankName = (c) => RANK_NAMES[rankOf(c)];

// "pair of Qs", "run 5–8", "J♥"; falls back to the card list when the pattern is missing.
export function describePlay(cards, pattern) {
  const ids = [...cards].sort((a, b) => a - b);
  const g = pattern?.groupSize;
  if (!g) return ids.map(cardName).join(" ");
  const r = `${rankName(ids.at(-1))}s`;
  if (pattern.kind === "bomb") return `bomb, ${ids.length} ${r}`;
  if (pattern.kind === "run") return `${["", "", "pair ", "triple "][g] ?? `${g}× `}run ${rankName(ids[0])}–${rankName(ids.at(-1))}`;
  return g === 1 ? cardName(ids[0]) : g === 2 ? `pair of ${r}` : `${["", "", "", "three", "four"][g] ?? g} ${r}`;
}

const RED_SUITS = new Set([2, 3]); // ♦ ♥
const FACES = new Set([8, 9, 10]); // J Q K

// "3♠", or "3♠ (bad copy)" where the engine writes "3♠'".
export const cardName = (id) => cardText(id).replace("'", "") + (deckOf(id) === BAD_DECK && cardText(id).endsWith("'") ? " (bad copy)" : "");

// One card face as an <svg> string. The element carries data-card="<id>" for click handling.
// options: selected (outlined), dim (greyed, e.g. placed elsewhere), small (log rows: bigger index, no pip).
// themes: a cards map to draw with instead of yours (the table's deck, or the locker's previews).
export function cardSvg(id, { selected = false, dim = false, small = false, themes = THEMED } = {}) {
  const r = rankOf(id);
  const rank = RANK_NAMES[r];
  const suit = SUIT_SYMBOLS[suitOf(id)];
  const bad = deckOf(id) === BAD_DECK;
  const classes = ["card", RED_SUITS.has(suitOf(id)) ? "red" : "black"];
  if (selected) classes.push("selected");
  if (dim) classes.push("dim");
  if (small) classes.push("small");
  classes.push(bad ? "bad-copy" : "good-copy");
  const big = small ? 1.5 : 1;
  // 2-deck games (.decks2 on a parent): the whole face carries a light wash, red on the good copy and black on
  // the bad (lower) one, whatever the suit. One-deck games hide it.
  const tint = `<rect class="tint" x=".6" y=".6" width="58.8" height="82.8" rx="5"/>`;
  // The deck colour is the card's own border: the rim has the face's outline and is drawn last (over the band),
  // and CARD_CSS hides the face's 1px stroke under .decks2. Red on the good copy, black on the bad one.
  const rim = `<rect class="rim" x=".6" y=".6" width="58.8" height="82.8" rx="5" stroke="${bad ? "#1a1a1a" : "#c8443a"}" stroke-width="3.2"/>`;
  const ix = (extra = "") =>
    `<g ${extra}><text class="rk" x="5" y="${17 * big}" font-size="${(rank === "10" ? 14 : 16) * big}">${rank}</text>` +
    `<text class="su" x="5.5" y="${30 * big + (small ? 3 : 0)}" font-size="${12 * big}">${suit}</text></g>`;
  const theme = !small && r >= 8 ? themes?.[suitOf(id)] : null;
  const art = theme ? themedCenter(theme, r, suitOf(id)) : ""; // "" when the theme has no art for it yet
  if (art) classes.push("themed", `r${rank}`);
  // A full-art theme's face covers the whole card (its own tint, bands and outline), so it goes under the indexes.
  if (art && isFullArt(theme))
    return `<svg class="${classes.join(" ")}" data-card="${id}" viewBox="0 0 60 84" role="img" aria-label="${cardName(id)}">` +
      `<rect class="cf" x=".6" y=".6" width="58.8" height="82.8" rx="5"/>${art}${tint}${ix()}${ix('transform="rotate(180 30 42)"')}${rim}</svg>`;
  const center = small ? "" : art ? art : FACES.has(r)
    ? `<text class="face" x="31" y="55" text-anchor="middle" font-size="30">${rank}</text>`
    : `<text class="pip" x="31" y="57" text-anchor="middle" font-size="${rank === "A" ? 34 : 26}">${suit}</text>`;
  return (
    `<svg class="${classes.join(" ")}" data-card="${id}" viewBox="0 0 60 84" role="img" aria-label="${cardName(id)}">` +
    `<rect class="cf" x=".6" y=".6" width="58.8" height="82.8" rx="5"/>${tint}<rect class="band" x=".6" y=".6" width="15" height="82.8" rx="4.5"/>` +
    `${ix()}${center}${small ? "" : ix('transform="rotate(180 30 42)"')}${rim}</svg>`
  );
}

// A face-down card. The pattern follows the deck: a deck's back is its faces' background in line work (card-full.js
// fullBack), the classic deck's a diamond grid. The colours follow your background theme (.back-fill, --back-ink in
// skins.css). theme: the deck's theme key, or null for classic.
const DIAMONDS = `<path d="${Array.from({ length: 21 }, (_, i) => { const x = -80 + i * 7; return `M${x} 4L${x + 76} 80M${x + 76} 4L${x} 80`; }).join("")}"/>`;
const BACKS = new Map(); // theme → markup: a table draws dozens of backs on every redraw
export const cardBackSvg = (theme = null) => {
  const key = isFullArt(theme) ? theme : null;
  if (!BACKS.has(key)) BACKS.set(key, backSvg(key));
  return BACKS.get(key);
};
const backSvg = (theme) =>
  `<svg class="card back" viewBox="0 0 60 84" role="img" aria-label="face-down card"><defs><clipPath id="cb-in"><rect x="4" y="4" width="52" height="76" rx="3"/></clipPath></defs>` +
  `<rect class="cf" x=".6" y=".6" width="58.8" height="82.8" rx="5"/><rect x="4" y="4" width="52" height="76" rx="3" class="back-fill"/>` +
  `<g class="back-pat" clip-path="url(#cb-in)">${fullBack(theme) || DIAMONDS}</g><rect class="back-rim" x="4" y="4" width="52" height="76" rx="3"/></svg>`;

// Several cards in a row, lowest first.
export function cardsSvg(ids, options = {}) {
  return [...ids].sort((a, b) => a - b).map((id) => cardSvg(id, options)).join("");
}

// The styles the drawing needs; app.js / review.js include this once via <style>.
export const CARD_CSS = `
.card { display: block; width: var(--cw, 3.4rem); height: auto; flex: none; overflow: visible; }
.card.small { width: var(--cws, 1.9rem); }
.card .cf { fill: #ece3d1; stroke: #3a352e; stroke-width: 1; }
.card .band { opacity: .1; }
.card .rk, .card .face { font-family: "Big Shoulders Display", Impact, sans-serif; font-weight: 900; }
.card .su, .card .pip { font-family: system-ui, sans-serif; }
.card.red text, .card.red .band { fill: #a63a30; } .card.black text, .card.black .band { fill: #262833; }
.card .tint { opacity: 0; pointer-events: none; } .decks2 .card .tint { opacity: .12; }
.card.good-copy .tint { fill: #c0392b; } .card.bad-copy .tint { fill: #111; }
.card .rim { fill: none; opacity: 0; pointer-events: none; } .decks2 .card .rim { opacity: 1; }
.card.selected .cf { stroke: #dca457; stroke-width: 3.5; }
.decks2 .card .cf { stroke: none; } .decks2 .card.selected .rim { stroke: #dca457; }
.card.dim { opacity: .32; }
.card.back .back-fill { fill: #5a3028; } .card.back { --back-ink: #dca457; color: var(--back-ink); }
.card.back .back-pat { fill: none; stroke: var(--back-ink); stroke-width: .9; opacity: .55; } .card.back .back-rim { fill: none; stroke: var(--back-ink); stroke-width: 1.2; }
.card.back .back-pat:has(.back-own) { opacity: 1; } .card.back:has(.back-own) .back-rim { stroke: #5ff0ff; }
${CARD_ART_CSS}`;
