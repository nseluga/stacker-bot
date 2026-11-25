// Card drawing. Pure: card id in, SVG markup out. No game or network state lives here.
// Own drawing (rank + suit glyphs on a rounded rectangle); the design pass replaces this file.

import { BAD_DECK, RANK_NAMES, SUIT_SYMBOLS, cardText, deckOf, rankOf, suitOf } from "/engine/cards.js";

const RED_SUITS = new Set([2, 3]); // ♦ ♥

// One card face as an <svg> string. The element carries data-card="<id>" for click handling.
// options: selected (lifted + outlined), dim (greyed, e.g. not playable), small (history rows).
export function cardSvg(id, { selected = false, dim = false, small = false } = {}) {
  const rank = RANK_NAMES[rankOf(id)];
  const suit = SUIT_SYMBOLS[suitOf(id)];
  const bad = deckOf(id) === BAD_DECK;
  const classes = ["card", RED_SUITS.has(suitOf(id)) ? "red" : "black"];
  if (selected) classes.push("selected");
  if (dim) classes.push("dim");
  if (small) classes.push("small");
  if (bad) classes.push("bad-copy");
  // A bad copy (the lower of two identical cards, 2-deck games) gets a corner mark and a tint.
  const badMark = bad ? `<path d="M0 0h16L0 16z" class="bad-corner"/>` : "";
  return (
    `<svg class="${classes.join(" ")}" data-card="${id}" viewBox="0 0 50 70" role="img" aria-label="${cardText(id)}">` +
    `<rect x="1" y="1" width="48" height="68" rx="6" class="card-face"/>${badMark}` +
    `<text x="25" y="27" text-anchor="middle" class="card-rank">${rank}</text>` +
    `<text x="25" y="56" text-anchor="middle" class="card-suit">${suit}</text></svg>`
  );
}

// A face-down card (other seats' hands).
export const cardBackSvg = () =>
  `<svg class="card back" viewBox="0 0 50 70" role="img" aria-label="face-down card"><rect x="1" y="1" width="48" height="68" rx="6" class="card-back"/></svg>`;

// Several cards in a row, lowest first.
export function cardsSvg(ids, options = {}) {
  return [...ids].sort((a, b) => a - b).map((id) => cardSvg(id, options)).join("");
}

// The styles the drawing needs; app.js / review.js include this once via <style> or style.css @import.
export const CARD_CSS = `
.card { width: 3.1rem; height: auto; flex: none; cursor: default; transition: transform .08s; }
.card.small { width: 1.9rem; }
.card-face { fill: #fff; stroke: #556; stroke-width: 1.5; }
.card-back { fill: #3a5a8c; stroke: #223; stroke-width: 1.5; }
.card-rank { font: 700 24px system-ui, sans-serif; }
.card-suit { font: 26px system-ui, sans-serif; }
.card.red text { fill: #c62828; } .card.black text { fill: #111; }
.card.bad-copy .card-face { fill: #eef1f6; } .bad-corner { fill: #8a94a6; }
.card.selected { transform: translateY(-.6rem); } .card.selected .card-face { stroke: #1565c0; stroke-width: 3; }
.card.dim { opacity: .45; }
`;
