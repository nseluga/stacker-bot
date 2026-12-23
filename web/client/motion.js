// The app's motion that CSS alone can't do; the speeds and curves are in style.css (:root, "Motion").
//
// glide: in a row of choices (tabs, filters, number pickers) the lit background is the chosen one's ::before. When the
// choice changes, it starts at the old choice's place and size and slides to the new one, so it reads as one highlight.
export const PICKERS = ".tabs, .lktabs, .lkslots, .seg, .segrow";
const CHOSEN = '[aria-selected="true"], [aria-current="page"], [aria-pressed="true"], input:checked + span';
const EASE = "cubic-bezier(.2, .8, .25, 1)", PICKED = {};
const last = new WeakMap(); // row -> the choice it showed, and where. The main bar is one row to the player, on every screen that has it.

export function glide(root = document) {
  for (const row of root.querySelectorAll(PICKERS)) {
    const el = row.querySelector(CHOSEN);
    if (!el?.offsetWidth) continue; // none chosen, or the row is hidden
    const r = row.getBoundingClientRect(), b = el.getBoundingClientRect(), k = row.offsetWidth / r.width; // k: the screen may still be growing in
    const key = row.matches(".nav") ? PICKED : row, was = last.get(key), now = { el, x: (b.left - r.left) * k, y: (b.top - r.top) * k, w: el.offsetWidth };
    last.set(key, now);
    if (!was || was.el === el || matchMedia("(prefers-reduced-motion: reduce)").matches) continue;
    el.animate([{ translate: `${was.x - now.x}px ${was.y - now.y}px`, width: `${was.w}px` }, { translate: "0 0", width: `${now.w}px` }],
      { duration: 260, easing: EASE, pseudoElement: "::before" });
  }
}

// A new screen comes in: from a little small when it is deeper in, from a little large on the way back. What holds things
// fixed to the window only fades, as a scale would move them with it; the phone's tab bar rises into place, unless the
// screen before had it too (barred): then it never moved.
export function arrive(screen, way, barred) {
  const go = (el, from) => el.animate([from, {}], { duration: 240, easing: EASE }), grow = { opacity: 0, scale: way === "in" ? .95 : 1.04 };
  const bar = screen.querySelector(".tabs.nav"), fixed = bar && getComputedStyle(bar).position === "fixed";
  for (const el of screen.children) if (!el.matches(".home") && !(fixed && el === bar)) go(el, el.matches(".sheetwrap, .rvscreen") ? { opacity: 0 } : grow);
  for (const el of screen.querySelectorAll(":scope > .home > .hero, .home > .panel > .panes")) go(el, grow);
  if (fixed && !barred) go(bar, { translate: "0 100%" });
}

// Play an element's CSS animation again from the start.
export function replay(el) {
  el.style.animation = "none"; void el.offsetWidth; el.style.animation = "";
}
