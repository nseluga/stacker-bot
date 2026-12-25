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
    const r = row.getBoundingClientRect(), b = el.getBoundingClientRect();
    // As shares of the row, which may still be growing in, or be a different width on the next screen (the main bar).
    const key = row.matches(".nav") ? PICKED : row, was = last.get(key), now = { el, x: (b.left - r.left) / r.width, y: (b.top - r.top) / b.height, w: b.width / r.width };
    last.set(key, now);
    if (!was || was.el === el || matchMedia("(prefers-reduced-motion: reduce)").matches) continue;
    const full = parseFloat(getComputedStyle(el, "::before").width) / el.offsetWidth, wide = full * was.w / now.w; // the light's width, in buttons
    el.animate([{ translate: `${(was.x - now.x) / now.w / wide * 100}% ${(was.y - now.y) * 100}%`, width: `${wide * 100}%` }, { translate: "0% 0%", width: `${full * 100}%` }],
      { duration: 260, easing: EASE, pseudoElement: "::before" });
  }
}

// From one menu page to another (render() in app.js): the new page is up in the same frame the old one goes, and settles
// from the side its tab is on (dir), or from a little small or large (way). It starts half there, never from nothing: a
// phone that paints its first frame late shows a swap, not an empty floor. `had`: homeParts() before, as what home kept
// stays put; `was`: where the bar stood. On a laptop it slides from there to its new place and size; on a phone it never moves.
export function settle(screen, dir, way, was, had) {
  const go = (el, from, to = {}, more) => el.animate([from, to], { duration: 200, easing: "cubic-bezier(.2, .6, .3, 1)", ...more });
  const faint = { opacity: .35 }, move = dir ? { ...faint, translate: `${dir * 16}px 0` } : { ...faint, scale: way === "in" ? .985 : 1.015 };
  const parts = homeParts(screen), bar = screen.querySelector(".tabs.nav");
  for (const el of parts) if (!had.has(el)) el.matches(".panel") ? go(el, faint, {}, { pseudoElement: "::before" }) : go(el, move); // the bar on the panel moves by itself
  for (const el of screen.children) if (el !== bar && !el.matches(".home")) go(el, move);
  for (const a of screen.getAnimations({ subtree: true })) if (a.animationName === "rise") a.finish(); // the page is what arrives, not its rows one by one
  if (!bar || !was || getComputedStyle(bar).position === "fixed") return;
  const wide = bar.getBoundingClientRect().width;
  bar.style.width = `${was.width}px`; // where the bar would be at its old width: the slide starts from there
  const at = bar.getBoundingClientRect();
  bar.style.width = "";
  go(bar, { translate: `${was.left - at.left}px ${was.top - at.top}px`, width: `${was.width}px` }, { width: `${wide}px` }, { duration: 240, easing: EASE });
}

// The leaderboard's next 25 (dir 1) or the 25 before.
export const turnPage = (list, dir) => list.animate([{ opacity: .35, translate: `${dir * 16}px 0` }, {}], { duration: 200, easing: "cubic-bezier(.2, .6, .3, 1)" });

// A table, or home again after one: it comes in from a little small when it is deeper in, from a little large on the way
// back, under the fading picture of the old screen. What holds things fixed to the window only fades, as a scale would
// move them with it. It waits a moment for the old one to clear, or for a few frames there would be text on top of text.
// `seen` runs once the new page is mostly there (80%).
export function arrive(screen, way, seen) {
  // A big page takes a phone 0.1 s or more to paint, and a fade runs on while it does: the first frame seen was the end
  // of it. So both halves stand still until the new page has been painted and frames come on time again. It waits at
  // .01: Safari paints nothing at 0, and a table then came in whole.
  const html = document.documentElement, held = [];
  html.classList.add("held");
  whenCalm(() => { html.classList.remove("held"); for (const a of held) a.play(); setTimeout(seen, 180); }, 2, 300);
  const go = (el, from, more) => { const a = el.animate([from, {}], { duration: 240, easing: EASE, ...more }); a.pause(); held.push(a); }, wait = { delay: 60, fill: "backwards", easing: "ease" }; // EASE is half done in 40 ms: a page would pop in, not fade
  const none = { opacity: .01 }, grow = { ...none, scale: way === "in" ? .96 : 1.03 };
  const bar = screen.querySelector(".tabs.nav"), fixed = bar && getComputedStyle(bar).position === "fixed";
  for (const el of screen.children) if (!el.matches(".home") && !(el === bar && fixed)) go(el, el.matches(".sheetwrap, .rvscreen") ? none : grow, wait);
  for (const el of screen.querySelectorAll(":scope > .home > .hero, .home > .panel > .panes")) go(el, grow, wait);
  const home = screen.querySelector(":scope > .home > .panel");
  if (home) go(home, none, { ...wait, pseudoElement: "::before" }); // its backing; the bar on it stays as it is
  if (fixed) go(bar, { translate: "0 100%" });
}

// What home shows now: its hero, its panel's backing (as the panel), a banner, the open tab's page.
export function homeParts(screen) {
  const panel = screen.querySelector(".home > .panel"), on = (el) => el.getClientRects().length && getComputedStyle(el).visibility !== "hidden";
  const parts = [...screen.querySelectorAll(".home > .hero, .home > .panel > :not(.tabs, .panes), .home .pane")].filter(on);
  return new Set(panel && getComputedStyle(panel, "::before").display !== "none" ? [...parts, panel] : parts);
}

// Runs fn once the phone has caught up: this many frames in a row came on time, or `most` ms have gone.
export function whenCalm(fn, need = 3, most = 500, on = 0, was = 0, end = performance.now() + most) {
  requestAnimationFrame((t) => { on = t - was < 25 ? on + 1 : 0; if (on >= need || t > end) fn(); else whenCalm(fn, need, most, on, t, end); });
}

// Play an element's CSS animation again from the start.
export function replay(el) {
  el.style.animation = "none"; void el.offsetWidth; el.style.animation = "";
}
