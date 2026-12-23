// Puts new HTML on the screen by changing only what differs, so whatever stays keeps its element: it can glide to its
// new state, a tap that began on it still counts, and a focused field keeps its keyboard. Afterwards the page holds
// exactly the new HTML, bar the clocks below.
//
// Clocks are the custom properties that say how far along an animation is (ms since it began). A page built from
// scratch needs them to carry on where the last one was. An element that stayed is already running, so a clock that
// describes the same run is left alone (writing it would jump the animation); a new run writes it and starts over.
const CLOCK = /(?:--(b?ph|fel|tel|el|sk|hel|pmel|shel|swel|bel|jel|rem|l0)|animation-delay)\s*:\s*(-?[\d.]+)(?:ms)?\s*;?/g;
const SAME = 250; // ms: two readings of one start differ by a slow frame at most; two events in one spot are further apart
const wroteAt = new WeakMap(); // element -> when its clocks were written (missing: when the screen was)
let drawnAt = 0, drawnKey = null;

const styleOf = (n) => n.getAttribute("style") ?? "";
const still = (css) => css.replace(CLOCK, "").replace(/[\s;]+/g, "");
// The moment each clock's animation began (the turn clock counts down instead: the moment it ends). Looping ones never restart.
function starts(css, at) {
  const out = {};
  for (const [, name = "delay", ms] of css.matchAll(CLOCK)) if (!/^(b?ph|l0)$/.test(name)) out[name] = name === "rem" ? at + Number(ms) : at - Math.abs(ms);
  return out;
}

// What makes a child the same child as before: its id, data-key, card or seat, else its kind and place among its like.
function label(n) {
  if (n.nodeType !== 1) return n.nodeName;
  if (n.className === "dd") n = n.querySelector("select"); // dropdown.js wraps each select
  const own = n.id || n.getAttribute("data-key") || n.getAttribute("data-card") || n.getAttribute("data-seat");
  return own ? `${n.nodeName}#${own}` : `${n.nodeName}.${(n.getAttribute("class") ?? "").split(" ")[0]}`;
}
function labels(nodes) {
  const seen = {};
  return nodes.map((n) => { const k = label(n); return `${k}/${(seen[k] = (seen[k] ?? 0) + 1)}`; });
}

const bare = (sel) => {
  const c = sel.cloneNode(true);
  for (const a of ["hidden", "tabindex", "data-dd", "disabled"]) c.removeAttribute(a);
  for (const o of c.querySelectorAll("[selected]")) o.removeAttribute("selected");
  return c.outerHTML;
};
function patchSelect(live, fresh) {
  const sel = live.querySelector("select");
  if (bare(sel) !== bare(fresh)) return live.replaceWith(fresh);
  sel.disabled = fresh.disabled;
  if (sel.value !== fresh.value) { sel.value = fresh.value; sel.dispatchEvent(new Event("change")); } // doesn't bubble: only dropdown.js relabels
}

// run: an ancestor's animation starts over, so every clock below it is written too. inherited: clocks the new HTML sets
// further up, which the page may hold older readings of; an added element needs the new ones.
function patch(live, fresh, now, run = false, inherited = "") {
  if (live.nodeType !== 1) { if (live.nodeValue !== fresh.nodeValue) live.nodeValue = fresh.nodeValue; return; }
  if (live.className === "dd" && fresh.nodeName === "SELECT") return patchSelect(live, fresh);
  if (live.dataset.word !== undefined && live.dataset.word === fresh.textContent) return; // Casino's reel wrote its own letters
  if (!run && fresh.nodeName === "svg" && live.isEqualNode(fresh)) return; // art, nearly all of a table's elements

  const was = styleOf(live), css = styleOf(fresh), clocks = (css.match(CLOCK) ?? []).join("");
  const before = starts(was, wroteAt.get(live) ?? drawnAt);
  const restart = Object.entries(starts(css, now)).some(([k, t]) => !(Math.abs(t - before[k]) < SAME));
  const top = restart && !run;
  run ||= restart;
  if (run) wroteAt.set(live, now);
  for (const { name } of [...live.attributes]) if (!fresh.hasAttribute(name) && !(name === "open" && live.nodeName === "DETAILS")) live.removeAttribute(name);
  for (const { name, value } of fresh.attributes) if (name !== "style" && live.getAttribute(name) !== value) live.setAttribute(name, value);
  if (css && (run ? was !== css : still(was) !== still(css))) live.setAttribute("style", run ? css : `${css.replace(CLOCK, "")};${(was.match(CLOCK) ?? []).join("")}`);

  if (live.nodeName === "INPUT") {
    if (live.type === "checkbox" || live.type === "radio") live.checked = fresh.checked;
    else if (live !== document.activeElement && live.value !== fresh.value) live.value = fresh.value;
  }
  if (live.reviewKey === undefined) patchKids(live, fresh, now, run, inherited + clocks); // a mounted review draws itself (keepReview)
  // Every animation below goes to its first frame; with the clocks just written, that is where a new page would have it.
  if (top) for (const a of live.getAnimations?.({ subtree: true }) ?? []) if (a.animationName) a.currentTime = 0;
}

function patchKids(live, fresh, now, run, clocks) {
  const old = [...live.childNodes], byLabel = new Map(labels(old).map((k, i) => [k, old[i]]));
  const want = [...fresh.childNodes], keys = labels(want), keep = new Set(keys);
  for (const [k, n] of byLabel) if (!keep.has(k)) n.remove(); // first, so what stays rarely has to move: moving restarts animations
  let at = live.firstChild;
  want.forEach((n, i) => {
    const have = byLabel.get(keys[i]);
    if (!have) {
      if (clocks && !run && n.nodeType === 1) n.setAttribute("style", clocks + styleOf(n));
      wroteAt.set(n, now);
      for (const d of n.querySelectorAll?.("[style]") ?? []) wroteAt.set(d, now);
      return live.insertBefore(n, at);
    }
    if (have === at) at = at.nextSibling; else live.insertBefore(have, at);
    patch(have, n, now, run, clocks);
  });
}

// key: which screen this is. The same one again is patched; another (or null) is built fresh.
export function paint(el, html, key) {
  const now = performance.now();
  if (key === null || key !== drawnKey) { el.innerHTML = html; drawnKey = key; drawnAt = now; return; }
  const t = document.createElement("template");
  t.innerHTML = html;
  patchKids(el, t.content, now, false, "");
}
