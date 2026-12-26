// Watching someone else's crate: when anyone online opens an Epic or Legendary crate, the server sends "crateWatch"
// to everyone else, and a bar like a friend's invite offers to watch. Watch opens a popup with the opener's avatar and
// their chest shuddering (chest3d.js); "crateSpin" (sent when the server answers the opener) flings it open when their
// shudder ends and rolls the same seeded reel they see. app.js routes the two messages here and gives the bar its
// place (bar), above the invites.
import { avatarSvg } from "./avatars.js";
import { CRATES, ITEMS, RARITY_NAME } from "./cosmetics.js";
import { chestRig, shudderFor, stageHtml } from "./chest3d.js";
import { LID_MS, spinReel } from "./locker.js";

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const reduce = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const W = { bar: null, offers: new Map(), view: null, watching: null, rig: null }; // offers: id → crateWatch message

export function watchInit(bar) {
  W.bar = bar;
  bar.addEventListener("click", (e) => {
    const b = e.target.closest("[data-act]");
    if (!b) return;
    const id = +b.dataset.id, m = W.offers.get(id);
    W.offers.delete(id);
    drawBar();
    if (b.dataset.act === "watchCrate" && m) open(m);
  });
}

function drawBar() {
  W.bar.innerHTML = [...W.offers.values()].map((m) => `<div class="invite watchinv" role="status"><span class="wiav" aria-hidden="true">${avatarSvg(m.look)}</span>` +
    `<span class="ivmsg"><b>${esc(m.from)}</b> is opening ${m.tier === "epic" ? "an" : "a"} <b class="t-${m.tier}">${esc(CRATES[m.tier]?.name ?? "crate")}</b>. Watch the spin?</span>` +
    `<span class="actions"><button type="button" class="btn" data-act="watchCrate" data-id="${m.id}">Watch</button><button type="button" class="btn ghost ivx" data-act="skipCrate" data-id="${m.id}" aria-label="Dismiss">Dismiss</button></span>` +
    `<i class="wibar" style="animation-duration:${m.in}ms" aria-hidden="true"></i></div>`).join("");
}

export function onCrateWatch(m) {
  if (!W.bar || !CRATES[m.tier]) return;
  m.at = Date.now(); // the opener broke it about now: their shudder runs from here
  W.offers.set(m.id, m);
  drawBar();
  // The spin message takes the bar away; this is only in case it never comes (a dropped socket).
  setTimeout(() => { if (W.offers.delete(m.id)) drawBar(); }, m.in + 5000);
}

function overlay() {
  if (W.view) return W.view;
  const v = Object.assign(document.createElement("div"), { id: "watchview", className: "crateview", hidden: true });
  v.innerHTML = `<div class="cvbox"></div>`;
  document.body.append(v);
  v.addEventListener("click", (e) => {
    if (e.target === v || e.target.closest("[data-act=wvClose]")) v.hidden = true, (W.watching = null), W.rig?.stop();
  });
  return (W.view = v);
}
function open(m) {
  const v = overlay();
  W.watching = m;
  v.hidden = false;
  v.firstChild.innerHTML = `<div class="wvwho"><span class="wvav" aria-hidden="true">${avatarSvg(m.look)}</span><span><b>${esc(m.from)}</b><span class="aside">is opening ${m.tier === "epic" ? "an" : "a"} ${esc(CRATES[m.tier].name)}</span></span></div>
${stageHtml(m.tier, null)}
<p class="aside cvsub">It's going to burst…</p><div class="actions cvwait"><button type="button" class="btn ghost" data-act="wvClose">Close</button></div>`;
  // The chest shudders from the start, building to full when the opener's does; the lid flies on crateSpin.
  W.rig?.stop();
  W.rig = chestRig(v.querySelector(".cvstage"), m.tier);
  W.rig.shudder(Math.max(600, m.at + shudderFor(m.tier) - Date.now()));
}

export function onCrateSpin(m) {
  if (W.offers.delete(m.id)) drawBar();
  const w = W.watching, v = W.view;
  if (!w || w.id !== m.id || !v || v.hidden || !ITEMS.has(m.item)) return;
  // The opener's lid flies once their shudder has run (the server holds Epic and Legendary for WATCH_MS; a Legendary's
  // shudder runs past it), then the same pause for the lid and the same reel.
  const rig = W.rig;
  setTimeout(() => {
    if (W.watching !== w || W.rig !== rig) return;
    rig.fling();
    v.querySelector(".cvsub").textContent = "";
    setTimeout(() => {
      if (W.watching !== w) return;
      spinReel(v, m.tier, m.item, m.seed, () => {
        if (W.watching !== w) return;
        const it = ITEMS.get(m.item);
        v.querySelector(".cvwait")?.remove();
        v.firstChild.insertAdjacentHTML("beforeend", `<div class="cvwon r-${it.rarity}"><span class="kick">${esc(w.from)} got ${RARITY_NAME[it.rarity]}</span><b>${esc(it.name)}</b>${m.frags ? `<span class="aside">Already theirs: +${m.frags} fragments.</span>` : ""}</div>
<div class="actions"><button type="button" class="btn" data-act="wvClose">Close</button></div>`);
      });
    }, reduce() ? 0 : LID_MS);
  }, Math.max(0, w.at + shudderFor(m.tier) - Date.now()));
}
