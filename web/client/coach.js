// The tutorial's coach: one bright bubble that slides to whatever it points at. A spotlight dims the rest of the
// screen around the target, and a bouncing finger marks a control to press. The bubble lives on <body>, outside
// #screen, so re-renders don't reset it; showTip runs after every render and moves it only when the target moves.

const dim = Object.assign(document.createElement("div"), { className: "tipdim", hidden: true });
const finger = Object.assign(document.createElement("div"), { className: "tipfinger", hidden: true, textContent: "👆" });
const box = Object.assign(document.createElement("div"), { className: "tip", hidden: true, role: "status" });
box.setAttribute("aria-live", "polite");
document.body.append(dim, finger, box);
let shown = "", onTap = null, onAct = null;
dim.addEventListener("click", () => onTap?.());
// A button in the bubble (data-act) goes to the app; a tap anywhere else on it counts as "continue".
box.addEventListener("click", (e) => { const b = e.target.closest("[data-act]"); if (b) onAct?.(b); else onTap?.(); });
export const onTipAct = (f) => (onAct = f);

const PAD = 8, GAP = 14;
const union = (els) => {
  const rs = els.map((e) => e.getBoundingClientRect()).filter((r) => r.width);
  if (!rs.length) return null;
  const l = Math.min(...rs.map((r) => r.left)), t = Math.min(...rs.map((r) => r.top));
  return { left: l, top: t, width: Math.max(...rs.map((r) => r.right)) - l, height: Math.max(...rs.map((r) => r.bottom)) - t };
};

// tip: { els (elements to point at; [] = mid-screen), say, tap (wait for a tap anywhere), press (a control to press:
// the finger shows), html (extra buttons), skip (label of a skip button, data-act="tipSkip") }, or null to hide.
// next: called on a tap when tap is set.
export function showTip(tip, next = null) {
  onTap = tip?.tap ? next : null;
  if (!tip) { box.hidden = dim.hidden = finger.hidden = true; shown = ""; return; }
  const key = tip.say + (tip.html ?? "") + !!tip.tap;
  if (key !== shown) {
    shown = key;
    box.innerHTML = `<p></p>${tip.html ?? ""}<div class="tiprow">${tip.tap ? `<span class="tiptap">Tap to continue</span>` : ""}${tip.skip ? `<button type="button" class="tipskip" data-act="tipSkip">${tip.skip}</button>` : ""}</div>`;
    box.querySelector("p").textContent = tip.say;
    box.classList.remove("pop"); void box.offsetWidth; box.classList.add("pop"); // replay the pop-in for a new line
  }
  box.hidden = false;
  const vw = innerWidth, vh = innerHeight;
  const r = union(tip.els) ?? { left: vw / 2, top: vh * 0.42, width: 0, height: 0 };
  const lit = tip.tap || tip.press;
  dim.hidden = !lit;
  dim.classList.toggle("catch", !!tip.tap);
  Object.assign(dim.style, r.width ? { left: `${r.left - PAD}px`, top: `${r.top - PAD}px`, width: `${r.width + 2 * PAD}px`, height: `${r.height + 2 * PAD}px` }
    : { left: `${vw / 2}px`, top: `${vh / 2}px`, width: "0px", height: "0px" });
  dim.classList.toggle("lit", !!r.width);
  // Above the target when there is room, else below; centred on it, kept on screen.
  const bw = box.offsetWidth, bh = box.offsetHeight;
  const above = r.top - GAP - PAD - bh > 8;
  const y = !r.width ? r.top - bh / 2 : above ? r.top - PAD - GAP - bh : r.top + r.height + PAD + GAP;
  const cx = r.left + r.width / 2;
  const x = Math.max(8, Math.min(vw - bw - 8, cx - bw / 2));
  box.style.transform = `translate(${Math.round(x)}px, ${Math.round(Math.max(8, Math.min(vh - bh - 8, y)))}px)`;
  box.style.setProperty("--ax", `${Math.round(cx - x)}px`);
  box.dataset.side = !r.width ? "none" : above ? "above" : "below";
  finger.hidden = !tip.press || !r.width;
  if (!finger.hidden) finger.style.transform = `translate(${Math.round(cx - 16)}px, ${Math.round(above ? r.top + r.height - 10 : r.top - 30)}px)${above ? "" : " rotate(180deg)"}`;
}
