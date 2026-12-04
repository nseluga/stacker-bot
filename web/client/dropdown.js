// Swaps every native <select> for a button + slide-down listbox. The hidden select stays the
// source of truth: picking an option sets its value and fires the usual bubbling "change".
let uid = 0;
let openDd = null;
// A pick can trigger a server re-render that replaces the select; put focus back on its successor.
let refocus = null;
const keyOf = (sel) => sel.dataset.seat ?? sel.className;
const CHEVRON = `<svg class="dd-chev" viewBox="0 0 12 12" aria-hidden="true"><path d="M2.5 4.5 6 8l3.5-3.5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
const CHECK = `<svg class="dd-check" viewBox="0 0 12 12" aria-hidden="true"><path d="M2.5 6.5 5 9l4.5-6" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>`;

function enhance(sel) {
  if (sel.dataset.dd) return;
  sel.dataset.dd = "1";
  const id = `dd${++uid}`;
  const wrap = document.createElement("span");
  wrap.className = "dd";
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "dd-btn";
  btn.setAttribute("aria-haspopup", "listbox");
  btn.setAttribute("aria-expanded", "false");
  btn.setAttribute("aria-controls", id);
  const label = sel.getAttribute("aria-label") ?? sel.closest("label")?.firstChild?.textContent?.trim();
  const list = document.createElement("ul");
  list.className = "dd-list";
  list.id = id;
  list.setAttribute("role", "listbox");
  list.tabIndex = -1;
  if (label) list.setAttribute("aria-label", label);
  sel.before(wrap);
  wrap.append(btn, list, sel);
  sel.hidden = true;
  sel.tabIndex = -1;

  let active = 0;
  const opts = () => [...list.children];
  const enabled = (i) => !sel.options[i].disabled;
  const sync = () => {
    const o = sel.options[sel.selectedIndex];
    btn.innerHTML = `<span class="dd-val">${o ? o.textContent.replace(/[&<>]/g, (c) => `&#${c.charCodeAt(0)};`) : ""}</span>${CHEVRON}`;
    if (label) btn.setAttribute("aria-label", `${label}: ${o?.textContent ?? ""}`);
    btn.disabled = sel.disabled;
  };
  const setActive = (i) => {
    opts().forEach((li, k) => li.classList.toggle("on", k === i));
    active = i;
    const li = opts()[i];
    if (li) { list.setAttribute("aria-activedescendant", li.id); li.scrollIntoView({ block: "nearest" }); }
  };
  const step = (dir) => {
    for (let i = active + dir; i >= 0 && i < sel.options.length; i += dir) if (enabled(i)) return setActive(i);
  };
  const open = () => {
    if (sel.disabled) return;
    openDd?.close(false);
    list.innerHTML = [...sel.options].map((o, i) =>
      `<li id="${id}-${i}" role="option" aria-selected="${i === sel.selectedIndex}"${o.disabled ? ' aria-disabled="true"' : ""}>${CHECK}<span></span></li>`).join("");
    opts().forEach((li, i) => { li.lastChild.textContent = sel.options[i].textContent; });
    wrap.dataset.open = "";
    btn.setAttribute("aria-expanded", "true");
    // Keep the list on screen: slide it left if it runs off the right, but never past the left edge.
    list.style.left = "";
    const r = list.getBoundingClientRect(), vw = document.documentElement.clientWidth;
    const shift = Math.max(8 - r.left, Math.min(0, vw - 8 - r.right));
    if (shift) list.style.left = `${shift}px`;
    setActive(Math.max(0, sel.selectedIndex));
    list.focus({ preventScroll: true });
    openDd = { close };
  };
  function close(refocus = true) {
    if (!("open" in wrap.dataset)) return;
    delete wrap.dataset.open;
    btn.setAttribute("aria-expanded", "false");
    list.removeAttribute("aria-activedescendant");
    if (openDd?.close === close) openDd = null;
    if (refocus) btn.focus();
  }
  const pick = (i) => {
    if (!enabled(i)) return;
    const changed = sel.selectedIndex !== i;
    sel.selectedIndex = i;
    sync();
    close();
    refocus = { key: keyOf(sel), at: Date.now() };
    if (changed) sel.dispatchEvent(new Event("change", { bubbles: true }));
  };

  btn.addEventListener("click", () => ("open" in wrap.dataset ? close() : open()));
  btn.addEventListener("keydown", (e) => {
    if (["ArrowDown", "ArrowUp"].includes(e.key)) { e.preventDefault(); open(); }
  });
  list.addEventListener("keydown", (e) => {
    const k = e.key;
    if (k === "ArrowDown") step(1);
    else if (k === "ArrowUp") step(-1);
    else if (k === "Home") { active = -1; step(1); }
    else if (k === "End") { active = sel.options.length; step(-1); }
    else if (k === "Enter" || k === " ") pick(active);
    else if (k === "Escape") close();
    else if (k === "Tab") return close(false);
    else if (k.length === 1) {
      const n = sel.options.length;
      for (let d = 1; d <= n; d++) {
        const i = (active + d) % n;
        if (enabled(i) && sel.options[i].textContent.trim().toLowerCase().startsWith(k.toLowerCase())) { setActive(i); break; }
      }
    } else return;
    e.preventDefault();
  });
  list.addEventListener("click", (e) => {
    e.preventDefault(); // inside a <label>, the click would otherwise re-click .dd-btn and reopen the list
    const li = e.target.closest("li");
    if (li) pick(opts().indexOf(li));
  });
  list.addEventListener("pointermove", (e) => {
    const i = opts().indexOf(e.target.closest("li"));
    if (i >= 0 && i !== active && enabled(i)) setActive(i);
  });
  list.addEventListener("focusout", (e) => { if (!wrap.contains(e.relatedTarget)) close(false); });
  sel.addEventListener("change", sync);
  new MutationObserver(sync).observe(sel, { attributes: true, attributeFilter: ["disabled"] });
  sync();
  if (refocus?.key === keyOf(sel) && Date.now() - refocus.at < 2000 && (!document.activeElement || document.activeElement === document.body)) btn.focus({ preventScroll: true });
}

document.addEventListener("pointerdown", (e) => { if (openDd && !e.target.closest(".dd[data-open]")) openDd.close(false); });
const scan = (root) => root.querySelectorAll?.("select:not([data-dd])").forEach(enhance);
new MutationObserver((ms) => ms.forEach((m) => m.addedNodes.forEach((n) => n.nodeType === 1 && (n.matches("select") ? enhance(n) : scan(n)))))
  .observe(document.body, { childList: true, subtree: true });
scan(document);
