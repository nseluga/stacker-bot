// The crate on the opening and watching screens: the 3D chest (chest3d.js), from its first frame. Its code is loaded ahead
// (loadCrate) with the first "locker" message; if it is still on its way the space stays empty, never the flat
// drawing first. crate-art.js's flat crate is only for a phone with no 3D, or a load that fails or takes over WAIT_MS.
import { crateArt, crateOpenArt } from "./crate-art.js";

const WAIT_MS = 4000;
const opens = new WeakMap(); // the 3D chest in a .cvcrate → how to throw its lid back
let lib = null, loading = null;

export const loadCrate = () => (loading ??= import("./chest3d.js").then((m) => { lib = m; }, () => { loading = null; })); // failed: the next crate tries again

function mount(box, tier) {
  try { opens.set(box, lib.mount(box, tier)); } catch { /* no 3D here: the flat crate */ }
}
export function showCrate(box, tier) {
  box.innerHTML = crateArt(tier); // under the 3D one it holds the space
  if (lib) return mount(box, tier); // now, before the screen is painted
  box.classList.add("wait3d");
  const settle = () => {
    if (!box.classList.contains("wait3d")) return; // opened already, or flat since WAIT_MS: it stays as it is
    if (lib && box.isConnected && !box.closest("[hidden]")) mount(box, tier);
    box.classList.remove("wait3d");
  };
  loadCrate().then(settle);
  setTimeout(settle, WAIT_MS);
}
// Lid back, light out.
export function openCrate(box, tier) {
  box.classList.remove("shake", "wait3d");
  box.classList.add("burst");
  if (box.classList.contains("in3d")) opens.get(box)();
  else box.innerHTML = crateOpenArt(tier);
}
