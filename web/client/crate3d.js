// The crate on the opening screen: crate-art.js's flat drawing at once, then the 3D chest (chest3d.js) as soon as it has
// loaded. No 3D on this phone, or a slow first load: the flat crate does the whole job.
import { crateArt, crateOpenArt } from "./crate-art.js";

const opens = new WeakMap(); // the 3D chest in a .cvcrate → how to throw its lid back

export function showCrate(box, tier) {
  box.innerHTML = crateArt(tier);
  import("./chest3d.js").then((m) => { if (box.isConnected && !box.closest("[hidden]") && !box.classList.contains("burst")) opens.set(box, m.mount(box, tier)); }).catch(() => {});
}
// Lid back, light out.
export function openCrate(box, tier) {
  box.classList.remove("shake");
  box.classList.add("burst");
  if (box.classList.contains("in3d")) opens.get(box)();
  else box.innerHTML = crateOpenArt(tier);
}
