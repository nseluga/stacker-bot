// Taps you feel: the phone apps' haptics plugin, else the browser's own vibration (Android), else nothing (iPhone Safari,
// computers, and an app installed before the plugin shipped). Off with the Vibration toggle (the "buzz" pref app.js keeps).
// kind -> [plugin method, its options, ms or pattern for the browser]
const KINDS = {
  tick: ["selectionChanged", {}, 6], // a card picked, a reel tile passing
  light: ["impact", { style: "LIGHT" }, 8],
  medium: ["impact", { style: "MEDIUM" }, 15],
  heavy: ["impact", { style: "HEAVY" }, 28],
  good: ["notification", { type: "SUCCESS" }, [12, 60, 24]],
  bad: ["notification", { type: "WARNING" }, [20, 50, 20]],
};
let started = false;
export function buzz(kind, after = 0) {
  if (after) return void setTimeout(buzz, after, kind);
  try { if (localStorage.getItem("buzz") === "0") return; } catch { /* no storage: buzz */ }
  const [method, options, ms] = KINDS[kind];
  const cap = globalThis.Capacitor;
  if (cap?.isPluginAvailable?.("Haptics")) {
    const H = cap.Plugins.Haptics;
    if (kind === "tick" && !started) started = true, H.selectionStart(); // selectionChanged does nothing before this
    return void H[method](options)?.catch?.(() => {});
  }
  globalThis.navigator?.vibrate?.(ms);
}
// Something to buzz with: a phone app, or a browser that vibrates on a touch screen. The toggle shows only then.
export const canBuzz = () => !!globalThis.Capacitor?.isPluginAvailable?.("Haptics") || (!!globalThis.navigator?.vibrate && matchMedia("(pointer: coarse)").matches);
