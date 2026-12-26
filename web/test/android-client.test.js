// The Android branches of the shared client. app.js and render.js are browser-only, so the pieces are cut out of the
// source and run against stubs, once per platform.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const read = (f) => readFileSync(new URL(`../client/${f}`, import.meta.url), "utf8");
const app = read("app.js"), render = read("render.js");
const cut = (src, from, to) => { const i = src.indexOf(from), j = src.indexOf(to, i); assert.ok(i >= 0 && j > i, `${from} not found`); return src.slice(i, j); };

test("store popups: Google Play on Android, the App Store on iOS, a reload in a browser", () => {
  const block = cut(render, "export const APP_STORE =", "export const seasonNameHtml").replaceAll("export ", "");
  const pages = (PLATFORM) => {
    const { updateHtml, storeUpdateHtml } = new Function("PLATFORM", "esc", "btn", "gatePage", `${block}; return { updateHtml, storeUpdateHtml };`)(PLATFORM, String, () => "", (...x) => x.join(" "));
    return [updateHtml(PLATFORM !== "web"), storeUpdateHtml("9.9")];
  };
  for (const h of pages("android")) assert.ok(/on Google Play|from Google Play/.test(h) && h.includes('href="market://details?id=org.stackerbot.app"') && !/App Store|itms/.test(h), h);
  for (const h of pages("ios")) assert.ok(/the App Store/.test(h) && h.includes('href="itms-apps://apps.apple.com/app/id6843182837"') && !/Google|market:/.test(h), h);
  assert.ok(!/Google|market:/.test(pages("web")[0]));
});

test("platform branches: the ios class and the App Store version check are iOS only; the updater reports in on both", () => {
  const block = cut(app, 'if (PLATFORM === "ios") document', "const ota = ");
  assert.match(cut(app, "const storeCheck = ", "catch(() => {});"), /itunes\.apple\.com/);
  assert.deepEqual(app.match(/^.*storeCheck\(\).*$/gm).map((l) => l.startsWith('if (PLATFORM === "ios") ')), [true]);
  assert.equal(app.match(/itunes\.apple\.com/g).length, 1);
  for (const [platform, ios, ready] of [["ios", true, 1], ["android", false, 1], ["web", false, 0]]) {
    const classes = new Set();
    let n = 0;
    const window = platform === "web" ? {} : { Capacitor: { isNativePlatform: () => true, Plugins: { CapacitorUpdater: { notifyAppReady: async () => n++ } } } };
    new Function("PLATFORM", "document", "window", block)(platform, { documentElement: { classList: classes } }, window);
    assert.deepEqual([classes.has("ios"), n], [ios, ready], platform);
  }
});

// ---- back button ----
const back = cut(app, "let backAt =", 'window.addEventListener("hashchange"');
function rig({ S = {}, open = {}, home = true, hash = "", plugins = { App: 1 }, web = false, at = "ABCD" } = {}) {
  const did = [], log = (x) => (...a) => { did.push([x, ...a].join(" ")); };
  let press = null, now = 10_000;
  const App = { addListener: (e, f) => { assert.equal(e, "backButton"); press = f; }, minimizeApp: log("minimize") };
  const layer = (name) => ({ click: log(name), hidePopover: log(name) });
  const document = {
    querySelectorAll: () => (open.layers ?? []).map(layer),
    querySelector: (q) => (q.startsWith("#cardinspect") ? open.inspect : q.startsWith(".dd") ? open.dd : open.pop) ? layer(q.slice(0, 12)) : null,
  };
  const state = { gate: null, menu: null, fsheet: false, sheet: null, reviewing: false, joined: null, lobby: null, tab: "play", ...S };
  const location = { hash };
  const env = { S: state, document, location, window: web ? {} : { Capacitor: { Plugins: plugins.App ? { App } : {} } }, emotePop: { hidden: !open.emote }, performance: { now: () => now }, route: () => ({ home: state.joined ? !at : home, lobbyCode: state.joined ? at : null }),
    render: log("render"), inviteDone: log("inviteDone"), emotePicker: log("emote"), closeMenu: log("menu"), setPop: log("setPop"), leaveTable: log("leave"), setTab: log("tab"), notice: log("notice") };
  new Function(...Object.keys(env), back)(...Object.values(env));
  return { did, state, location, press: (ms = 0) => { now += ms; did.length = 0; press(); return did[0]; }, wired: () => !!press };
}

test("back: closes the topmost open thing first, and nothing else", () => {
  const seat = { joined: { seat: 0, code: "ABCD" }, lobby: { phase: "hand" } };
  assert.equal(rig({ S: seat, open: { inspect: true, layers: ["crate"] } }).press(), "#cardinspect");
  assert.equal(rig({ S: seat, open: { layers: ["under", "over"] } }).press(), "over");
  assert.equal(rig({ S: seat, open: { dd: true } }).press(), ".dd[data-ope");
  assert.equal(rig({ S: seat, open: { pop: true } }).press(), ":popover-ope");
  assert.equal(rig({ S: seat, open: { emote: true } }).press(), "emote false");
  assert.equal(rig({ S: { ...seat, menu: 1 } }).press(), "menu");
  assert.equal(rig({ S: { ...seat, fsheet: true } }).press(), "setPop fsheet false");
  for (const k of ["sheet", "reviewing"]) {
    const r = rig({ S: { ...seat, [k]: true } });
    assert.equal(r.press(), "render");
    assert.ok(!r.state[k]);
  }
});

test("back: popups that can be dismissed are; the 'too old' screen sends the app away", () => {
  const r = rig({ S: { gate: { kind: "store" } } });
  assert.equal(r.press(), "render");
  assert.equal(r.state.gate, null);
  assert.equal(rig({ S: { gate: { kind: "invite" } } }).press(), "inviteDone");
  assert.equal(rig({ S: { gate: { kind: "update" } } }).press(), "minimize");
});

test("back: mid-match it takes a second press within three seconds to leave; a lobby or finished match takes one", () => {
  for (const phase of ["hand", "handOver"]) {
    const r = rig({ S: { joined: { seat: 0, code: "ABCD" }, lobby: { phase } } });
    assert.match(r.press(), /^notice/);
    assert.match(r.press(5000), /^notice/); // too late: asks again
    assert.equal(r.press(1000), "leave");
  }
  for (const phase of ["lobby", "matchOver"]) assert.equal(rig({ S: { joined: { seat: 0, code: "ABCD" }, lobby: { phase } } }).press(), "leave");
});

test("back: seated but on another page it returns to the table; on home it keeps the seat", () => {
  for (const phase of ["lobby", "hand", "matchOver"]) {
    const S = { joined: { seat: 0, code: "ABCD" }, lobby: { phase } }, other = rig({ S, at: "WXYZ", hash: "#lobby=WXYZ" });
    assert.equal(other.press(), undefined);
    assert.equal(other.location.hash, "lobby=ABCD");
    assert.equal(rig({ S, at: null }).press(), "minimize");
  }
});

test("back: a page goes home, another tab goes to Play, and Play goes to the background", () => {
  const r = rig({ home: false, hash: "#leaderboard" });
  assert.equal(r.press(), undefined);
  assert.equal(r.location.hash, "");
  assert.equal(rig({ S: { tab: "profile" } }).press(), "tab play");
  assert.equal(rig().press(), "minimize");
});

test("back: a shell without the App plugin (iPhone 1.3 to 1.6) and a browser load fine and listen to nothing", () => {
  assert.equal(rig({ plugins: {} }).wired(), false);
  assert.equal(rig({ web: true }).wired(), false);
});
