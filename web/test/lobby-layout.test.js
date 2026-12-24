// The lobby is laid out as the game: the same top bar (Exit, settings), the table in the game's own column (so it sits
// where it will once dealt), the options under it, no Stacker Pass button. And the UFO landing flies over the seats.
import assert from "node:assert/strict";
import { test } from "node:test";
import { readFileSync } from "node:fs";
import { register } from "node:module";

register("./qa-ui-hooks.mjs", import.meta.url);

const { lobbyHtml } = await import("../client/render.js");
const seat = (kind, name) => ({ kind, name, connected: true, agent: kind === "bot" ? "greedy" : null });
const lobby = (n, over = {}) => ({ code: "ABCD", phase: "lobby", host: 0, numPlayers: n, numDecks: 1, target: 6, moveSecs: 30, botWait: "3-5", rated: false, scores: Array(n).fill(0),
  seats: [seat("human", "Me"), ...Array.from({ length: n - 1 }, () => ({ kind: "open", name: "", connected: false, agent: null }))], ...over });
const friends = { name: "Me", friends: [], incoming: [], sent: [] };
const render = (over = {}) => lobbyHtml({ lobby: lobby(4), seat: 0, agents: ["greedy"], models: [], link: "x", pending: false, friends, ...over });
const css = (f) => readFileSync(new URL(`../client/${f}`, import.meta.url), "utf8");

// catches: the lobby keeping its own header and panel-first layout, a second way out instead of the game's Exit, or
// settings left on a gear popover instead of the game's settings button.
test("lobby: the game's top bar, the table in the game's column, options under it", () => {
  const html = render();
  assert.match(html, /<div class="mbar"><button type="button" class="mexit" data-act="leave"/);
  assert.match(html, /class="mgear" data-act="sheet" data-sheet="settings"/);
  assert.match(html, /<div class="tablegrid lobbygrid">\s*<div class="tablecol"><div class="ring"/);
  assert.ok(html.indexOf('class="ring"') < html.indexOf("lbopts"), "the options come after the table");
  assert.ok(html.indexOf("lbopts") < html.indexOf('data-act="start"'), "Deal is in the row under the options, where Play is in a game");
  assert.doesNotMatch(html, /class="gear"|class="stpop/, "no popover");
  assert.doesNotMatch(html, /data-act="leave"[^]*data-act="leave"/, "Exit is the only way out");
});

// catches: the Stacker Pass button coming back to the lobby.
test("lobby: no Stacker Pass button", () => {
  for (const s of [0, null]) assert.doesNotMatch(render({ seat: s }), /data-act="passPop"|>Pass</, String(s));
});

// catches: the long "app closed" line coming back, which wrapped beside Invite on every phone.
test("lobby: an offline friend who can be invited reads 'gets notified'; one who can't reads 'offline'", () => {
  const html = render({ friends: { ...friends, friends: [{ name: "Ann", status: "offline", push: true }, { name: "Bob", status: "offline" }] } });
  assert.match(html, />Ann<\/b><span class="aside">gets notified</);
  assert.match(html, />Bob<\/b><span class="aside">offline</);
});

// catches: table settings shown to a guest, or the player's own settings (sound, theme) missing from the lobby's sheet.
test("lobby settings sheet: host gets table settings and their own; a guest only their own", () => {
  const prefs = { skins: [["", "Patio"]], skin: "", sound: true };
  const host = render({ sheet: "settings", prefs });
  assert.match(host, /class="sheet settings"/);
  assert.ok(host.indexOf('id="sttarget"') < host.indexOf('id="soundpref"'), "table settings first");
  const guest = lobbyHtml({ lobby: lobby(4, { host: 1, seats: [seat("human", "Me"), seat("human", "Host"), ...lobby(4).seats.slice(2)] }), seat: 0, agents: ["greedy"], models: [], link: "x", pending: false, friends, sheet: "settings", prefs });
  assert.doesNotMatch(guest, /id="sttarget"/);
  assert.match(guest, /id="soundpref"/);
  assert.doesNotMatch(render({ prefs }), /class="sheetwrap"/, "closed by default");
});

// catches: the UFO's saucer drawn under the seats (the pile below the pods' z-index while it flies past them).
test("css: a UFO landing lifts the pile over the seats, under an open seat menu", () => {
  const z = (file, sel) => Number(css(file).match(new RegExp(`${sel.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\s*\\{[^}]*z-index:\\s*(\\d+)`))?.[1]);
  const ufo = z("extras.css", ".pile:has(> .play.fx-ufo.land)"), pod = z("style.css", ".pod"), menu = z("extras.css", ".pod:has(.seatmenu)");
  assert.ok(ufo > pod, `pile ${ufo} over pods ${pod}`);
  assert.ok(ufo > z("extras.css", ".emotebtn"), "over the seat badges");
  assert.ok(ufo < menu, `under an open seat menu (${menu})`);
});

// catches: the room left under the table for your seat (a phone held upright) also applied in landscape, where the
// table is centred beside the options: there it pushed the lobby's table above the game's and cut off the top seat.
test("css: in phone landscape the lobby's table keeps the game's place (no room left under it)", () => {
  const land = css("mobile.css").split("@media (orientation: landscape) and (max-height: 500px) {").slice(1).join("\n");
  assert.match(land, /\.lobbygrid \.tablecol > \.ring \{ margin-bottom: 0; \}/);
});

// catches: the phone avatars going back to 2x (92px at 3-5 seats), which ran the side seats past a 360-375px screen's
// edges and the top seat's cards onto the table's rim. Measured in a browser: 72 / 66 / 56px keep every seat on a 360px screen.
test("css: phone seat avatars sized to stay on a 360px screen", () => {
  const phone = css("camera.css").split("@media (max-width: 600px) {")[1].split("\n}")[0];
  const av = (sel) => Number(phone.match(new RegExp(`${sel}\\s*\\{ --av: (\\d+)px`))?.[1]);
  assert.ok(av("\\.ring") <= 72, `3-5 seats: ${av("\\.ring")}`);
  assert.ok(av('\\.ring\\[data-n="6"\\]') <= 66);
  assert.ok(av('\\.ring:is\\(\\[data-n="7"\\], \\[data-n="8"\\]\\)') <= 56);
});
