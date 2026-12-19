// Where each seat's cards-left chip goes on a phone: camera.css reads the classes pod() gives a seat. A side seat
// (left / right) has its chip under it, an upper side seat (up) beside it on the side away from the table, and a tight
// seat (a neighbour stands where the chip would go) on its own foot.
// catches: a crowded seat (the middle side seats at 7 and 8, the top seat at 6 and 8, the bottom at 7 and 8) losing
// "tight", so its chip lands on a neighbour's name or cards; or a roomy seat gaining it, so its chip covers its cards
// for nothing.
import assert from "node:assert/strict";
import { test } from "node:test";
import { readFileSync } from "node:fs";
import { register } from "node:module";

register("./qa-ui-hooks.mjs", import.meta.url);

const { lobbyHtml } = await import("../client/render.js");
const bot = (i) => ({ kind: "bot", name: `B${i}`, connected: true, agent: "greedy" });
const lobby = (n) => ({ code: "ABCD", phase: "lobby", host: 0, numPlayers: n, numDecks: 1, target: 6, moveSecs: 30, botWait: "3-5", rated: false,
  scores: Array(n).fill(0), seats: Array.from({ length: n }, (_, i) => bot(i)) });
// The place words of each seat, from the bottom seat (yours) round the table.
const places = (n) => [...lobbyHtml({ lobby: lobby(n), seat: 0, agents: ["greedy"], models: [], link: "x", pending: false })
  .matchAll(/<div class="pod ([^"]*)" data-seat="(\d)"/g)]
  .sort((a, b) => a[2] - b[2]).map((m) => m[1].split(" ").filter((c) => ["left", "right", "up", "tight"].includes(c)).join(" "));

test("seat places at 3 to 8 seats: under for side seats, beside for upper ones, on the foot where it is tight", () => {
  assert.deepEqual(places(3), ["", "left up", "right up"]);
  assert.deepEqual(places(4), ["", "left", "up", "right"]);
  assert.deepEqual(places(5), ["", "left", "left up", "right up", "right"]);
  assert.deepEqual(places(6), ["", "left", "left up", "up tight", "right up", "right"]);
  assert.deepEqual(places(7), ["tight", "left", "left tight", "left up", "right up", "right tight", "right"]);
  assert.deepEqual(places(8), ["tight", "left", "left tight", "left up", "up tight", "right up", "right tight", "right"]);
});

test("css: a tight seat's chip leaves the under-the-seat rule and sits on its foot, phones upright and on their side", () => {
  const css = readFileSync(new URL("../client/camera.css", import.meta.url), "utf8");
  const block = css.split("@media (max-width: 600px), (orientation: landscape) and (max-height: 500px) {")[1].split("\n}")[0];
  assert.match(block, /\.pod:is\(\.left, \.right\):not\(\.up, \.tight\) \.cnt \{ top: calc\(100% \+ 8px\);/);
  assert.match(block, /\.pod\.tight \.cnt \{ top: calc\(100% - 15px\);/);
});

// catches: the pinwheel spreading back to 5-8 seats (chips off the screen's edge, onto a neighbour's name: verify run
// 2026-12-18), or 3-4 seats losing it to the under-the-seat rule; or the top row / lower half losing far / down.
test("3 and 4 seats pinwheel the chips; 5 to 8 keep the under / beside / foot places", () => {
  const css = readFileSync(new URL("../client/camera.css", import.meta.url), "utf8");
  const block = css.split("@media (max-width: 600px), (orientation: landscape) and (max-height: 500px) {")[1].split("\n}")[0];
  const few = '.ring:is([data-n="3"], [data-n="4"])', many = '.ring:not([data-n="3"], [data-n="4"])';
  for (const rule of [`${few} .pod.far:not(.left, .right) .cnt { left: auto; right: calc(100% + 3px); }`, `${few} .pod.left .cnt { left: 50%; top: calc(100% + 26px);`, `${few} .pod.right .cnt { left: 50%; right: auto; top: auto; bottom: calc(100% + 22px);`,
    `${many} .pod:is(.left, .right):not(.up, .tight) .cnt {`, `html:root ${many} .pod:is(.left, .right):not(.up, .tight):has(.cnt) .av {`, `html:root ${many} .pod:is(.left, .right):not(.up, .tight):has(.cnt) {`, `${many} .pod.left.up .cnt {`])
    assert.ok(block.includes(rule), rule);
  const words = (n) => [...lobbyHtml({ lobby: lobby(n), seat: 0, agents: ["greedy"], models: [], link: "x", pending: false })
    .matchAll(/<div class="pod ([^"]*)" data-seat="(\d)"/g)].sort((a, b) => a[2] - b[2]).map((m) => m[1].split(" ").filter((c) => ["far", "down"].includes(c)).join(" "));
  assert.deepEqual(words(3), ["down", "", ""]);
  assert.deepEqual(words(4), ["down", "", "far", ""]);
  assert.deepEqual(words(8), ["down", "down", "", "", "far", "", "", "down"]);
});

// catches: the phone table losing its drop into the spare height (it sat high, the gap above the clock empty), or the
// top row dropping with it onto the bar.
test("css: top-down phone table sits --drop lower; the top row stays where it was", () => {
  const css = readFileSync(new URL("../client/mobile.css", import.meta.url), "utf8");
  assert.match(css, /html:not\(\[data-cam\]\) \.tablecol \.ring \{ --drop: clamp\(0px, [^;]+, 48px\); margin-top: calc\(34px \+ var\(--drop\)\); \}/);
  assert.match(css, /\.pod\.far \{ margin-top: calc\([^;]*- var\(--drop, 0px\)\); \}/);
});
