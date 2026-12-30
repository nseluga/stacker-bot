// Phrase emotes animate the sender's avatar (emote.js ANIMS, camera.css .pod.emo-*).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { ANIMS, PHRASES } from "../client/emote.js";

const css = readFileSync(new URL("../client/camera.css", import.meta.url), "utf8");

// catches: a new phrase shipped with no avatar animation, an ANIMS key that isn't a phrase (typo), or a class with
// no camera.css rule or no @keyframes behind it (the avatar would just sit there).
test("emote anims: every phrase has one, each with a rule and its keyframes", () => {
  assert.deepEqual(Object.keys(ANIMS).sort(), [...PHRASES].sort());
  for (const [phrase, [key]] of Object.entries(ANIMS)) {
    const rule = css.match(new RegExp(`\\.pod\\.emo-${key} \\{ --emo: ([\\w-]+) `));
    assert.ok(rule, `${phrase}: no .pod.emo-${key} rule`);
    assert.match(css, new RegExp(`@keyframes ${rule[1]} \\{`), `${phrase}: no @keyframes ${rule[1]}`);
  }
});

// catches: the class or the 💢 never reaching the sender's seat, landing on a seat that sent something else, or a
// re-render restarting the animation instead of resuming it (--tel).
test("emote anims: the sender's seat gets its class and glyph, others don't", async () => {
  const { register } = await import("node:module");
  register("./qa-ui-hooks.mjs", import.meta.url); // client imports "/engine/..."
  const { lobbyHtml } = await import("../client/render.js");
  const seat = (name) => ({ kind: "human", name, lb: null, look: null, bomb: "normal", frame: null, connected: true });
  const lobby = { code: "ABCD", phase: "lobby", numPlayers: 3, numDecks: 1, scenario: false, tutorial: false, target: 50, host: 0, deck: null,
    seats: [seat("Me"), seat("Ann"), seat("Bo")], scores: [0, 0, 0], handNumber: 0, watchers: 0, ready: [], readyNeeded: 0 };
  const html = lobbyHtml({ lobby, seat: 0, agents: [], link: "x", friends: null,
    emotes: { 1: { emoji: "beech", el: 300 }, 2: { emoji: "hello there", el: 0 } } });
  const podOf = (i) => html.match(new RegExp(`<div class="pod [^"]*" data-seat="${i}" [^>]*>`))[0];
  assert.match(podOf(1), /\btalking emo-rage\b/);
  assert.match(podOf(1), /--tel:-300ms/);
  assert.doesNotMatch(podOf(2), /emo-/); // a typed message only chatters
  assert.equal(html.match(/class="emofx"[^>]*>💢/g).length, 1);
  // catches: a ready-made phrase staying centred on a side seat, so its bubble runs off a phone's edge
  assert.match(html, /class="emote say [lr]"[^>]*>beech/);
});

// catches: a phrase typed by hand animating like the tapped one, the server dropping (or inventing) the `typed` mark,
// or the message box not sending it.
test("emote anims: a typed phrase shows its bubble but doesn't animate; a tapped one does", async () => {
  const { default: WebSocket } = await import("ws");
  const { startServer } = await import("../server/index.js");
  const { lobbyHtml } = await import("../client/render.js");
  const server = await startServer({ botDelayMs: 0 });
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`), msgs = [];
  ws.on("message", (d) => msgs.push(JSON.parse(d)));
  const emotes = async (n) => { for (let i = 0; i < 300; i++) { const e = msgs.filter((m) => m.type === "emote"); if (e.length >= n) return e; await new Promise((r) => setTimeout(r, 10)); } throw new Error("timeout"); };
  try {
    await new Promise((r) => ws.once("open", r));
    const send = (m) => ws.send(JSON.stringify(m));
    send({ type: "create", name: "host", numPlayers: 4 });
    send({ type: "emote", emoji: "Lay it down", typed: true });
    await emotes(1);
    await new Promise((r) => setTimeout(r, 1050)); // one a second
    send({ type: "emote", emoji: "Lay it down" });
    const [typed, tapped] = await emotes(2);
    assert.deepEqual(typed, { type: "emote", seat: 0, emoji: "Lay it down", typed: true });
    assert.deepEqual(tapped, { type: "emote", seat: 0, emoji: "Lay it down" });
    const lobby = msgs.find((m) => m.type === "lobby");
    const draw = (e) => lobbyHtml({ lobby, seat: 0, agents: [], link: "x", friends: null, emotes: { 0: { ...e, el: 0 } } });
    assert.doesNotMatch(draw(typed), /emo-slam/);
    assert.match(draw(typed), /class="emote say[^>]*>Lay it down/);
    assert.match(draw(tapped), /emo-slam/);
  } finally { ws.close(); await server.close(); }
  const app = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
  assert.match(app, /if \(isText\(t\)\) sendEmote\(t, true\)/);
  assert.match(app, /live\[seat\] = \{ emoji: e\.emoji, typed: e\.typed,/); // liveEmotes copies field by field
});
