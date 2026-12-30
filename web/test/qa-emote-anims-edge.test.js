// QA edge cases for phrase-emote avatar animations (emote.js ANIMS, camera.css .pod.emo-*, render.js pod()).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";
import { test } from "node:test";

import { ANIMS, PHRASES, RENAMED, emoteMs } from "../client/emote.js";

const css = readFileSync(new URL("../client/camera.css", import.meta.url), "utf8");
register("./qa-ui-hooks.mjs", import.meta.url);
const { lobbyHtml } = await import("../client/render.js");

const seat = (name) => ({ kind: "human", name, lb: null, look: null, bomb: "normal", frame: null, connected: true });
const lobby = { code: "ABCD", phase: "lobby", numPlayers: 3, numDecks: 1, scenario: false, tutorial: false, target: 50, host: 0, deck: null,
  seats: [seat("Me"), seat("Ann"), seat("Bo")], scores: [0, 0, 0], handNumber: 0, watchers: 0, ready: [], readyNeeded: 0 };
const render = (emotes) => lobbyHtml({ lobby, seat: 0, agents: [], link: "x", friends: null, emotes });
const podOf = (html, i) => html.match(new RegExp(`<div class="pod [^"]*" data-seat="${i}" [^>]*>`))[0];

// catches: a phrase's animation running past its bubble (emoteMs 2500), or a wrong iteration count.
test("qa emote anims: every phrase's total animation time is the bubble's 2.5 s", () => {
  for (const [phrase, [key]] of Object.entries(ANIMS)) {
    const [, dur, iter] = css.match(new RegExp(`\\.pod\\.emo-${key} \\{ --emo: [\\w-]+ ([\\d.]+)s [^;]*?(?: (\\d+))?(?: both)?; \\}`));
    assert.equal(Math.round(parseFloat(dur) * (Number(iter) || 1) * 1000), emoteMs(phrase), `${phrase}: ${dur}s x ${iter || 1}`);
  }
});

// catches: each phrase landing the wrong class, a glyph on a phrase that has none, or glyphs missing on beech / water / guau.
test("qa emote anims: each phrase renders its own class; only beech, water, guau, I hate you stackerbot and cold brew carry a drawing", () => {
  for (const [phrase, [key, glyph]] of Object.entries(ANIMS)) {
    const html = render({ 1: { emoji: phrase, el: 0 } });
    assert.match(podOf(html, 1), new RegExp(`\\btalking emo-${key}\\b`), phrase);
    assert.doesNotMatch(podOf(html, 0) + podOf(html, 2), /emo-|talking/, `${phrase}: other seats`);
    assert.equal((html.match(/class="emofx"/g) ?? []).length, glyph || key === "brew" ? 1 : 0, phrase); // cold brew draws its can (brew.js)
    if (glyph) assert.match(html, new RegExp(`class="emofx"[^>]*>${glyph}<`));
  }
  assert.deepEqual(Object.entries(ANIMS).filter(([, a]) => a[1]).map(([p, a]) => [p, a[1]]), [["beech", "💢"], ["water", "💧"], ["guau", "⭐"], ["I hate you stackerbot", "💔"]]);
});

// catches: emoji, picture, typed text, a typed look-alike, or Object.prototype names getting a phrase animation or a crash.
test("qa emote anims: emoji, picture, typed messages and prototype names stay on the old chatter", () => {
  for (const emoji of ["🥜", "😂", "drop-sack", "hello there", "Beech", "beech!", " yes king", "toString", "__proto__", "constructor", "hasOwnProperty", "<b>x</b>"]) {
    const html = render({ 1: { emoji, el: 100 } });
    assert.match(podOf(html, 1), /\btalking\b/, emoji);
    assert.doesNotMatch(podOf(html, 1), /emo-/, emoji);
    assert.doesNotMatch(html, /class="emofx"/, emoji);
  }
});

// catches: the retired renamed phrase ("Go high") or the old BOUNCES export leaving a gap: every renamed target animates.
test("qa emote anims: renamed phrases resolve to animated ones; PHRASES and ANIMS stay in step", () => {
  for (const to of Object.values(RENAMED)) assert.ok(Object.hasOwn(ANIMS, to), to);
  assert.equal(PHRASES.length, Object.keys(ANIMS).length);
});

// catches: re-render restarting the animation (--tel carried), glyph vanishing without a face (avatar undefined: none here), and an emote on an open seat.
test("qa emote anims: --tel carries the elapsed time; a reduced-motion rule stops face, glyph and typing", () => {
  const html = render({ 1: { emoji: "water", el: 1234.6 } });
  assert.match(podOf(html, 1), /--tel:-1235ms/);
  const rm = css.match(/@media \(prefers-reduced-motion: reduce\) \{([^\n]*)\}/)[1];
  assert.match(rm, /\.pod \.face/);
  assert.match(rm, /\.pod \.emofx/);
  assert.match(rm, /animation: none !important/);
  // the glyph is hidden (opacity 0) until its own animation shows it, so with animation off it never appears
  assert.match(css, /\.pod \.emofx \{[^}]*opacity: 0;/);
});

// catches: the glyph rules losing their keyframes.
test("qa emote anims: glyph animations have keyframes", () => {
  for (const k of ["vein", "drip"]) assert.match(css, new RegExp(`@keyframes ${k} \\{`));
});
