// While you look at another page, your table goes on without you: a pass played for you must not wipe that page's
// message, and the lesson's tips stay on the lesson's own table.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";
import { test } from "node:test";

register("./qa-ui-hooks.mjs", import.meta.url);
const { lobbyHtml } = await import("../client/render.js");

const app = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
const fn = (name, args) => new Function(...Object.keys(args), `${app.match(new RegExp(`\\nfunction ${name}\\([\\s\\S]*?\\n\\}`))[0]}\nreturn ${name};`)(...Object.values(args));

test("send: a move played for you on another page keeps that page's message; at the table, or for anything you press, it clears", () => {
  const after = (msg, lobbyCode) => { const S = { error: "why" }; fn("send", { S, net: { send: () => true }, route: () => ({ lobbyCode }), render() {} })(msg); return S.error; };
  assert.equal(after({ type: "move", action: "pass" }, undefined), "why");
  assert.equal(after({ type: "move", action: "pass" }, "ABCD"), "");
  assert.equal(after({ type: "create" }, undefined), "");
});

test("lesson tips show at the lesson's table only, not on a page about another one", () => {
  const S = { tour: null, lobby: { tutorial: true, handNumber: 1, phase: "handOver" }, joined: { code: "ABCD", seat: 0 } };
  const at = (lobbyCode) => fn("coachNow", { S, route: () => ({ lobbyCode }), TIPS: { hand1Over: ["tip"] }, SCRIPTS: [] })();
  assert.equal(at("ABCD")?.key, "h1over");
  assert.equal(at("WXYZ"), null);
  assert.equal(at(undefined), null);
});

test("lobby: another player's figure opens the same card as their name; your own and an open chair's do nothing", () => {
  const seats = (n) => Array.from({ length: n }, (_, i) => (i === n - 1 ? { kind: "open" } : { kind: "human", name: `p${i}`, connected: true }));
  const html = (n) => lobbyHtml({ lobby: { code: "ABCD", target: 6, numDecks: 1, clock: 30, host: 0, seats: seats(n), ready: [], phase: "lobby" }, seat: 0, agents: [], models: {}, link: "x" });
  const figures = (h) => [...h.matchAll(/<div class="av" data-act="seatMenu" data-seat="(\d)">/g)].map((m) => m[1]).sort();
  assert.deepEqual(figures(html(4)), ["1", "2"]);
  assert.match(html(4), />joined</);
  assert.doesNotMatch(html(8), />joined</, "no room for the word past 4 seats");
});
