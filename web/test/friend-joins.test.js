// A friend's invite: one name asked, not two. app.js can't be imported (it needs the DOM), so the block that answers
// "pick your season name first" runs here with stubs.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";
import { test } from "node:test";

const src = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
const block = src.split('m.message === "pick your season name first") {')[1].split("\n    } else if")[0];
function answer({ retry, field, online = true }) {
  const sent = [], S = { retry };
  new Function("S", "$", "net", "store", "pid", block)(S, (id) => (id === "name" ? field : null), { send: (m) => online && !!sent.push(m) }, { get: () => "Robin" }, "p1");
  return { S, sent };
}

test("a join page's name becomes the season name at once, and the join follows it", () => {
  const { S, sent } = answer({ retry: { type: "join" }, field: { value: "Robin" } });
  assert.deepEqual(sent[0], { type: "rename", name: "Robin", pid: "p1" });
  assert.ok(S.gate.quiet && S.gate.pending && S.gate.retry.type === "join");
});
test("no name typed, no join form, or no connection: the name screen asks", () => {
  for (const c of [{ retry: { type: "join" }, field: { value: " " } }, { retry: { type: "create" }, field: null }, { retry: { type: "join" }, field: { value: "Robin" }, online: false }]) {
    const { S, sent } = answer(c);
    assert.ok(!S.gate.quiet && !S.gate.pending && !sent.some((m) => m.type === "rename"));
  }
});
test("once named, the retry uses that name, not one that was just refused", () => {
  assert.match(src, /S\.gate\?\.kind === "name" && m\.named\) \{[^\n]*store\.set\(m\.name\); if \(retry\) return send\(\{ \.\.\.retry, name: store\.get\(\) \}\)/);
});
test("the join page says what the game is and what the name is for, only to those who need it", async () => {
  register("./qa-ui-hooks.mjs", import.meta.url);
  const { joinHtml } = await import("../client/render.js");
  const is = (o) => joinHtml({ code: "ABCD", name: "", peek: { phase: "lobby", numPlayers: 4, target: 6, seats: [{ kind: "human", name: "Ada" }, { kind: "open" }] }, ...o });
  assert.match(is({ first: true, fresh: true }), /card game[^]*leaderboard name too/);
  assert.doesNotMatch(is({}), /card game|leaderboard name/);
});
