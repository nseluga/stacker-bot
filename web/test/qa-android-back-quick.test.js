// Android back on the name popup has to undo what "Not now" undoes. The popup can be up because Play bots is waiting
// for a table (S.quick); if back leaves that set, home stays on "Dealing…" with every way to a table greyed out.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const app = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
const block = app.slice(app.indexOf("let backAt ="), app.indexOf('window.addEventListener("hashchange"', app.indexOf("let backAt =")));

test("back on the name popup drops the table Play bots was waiting for, like Not now", () => {
  assert.match(block, /function goBack/);
  let press;
  const S = { gate: { kind: "name", retry: { type: "create" } }, quick: "open", tab: "play" };
  const env = { S, render: () => {}, window: { Capacitor: { Plugins: { App: { addListener: (_, f) => (press = f) } } } },
    document: { querySelector: () => null, querySelectorAll: () => [] } };
  new Function(...Object.keys(env), block)(...Object.values(env));
  press();
  assert.equal(S.gate, null);
  assert.equal(S.quick, null);
});
