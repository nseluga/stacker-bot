// Render checks for the Friends tab rows.
import { test } from "node:test";
import assert from "node:assert/strict";
import { register } from "node:module";

register("./qa-ui-hooks.mjs", import.meta.url); // client imports "/engine/..."

test("friends tab: a friend sitting at your own table reads 'at your table' and offers no Join", async () => {
  const { homeHtml } = await import("../client/render.js");
  const friends = { name: "Me", friends: [{ name: "Ann", status: "table", phase: "lobby", code: "ABCD", open: 2 }], incoming: [], sent: [] };
  const other = homeHtml({ tab: "friends", friends, err: {} });
  assert.match(other, /at table ABCD/);
  assert.match(other, /href="#lobby=ABCD">Join/);
  const mine = homeHtml({ tab: "friends", friends, err: {}, myTable: "ABCD" });
  assert.match(mine, /at your table/);
  assert.doesNotMatch(mine, /href="#lobby=ABCD">Join/);
});
