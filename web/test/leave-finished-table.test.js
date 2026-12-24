// Your match is over but you're still on its results screen: joining, starting or watching another table leaves it for you.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";
import { after, test } from "node:test";
import WebSocket from "ws";
import { greedyAgent } from "../engine/agents.js";
import { card } from "../engine/cards.js";
import { startServer } from "../server/index.js";

register("./qa-ui-hooks.mjs", import.meta.url);
const { seatBanner } = await import("../client/render.js");
const src = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");

const server = await startServer({ port: 0, botDelayMs: 0, agents: { greedy: greedyAgent } });
after(() => server.close());

async function client() {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`), msgs = [];
  ws.on("message", (d) => msgs.push(JSON.parse(d)));
  await new Promise((r) => ws.once("open", r));
  const send = (m) => ws.send(JSON.stringify(m));
  const until = async (pred, from = 0) => {
    for (let i = 0; i < 500; i++) { const m = msgs.slice(from).find(pred); if (m) return m; await new Promise((r) => setTimeout(r, 10)); }
    throw new Error(`timeout; last: ${JSON.stringify(msgs.slice(-2))}`);
  };
  return { send, until, msgs };
}

// One card each, first to 1: seat 0 leads its last card and the match is over in a moment.
async function finishedMatch() {
  const c = await client();
  c.send({ type: "create", name: "me", target: 1, scenario: { numPlayers: 3, hands: [[card(12, 3)], [card(1, 0), card(2, 0)], [card(3, 0), card(4, 0)]], turn: 0, table: null, tableSeat: null, passed: [false, false, false], finishOrder: [], openingCard: null } });
  const { code } = await c.until((m) => m.type === "joined");
  for (const seat of [1, 2]) c.send({ type: "setSeat", seat, agent: "greedy" });
  c.send({ type: "start" });
  await c.until((m) => m.type === "state" && m.turn === 0);
  c.send({ type: "move", action: [card(12, 3)] });
  await c.until((m) => m.type === "lobby" && m.phase === "matchOver");
  return { c, code };
}

test("after a finished match, leave then join (or watch) lands at the other table on the same socket", async () => {
  const host = await client();
  host.send({ type: "create", name: "host", numPlayers: 4 });
  const { code } = await host.until((m) => m.type === "joined");
  for (const [msg, reply] of [[{ type: "join", code, name: "me" }, "joined"], [{ type: "spectate", code }, "watching"]]) {
    const { c, code: old } = await finishedMatch();
    let from = c.msgs.length;
    c.send(msg);
    assert.equal((await c.until((m) => m.type === "error", from)).message, "already in a lobby"); // why the client must leave first
    from = c.msgs.length;
    c.send({ type: "leave" });
    c.send(msg);
    assert.equal((await c.until((m) => m.type === reply || m.type === "error", from)).code, code, reply);
    assert.ok(!c.msgs.slice(from).some((m) => m.code === old), "nothing more from the old table");
  }
});

// app.js is browser-only: read as source. A match still being played must keep its seat.
test("app.js: create/join and watch drop a finished seat, and only a finished (or empty, undealt, or lesson) one", () => {
  assert.match(src, /const matchDone = \(lobby\) => lobby\?\.phase === "matchOver";/);
  assert.match(src, /const freeToGo = \(at = S\.joined \? S\.lobby : S\.seated\) => aloneAt\(at\) \|\| matchDone\(at\) \|\| !!at\?\.tutorial;/);
  assert.match(src, /if \(mine && freeToGo\(\)\) dropSeat\(\);\s*else if \(mine\) \{ S\.error = oneTable\(mine\)/);
  assert.match(src, /act === "spectate"\) \{\s*if \(S\.joined && matchDone\(S\.lobby\)\) dropSeat\(\);[^\n]*\n\s*send\(\{ type: "spectate"/);
});

test("app.js: a seat reconnecting on its own leaves another table's link open; pressing Rejoin goes to the seat", () => {
  const expr = (name) => src.match(new RegExp(`const ${name} = (.+);`))[1];
  const stay = (S, link) => !!new Function("S", "m", "route", `const auto = ${expr("auto")}; return ${expr("stay")};`)(S, { code: "OLD" }, () => ({ lobbyCode: link }));
  const load = { joined: null, rejoining: true, lastAct: null };
  assert.equal(stay(load, "NEW"), true, "page load on another table's link");
  assert.equal(stay({ joined: { code: "OLD" }, rejoining: false, lastAct: "join" }, "NEW"), true, "dropped socket");
  assert.equal(stay(load, null), false, "page load on home still returns to the table");
  assert.equal(stay({ ...load, lastAct: "rejoin" }, "NEW"), false, "Rejoin pressed");
  assert.equal(stay({ joined: null, rejoining: false, lastAct: "join" }, "NEW"), false, "a fresh join");
});

test("seat banner: a finished match doesn't say it is still going", () => {
  const b = (phase) => seatBanner({ code: "ABCD", here: true, lobby: { phase, handNumber: 3 } });
  assert.match(b("matchOver"), /game over.*Joining another table leaves this one/s);
  assert.doesNotMatch(b("matchOver"), /still going|in progress/);
  assert.match(b("handOver"), /hand 3, in progress.*still going/s);
});

// catches: the saved seat telling someone whose match is over that they would forfeit it, or that their turns are passing.
test("a seat saved for the next match is one to leave, not to forfeit", () => {
  const b = (phase) => seatBanner({ code: "ABCD", here: false, name: "Al", lobby: { phase, handNumber: 3 } });
  assert.match(b("matchOver"), />Leave<.*>Rejoin as Al</s);
  assert.match(b("matchOver"), /next match deals once everyone is ready/);
  assert.match(b("hand"), />Forfeit</);
  assert.match(b("hand"), /your turns pass/);
});
