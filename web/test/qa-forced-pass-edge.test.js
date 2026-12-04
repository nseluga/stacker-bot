// QA edge cases for the forced-pass hold: the person passes during the hold; a staged table with empty history.
import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { card } from "../engine/cards.js";
import { startServer } from "../server/index.js";

const dir = mkdtempSync(join(tmpdir(), "qa-fpe-"));
const servers = [];
const boot = async (botDelayMs) => {
  const s = await startServer({ port: 0, botDelayMs, models: [], resultsFile: join(dir, `r${servers.length}.json`), gamesFile: join(dir, `g${servers.length}.json`) });
  servers.push(s);
  return s;
};
after(() => Promise.all(servers.map((s) => s.close())));
class C {
  constructor(server) {
    this.msgs = [];
    this.ws = new WebSocket(`ws://localhost:${server.port}/ws`);
    this.ws.on("message", (d) => this.msgs.push({ ...JSON.parse(d), _t: Date.now() }));
    this.opened = new Promise((r) => this.ws.once("open", r));
  }
  send(m) { this.ws.send(JSON.stringify(m)); }
  async waitFor(pred, { from = 0, ms = 8000 } = {}) {
    for (const end = Date.now() + ms; Date.now() < end; await new Promise((r) => setTimeout(r, 10))) {
      const hit = this.msgs.slice(from).find(pred);
      if (hit) return hit;
    }
    throw new Error("timeout; last " + JSON.stringify(this.msgs.slice(-2).map(({ hand, hands, ...m }) => m)));
  }
}
const sc = (n, hands, o = {}) => ({ numPlayers: n, hands, turn: 0, table: null, tableSeat: null, passed: Array(n).fill(false), finishOrder: [], openingCard: null, ...o });

test("person passes themselves during the hold: exactly one pass per seat, no double pass", async () => {
  const D = 1000;
  const server = await boot(D);
  const pair = [card(4, 0), card(4, 1)];
  const scenario = sc(4, [[...pair, card(9, 0)], [card(2, 0)], [card(3, 0)], [card(5, 0)]]);
  const h = new C(server);
  await h.opened;
  h.send({ type: "create", name: "host", target: 6, scenario });
  const { code } = await h.waitFor((m) => m.type === "joined");
  const p = new C(server);
  await p.opened;
  p.send({ type: "join", code, name: "p1" });
  await p.waitFor((m) => m.type === "joined");
  h.send({ type: "setSeat", seat: 2, agent: "greedy" });
  h.send({ type: "setSeat", seat: 3, agent: "greedy" });
  h.send({ type: "start" });
  await h.waitFor((m) => m.type === "state" && m.turn === 0);
  const from = h.msgs.length;
  h.send({ type: "move", action: pair });
  const seen = await p.waitFor((m) => m.type === "state" && m.turn === 1 && m.table);
  await new Promise((r) => setTimeout(r, 400)); // inside the 1.5 s hold
  const t = Date.now();
  p.send({ type: "move", action: "pass" });
  const back = await h.waitFor((m) => m.type === "state" && m.turn === 0 && m.table === null, { from, ms: 4000 });
  assert.ok(back._t - t < 1.5 * D, `rest of chain should pass at once after the person's pass (took ${back._t - t}ms)`);
  assert.ok(seen);
  // Host leads again (a person passed, the rest were forced): the history holds exactly one pass per seat.
  const hist = back.history;
  assert.deepEqual(hist.map((e) => [e.seat, e.action === "pass" ? "pass" : "play"]), [[0, "play"], [1, "pass"], [2, "pass"], [3, "pass"]]);
});

test("staged table with EMPTY history and a forced seat: no crash, seat is passed after one hold", async () => {
  const D = 400;
  const server = await boot(D);
  const scenario = sc(3, [[card(0, 0)], [card(2, 0), card(2, 1), card(2, 2)], [card(3, 0), card(3, 1)]], { turn: 0, table: [card(4, 0), card(4, 1)], tableSeat: 2 });
  const h = new C(server);
  await h.opened;
  h.send({ type: "create", name: "host", target: 6, scenario });
  await h.waitFor((m) => m.type === "joined");
  h.send({ type: "setSeat", seat: 1, agent: "greedy" });
  h.send({ type: "setSeat", seat: 2, agent: "greedy" });
  h.send({ type: "start" });
  const t0 = Date.now();
  // seat 0 has 1 card vs a pair -> forced; seat 1 (3 cards) is not forced and takes the turn.
  const s = await h.waitFor((m) => m.type === "state" && m.turn !== 0, { ms: 4000 });
  assert.equal(s.turn, 1);
  assert.ok(Date.now() - t0 < 4000);
  assert.ok(servers[servers.length - 1].port > 0); // still serving
});
