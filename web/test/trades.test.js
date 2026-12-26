// Trades between friends (PROTOCOL.md, "Locker": `offerTrade`, `answerTrade`, `cancelTrade`).
import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { CRAFT_COST, ITEMS, LOOT, tradable } from "../client/cosmetics.js";
import { startServer } from "../server/index.js";
import { openLocker } from "../server/locker.js";

const A = "trader-a-pid-1", B = "trader-b-pid-2";
const tmp = () => path.join(mkdtempSync(path.join(tmpdir(), "rt-")), "locker.jsonl");
// A locker file where each pid holds the given items and fragments.
function seed(file, holdings) {
  const lines = Object.entries(holdings).flatMap(([id, { items = [], frags = 0 }]) => [{ type: "open", id, tier: "common", items, frags, t: 1 }]);
  writeFileSync(file, lines.map((l) => JSON.stringify(l)).join("\n") + "\n");
  return openLocker(file);
}

// catches: an untradable or unowned item getting through, a trade with yourself, an empty trade, or the open-offer cap missing.
test("trades: offers are checked when made", () => {
  const [x, y, z] = LOOT.filter((it) => tradable(it.id)).map((it) => it.id);
  const lk = seed(tmp(), { [A]: { items: [x], frags: 50 }, [B]: { items: [y] } });
  assert.equal(lk.offer(A, A, { give: [x], get: [] }).error, "you can't trade with yourself");
  assert.equal(lk.offer(A, B, { give: [], get: [] }).error, "a trade needs something in it");
  assert.equal(lk.offer(A, B, { give: ["hat:none"], get: [] }).error, "that can't be traded");
  assert.equal(lk.offer(A, B, { give: [z], get: [] }).error, "you don't have that item");
  assert.equal(lk.offer(A, B, { give: [], get: [z] }).error, "they don't have that item");
  assert.equal(lk.offer(A, B, { give: [], get: [], giveFrags: 51 }).error, "not enough fragments");
  assert.equal(lk.offer(A, B, { give: [x, x], get: [] }).error, "bad trade");
  assert.equal(lk.offer(A, B, { give: [x], get: [], giveFrags: -1 }).error, "bad trade");
  assert.ok(lk.offer(A, B, { give: [], get: [], getFrags: 999 }).tid, "their fragments aren't checked (or shown) until they accept");
  for (let i = 1; i < 10; i++) assert.ok(lk.offer(A, B, { give: [], get: [y] }).tid);
  assert.equal(lk.offer(A, B, { give: [], get: [y] }).error, "too many open offers");
  assert.deepEqual(lk.tradeInv(A, B), { mine: [x], theirs: [y] });
});

// catches: items or fragments not moving, moving the wrong way, a worn item kept after it was traded away, offers
// lost on restart, or a counter that leaves the original open.
test("trades: counter, accept, and everything moves (and stays moved)", () => {
  const [x, y] = LOOT.filter((it) => tradable(it.id) && it.kind === "part" && it.slot === "hat").map((it) => it.id);
  const file = tmp();
  let lk = seed(file, { [A]: { items: [x], frags: 30 }, [B]: { items: [y], frags: 5 } });
  lk.setLook(A, { base: "custom", hat: x.split(":")[1] });
  assert.equal(lk.get(A).look.hat, x.split(":")[1]);
  const first = lk.offer(A, B, { give: [x], get: [y], giveFrags: 0, getFrags: 0 });
  lk = openLocker(file);
  assert.equal(lk.offersOf(B).incoming[0].tid, first.tid, "kept across a restart");
  // B counters: also wants 20 of A's fragments.
  const counter = lk.offer(B, A, { give: [y], get: [x], giveFrags: 0, getFrags: 20 }, first.tid);
  assert.ok(counter.tid);
  assert.deepEqual(lk.offersOf(B).incoming, [], "the countered offer is gone");
  assert.equal(lk.answer(B, counter.tid, true).error, "that offer is gone", "only the recipient answers");
  assert.ok(lk.answer(A, counter.tid, true).done);
  for (const l of [lk, openLocker(file)]) {
    assert.ok(l.get(A).owned.includes(y) && !l.get(A).owned.includes(x));
    assert.ok(l.get(B).owned.includes(x) && !l.get(B).owned.includes(y));
    assert.equal(l.get(A).frags, 10);
    assert.equal(l.get(B).frags, 25);
    assert.equal(l.get(A).look.hat, "none", "the traded-away hat comes off");
    assert.deepEqual(l.offersOf(A), { incoming: [], outgoing: [] });
  }
});

// catches: a trade going through after its items moved on, decline or cancel by the wrong side, or a void offer left open.
test("trades: decline, cancel, and an offer that can no longer go through", () => {
  const [x, y, z] = LOOT.filter((it) => tradable(it.id)).map((it) => it.id), cost = CRAFT_COST[ITEMS.get(z).rarity];
  const lk = seed(tmp(), { [A]: { items: [x], frags: cost }, [B]: { items: [y] } });
  const o1 = lk.offer(A, B, { give: [x], get: [] });
  assert.equal(lk.answer(A, o1.tid, false).error, "that offer is gone", "the sender can't answer their own");
  assert.ok(lk.answer(B, o1.tid, false).done);
  assert.equal(lk.answer(B, o1.tid, true).error, "that offer is gone");
  const o2 = lk.offer(A, B, { give: [], get: [y] });
  assert.equal(lk.cancel(B, o2.tid).error, "that offer is gone", "only the sender cancels");
  assert.ok(lk.cancel(A, o2.tid).done);
  const o3 = lk.offer(A, B, { give: [], get: [], giveFrags: 10 });
  assert.equal(lk.craft(A, z).item, z); // A spends the fragments first
  const r = lk.answer(B, o3.tid, true);
  assert.equal(r.error, "that trade can't go through anymore");
  assert.deepEqual(lk.offersOf(B).incoming, [], "and it ends");
  assert.equal(lk.get(B).frags, 0);
});

// ---- over the socket ----
const servers = [], sockets = [];
after(() => { for (const ws of sockets) ws.terminate(); return Promise.all(servers.map((s) => s.close())); }); // a failed test must not leave a socket holding the server open
async function client(server, pid) {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`), msgs = [];
  sockets.push(ws);
  ws.on("message", (d) => msgs.push(JSON.parse(d)));
  await new Promise((r) => ws.once("open", r));
  const send = (m) => ws.send(JSON.stringify({ pid, ...m }));
  const wait = async (type, from = 0, ok = () => true) => {
    for (let i = 0; i < 300; i++) {
      const hit = msgs.slice(from).find((x) => (x.type === type && ok(x)) || x.type === "error");
      if (hit) return hit;
      await new Promise((r) => setTimeout(r, 10));
    }
    throw new Error("no " + type);
  };
  return { msgs, send, wait, close: () => ws.close() };
}

// catches: a stranger able to trade, an accepted trade not reaching both sides'
// lockers, or the recipient never hearing of the offer.
test("server: a trade between friends end to end", async () => {
  const dir = mkdtempSync(path.join(tmpdir(), "rt-srv-")), lockerFile = path.join(dir, "locker.jsonl");
  const [x, y] = LOOT.filter((it) => tradable(it.id)).map((it) => it.id);
  writeFileSync(lockerFile, [{ type: "open", id: A, tier: "common", items: [x], frags: 100, t: 1 }, { type: "open", id: B, tier: "common", items: [y], t: 1 }].map((l) => JSON.stringify(l)).join("\n") + "\n");
  const s = await startServer({ botDelayMs: 0, models: [], gamesFile: null, resultsFile: path.join(dir, "r.jsonl"), lockerFile });
  servers.push(s);
  const a = await client(s, A), b = await client(s, B);
  for (const [c, name] of [[a, "Ayla"], [b, "Bodhi"]]) { c.send({ type: "rename", name }); await c.wait("profile"); c.send({ type: "friends" }); await c.wait("friends"); }

  let m = a.msgs.length;
  a.send({ type: "offerTrade", to: "Bodhi", give: [x], get: [y] });
  assert.equal((await a.wait("error", m)).message ?? "", "you can only trade with friends");
  m = a.msgs.length;
  a.send({ type: "addFriend", name: "Bodhi" });
  assert.equal((await a.wait("friends", m)).type, "friends");
  const mf = b.msgs.length;
  b.send({ type: "addFriend", name: "Ayla" }); // both ways: friends now
  assert.equal((await b.wait("friends", mf, (f) => f.friends.some((x) => x.name === "Ayla"))).type, "friends");

  m = a.msgs.length;
  a.send({ type: "tradeInv", name: "bodhi" });
  const inv = await a.wait("tradeInv", m);
  assert.deepEqual([inv.name, inv.mine, inv.theirs, inv.frags], ["Bodhi", [x], [y], 100]);
  const mb = b.msgs.length;
  a.send({ type: "offerTrade", to: "Bodhi", give: [x], get: [y], giveFrags: 10 });
  assert.equal((await a.wait("tradeSent", m)).to, "Bodhi");
  const heard = await b.wait("trades", mb, (t) => t.incoming.length === 1);
  const offer = heard.incoming[0];
  assert.deepEqual([offer.from, offer.to, offer.give, offer.get, offer.giveFrags], ["Ayla", "Bodhi", [x], [y], 10]);
  assert.ok(!JSON.stringify(heard).includes(A), "no pid on the wire");

  const ma = a.msgs.length, mb2 = b.msgs.length;
  b.send({ type: "answerTrade", tid: offer.tid, accept: true });
  const la = await a.wait("locker", ma, (x) => x.traded), lb = await b.wait("locker", mb2, (x) => x.traded);
  assert.ok(la.owned.includes(y) && !la.owned.includes(x));
  assert.ok(lb.owned.includes(x) && !lb.owned.includes(y));
  assert.deepEqual([la.frags, lb.frags], [90, 10]);
  assert.deepEqual(la.traded, { with: "Bodhi", got: [y], gotFrags: 0 });
  assert.deepEqual(lb.traded, { with: "Ayla", got: [x], gotFrags: 10 });
  a.close(); b.close();
});

// catches: a hat traded away mid-table still showing on its old owner to everyone there.
test("server: a worn item traded away comes off at the table", async () => {
  const dir = mkdtempSync(path.join(tmpdir(), "rt-worn-")), lockerFile = path.join(dir, "locker.jsonl");
  const hat = LOOT.find((it) => tradable(it.id) && it.kind === "part" && it.slot === "hat").id;
  writeFileSync(lockerFile, JSON.stringify({ type: "open", id: A, tier: "common", items: [hat], t: 1 }) + "\n");
  const s = await startServer({ botDelayMs: 0, models: [], gamesFile: null, resultsFile: path.join(dir, "r.jsonl"), lockerFile });
  servers.push(s);
  const a = await client(s, A), b = await client(s, B);
  for (const [c, name] of [[a, "Ayla"], [b, "Bodhi"]]) { c.send({ type: "rename", name }); await c.wait("profile"); c.send({ type: "friends" }); await c.wait("friends"); }
  a.send({ type: "addFriend", name: "Bodhi" });
  await b.wait("friends", 0, (f) => f.incoming.length);
  b.send({ type: "addFriend", name: "Ayla" });
  await b.wait("friends", 0, (f) => f.friends.length);
  a.send({ type: "setLook", look: { base: "custom", hat: hat.split(":")[1] } });
  await a.wait("locker", 0, (l) => l.look.hat === hat.split(":")[1]);
  a.send({ type: "create", name: "Ayla", numPlayers: 4, target: 1 });
  const worn = await a.wait("lobby", 0, (l) => l.seats.some((x) => x.look));
  assert.equal(worn.seats.find((x) => x.look)?.look.hat, hat.split(":")[1]);
  a.send({ type: "offerTrade", to: "Bodhi", give: [hat], get: [] });
  const offer = (await b.wait("trades", 0, (t) => t.incoming.length)).incoming[0], from = a.msgs.length;
  b.send({ type: "answerTrade", tid: offer.tid, accept: true });
  const fresh = await a.wait("lobby", from);
  assert.equal(fresh.seats.find((x) => x.look)?.look.hat, "none");
});
