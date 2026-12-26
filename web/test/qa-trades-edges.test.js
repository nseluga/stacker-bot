// Edge cases for trades between friends (PROTOCOL.md, "Locker": `offerTrade`, `answerTrade`, `cancelTrade`).
import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { ITEMS, KEPT, LOOT, TRADE_ITEMS, craftable, tradable } from "../client/cosmetics.js";
import { startServer } from "../server/index.js";
import { openLocker } from "../server/locker.js";

const A = "edge-a-pid-1", B = "edge-b-pid-2", C = "edge-c-pid-3";
const tmpFile = (n = "locker.jsonl") => path.join(mkdtempSync(path.join(tmpdir(), "qa-tr-")), n);
const lines = (holdings) => Object.entries(holdings).map(([id, { items = [], frags = 0 }]) => JSON.stringify({ type: "open", id, tier: "common", items, frags, t: 1 })).join("\n") + "\n";
function seed(holdings, kept) {
  const file = tmpFile();
  writeFileSync(file, lines(holdings));
  return { file, lk: openLocker(file, kept) };
}
const trade = (lk, from, to, offer) => {
  const o = lk.offer(from, to, offer);
  if (o.error) return o;
  return lk.answer(to, o.tid, true);
};
const PLAIN = LOOT.filter((it) => tradable(it.id) && !KEPT.has(it.id)).map((it) => it.id);

// catches: a kept account (one that holds the KEPT items for free) giving away a KEPT item it also pulled from a crate
// and still holding it afterwards, so one item becomes two. It needs a receiver who isn't kept: none exists while the
// server's SEASON is <= KEEP_SEASON, so this is latent until SEASON is raised.
test("trades: an item moves; the giver no longer holds it, kept giver and non-kept receiver included", () => {
  for (const item of ["bg:beach", "hair:part", "emote:water"]) {
    assert.ok(tradable(item) && KEPT.has(item), item);
    const { lk } = seed({ [A]: { items: [item] }, [B]: {} }, (id) => id === A);
    const r = trade(lk, A, B, { give: [item], get: [] });
    const copies = [A, B].filter((id) => lk.has(id, item)).length;
    assert.equal(copies, 1, `${item}: ${r.error ?? "trade accepted"}; copies held afterwards: ${copies}`);
  }
});

// catches: free, pass-only or personal items moving, even when they sit in the giver's unlocks.
test("trades: free, pass-only and personal items are never tradable", () => {
  const fixed = [...ITEMS.values()].filter((it) => !craftable(it.id)).map((it) => it.id);
  const sample = ["hat:frostcrown", "base:bug", "base:myco", "deck:mudd:0", "deck:mudd:3", fixed.find((id) => ITEMS.get(id).rarity === "free")];
  const { lk } = seed({ [A]: { items: sample }, [B]: { items: [] } });
  for (const it of sample) {
    assert.ok(ITEMS.has(it), it);
    assert.equal(lk.offer(A, B, { give: [it], get: [] }).error, "that can't be traded", it);
    assert.equal(lk.offer(B, A, { give: [], get: [it] }).error, "that can't be traded", it);
  }
  assert.deepEqual(lk.tradeInv(A, B), { mine: [], theirs: [] });
});

// catches: malformed client values reaching the ledger (string or fractional fragments, too many items).
test("trades: malformed offers are refused and write nothing", () => {
  const { lk } = seed({ [A]: { items: PLAIN.slice(0, 9), frags: 100 }, [B]: {} });
  const bad = [{ give: "x", get: [] }, { give: [1], get: [] }, { give: [], get: [], giveFrags: "5" }, { give: [], get: [], giveFrags: 1.5 }, { give: [], get: [], getFrags: -5 },
    { give: [], get: [], giveFrags: Infinity }, { give: [], get: [], giveFrags: 1e8 }, { give: PLAIN.slice(0, TRADE_ITEMS + 1), get: [] }];
  for (const o of bad) assert.equal(lk.offer(A, B, o).error, "bad trade", JSON.stringify(o));
  assert.ok(lk.offer(A, B, { give: PLAIN.slice(0, TRADE_ITEMS), get: [] }).tid, "eight is allowed");
  assert.equal(lk.offersOf(B).incoming.length, 1);
});

// catches: the same item or fragments spent twice through two open offers, or a replayed accept.
test("trades: two offers of one item or one pot of fragments: only the first accept goes through", () => {
  const [x] = PLAIN;
  const { lk, file } = seed({ [A]: { items: [x], frags: 50 }, [B]: {}, [C]: {} });
  const toB = lk.offer(A, B, { give: [x], get: [], giveFrags: 50 }), toC = lk.offer(A, C, { give: [x], get: [] }), toC2 = lk.offer(A, C, { give: [], get: [], giveFrags: 50 });
  assert.ok(lk.answer(B, toB.tid, true).done);
  assert.equal(lk.answer(B, toB.tid, true).error, "that offer is gone");
  assert.equal(lk.answer(C, toC.tid, true).error, "that trade can't go through anymore");
  assert.equal(lk.answer(C, toC2.tid, true).error, "that trade can't go through anymore");
  const again = openLocker(file);
  assert.deepEqual([again.get(A).frags, again.get(B).frags, again.get(C).frags], [0, 50, 0]);
  assert.deepEqual([A, B, C].map((id) => again.has(id, x)), [false, true, false]);
});

// catches: the recipient paying fragments they don't have, and a counter aimed at someone else's offer.
test("trades: the recipient's fragments are checked at accept, and only an offer to you can be countered", () => {
  const [x, y] = PLAIN;
  const { lk } = seed({ [A]: { items: [x] }, [B]: { items: [y], frags: 4 }, [C]: { frags: 100 } });
  const o = lk.offer(A, B, { give: [x], get: [], getFrags: 5 });
  assert.ok(o.tid);
  assert.equal(lk.offer(C, A, { give: [], get: [x], giveFrags: 1 }, o.tid).error, "that offer is gone");
  assert.equal(lk.offer(B, C, { give: [y], get: [] }, o.tid).error, "that offer is gone");
  assert.equal(lk.offer(A, B, { give: [x], get: [] }, o.tid).error, "that offer is gone", "the sender can't counter their own");
  assert.equal(lk.answer(B, o.tid, true).error, "that trade can't go through anymore");
  assert.deepEqual([lk.get(A).frags, lk.get(B).frags, lk.has(A, x)], [0, 4, true]);
});

// catches: a worn deck piece, bomb animation or background staying worn after it was traded away.
test("trades: a worn deck piece, bomb and background come off", () => {
  const pick = (re) => PLAIN.find((id) => re.test(id));
  const set = pick(/^deck:/).split(":")[1], suits = [0, 1, 2, 3].map((n) => `deck:${set}:${n}`), bomb = pick(/^bomb:/), bg = pick(/^bg:/);
  const { lk, file } = seed({ [A]: { items: [...suits, bomb, bg] }, [B]: {} });
  lk.setLook(A, { base: "custom" }, { 0: set, 1: set, 2: set, 3: set }, bg.slice(3), bomb.slice(5));
  const before = lk.get(A);
  assert.deepEqual([before.bg, before.bomb, Object.values(before.cards).includes(set)], [bg.slice(3), bomb.slice(5), true]);
  assert.ok(trade(lk, A, B, { give: [suits[2], bomb, bg], get: [] }).done, "one suit of the worn deck, the bomb and the background");
  for (const l of [lk, openLocker(file)]) {
    const now = l.get(A);
    assert.deepEqual([now.bg, now.bomb, Object.values(now.cards).includes(set)], ["patio", "normal", false]);
    assert.equal(l.bgOf(A), "patio");
    assert.equal(l.cardsOf(A), null);
  }
});

// catches: offers or trades lost or doubled across restarts, or an offer id reused after one.
test("trades: ids stay unique and offers survive repeated restarts", () => {
  const [x, y] = PLAIN;
  const { lk, file } = seed({ [A]: { items: [x] }, [B]: { items: [y] } });
  const first = lk.offer(A, B, { give: [x], get: [] });
  lk.cancel(A, first.tid);
  const second = openLocker(file).offer(A, B, { give: [x], get: [y] });
  assert.notEqual(second.tid, first.tid);
  const third = openLocker(file);
  assert.deepEqual(third.offersOf(B).incoming.map((o) => o.tid), [second.tid]);
  assert.ok(third.answer(B, second.tid, true).done);
  const fourth = openLocker(file);
  assert.deepEqual([fourth.has(A, y), fourth.has(B, x), fourth.has(A, x), fourth.has(B, y)], [true, true, false, false]);
  assert.deepEqual(fourth.offersOf(A), { incoming: [], outgoing: [] });
});

// ---- over the socket ----
const servers = [], sockets = [];
after(() => { for (const ws of sockets) ws.terminate(); return Promise.all(servers.map((s) => s.close())); });
async function client(server, pid) {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`), msgs = [];
  sockets.push(ws);
  ws.on("message", (d) => msgs.push(JSON.parse(d)));
  await new Promise((r) => ws.once("open", r));
  // Send, then wait for the first reply of `type` (or an error) that passes ok.
  const ask = async (m, type, ok = () => true) => {
    const from = msgs.length;
    ws.send(JSON.stringify({ pid, ...m }));
    return wait(type, ok, from);
  };
  const wait = async (type, ok = () => true, from = 0) => {
    for (let i = 0; i < 300; i++) {
      const hit = msgs.slice(from).find((x) => (x.type === type && ok(x)) || x.type === "error");
      if (hit) return hit;
      await new Promise((r) => setTimeout(r, 10));
    }
    throw new Error("no " + type);
  };
  return { msgs, ask, wait, close: () => ws.close() };
}
const boot = async (dir) => {
  const s = await startServer({ botDelayMs: 0, models: [], gamesFile: null, reportsFile: path.join(dir, "rep.jsonl"), sourcesFile: path.join(dir, "src.jsonl"), resultsFile: path.join(dir, "r.jsonl"), lockerFile: path.join(dir, "locker.jsonl") });
  servers.push(s);
  return s;
};
const named = async (s, pid, name) => {
  const c = await client(s, pid);
  await c.ask({ type: "rename", name }, "profile");
  await c.ask({ type: "friends" }, "friends");
  return c;
};

// catches: a stranger (or a one-way follower) trading or touching others' offers, an unfriended offer being accepted,
// offers or results lost on a server restart, or a removed message still handled.
test("server: strangers are kept out, unfriending blocks accept, and it all survives a restart", async () => {
  const dir = mkdtempSync(path.join(tmpdir(), "qa-tr-srv-"));
  const [x, y] = PLAIN;
  writeFileSync(path.join(dir, "locker.jsonl"), lines({ [A]: { items: [x], frags: 40 }, [B]: { items: [y], frags: 7 }, [C]: { frags: 40 } }));
  let s = await boot(dir);
  let a = await named(s, A, "Edgea"), b = await named(s, B, "Edgeb");
  const c = await named(s, C, "Edgec");

  await a.ask({ type: "addFriend", name: "Edgeb" }, "friends");
  assert.equal((await a.ask({ type: "offerTrade", to: "Edgeb", give: [x], get: [] }, "tradeSent")).message, "you can only trade with friends", "one-way follow is not friendship");
  await b.ask({ type: "addFriend", name: "Edgea" }, "friends");

  for (const [m, type] of [[{ type: "tradeInv", name: "Edgea" }, "tradeInv"], [{ type: "offerTrade", to: "Edgea", give: [], get: [x] }, "tradeSent"], [{ type: "offerTrade", to: "Edgeb", give: [], get: [y], giveFrags: 1 }, "tradeSent"]])
    assert.equal((await c.ask(m, type)).type, "error", "stranger " + JSON.stringify(m));
  assert.equal((await a.ask({ type: "offerTrade", to: "Edgea", give: [], get: [], giveFrags: 1 }, "tradeSent")).type, "error", "with yourself");
  assert.equal((await a.ask({ type: "bet", amount: 5 }, "locker")).message, "unknown message type");

  assert.equal((await a.ask({ type: "offerTrade", to: "Edgeb", give: [x], get: [y], giveFrags: 3, getFrags: 2 }, "tradeSent")).to, "Edgeb");
  const tid = (await b.ask({ type: "trades" }, "trades")).incoming[0].tid;
  assert.equal((await c.ask({ type: "answerTrade", tid, accept: true }, "trades")).type, "error", "a third person answering");
  assert.equal((await c.ask({ type: "cancelTrade", tid }, "trades")).type, "error", "a third person cancelling");
  assert.equal((await c.ask({ type: "offerTrade", to: "Edgea", give: [], get: [], giveFrags: 1, counter: tid }, "tradeSent")).type, "error");

  // restart: the offer is still there for both
  a.close(); b.close(); c.close(); await s.close(); servers.splice(servers.indexOf(s), 1);
  s = await boot(dir);
  a = await named(s, A, "Edgea"); b = await named(s, B, "Edgeb");
  assert.equal((await a.ask({ type: "trades" }, "trades")).outgoing[0]?.tid, tid);
  assert.equal((await b.ask({ type: "trades" }, "trades")).incoming[0]?.tid, tid);

  assert.equal((await b.ask({ type: "dropFriend", name: "Edgea" }, "friends")).type, "friends");
  assert.equal((await b.ask({ type: "answerTrade", tid, accept: true }, "locker")).type, "error", "no longer friends");
  await a.ask({ type: "addFriend", name: "Edgeb" }, "friends"); // dropping removes both directions
  await b.ask({ type: "addFriend", name: "Edgea" }, "friends");
  const done = await b.ask({ type: "answerTrade", tid, accept: true }, "locker", (l) => l.traded);
  assert.deepEqual([done.frags, done.owned.includes(x), done.owned.includes(y)], [8, true, false]);

  // restart again: the result stays
  a.close(); b.close(); await s.close(); servers.splice(servers.indexOf(s), 1);
  s = await boot(dir);
  a = await named(s, A, "Edgea"); b = await named(s, B, "Edgeb");
  const la = await a.ask({ type: "locker" }, "locker"), lb = await b.ask({ type: "locker" }, "locker");
  assert.deepEqual([la.frags, la.owned.includes(y), la.owned.includes(x)], [39, true, false]);
  assert.deepEqual([lb.frags, lb.owned.includes(x), lb.owned.includes(y)], [8, true, false]);
  assert.deepEqual((await a.ask({ type: "trades" }, "trades")).outgoing, []);
});
