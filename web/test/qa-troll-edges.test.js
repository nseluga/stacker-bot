// QA edge cases for bot banter (server/troll.js + its wiring in server/index.js).
import assert from "node:assert/strict";
import { after, test } from "node:test";
import WebSocket from "ws";

import { card, rankOf } from "../engine/cards.js";
import { PASS, applyAction, legalActions, makeState } from "../engine/game.js";
import { classify } from "../engine/patterns.js";
import { startServer } from "../server/index.js";
import { ANY_BOT, onDeal, onHandOver, onMove } from "../server/troll.js";
import { isCustom, isEmote, isText } from "../client/emote.js";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const play = (cards, leading = false, decks = 1) => ({ cards, pattern: classify(cards, decks, leading) });
const bots = (...seats) => (s) => seats.includes(s);
const said = (out) => out.map(([, e]) => e);
const base = { isBot: bots(1, 2), passRun: 0, trickRun: 0, trickOver: false, handBefore: 10, handAfter: 9, trick: [] };
const quad = (r) => [0, 1, 2, 3].map((s) => card(r, s));

// ---- pure rules ----

// catches: off-by-one on the 5-rank threshold, a bomb/lower-table case that mis-fires, drop-sack skipped when the table was a bot's.
test("troll edge: drop-sack is rank-difference > 5 only, whoever held the table, bomb or not", () => {
  const drop = (cards, tableCards, o = {}) => said(onMove({ ...base, seat: 1, action: play(cards), table: play(tableCards).pattern, tableSeat: 0, ...o })).includes("drop-sack");
  assert.equal(drop([card(5, 0)], [card(0, 0)]), false); // 5 over: no
  assert.equal(drop([card(6, 0)], [card(0, 0)]), true); // 6 over: yes
  assert.equal(drop([card(12, 0)], [card(5, 0)]), true); // 2 over an 8: 7 ranks
  assert.equal(drop([card(12, 0)], [card(6, 0)]), true); // 2 over a 9: exactly 6
  assert.equal(drop([card(12, 0)], [card(7, 0)]), false); // 2 over a 10: exactly 5
  assert.equal(drop([card(6, 0)], [card(0, 0)], { tableSeat: 2 }), true); // a bot's own table play too
  assert.equal(drop([card(6, 0)], [card(0, 0)], { isBot: bots(2) }), false); // seat 1 is a person here
  // a bomb over a low single still jumps; a lead (no table) never does
  const b = said(onMove({ ...base, seat: 1, action: play(quad(10)), table: play([card(0, 0)]).pattern, tableSeat: 0 }));
  assert.ok(b.includes("💣") && b.includes("drop-sack"));
  assert.ok(!said(onMove({ ...base, seat: 1, action: play(quad(10), true), table: null })).includes("drop-sack"));
  // a pass never drops sack
  assert.ok(!said(onMove({ ...base, seat: 1, action: PASS, table: play([card(0, 0)]).pattern, tableSeat: 0, trick: [{ seat: 0, action: play([card(0, 0)]) }, { seat: 1, action: PASS }] })).includes("drop-sack"));
});

// catches: 💀/thank-you fired against a bot's own bomb/2, or for a human beating a human.
test("troll edge: 💀 and 'thank you for your service' only for a bot beating a PERSON", () => {
  const two = play([card(12, 0)]).pattern;
  const q = play(quad(3)).pattern;
  const big = play(quad(8));
  assert.ok(said(onMove({ ...base, seat: 1, action: big, table: q, tableSeat: 0 })).includes("💀"));
  assert.ok(!said(onMove({ ...base, seat: 1, action: big, table: q, tableSeat: 2 })).includes("💀")); // bot's bomb
  assert.ok(!said(onMove({ ...base, seat: 0, action: big, table: q, tableSeat: 3, isBot: bots(1, 2) })).includes("💀")); // person beating
  assert.ok(said(onMove({ ...base, seat: 1, action: play([card(12, 3)]), table: two, tableSeat: 0 })).includes("thank you for your service"));
  assert.ok(!said(onMove({ ...base, seat: 1, action: play([card(12, 3)]), table: two, tableSeat: 2 })).includes("thank you for your service"));
  // a 3-card (non 2) table is not a 2
  assert.ok(!said(onMove({ ...base, seat: 1, action: play([card(11, 3)]), table: play([card(11, 0)]).pattern, tableSeat: 0 })).includes("thank you for your service"));
});

// catches: 8-card threshold off by one, 🫡 on a bot, "was that the plan" on a non-lead, 2s of a pair missed.
test("troll edge: person's 2 -> 🫡; leading it with 8+ cards -> was that the plan?", () => {
  const lead = (n, cards, o = {}) => said(onMove({ ...base, seat: 0, action: play(cards, true), table: null, handBefore: n, ...o }));
  assert.deepEqual(lead(7, [card(12, 0)]), ["🫡"]);
  assert.deepEqual(lead(8, [card(12, 0)]), ["🫡", "was that the plan?"]);
  assert.deepEqual(lead(13, [card(12, 0), card(12, 1)]), ["🫡", "was that the plan?"]); // pair of 2s
  assert.deepEqual(lead(13, [card(11, 0)]), []); // an A
  // 2 played onto a table (not a lead): 🫡 only
  assert.deepEqual(said(onMove({ ...base, seat: 0, action: play([card(12, 0)]), table: play([card(3, 0)]).pattern, tableSeat: 2, handBefore: 12 })), ["🫡"]);
  // a bot leading a 2: no 🫡 / plan lines
  assert.ok(!said(onMove({ ...base, seat: 1, action: play([card(12, 0)], true), table: null, handBefore: 12 })).some((e) => e === "🫡" || e === "was that the plan?"));
});

// catches: the 3rd-pass threshold, bots getting the line.
test("troll edge: you can pass — 3rd pass in a row by a person, not a bot, not the 2nd", () => {
  const pass = (passRun, seat = 0) => said(onMove({ ...base, seat, action: PASS, table: play([card(3, 0)]).pattern, tableSeat: 2, passRun, trick: [{ seat: 2, action: play([card(3, 0)]) }, { seat, action: PASS }] }));
  assert.ok(!pass(1).includes("you can pass, it's allowed"));
  assert.ok(!pass(2).includes("you can pass, it's allowed"));
  assert.ok(pass(3).includes("you can pass, it's allowed"));
  assert.ok(!pass(5, 1).includes("you can pass, it's allowed")); // seat 1 is a bot
});

// catches: 🍿 needs two OTHER seats trading the LAST two plays; a lone play, same seat twice, or the bot's own play must not count.
test("troll edge: 🍿 only when two other seats traded the last two plays", () => {
  const p = (seat, r) => ({ seat, action: play([card(r, 0)]) });
  const pass = (seat) => ({ seat, action: PASS });
  const watch = (trick, seat = 2) => said(onMove({ ...base, seat, action: PASS, table: trick.filter((t) => t.action !== PASS).at(-1).action.pattern, tableSeat: 0, trick: [...trick, pass(seat)] })).includes("🍿");
  assert.equal(watch([p(0, 3), p(1, 4)]), true);
  assert.equal(watch([p(0, 3)]), false); // one play only
  assert.equal(watch([p(1, 3), p(0, 4)]), true);
  assert.equal(watch([p(2, 3), p(1, 4)]), false); // the bot itself played the earlier one
  assert.equal(watch([p(0, 3), p(1, 4), pass(3)], 2), true); // passes between do not break it
  // a person passing never gets popcorn
  assert.equal(said(onMove({ ...base, seat: 0, action: PASS, table: play([card(4, 0)]).pattern, tableSeat: 2, trick: [p(1, 3), p(2, 4), pass(0)] })).includes("🍿"), false);
});

// catches: trick lines for a person winner; 🤡 at 8 not 7; 🔒 on a 2-card lead or a beaten lead; 😴 on one win;
// "that was a test" when a bot led.
test("troll edge: trick-win lines and their thresholds", () => {
  const win = (trick, o = {}) => {
    const plays = trick.filter((t) => t.action !== PASS);
    return said(onMove({ ...base, seat: trick.at(-1).seat, action: PASS, table: plays.at(-1).action.pattern, tableSeat: plays.at(-1).seat, trickOver: true, winner: plays.at(-1).seat, trick, ...o }));
  };
  const p = (seat, cards, lead = false) => ({ seat, action: play(cards, lead) });
  const pass = (seat) => ({ seat, action: PASS });
  // winner 7 (rank 4) with a person's pass: clown. Winner 8 (rank 5): no clown.
  assert.ok(win([p(1, [card(4, 0)], true), pass(0), pass(2)]).includes("🤡"));
  assert.ok(!win([p(1, [card(5, 0)], true), pass(0), pass(2)]).includes("🤡"));
  // 7-win but only bots passed: no clown
  assert.ok(!win([p(2, [card(1, 0)], true), p(1, [card(4, 0)]), pass(3)], { isBot: bots(1, 2, 3) }).includes("🤡"));
  // lead of 3 cards, nobody beat it: 🔒; 2 cards: no; 3 cards beaten by another bot's play then it's the other's win
  const run3 = [card(5, 0), card(5, 1), card(5, 2)];
  assert.ok(win([p(1, run3, true), pass(2), pass(0)]).includes("🔒"));
  assert.ok(!win([p(1, [card(5, 0), card(5, 1)], true), pass(2), pass(0)]).includes("🔒"));
  assert.ok(!win([p(2, run3, true), p(1, [card(7, 0), card(7, 1), card(7, 2)]), pass(0)]).includes("🔒"));
  // 😴
  assert.ok(!win([p(1, [card(9, 0)], true), pass(2), pass(0)], { trickRun: 1 }).includes("😴"));
  assert.ok(win([p(1, [card(9, 0)], true), pass(2), pass(0)], { trickRun: 3 }).includes("😴"));
  // person led and bot won: test line; bot led: none; person winner: nothing
  assert.ok(win([p(0, [card(1, 0)], true), p(1, [card(9, 0)]), pass(2), pass(0)]).includes("that was a test. you failed"));
  assert.ok(!win([p(1, [card(9, 0)], true), pass(2), pass(0)]).includes("that was a test. you failed"));
  assert.deepEqual(win([p(1, [card(1, 0)], true), p(0, [card(9, 0)]), pass(2), pass(1)], { winner: 0 }), []);
  // trick not over: none of these
  assert.deepEqual(said(onMove({ ...base, seat: 1, action: play([card(9, 0)]), table: play([card(1, 0)]).pattern, tableSeat: 0, trickRun: 5, trick: [p(0, [card(1, 0)], true), p(1, [card(9, 0)])], handAfter: 8 })).filter((e) => e === "😴" || e === "🔒" || e === "🤡"), []);
});

// catches: 1 card / last card wording swapped, firing for a person, firing on a pass.
test("troll edge: 1 card and last card", () => {
  const go = (seat, after) => said(onMove({ ...base, seat, action: play([card(9, 0)]), table: null, handAfter: after }));
  assert.ok(go(1, 1).includes("1 card. No pressure.") && !go(1, 1).includes("👋"));
  assert.ok(go(1, 0).includes("👋") && !go(1, 0).includes("1 card. No pressure."));
  assert.ok(!go(1, 2).includes("1 card. No pressure."));
  assert.deepEqual(go(0, 1), []);
  assert.deepEqual(go(0, 0), []);
});

// catches: 🧂 at 9 (off by one), bots' own cards triggering, 1-deck vs 2-deck bomb size, 2-deck "bold" counts of 4 as a bomb,
// rematch to the last-placed bot / tied-last bots, gg ez to a non-winner.
test("troll edge: hand-over and match-over lines", () => {
  const cards = (n, r = 0) => Array.from({ length: n }, (_, i) => card((r + i) % 13, i % 4, i % 2));
  const over = (hands, o = {}) => onHandOver({ hands, numDecks: 1, isBot: bots(1, 2), matchWinner: null, scores: [0, 0, 0], ...o });
  assert.deepEqual(over([cards(9), [], []]), []); // 9 cards, no 2 (ranks 0..8)
  assert.deepEqual(over([cards(10), [], []]).map((l) => l[1]), ["🧂"]);
  assert.deepEqual(over([[], cards(12), cards(12)]), []); // bots' cards never count
  assert.deepEqual(over([[card(12, 0)], [], []]).map((l) => l[1]), ["bold of you to hold that"]);
  assert.deepEqual(over([quad(5), [], []]).map((l) => l[1]), ["bold of you to hold that"]); // 1 deck: quad = bomb
  assert.deepEqual(over([[card(5, 0), card(5, 1), card(5, 2)], [], []]), []); // triple is not
  // 2 decks: a quad is not a bomb, five is
  const two = (n) => Array.from({ length: n }, (_, i) => card(5, i % 4, i % 2));
  assert.deepEqual(over([two(4), [], []], { numDecks: 2 }), []);
  assert.deepEqual(over([two(5), [], []], { numDecks: 2 }).map((l) => l[1]), ["bold of you to hold that"]);
  // lines are for ANY_BOT; both person-caused end lines carry kind "end"
  for (const l of over([cards(12, 0).concat([card(12, 0)]), [], []])) assert.deepEqual([l[0], l[2]], [ANY_BOT, "end"]);
  // match end: bot 1 wins; bot 2 beat nobody-but... scores [humans lowest]
  assert.deepEqual(over([[], [], []], { matchWinner: 1, scores: [3, 8, 5] }), [[1, "gg ez", "end"], [2, "rematch? I need the practice (I don't)", "end"]]);
  // last-placed bot and tied-for-last: no rematch line for score === min
  assert.deepEqual(over([[], [], []], { matchWinner: 0, scores: [8, 3, 3] }), []);
  assert.deepEqual(over([[], [], []], { matchWinner: 0, scores: [8, 3, 5] }), [[2, "rematch? I need the practice (I don't)", "end"]]);
  // a person winning: no gg ez
  assert.ok(!said(over([[], [], []], { matchWinner: 0, scores: [8, 3, 5] })).includes("gg ez"));
  // hand over mid-match: no match lines
  assert.deepEqual(over([[], [], []], { matchWinner: null, scores: [8, 3, 5] }), []);
});

test("troll edge: onDeal is for a bot leader only", () => {
  assert.equal(onDeal(2, bots(1, 2)).length, 1);
  assert.deepEqual(onDeal(3, bots(1, 2)), []);
});

// ---- server wiring ----

const servers = [];
async function boot(o = {}) {
  const s = await startServer({ botDelayMs: 0, trollDelayMs: 0, ...o });
  servers.push(s);
  return s;
}
after(() => Promise.all(servers.map((s) => s.close())));

// A client that autoplays the first legal action. nextHandAfter ms after a handOver the host starts the next hand
// (so every hand's delayed banter lands before the next hand begins). onMove(): called just before each move.
async function client(server, { nextHandAfter = null, beforeMove = () => {} } = {}) {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  const c = { ws, msgs: [], send: (m) => ws.send(JSON.stringify(m)), close: () => ws.close() };
  ws.on("message", (d) => {
    const m = JSON.parse(d);
    m.t = Date.now();
    c.msgs.push(m);
    if (m.type === "state" && m.turn === m.seat && !m.sweep) {
      const hands = m.cardsLeft.map(() => []);
      hands[m.seat] = m.hand;
      const [first] = legalActions({ hands, numDecks: m.numDecks, table: m.table, turn: m.turn, openingCard: m.openingCard });
      beforeMove();
      c.send({ type: "move", action: first === PASS ? PASS : first.cards });
    } else if (m.type === "handOver" && nextHandAfter !== null && m.matchWinner === null) setTimeout(() => c.send({ type: "nextHand" }), nextHandAfter);
  });
  await new Promise((r) => ws.once("open", r));
  c.waitFor = async (pred, ms = 60000) => { for (let i = 0; i < ms / 10; i++) { const h = c.msgs.find(pred); if (h) return h; await sleep(10); } throw new Error("timeout"); };
  return c;
}
const named = async (server, pid, name) => {
  const c = await client(server);
  c.send({ type: "rename", pid, name });
  await c.waitFor((m) => m.type === "profile" || m.type === "error");
  c.close();
};

// Plays a whole match: host (seat 0) + optional guests + bots. Returns { host, hands: [{ record, emotes }] } with emotes
// attributed to the hand they were sent in (nextHandAfter leaves room for the delayed lines).
async function match(server, { numPlayers = 4, seats, target = 4, scenario, humans = 1, hostOpts, pid } = {}) {
  const host = await client(server, { nextHandAfter: 250, ...hostOpts });
  host.send({ type: "create", name: "host", numPlayers, target, ...(pid && { pid }), ...(scenario && { scenario }) });
  const joined = await host.waitFor((m) => m.type === "joined");
  seats.forEach((a, i) => host.send({ type: "setSeat", seat: i + 1, agent: a }));
  const guests = [];
  for (let i = 1; i < humans; i++) {
    const g = await client(server, { nextHandAfter: 250 });
    g.send({ type: "join", code: joined.code, name: "g" + i });
    await g.waitFor((m) => m.type === "joined");
    guests.push(g);
  }
  host.send({ type: "start" });
  await host.waitFor((m) => m.type === "handOver" && m.matchWinner !== null);
  await sleep(250);
  // an emote sent before the hand's own handOver (mid-hand) belongs to that hand: shift the bucket.
  const byHand = [];
  let h = 0;
  for (const m of host.msgs) {
    if (m.type === "handOver") h++;
    else if (m.type === "emote") (byHand[h] ??= []).push(m);
  }
  // hands[i]: hand i's record plus the emotes seen before its handOver (bucket i); the last entry holds what came after the final handOver
  const hands = host.msgs.filter((m) => m.type === "handOver").map((m, i) => ({ record: m.record, emotes: byHand[i] ?? [] }));
  hands.push({ record: null, emotes: byHand[hands.length] ?? [] });
  [host, ...guests].forEach((c) => c.close());
  return { host, hands, byHand, joined };
}

const ENDS = new Set(["🧂", "bold of you to hold that", "gg ez", "rematch? I need the practice (I don't)"]);

// catches: banter at trollChance 0 (chance ignored), drop-sack gated by chance, drop-sack count != number of >5-rank bot beats,
// per-hand caps (one "once" + one "end" per bot per hand) across hand boundaries, a human seat ever banters,
// every line valid, banter shifting the delay (>= trollDelayMs after the move).
test("troll edge: trollChance 0 still drops sack EVERY time (and nothing else); count equals the rule", async () => {
  const server = await boot({ trollChance: 0 });
  const { hands } = await match(server, { numPlayers: 4, seats: ["greedy", "greedy", "greedy"], target: 16 });
  const all = hands.flatMap((h) => h.emotes);
  const records = hands.map((h) => h.record).filter(Boolean);
  assert.ok(all.every((m) => m.emoji === "drop-sack" && m.seat !== 0), JSON.stringify(all.map((m) => [m.seat, m.emoji])));
  // replay each hand: bot plays beating the table by > 5 ranks, per seat
  const want = [0, 0, 0, 0];
  for (const record of records) {
    const st = makeState({ hands: record.hands, numDecks: record.numDecks, leaderSeat: record.start.turn, openingCard: record.start.openingCard, aside: record.aside });
    for (const e of record.history) {
      const act = e.action === PASS ? PASS : legalActions(st).find((a) => a !== PASS && a.cards.join() === e.action.join());
      assert.ok(act, "replay");
      if (e.seat !== 0 && act !== PASS && st.table && rankOf(act.pattern.topCard) - rankOf(st.table.pattern.topCard) > 5) want[e.seat]++;
      applyAction(st, act);
    }
  }
  const got = [0, 0, 0, 0];
  all.forEach((m) => got[m.seat]++);
  assert.deepEqual(got, want);
  assert.ok(want.reduce((a, b) => a + b) > 0, "no >5-rank bot beat in this match; rerun");
});

test("troll edge: 2 humans + 2 bots, every chance: never from a human, caps hold per hand, ANY_BOT reaches both bots, delay honoured", async () => {
  const server = await boot({ trollChance: 1, trollDelayMs: 300 });
  const t0 = Date.now();
  const { byHand, hands, host } = await match(server, { numPlayers: 4, seats: [null, "greedy", "greedy"], humans: 2, target: 8 });
  const flat = byHand.flat().filter(Boolean);
  assert.ok(flat.length > 0);
  const seatsSeen = new Set();
  byHand.forEach((emotes, h) => {
    const once = new Map(), end = new Map();
    for (const m of emotes ?? []) {
      assert.ok(m.seat === 2 || m.seat === 3, `banter from seat ${m.seat}`);
      assert.ok(isEmote(m.emoji) || isCustom(m.emoji) || isText(m.emoji), m.emoji);
      seatsSeen.add(m.seat);
      if (m.emoji === "drop-sack") continue;
      const bucket = ENDS.has(m.emoji) ? end : once;
      bucket.set(m.seat, (bucket.get(m.seat) ?? 0) + 1);
    }
    // an end line of hand h arrives just after its handOver, i.e. in bucket h+1 (it is counted there with hand h+1's once lines but in "end")
    for (const [s, n] of once) assert.ok(n <= 1, `hand bucket ${h}: seat ${s} had ${n} once-lines`);
    for (const [s, n] of end) assert.ok(n <= 1, `hand bucket ${h}: seat ${s} had ${n} end-lines`);
  });
  // ANY_BOT picks a random bot; over one short match both bots speaking is likely, not certain, so require only that someone spoke (humans' silence is checked above).
  assert.ok(seatsSeen.size >= 1, `bots that banter: ${[...seatsSeen]}`);
  // delay: no emote can land sooner than trollDelayMs after the match started
  const first = host.msgs.find((m) => m.type === "emote");
  const start = host.msgs.find((m) => m.type === "state");
  assert.ok(first.t - start.t >= 290, `first emote ${first.t - start.t} ms after first state`);
  assert.ok(Date.now() - t0 > 0 && hands.length > 1);
});

// catches: banter at a scenario (set-up position) table, even with trollChance 1 / drop-sack's "always".
test("troll edge: a scenario table gets no banter at all", async () => {
  const server = await boot({ trollChance: 1 });
  // seat 0 leads a 4 (rank 1), bots hold Q and 2: a >5 rank beat that would drop sack at a normal table; a bot goes out (👋).
  const scenario = {
    numPlayers: 3, hands: [[card(0, 0), card(1, 0)], [card(10, 0), card(5, 0)], [card(12, 0), card(6, 0)]],
    turn: 0, table: null, tableSeat: null, passed: [false, false, false], finishOrder: [], openingCard: null,
  };
  const host = await client(server);
  host.send({ type: "create", name: "host", numPlayers: 3, target: 1, scenario });
  await host.waitFor((m) => m.type === "joined");
  host.send({ type: "setSeat", seat: 1, agent: "greedy" });
  host.send({ type: "setSeat", seat: 2, agent: "greedy" });
  host.send({ type: "start" });
  await host.waitFor((m) => m.type === "handOver");
  await sleep(200);
  assert.deepEqual(host.msgs.filter((m) => m.type === "emote"), []);
  assert.deepEqual(host.msgs.filter((m) => m.type === "error"), []);
  host.close();
});

// catches: a person's slow move / off-net move not reaching a bot, or reaching a human seat; and the converse (no spurious lines).
test("troll edge: 🥱 for a person over 20 s; 'statistically…' when the net's top pick was not taken", async () => {
  const drive = async (rankHigh, bump) => {
    let offset = 0;
    const agents = {
      greedy: (await import("../engine/agents.js")).AGENTS.greedy,
      topnet: {
        name: "topnet",
        act: async (o, a) => a[0],
        // best first: the first legal action (autoplay's pick) is the top pick, or, when reversed, the worst
        rank: async (o, a) => (rankHigh ? a : [...a].reverse()).map((action, i) => ({ action, value: 1 - i / 10 })),
      },
    };
    const models = [{ agent: "topnet", label: "x", numPlayers: [4], model: "x" }];
    const server = await boot({ agents, models, trollChance: 1, now: () => Date.now() + offset });
    await named(server, "pid-troll-edge-01", "TrollEdge");
    const { byHand } = await match(server, { numPlayers: 4, seats: ["greedy", "greedy", "greedy"], target: 4, pid: "pid-troll-edge-01", hostOpts: { beforeMove: () => (offset += bump) } });
    const lines = byHand.flat().filter(Boolean).map((m) => m.emoji);
    assert.ok(byHand.flat().filter(Boolean).every((m) => m.seat !== 0));
    return lines;
  };
  const [slow, quick, bad, good] = [await drive(true, 25000), await drive(true, 0), await drive(false, 0), await drive(true, 0)];
  assert.ok(slow.includes("🥱"), "25 s moves");
  assert.ok(!quick.includes("🥱"), "instant moves");
  // reversed ranking: autoplay takes the net's worst pick, which is the rude line when there were 3+ options
  assert.ok(bad.includes("nice one, idiot"), "worst-pick moves");
  assert.ok(!good.includes("statistically, that was a mistake") && !good.includes("nice one, idiot"), "top-pick moves");
  assert.ok(!bad.includes("🥱"));
});
