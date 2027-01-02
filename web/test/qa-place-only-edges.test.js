// Place-only ratings (leaderboard.js, rateElo) at their edges: any score with the same finishing order, ties, lost
// seats, fixed bot levels, and a restart replaying to what the live process showed.
import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { test } from "node:test";

import { BOT_LEVELS, openLeaderboard, rateElo } from "../server/leaderboard.js";

const person = (id) => ({ id, name: id, bot: false });
const bot = (v) => ({ id: "bot:" + v, name: v, bot: true });
const V0 = bot("specialist-v0.1"), V1 = bot("specialist-v1.0");
const FOUR = ["a", "b", "c", "d"].map(person);
const change = (scores, lost = [], players = FOUR, start = {}, played = {}) => {
  const r = new Map(Object.entries(start));
  rateElo(r, players, scores, lost, new Map(Object.entries(played)));
  return players.map((p) => r.get(p.id) - (start[p.id] ?? 1000));
};
const close = (x, y) => assert.ok(Math.abs(x - y) < 1e-9, `${x} != ${y}`);
const expected = (own, ...theirs) => theirs.reduce((a, r) => a + 1 / (1 + 10 ** ((r - own) / 1450)), 0) / theirs.length;

test("place only: every score with the same finishing order moves the same", () => {
  const order = (s) => s.map((x, i) => s.map((y, j) => (j === i ? "" : Math.sign(x - y))).join()).join("|");
  const seen = new Map(), start = { a: 1300, b: 900, c: 1100, d: 1000 };
  for (let n = 0; n < 7 ** 4; n++) {
    const scores = [0, 1, 2, 3].map((i) => Math.floor(n / 7 ** i) % 7);
    const got = change(scores, [], FOUR, start);
    if (seen.has(order(scores))) assert.deepEqual(got, seen.get(order(scores)), `${scores}`);
    else seen.set(order(scores), got);
  }
  assert.equal(seen.size, 75); // every ordering of 4 with ties
});

test("place only: ties share their places' results", () => {
  const k = 160; // first match, everyone even: expected 0.5
  const of = (scores) => change(scores).map((d) => d / k + 0.5);
  of([6, 6, 2, 0]).forEach((x, i) => close(x, [0.78125, 0.78125, 0.25, 0.1875][i]));
  of([6, 2, 2, 0]).forEach((x, i) => close(x, [1, 0.40625, 0.40625, 0.1875][i]));
  of([6, 2, 2, 2]).forEach((x, i) => close(x, [1, 1 / 3, 1 / 3, 1 / 3][i]));
  of([3, 3, 3, 3]).forEach((x) => close(x, 0.5));
});

test("place only: a lost seat ranks last whatever it scored", () => {
  assert.deepEqual(change([9, 4, 2, 0], [0]), change([0, 6, 4, 2]));
  // two lost seats rank under both who stayed, and among themselves by score
  assert.deepEqual(change([9, 8, 1, 0], [0, 1]), change([1, 0, 6, 5]));
});

test("bot levels: a bot opponent counts at its level, a person at their current rating, unlisted bots at 1500", () => {
  assert.deepEqual(BOT_LEVELS, { [V0.id]: 1500, [V1.id]: 1650 });
  const next = bot("specialist-v9");
  const players = [person("a"), V0, V1, next];
  const start = { a: 1234, [V0.id]: 2900, [V1.id]: 200, [next.id]: 2000 };
  const d = change([6, 4, 2, 0], [], players, start, { a: 100, [V0.id]: 100, [V1.id]: 100, [next.id]: 100 });
  close(d[0], 40 * (1 - expected(1234, 1500, 1650, 1500)));
  close(d[1], 40 * (0.5625 - expected(2900, 1234, 1650, 1500)));
  close(d[2], 40 * (0.25 - expected(200, 1234, 1500, 1500)));
  close(d[3], 40 * (0.1875 - expected(2000, 1234, 1500, 1650)));
});

test("bots start at 1000 and use people's k: 160 / (1 + n/8), floor 40", () => {
  for (const [n, k] of [[0, 160], [8, 80], [16, 160 / 3], [24, 40], [500, 40]]) {
    const r = new Map();
    rateElo(r, [person("a"), V0, person("b"), person("c")], [0, 6, 0, 0], [], new Map([[V0.id, n]]));
    close(r.get(V0.id) - 1000, k * (1 - expected(1000, 1000, 1000, 1000)));
  }
});

test("restart: the replayed file gives the ratings the live process had, across a season roll", () => {
  const file = path.join(mkdtempSync(path.join(tmpdir(), "po-")), "r.jsonl");
  let t = Date.parse("2027-01-05T00:00:00Z"), seed = 3;
  const rnd = (m) => (seed = (seed * 16807) % 2147483647) % m;
  const open = () => openLeaderboard(file, [], {}, 3, () => t);
  const live = open();
  const pool = [...["a", "b", "c", "d", "e", "deleted:1"].map(person), V0, V1, bot("specialist-v9")];
  const play = () => {
    const players = [0, 1, 2, 3].map(() => pool[rnd(pool.length)]);
    live.record({ rated: rnd(5) > 0, numPlayers: 4, target: 6, players, scores: players.map(() => rnd(7)), ...(rnd(4) === 0 && { lost: [rnd(4)] }) });
    t += 60000;
  };
  const state = (lb) => ({ season: lb.season, finals: lb.finals && [...lb.finals.standing], top: lb.top(null, Infinity), profiles: pool.map((p) => lb.profile(p.id)) });
  for (let i = 0; i < 300; i++) play();
  assert.deepEqual(state(open()), state(live));
  t = Date.parse("2027-02-03T00:00:00Z");
  for (let i = 0; i < 100; i++) play();
  assert.equal(live.season, 4);
  assert.deepEqual(state(open()), state(live));
});
