// QA edges for placement matches (season 3 on): k per seat, nothing about a hidden rating in any reply or screen,
// restart and season roll, and the #ratings help against the server's own numbers.
import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { test } from "node:test";
import { register } from "node:module";

import { seasonEndAfter } from "../client/cosmetics.js";

register("./qa-ui-hooks.mjs", import.meta.url);
const { boardHtml, profileHtml, homeHtml, lobbyHtml, handOverHtml, RATINGS } = await import("../client/render.js");
const { openLeaderboard, rateElo } = await import("../server/leaderboard.js");

const V01 = { id: "bot:specialist-v0.1", name: "v0.1", bot: true };
const V10 = { id: "bot:specialist-v1.0", name: "v1.0", bot: true };
const who = (id) => ({ id, name: id.toUpperCase(), bot: false });
const m = (players, scores, lost) => ({ rated: true, numPlayers: 4, target: 6, players, scores, ...(lost && { lost }) });
const T0 = Date.UTC(2027, 0, 5);
const open = (file = null, clock = { t: T0 }) => openLeaderboard(file, [], {}, 3, () => clock.t);
const tmp = () => path.join(mkdtempSync(path.join(tmpdir(), "placement-")), "results.jsonl");
const BAD = /\bnull\b|NaN|undefined|Infinity/;
const text = (html) => html.replace(/<[^>]*>/g, " ");

// The Elo rule written out again, with k handed in: what each seat moves.
const S = [1, 0.5625, 0.25, 0.1875];
function byHand(ratings, ids, scores, k) {
  const level = ids.map((id) => (id === V01.id ? 1500 : id === V10.id ? 1650 : ratings[id] ?? 1000));
  const own = ids.map((id) => ratings[id] ?? 1000);
  const delta = ids.map((_, i) => {
    const above = scores.filter((s) => s > scores[i]).length;
    const exp = level.reduce((a, r, j) => (j === i ? a : a + 1 / (1 + 10 ** ((r - own[i]) / 1450))), 0) / 3;
    return k * (S[above] - exp);
  });
  ids.forEach((id, i) => (ratings[id] = (ratings[id] ?? 1000) + delta[i]));
}

test("k is 80 for matches 1-5 and 24 from the 6th, for people and both bots", () => {
  const lb = open(), table = [who("a"), who("b"), V01, V10], r = {};
  const scores = [[6, 0, 2, 4], [0, 6, 4, 2], [4, 2, 6, 0], [2, 4, 0, 6], [6, 4, 2, 0], [0, 2, 4, 6], [6, 0, 2, 4], [4, 6, 0, 2]];
  scores.forEach((s, n) => {
    lb.record(m(table, s));
    byHand(r, table.map((p) => p.id), s, n < 5 ? 80 : 24);
    for (const p of table) assert.equal(lb.profile(p.id).rating, n < 4 ? null : Math.round(r[p.id]), `${p.id} after match ${n + 1}`);
  });
});

test("per seat: a bot in 3 seats counts 3, is placed on its second match", () => {
  const lb = open(), table = [who("a"), V01, V01, V01];
  const first = lb.record(m(table, [6, 4, 2, 0]));
  assert.deepEqual(first.map((x) => x.placed), [1, 3, 3, 3]);
  assert.equal(lb.profile(V01.id).rating, null);
  const second = lb.record(m(table, [6, 4, 2, 0]));
  assert.equal(second[1].placed, 5);
  assert.equal(second[1].change, null);
  assert.equal(second[1].rating, lb.profile(V01.id).rating);
  assert.deepEqual([second[0].placed, second[0].rating], [2, null]);
});

// Ten different ratings are in play; none of them may appear for the player still in placement.
test("nothing in any reply carries a placement rating, live or after a restart; others still see their own change", () => {
  const file = tmp(), lb = open(file);
  const vets = [who("v1"), who("v2"), who("v3")];
  lb.claim("Newbie", "newbie-pid"); lb.claim("Vet", "v1");
  for (let i = 0; i < 6; i++) lb.record(m([vets[0], vets[1], vets[2], V01], [6, 4, 2, 0]));
  const table = [{ id: "newbie-pid", name: "Newbie", bot: false }, ...vets];
  for (let n = 1; n <= 4; n++) {
    const out = lb.record(m(table, n % 2 ? [6, 4, 2, 0] : [0, 4, 2, 6], n === 4 ? [0] : undefined));
    assert.deepEqual(out[0], { change: null, rating: null, placed: n });
    for (const o of out.slice(1)) assert.ok(Number.isInteger(o.change) && Number.isInteger(o.rating) && !("placed" in o), JSON.stringify(o));
    for (const b of [lb, open(file)]) {
      for (const p of [b.profile("newbie-pid"), b.player("Newbie")]) {
        assert.deepEqual([p.rating, p.best, p.rank], [null, null, null]);
        assert.deepEqual(p.recent.map((x) => x.change), Array(n).fill(null));
        assert.equal(p.ranked, 4);
      }
      for (const min of [0, 5]) {
        const row = b.top("newbie-pid", 100, min).find((x) => x.me);
        assert.equal(row?.rating, min ? undefined : null);
      }
    }
  }
  const fifth = lb.record(m(table, [6, 4, 2, 0]))[0];
  assert.equal(fifth.placed, 5);
  const p = lb.profile("newbie-pid");
  assert.deepEqual([p.rating, p.best, p.ranked], [fifth.rating, fifth.rating, 5]);
  assert.ok(p.rank >= 1 && p.rank <= 5);
  assert.deepEqual(p.recent.slice(0, 5).map((x) => x.change), Array(5).fill(null)); // placement stays unsigned after the reveal
  const sixth = lb.record(m(table, [6, 4, 2, 0]))[0];
  assert.ok(Number.isInteger(sixth.change) && !("placed" in sixth));
  assert.equal(lb.profile("newbie-pid").recent[0].change, sixth.change);
});

test("Everyone board: placement players go after the ranked ones, ordered by matches, whatever their hidden rating", () => {
  const order = (scores) => {
    const lb = open();
    for (let i = 0; i < 5; i++) lb.record(m([who("r1"), who("r2"), who("r3"), who("r4")], [0, 2, 4, 6]));
    lb.record(m([who("p"), who("q"), who("s"), who("t")], scores));
    lb.record(m([who("u"), who("w"), V01, V10], [6, 4, 2, 0]));
    lb.record(m([who("u"), who("w"), V01, V10], [6, 4, 2, 0]));
    return lb.top(null).map((r) => r.name);
  };
  assert.deepEqual(order([6, 4, 2, 0]), order([0, 2, 4, 6]));
  const names = order([6, 4, 2, 0]);
  assert.deepEqual(names.slice(0, 4).sort(), ["R1", "R2", "R3", "R4"]);
});

test("restart equals live, and a roll out of season 3 writes clean finals, then placement starts again", () => {
  const file = tmp(), clock = { t: T0 }, lb = open(file, clock);
  const full = [who("a"), who("b"), who("c"), who("d")];
  for (const id of ["a", "b", "c", "d", "half"]) lb.claim(id.toUpperCase(), id);
  for (let i = 0; i < 7; i++) lb.record(m(full, [[6, 4, 2, 0], [0, 6, 4, 2]][i % 2]));
  for (let i = 0; i < 3; i++) lb.record(m([who("half"), who("deleted:1"), V01, V01], [6, 4, 2, 0], i === 1 ? [0] : undefined));
  const ids = ["a", "b", "c", "d", "half", V01.id];
  const snap = (b) => [b.season, b.top(null, Infinity), ids.map((id) => b.profile(id)), b.finals && [...b.finals.standing]];
  assert.deepEqual(snap(open(file, clock)), snap(lb));
  clock.t = seasonEndAfter(T0);
  lb.roll();
  assert.equal(lb.season, 4);
  assert.deepEqual(lb.finals.standing.get("half"), { place: null, of: 5, rating: null, best: null }); // a-d and the bot (6 seats)
  assert.doesNotMatch(JSON.stringify([...lb.finals.standing].filter(([id]) => id !== "half")), /null|NaN|Infinity/);
  assert.equal(lb.profile("half").finish, null);
  assert.deepEqual(lb.profile("half").medals, []);
  assert.equal(lb.profile("a").finish.of, 5);
  assert.deepEqual(lb.record(m(full, [6, 4, 2, 0]))[0], { change: null, rating: null, placed: 1 });
  assert.deepEqual(snap(open(file, clock)), snap(lb));
});

test("screens for 0, 3, 4, 5 and 6 ranked matches read cleanly and show a rating only from 5", () => {
  const friends = { name: "Me", friends: [], incoming: [], sent: [] };
  for (const n of [0, 3, 4, 5, 6]) {
    const lb = open();
    lb.claim("Me", "me-pid-1");
    for (let i = 0; i < n; i++) lb.record(m([{ id: "me-pid-1", name: "Me", bot: false }, V01, V10, who("z")], [6, 4, 2, 0]));
    const p = { ...lb.profile("me-pid-1"), season: 3, seasonEnds: T0 };
    const board = lb.top("me-pid-1");
    const seat = { kind: "human", name: "Me2", lb: "Me", connected: true };
    const lobby = { code: "ABCD", phase: "lobby", host: 0, numPlayers: 4, numDecks: 1, target: 6, moveSecs: 20, rankedSecs: 20, botWait: "1", rated: false, scores: [0, 0, 0, 0], seats: [{ kind: "human", name: "X", connected: true }, seat, { kind: "open" }, { kind: "open" }] };
    const seatHtml = lobbyHtml({ lobby, seat: 0, agents: [], models: {}, link: "x", pending: false, friends, menu: { seat: 1, muted: false, report: true, reported: false, friends, ask: "Me", player: { ...lb.player("Me"), ask: "Me" } } });
    const screens = {
      profile: profileHtml(p, "me-pid-1"),
      other: profileHtml({ ...lb.player("Me"), ask: "Me" }, null),
      // the Ranks pane alone: the other panes need app state this test doesn't build
      ranks: homeHtml({ tab: "ranks", err: {}, board, profile: p, friends, saved: null, site: "x", code: "", name: "Me", setup: { numPlayers: 4, numDecks: 1, target: 6, clock: 20, rankedSecs: 20, botWait: "1" }, agents: [], models: {} }).match(/id="pane-ranks"[^]*?(?=<div class="pane"|$)/)[0],
      board: boardHtml(board, true, friends, { season: 3, seasonEnds: T0 }),
      seat: seatHtml.slice(seatHtml.indexOf('class="seatmenu')),
    };
    for (const [name, html] of Object.entries(screens)) assert.doesNotMatch(text(html), BAD, `${name} at ${n}`);
    const label = n === 0 ? /unranked/i : n < 5 ? new RegExp(`Placement ${n}/5`) : /(Bronze|Silver|Gold|Platinum) I/;
    for (const name of ["profile", "other", "seat"]) assert.match(screens[name], label, `${name} at ${n}`);
    if (n) assert.match(screens.board, label, `board at ${n}`);
    const card = text(screens.ranks.slice(screens.ranks.indexOf('class="rankcard'), screens.ranks.indexOf("</section>", screens.ranks.indexOf('class="rankcard'))));
    if (n < 5) {
      assert.match(card, new RegExp(`${n} of 5 placement matches played`));
      assert.match(card, new RegExp(`${5 - n} ranked match${5 - n === 1 ? "" : "es"} to go until your rank is revealed`));
      assert.doesNotMatch(screens.seat, /class="elo"/);
      for (const name of n ? ["profile", "other"] : ["other"]) assert.match(screens[name], /<b>—<\/b><span>Rating/, `${name} at ${n}`);
    } else {
      assert.match(card, new RegExp(`${p.rating} rating`));
      assert.match(screens.seat, new RegExp(`class="elo">${p.rating}<`));
    }
  }
});

test("stamp: 1-4 count up with no rating, the reveal names every rank it can land on, the 6th is signed", () => {
  const lobby = { code: "ABCD", target: 6, seats: [0, 1, 2, 3].map((i) => ({ kind: "human", name: `p${i}` })), rated: true };
  const stamp = (r) => handOverHtml({ lobby, over: { record: {}, points: [2, 1, 0, 0], scores: [6, 3, 1, 0], matchWinner: 0, ratings: [r, {}, {}, {}] }, seat: 0 }).match(/<div class="elostamp[^]*?<\/div>/)[0];
  for (const n of [1, 2, 3, 4]) assert.equal(text(stamp({ change: null, rating: null, placed: n })).trim().replace(/\s+/g, " "), `Placement match ${n} of 5`);
  for (const [rating, rank] of [[840, "Bronze III"], [1000, "Silver II"], [1149, "Gold I"], [1240, "Platinum II"], [1500, "Master"]])
    assert.equal(text(stamp({ change: null, rating, placed: 5 })).trim().replace(/\s+/g, " "), `${rank} rating ${rating}`);
  assert.match(stamp({ change: -3, rating: 1101 }), /down"[^>]*><b>−3<\/b><span>rating 1101</);
  assert.match(stamp({ change: 0, rating: 1101 }), /<b>±0</);
});

test("#ratings help: the table of moves is what the server does after placement", () => {
  const html = RATINGS.find(([h]) => h === "What a match is worth")[1](3);
  const shown = [...html.matchAll(/<tr><td>(1st|2nd|3rd|4th)<\/td><td class="num"><b>([^<]+)<\/b><\/td><td class="num"><b>([^<]+)<\/b>/g)].map((x) => [x[2], x[3]]);
  assert.equal(shown.length, 4);
  const signed = (d) => (d < 0 ? "−" : "+") + Math.abs(Math.round(d));
  const real = [0, 1, 2, 3].map((place) => [1000, 1300].map((at) => {
    const ratings = new Map([["me", at]]), bots = [0, 1, 2].map((i) => ({ ...V01, id: V01.id }));
    const scores = [[6, 4, 2, 0], [4, 6, 2, 0], [2, 6, 4, 0], [0, 6, 4, 2]][place];
    rateElo(ratings, [who("me"), ...bots], scores, [], new Map([["me", 5], [V01.id, 5]]));
    return signed(ratings.get("me") - at);
  }));
  assert.deepEqual(shown, real);
  assert.match(html, /first 5 ranked matches/);
});
