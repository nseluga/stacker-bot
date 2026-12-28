// Stacked, the end-of-season recap (server/recap.js; PROTOCOL.md, "Stacked").
import assert from "node:assert/strict";
import { existsSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { startServer } from "../server/index.js";
import { buildRecaps, openRecaps, playKey, playsLeft, signature } from "../server/recap.js";

const c = (rank, suit = 0) => rank * 8 + suit * 2 + 1; // rank 0 is a 3, 12 is a 2
const jsonl = (list) => list.map((l) => JSON.stringify(l)).join("\n") + "\n";
const tmp = () => mkdtempSync(path.join(tmpdir(), "recap-"));
const DEC = Date.UTC(2026, 11, 1, 8), JAN = Date.UTC(2027, 0, 1, 8), FEB = Date.UTC(2027, 1, 1, 8); // midnight, Pacific
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

// One finished match: scores after each hand; seat 0 goes out with a 2 in every hand, while seat 1 holds `theirs`.
const game = (id, t, pids, scores, theirs = [c(2), c(7)]) => scores.map((after, i) => ({
  id, code: "AAAA", t: t + i, numPlayers: 4, target: 6, hand: i + 1, names: ["A", "B", "Bot 1", "Bot 2"], pids,
  points: after.map((x, j) => x - (scores[i - 1]?.[j] ?? 0)), scores: after,
  record: { numPlayers: 4, numDecks: 1, hands: [[c(12)], theirs, [c(3), c(8)], [c(4), c(9)]], aside: [], start: { turn: 0, openingCard: null }, history: [{ seat: 0, action: [c(12)] }] },
}));
const match = (t, pids, scores, rated = true) => ({ type: "match", t, rated, numPlayers: 4, target: 6, players: pids.map((id, i) => ({ id: id ?? `bot:${i}`, name: "x", bot: !id })), scores });

test("playsLeft and playKey: fewest plays to empty a hand; low singles are never a signature", () => {
  const counts = (o) => Array.from({ length: 13 }, (_, i) => o[i] ?? 0);
  assert.equal(playsLeft(counts({})), 0);
  assert.equal(playsLeft(counts({ 2: 2 })), 1);
  assert.equal(playsLeft(counts({ 2: 1, 3: 1, 4: 1, 9: 1 })), 2);
  assert.equal(playsLeft(counts({ 2: 1, 5: 1, 9: 1 })), 3);
  assert.equal(playKey({ kind: "set", groupSize: 1, numRanks: 1, topCard: c(7) }), null); // a 10
  assert.equal(playKey({ kind: "set", groupSize: 1, numRanks: 1, topCard: c(8) }), "single:J");
  assert.equal(playKey({ kind: "run", groupSize: 1, numRanks: 5, topCard: c(8) }), "run:5");
  assert.equal(playKey({ kind: "bomb", groupSize: 4, numRanks: 1, topCard: c(8) }), "bomb");
});

test("signature: the play furthest above everyone else's rate per chance, not the one made most often", () => {
  const p = { could: new Map([["pair:K", 100], ["pair:Q", 20], ["bomb", 7]]), did: new Map([["pair:K", 60], ["pair:Q", 15], ["bomb", 7]]), example: new Map([["pair:Q", [81, 83]]]) };
  const could = new Map([["pair:K", 1100], ["pair:Q", 1020], ["bomb", 1007]]), did = new Map([["pair:K", 660], ["pair:Q", 215], ["bomb", 107]]);
  const s = signature(p, could, did); // kings 60% against 60%; queens 75% against 20%; bombs: too few chances
  assert.deepEqual([s.key, s.you, s.them, s.chances, s.cards], ["pair:Q", 75, 20, 20, [81, 83]]);
  assert.equal(signature({ could: new Map([["bomb", 7]]), did: new Map([["bomb", 7]]), example: new Map() }, could, did), null);
});

test("best moment: the first rule that fits, on whole matches", async () => {
  const one = [c(2), c(2, 1)], two = [c(2), c(7)];
  const cases = [
    [1, [[0, 3, 0, 0], [2, 4, 0, 0], [4, 5, 0, 0], [6, 5, 0, 0]], two], // 3 down, rival two plays from winning
    [2, [[2, 2, 0, 0], [4, 4, 0, 0], [6, 4, 0, 0]], one],
    [3, [[0, 3, 0, 0], [2, 3, 0, 0], [4, 3, 0, 0], [6, 3, 0, 0]], one], // the rival could not have won it: not near
    [4, [[2, 2, 0, 0], [4, 4, 0, 0], [6, 4, 0, 0]], two],
    [5, [[0, 2, 0, 0], [2, 2, 0, 0], [4, 2, 0, 0], [6, 2, 0, 0]], one],
    [6, [[2, 0, 0, 0], [4, 0, 0, 0], [6, 0, 0, 0]], one],
    [7, [[0, 2, 0, 0], [0, 4, 0, 0], [1, 6, 0, 0]], one],
  ];
  const dir = tmp(), results = path.join(dir, "results.jsonl"), games = path.join(dir, "games.jsonl"), pid = (i) => `player-${i}-aaaa`;
  const low = [[0, 1, 1, 2], [0, 2, 2, 4], [0, 3, 3, 6]]; // a lost match each: never beats rules 1 to 6
  writeFileSync(results, jsonl([{ type: "season", n: 2, t: DEC }, ...cases.flatMap(([, s], i) => Array.from({ length: 5 }, () => match(DEC + 9, [pid(i), null, null, null], s.at(-1))))]));
  writeFileSync(games, jsonl(cases.flatMap(([rule, s, theirs], i) => [...(rule < 7 ? game(`l${i}`, DEC + 5, [pid(i), null, null, null], low) : []), ...game(`g${i}`, DEC + 1, [pid(i), null, null, null], s, theirs)])));
  const recaps = await buildRecaps({ results, games, season: 2, nameOf: (id) => id, standing: () => null });
  assert.deepEqual(cases.map((_, i) => recaps.get(pid(i)).moment.rule), cases.map(([r]) => r));
  assert.deepEqual([recaps.get(pid(0)).moment.down, recaps.get(pid(0)).moment.near], [3, { plays: 2, cards: 2 }]);
  assert.deepEqual([recaps.get(pid(6)).moment.place, recaps.get(pid(6)).moment.scores], [2, [[0, 2], [0, 4], [1, 6]]]);
});

const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
const connect = async (s) => {
  const ws = new WebSocket(`ws://localhost:${s.port}/ws`);
  await new Promise((r) => ws.once("open", r));
  ws.ask = (m, type) => new Promise((resolve) => {
    const on = (d) => { const x = JSON.parse(d); if (x.type === type || x.type === "error") ws.off("message", on), resolve(x); };
    ws.on("message", on);
    ws.send(JSON.stringify(m));
  });
  return ws;
};
const until = async (f) => { for (let i = 0; i < 400; i++) { if (await f()) return; await wait(25); } assert.fail("never happened"); };
const ANN = "ann-aaaa-login", BO = "bo-bbbbb-login", CY = "cy-ccccc-login";

// Ann and Bo: 5 ranked matches together, Ann wins 4. Cy: 2 matches. Season 2 (shown as Season 1) runs until JAN.
const season = () => {
  const dir = tmp(), four = [ANN, BO, null, null], win = [[2, 2, 0, 0], [4, 4, 0, 0], [6, 4, 0, 0]], loss = [[0, 2, 0, 0], [2, 4, 0, 0], [2, 6, 0, 0]];
  writeFileSync(path.join(dir, "results.jsonl"), jsonl([{ type: "season", n: 2, t: DEC }, { type: "name", name: "Ann", id: ANN }, { type: "name", name: "Bo Peep", id: BO }, { type: "name", name: "Cy", id: CY },
    ...[win, win, loss, win, win].map((s, i) => match(DEC + i * 1000, four, s.at(-1))), ...[1, 2].map((i) => match(DEC + i, [CY, null, null, null], [6, 1, 0, 0]))]));
  writeFileSync(path.join(dir, "games.jsonl"), jsonl([...[win, win, loss, win, win].flatMap((s, i) => game(`m${i}`, DEC + i * 1000, four, s)), ...[1, 2].flatMap((i) => game(`c${i}`, DEC + i, [CY, null, null, null], [[6, 1, 0, 0]]))]));
  return dir;
};

test("a live server builds the recaps by itself when a season ends, every time, and never for the preseason", async () => {
  const dir = season(), file = (n) => path.join(dir, `recaps-${n}.json`);
  let t = JAN - 60000;
  const s = await startServer({ botDelayMs: 0, models: [], rulers: {}, resultsFile: path.join(dir, "results.jsonl"), gamesFile: path.join(dir, "games.jsonl"), now: () => t });
  servers.push(s);
  const ws = await connect(s);
  assert.equal((await ws.ask({ type: "profile", pid: ANN }, "profile")).stacked, null); // the season is still on
  assert.ok(!existsSync(file(1)) && !existsSync(file(2)));

  t = JAN + 1000;
  await until(async () => (await ws.ask({ type: "profile", pid: ANN }, "profile")).stacked);
  assert.deepEqual((await ws.ask({ type: "profile", pid: ANN }, "profile")).stacked, { season: 2, claimed: false });
  assert.equal((await ws.ask({ type: "profile", pid: "nobody-played" }, "profile")).stacked, null);

  const own = await ws.ask({ type: "stacked", pid: ANN }, "stacked"), r = own.recap;
  assert.deepEqual([own.mine, own.claimed, r.name, r.season, r.full, r.crate], [true, false, "Ann", 2, true, true]);
  assert.deepEqual([r.climb.place, r.climb.of, r.climb.wins, r.climb.streak], [1, 4, 4, 2]); // her place as the season ended (ranked bots count, as on the board), though the board is empty now
  assert.deepEqual([r.volume.matches, r.volume.hands, r.volume.cards], [5, 15, 15]);
  assert.deepEqual([r.people.most.name, r.people.most.n, r.moment.rule, r.moment.rival.name], ["Bo Peep", 5, 4, "Bo Peep"]);
  assert.ok(!JSON.stringify(own).includes("login"), "an id left the server");

  // A shared link: the owner's name only, no crate, no way back to a login.
  const shared = await ws.ask({ type: "stacked", pid: "a-visitor-pid", code: own.code }, "stacked"), text = JSON.stringify(shared);
  assert.deepEqual([shared.mine, shared.recap.name, shared.recap.crate, shared.recap.people.most.n], [false, "Ann", false, 5]);
  assert.ok(!/login|Bo Peep|"code"|claimed|Bot 1/.test(text), text);
  assert.equal((await ws.ask({ type: "stacked", pid: "a-visitor-pid", code: "nope" }, "stacked")).recap, null);
  assert.equal((await ws.ask({ type: "stacked", pid: ANN, code: own.code }, "stacked")).mine, true); // your own link is still yours

  // The crate: once, and only with 5 ranked matches.
  const first = await ws.ask({ type: "claimStacked", pid: ANN }, "locker"), second = await ws.ask({ type: "claimStacked", pid: ANN }, "locker");
  assert.deepEqual([first.stacked, first.crates.epic, second.stacked, second.crates.epic], [true, 1, false, 1]);
  assert.equal((await ws.ask({ type: "stacked", pid: ANN }, "stacked")).claimed, true);
  const cy = await ws.ask({ type: "stacked", pid: CY }, "stacked");
  assert.deepEqual([cy.recap.full, cy.recap.crate, cy.recap.climb, cy.recap.people, cy.recap.signature, cy.recap.moment, cy.recap.style.key], [false, false, null, null, null, null, "newcomer"]);
  assert.equal((await ws.ask({ type: "claimStacked", pid: CY }, "locker")).stacked, false);
  assert.match((await ws.ask({ type: "claimStacked", pid: 7 }, "locker")).message, /bad pid/);

  // The next season ends too: its own file (nobody played, so nobody has one), and last season's link still opens.
  t = FEB + 1000;
  await until(async () => (await ws.ask({ type: "peek", code: "ZZZZ" }, "peek"), existsSync(file(3))));
  assert.deepEqual(JSON.parse(readFileSync(file(3), "utf8")), []);
  await until(async () => (await ws.ask({ type: "profile", pid: ANN }, "profile")).stacked === null);
  assert.equal((await ws.ask({ type: "stacked", pid: "a-visitor-pid", code: own.code }, "stacked")).recap.name, "Ann");
  assert.ok(!existsSync(file(1)));
  assert.equal(openRecaps(dir, { results: "x", games: "x" }).build({ season: 1, names: new Map(), standing: new Map() }), null);
});

test("a server started after the season ended builds what is missing, and keeps a finished file", async () => {
  const dir = season(), opts = { botDelayMs: 0, models: [], rulers: {}, resultsFile: path.join(dir, "results.jsonl"), gamesFile: path.join(dir, "games.jsonl"), now: () => JAN + 5000 };
  const one = await startServer(opts);
  await until(() => existsSync(path.join(dir, "recaps-2.json")));
  await one.close();
  const was = readFileSync(path.join(dir, "recaps-2.json"), "utf8");
  const two = await startServer(opts);
  servers.push(two);
  const ws = await connect(two);
  assert.ok((await ws.ask({ type: "profile", pid: BO }, "profile")).stacked); // from the file, at once
  await wait(300);
  assert.equal(readFileSync(path.join(dir, "recaps-2.json"), "utf8"), was); // the same codes: shared links live on
});

test("phone notice: one about the recap, in the evening, in place of that day's crate notice; none once it was seen", async () => {
  const dir = season(), sent = [];
  let t = Date.UTC(2027, 0, 3, 20); // noon
  const s = await startServer({ botDelayMs: 0, models: [], rulers: {}, gift: null, resultsFile: path.join(dir, "results.jsonl"), gamesFile: path.join(dir, "games.jsonl"), now: () => t,
    push: async (token, msg) => (sent.push([token.slice(0, 2), msg.title, msg.data.open]), "ok") });
  servers.push(s);
  const ws = await connect(s);
  await until(async () => (await ws.ask({ type: "profile", pid: ANN }, "profile")).stacked);
  ws.send(JSON.stringify({ type: "pushToken", pid: ANN, token: "aa".repeat(32) }));
  ws.send(JSON.stringify({ type: "pushToken", pid: BO, token: "bb".repeat(32) }));
  await ws.ask({ type: "stacked", pid: BO }, "stacked"); // Bo has already looked
  const at = async (d, h) => { t = Date.UTC(2027, 0, d, h + 8); s.remindCrates(); await wait(30); return sent.splice(0).filter(([, title]) => /Stacked/.test(title)); };
  // From the 4th: through the 3rd the New Year notice comes first (test/season-2.test.js).
  assert.deepEqual(await at(4, 12), []);
  assert.deepEqual(await at(4, 18), [["aa", "Your Season 1, Stacked", "#stacked"]]);
  assert.deepEqual(await at(4, 19), []);
  assert.deepEqual(await at(5, 18), []);
});
