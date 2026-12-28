// Season 2 edges season-2.test.js leaves out: Season 1 leftovers that are items or fragments only, the current season
// never claimed by itself, a gift in the way, and the New Year notice across online players, hours and a restart.
import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { XP_PER_TIER } from "../client/cosmetics.js";
import { openLocker } from "../server/locker.js";
import { NEW_YEAR, startServer } from "../server/index.js";

const MIDNIGHT = Date.UTC(2027, 0, 1, 8), HOUR = 3600_000; // Jan 1, Pacific
const PID = "aaaaaaaa-season-2";
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const servers = new Set();
after(() => Promise.all([...servers].map((s) => s.close())));
const fresh = () => {
  const dir = mkdtempSync(path.join(tmpdir(), "s2edge-"));
  return { results: path.join(dir, "results.jsonl"), lockers: () => openLocker(path.join(dir, "lockers.jsonl")) };
};
const boot = async (clock, resultsFile, opts = {}) => {
  const s = await startServer({ botDelayMs: 0, resultsFile, gamesFile: null, models: [], rulers: {}, gift: null, now: () => clock.t, ...opts });
  servers.add(s);
  return s;
};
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
// A Season 1 pass with tier 1 (a crate) claimed and tier 2 (the party hat) reached and left.
const left = (l) => { l.addXp(PID, "2026-12", XP_PER_TIER * 2, { t: MIDNIGHT - HOUR }); l.claim(PID, "2026-12", 1, MIDNIGHT - HOUR); };

for (const [what, keep, says] of [["only an item was left", [], /Party hat\.$/i], ["only fragments were left", ["hat:party"], /fragments\.$/]])
  test(`Season 1 leftovers: a gift popup when ${what}`, async () => {
    const f = fresh(), l = f.lockers();
    if (keep.length) l.keepsake(PID, "k", keep, MIDNIGHT - HOUR);
    left(l);
    const s = await boot({ t: MIDNIGHT }, f.results), ws = await connect(s);
    const jan = await ws.ask({ type: "locker", pid: PID }, "locker");
    assert.equal(jan.gift?.title, "Your Season 1 rewards");
    assert.match(jan.gift.message, says);
    assert.deepEqual(jan.gift.crates, []);
    assert.equal((await ws.ask({ type: "locker", pid: PID }, "locker")).gift, undefined);
  });

test("Season 2 rewards are never claimed by themselves", async () => {
  const f = fresh();
  f.lockers().addXp(PID, "2027-01", XP_PER_TIER * 30, { t: MIDNIGHT });
  const s = await boot({ t: MIDNIGHT + HOUR }, f.results), ws = await connect(s);
  for (let i = 0; i < 2; i++) {
    const m = await ws.ask({ type: "locker", pid: PID }, "locker");
    assert.deepEqual([m.gift, m.pass.claimed, m.owned.includes("base:luau")], [undefined, [], false]);
  }
});

test("an unclaimed Christmas gift comes first, Season 1 leftovers on the next ask, both once, also after a restart", async () => {
  const f = fresh(), clock = { t: MIDNIGHT };
  left(f.lockers());
  const gift = { key: "xmas-s1", crates: ["common"], title: "Gift", message: "m" };
  let s = await boot(clock, f.results, { gift }), ws = await connect(s);
  const ask = async () => (await ws.ask({ type: "locker", pid: PID }, "locker")).gift?.title;
  assert.equal(await ask(), "Gift");
  assert.equal(await ask(), "Your Season 1 rewards");
  ws.close(); servers.delete(s); await s.close();
  s = await boot(clock, f.results, { gift }); ws = await connect(s);
  assert.equal(await ask(), undefined);
});

test("New Year notice: not to a player online, within the hour once they leave, never after 9 pm, never twice across a restart, nothing else that day", async () => {
  const f = fresh(), clock = { t: MIDNIGHT - 30 * HOUR }, sent = [];
  const opts = { push: async (token, msg) => (sent.push(msg.title), "ok") };
  let s = await boot(clock, f.results, opts), ws = await connect(s);
  await ws.ask({ type: "locker", pid: PID }, "locker"); // a daily crate yesterday, so the daily notice would be due too
  await ws.ask({ type: "pushToken", pid: PID, token: "aa".repeat(32) }, "friends");
  const at = async (day, hour) => { clock.t = MIDNIGHT + ((day - 1) * 24 + hour) * HOUR; s.remindCrates(); await wait(40); return sent.splice(0); };
  assert.deepEqual(await at(1, 10), [], "online");
  ws.close(); await wait(50);
  assert.deepEqual(await at(1, 21), [], "9 pm is too late");
  assert.deepEqual(await at(1, 11), [NEW_YEAR.title], "the next hourly check");
  assert.deepEqual(await at(1, 17), [], "one a day: no daily crate notice on top");
  servers.delete(s); await s.close();
  s = await boot(clock, f.results, opts);
  assert.deepEqual(await at(1, 18), [], "restart, same day");
  assert.ok(!(await at(2, 10)).includes(NEW_YEAR.title), "restart, next day");
});
