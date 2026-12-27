// Stacked: the end-of-season recap (PROTOCOL.md, "Stacked"). Works out one recap per player from the two season logs.
// Slow (it replays every hand), so it never runs inside the game server's own process.
import { fork } from "node:child_process";
import { randomBytes } from "node:crypto";
import { createReadStream, existsSync, readFileSync, readdirSync, renameSync, writeFileSync } from "node:fs";
import { setPriority } from "node:os";
import path from "node:path";
import readline from "node:readline";
import { fileURLToPath } from "node:url";

import { dayOf } from "../client/cosmetics.js";
import { RANK_NAMES, rankOf } from "../engine/cards.js";
import { PASS, applyAction, legalActions, makeState } from "../engine/game.js";
import { ahead } from "./leaderboard.js";

const FIRST = 2; // the server's season 1 was the preseason: it gets no recap
const RETRY_MS = 3600_000; // after a failed build
export const FULL_MIN = 5; // matches for the whole set; fewer get cards 1, 2 and 7
export const CRATE_MIN = 5; // ranked matches for the crate (the leaderboard's bar)
const SIG_MIN = 8; // hands you could have made a play in, before it can be your signature
const PICKS_MIN = 100; // graded moves before you can be the Professor
const RIVAL_MIN = 3; // matches together before someone is a rival
const STANDOUT = 0.5; // a style needs to sit this many spreads above average, else All-Rounder

export async function* lines(file) {
  for await (const s of readline.createInterface({ input: createReadStream(file) })) {
    let l;
    try { l = JSON.parse(s); } catch { continue; } // a torn last line from a crash is skipped
    if (l) yield l;
  }
}

// Fewest plays that empty a hand, given how many cards of each rank it holds (runs are 3+ ranks in a row).
const memo = new Map();
export function playsLeft(counts) {
  const k = counts.join();
  if (memo.has(k)) return memo.get(k);
  const r = counts.findIndex((x) => x > 0);
  if (r < 0) return 0;
  let best = Infinity;
  const less = (from, to, g) => counts.map((x, i) => (i >= from && i <= to ? x - g : x));
  for (let g = 1; g <= counts[r]; g++) {
    best = Math.min(best, 1 + playsLeft(less(r, r, g)));
    for (let e = r + 1; e < counts.length && counts[e] >= g; e++) if (e - r >= 2) best = Math.min(best, 1 + playsLeft(less(r, e, g)));
  }
  memo.set(k, best);
  return best;
}
const rankCounts = (cards) => cards.reduce((a, c) => (a[rankOf(c)]++, a), Array(RANK_NAMES.length).fill(0));

// A play's name for the signature: sets by rank, runs by length. null for the dull ones (single 3 to 10).
export function playKey({ kind, groupSize, numRanks, topCard }) {
  if (kind === "bomb") return "bomb";
  if (kind === "run") return `${["", "run", "doublerun", "triplerun"][groupSize] ?? "bigrun"}:${numRanks}`;
  if (groupSize === 1 && rankOf(topCard) < RANK_NAMES.indexOf("J")) return null;
  return `${["", "single", "pair", "triple", "quad"][groupSize]}:${RANK_NAMES[rankOf(topCard)]}`;
}

const cardKey = (cards) => [...cards].sort((a, b) => a - b).join();
const blank = () => ({ matches: 0, ranked: 0, wins: 0, streak: 0, bestStreak: 0, hands: 0, cards: 0, plays: 0, runs: 0, longest: [], bombs: 0,
  days: new Map(), could: new Map(), did: new Map(), example: new Map(), others: new Map(), picks: 0, top: 0, finished: 0, peopled: 0, comebacks: 0, moments: [] });
const bump = (map, k, n = 1) => map.set(k, (map.get(k) ?? 0) + n);

// results, games: the log files. season: the server's season number. nameOf(id), standing(id) → { place, of, rating,
// best } | null: from the leaderboard at the season's end. Returns Map id → recap (ids stay on the server).
export async function buildRecaps({ results, games, season, nameOf, standing }) {
  const people = new Map();
  const of = (id) => people.get(id) ?? people.set(id, blank()).get(id);
  let now = 1, from = 0, to = Infinity;
  for await (const l of lines(results)) {
    if (l.type === "season") {
      now = l.n;
      if (now === season) from = l.t;
      if (now === season + 1) to = l.t;
      continue;
    }
    if (now !== season) continue;
    if (l.type === "pick") {
      const p = of(l.id);
      p.picks++;
      if (l.best) p.top++;
    }
    if (l.type !== "match") continue;
    const lost = l.lost ?? [];
    const human = (p) => !p.bot && !p.id.startsWith("deleted:");
    l.players.forEach((me, i) => {
      if (!human(me)) return;
      const p = of(me.id), won = l.scores.every((_, j) => !ahead(l.scores, lost, j, i));
      const win = won && !lost.includes(i);
      p.matches++;
      if (l.rated !== false) p.ranked++;
      if (win) p.wins++;
      p.streak = win ? p.streak + 1 : 0;
      p.bestStreak = Math.max(p.bestStreak, p.streak);
      l.players.forEach((q, j) => {
        if (j === i || !human(q)) return;
        const o = p.others.get(q.id) ?? { n: 0, up: 0, down: 0 };
        o.n++;
        if (ahead(l.scores, lost, i, j)) o.up++;
        else if (ahead(l.scores, lost, j, i)) o.down++;
        p.others.set(q.id, o);
      });
    });
  }

  const matches = new Map(); // id → its hands
  for await (const l of lines(games)) {
    if (l.t < from || l.t >= to) continue;
    if (!matches.has(l.id)) matches.set(l.id, []);
    const played = matches.get(l.id);
    if (played.length) played.at(-1).record = null; // only a match's last hand is looked at again: the rest is memory
    played.push({ hand: l.hand, t: l.t, target: l.target, names: l.names, pids: l.pids, points: l.points, scores: l.scores, record: l.record });
    const r = l.record, day = dayOf(l.t);
    const st = makeState({ hands: r.hands, numDecks: r.numDecks, leaderSeat: r.start.turn, openingCard: r.start.openingCard, aside: r.aside });
    const could = l.pids.map(() => new Set()), did = l.pids.map(() => new Set());
    for (const h of r.history) {
      const id = l.pids[h.seat], legal = legalActions(st);
      if (id) for (const a of legal) if (a !== PASS) could[h.seat].add(playKey(a.pattern));
      if (h.action === PASS) { applyAction(st, PASS); continue; }
      const want = cardKey(h.action), a = legal.find((x) => x !== PASS && cardKey(x.cards) === want);
      if (!a) break; // rules changed since this hand: what came before still counts
      if (id) {
        const p = of(id), k = playKey(a.pattern);
        p.plays++;
        p.cards += a.cards.length;
        did[h.seat].add(k);
        if (k) p.example.set(k, a.cards);
        if (a.pattern.kind === "bomb") p.bombs++;
        if (a.pattern.kind === "run") {
          p.runs++;
          if (a.pattern.groupSize === 1 && a.cards.length > p.longest.length) p.longest = a.cards;
        }
      }
      applyAction(st, a);
    }
    l.pids.forEach((id, i) => {
      if (!id) return;
      const p = of(id);
      p.hands++;
      bump(p.days, day);
      for (const k of could[i]) if (k) bump(p.could, k);
      for (const k of did[i]) if (k) bump(p.did, k);
    });
  }
  for (const hands of matches.values()) moments(hands.sort((a, b) => a.hand - b.hand), of, nameOf);

  // Everyone's totals, for "everyone else".
  const could = new Map(), did = new Map();
  for (const p of people.values()) {
    for (const [k, n] of p.could) bump(could, k, n);
    for (const [k, n] of p.did) bump(did, k, n);
  }
  const styles = styleOf([...people.values()].filter((p) => p.ranked >= CRATE_MIN));
  const styled = new Map([...people].map(([id, p]) => [id, p.matches < FULL_MIN ? "newcomer" : styles(p)]));
  const inStyle = {};
  for (const s of styled.values()) inStyle[s] = (inStyle[s] ?? 0) + 1;

  const recaps = new Map();
  for (const [id, p] of people) {
    if (!p.matches || !p.hands) continue;
    const full = p.matches >= FULL_MIN;
    const [day, dayHands] = [...p.days].sort((a, b) => b[1] - a[1])[0];
    const others = [...p.others].map(([o, v]) => ({ ...v, id: o, name: nameOf(o) })).filter((o) => o.name).sort((a, b) => b.n - a.n);
    const most = others[0] ?? null;
    const rival = others.filter((o) => o !== most && o.up + o.down >= RIVAL_MIN)
      .sort((a, b) => Math.abs(a.up - a.down) / (a.up + a.down) - Math.abs(b.up - b.down) / (b.up + b.down) || b.n - a.n)[0] ?? null;
    recaps.set(id, {
      season, name: nameOf(id), full, crate: p.ranked >= CRATE_MIN,
      volume: { matches: p.matches, hands: p.hands, cards: p.cards, day, dayHands },
      climb: full ? { ...standing(id), wins: p.wins, streak: p.bestStreak } : null,
      people: full ? { most, rival } : null,
      signature: full ? signature(p, could, did) : null,
      moment: full ? pickMoment(p.moments) : null,
      style: { key: styled.get(id), count: inStyle[styled.get(id)], bombs: p.bombs, longest: p.longest, wins: p.wins, matches: p.matches, hands: p.hands,
        comebacks: p.comebacks, topPct: p.picks >= PICKS_MIN ? Math.round((100 * p.top) / p.picks) : null, peopled: p.peopled, runPct: p.plays ? Math.round((100 * p.runs) / p.plays) : 0 },
    });
  }
  return recaps;
}

// The play you make most above everyone else's rate, counting only hands where you could have made it.
export function signature(p, allCould, allDid) {
  let best = null;
  for (const [k, n] of p.could) {
    const uses = p.did.get(k) ?? 0, theirN = allCould.get(k) - n, r = ((allDid.get(k) ?? 0) - uses) / theirN;
    if (n < SIG_MIN || theirN < 30 || !(r > 0 && r < 1)) continue;
    const z = (uses - n * r) / Math.sqrt(n * r * (1 - r));
    if (z > (best?.z ?? 0)) best = { z, key: k, uses, chances: n, you: Math.round((100 * uses) / n), them: Math.round(100 * r), cards: p.example.get(k) };
  }
  return best;
}

// One finished match → a moment for each person in it. rule: lower is better (see pickMoment).
function moments(hands, of, nameOf) {
  const end = hands.at(-1), top = Math.max(...end.scores);
  if (hands[0].hand !== 1 || top < end.target || end.scores.filter((s) => s === top).length > 1) return;
  const w = end.scores.indexOf(top), n = end.pids.length, withPeople = end.pids.filter(Boolean).length > 1;
  const who = (i) => ({ id: end.pids[i], name: (end.pids[i] && nameOf(end.pids[i])) || end.names[i], bot: !end.pids[i] });
  end.pids.forEach((id, i) => {
    if (!id) return;
    const p = of(id);
    p.finished++;
    if (withPeople) p.peopled++;
    if (i !== w) {
      const rivals = end.scores.map((_, j) => j).filter((j) => end.scores[j] > end.scores[i]);
      p.moments.push({ rule: 7, sort: rivals.length, t: end.t, withPeople, place: rivals.length + 1, of: n, scores: track(hands, i, w), rival: who(w) });
      return;
    }
    let down = 0, leader = null;
    for (const h of hands.slice(0, -1)) {
      const m = Math.max(...h.scores), d = m - h.scores[i];
      if (d > down) (down = d), (leader = h.scores.indexOf(m));
    }
    // How near a rival was: only counts if going out first here would have won them the match.
    const first = Math.max(...end.points), before = end.scores.map((s, j) => s - end.points[j]);
    const left = end.record.hands.map((h) => [...h]);
    let play = null;
    for (const h of end.record.history) {
      if (h.action === PASS) continue;
      left[h.seat] = left[h.seat].filter((c) => !h.action.includes(c));
      if (h.seat === i) play = h.action;
      if (h.seat === i && !left[i].length) break;
    }
    let near = null;
    if (end.points[i] === first)
      for (let j = 0; j < n; j++) {
        if (j === i || before[j] + first < end.target || before[j] + first <= before[i] + 1) continue;
        const k = playsLeft(rankCounts(left[j]));
        if (!near || k < near.plays) near = { seat: j, plays: k, cards: left[j].length };
      }
    if (down >= 3) p.comebacks++;
    const close = near && near.plays <= 2;
    const rule = down >= 3 && close ? 1 : near?.plays === 1 ? 2 : down >= 3 ? 3 : close ? 4 : down === 2 ? 5 : 6;
    const second = end.scores.reduce((a, s, j) => (j !== i && (a === null || s > end.scores[a]) ? j : a), null);
    const r = close ? near.seat : down >= 2 ? leader : second;
    p.moments.push({ rule, sort: rule === 6 ? -(top - end.scores[second]) : 0, t: end.t, withPeople, down, near: close ? { plays: near.plays, cards: near.cards } : null,
      scores: track(hands, i, r), rival: who(r), play });
  });
}
const track = (hands, me, them) => hands.map((h) => [h.scores[me], h.scores[them]]);

// 1 down 3+ and a rival within two plays, 2 rival one play from out, 3 down 3+, 4 rival two plays from out, 5 down 2,
// 6 biggest win, 7 (no wins) best finish. Ties: with people first, then the latest.
const pickMoment = (list) => [...list].sort((a, b) => a.rule - b.rule || a.sort - b.sort || b.withPeople - a.withPeople || b.t - a.t)[0] ?? null;

// Each style's rate, pulled toward the average when there is little to go on, in spreads above average: highest wins.
const STYLES = {
  bomber: { got: (p) => p.bombs, per: (p) => p.hands, pull: 30 },
  closer: { got: (p) => p.comebacks, per: (p) => p.finished, pull: 5 },
  runner: { got: (p) => p.runs, per: (p) => p.plays, pull: 50 },
  host: { got: (p) => p.peopled, per: (p) => p.finished, pull: 5 },
  professor: { got: (p) => p.top, per: (p) => p.picks, pull: 100, ok: (p) => p.picks >= PICKS_MIN },
  grinder: { got: (p) => Math.log(p.hands + 1), per: () => 1, pull: 0 },
};
function styleOf(field) {
  const scales = Object.entries(STYLES).map(([key, s]) => {
    const pool = field.filter((p) => s.ok?.(p) ?? true), sum = (f) => pool.reduce((a, p) => a + f(p), 0);
    const mean = sum(s.got) / sum(s.per), rate = (p) => (s.got(p) + s.pull * mean) / (s.per(p) + s.pull);
    const mid = sum(rate) / pool.length, spread = Math.sqrt(sum((p) => (rate(p) - mid) ** 2) / pool.length);
    return { key, z: (p) => ((s.ok?.(p) ?? true) && spread > 0 ? (rate(p) - mid) / spread : -Infinity) };
  });
  return (p) => {
    const best = scales.map(({ key, z }) => ({ key, z: z(p) })).sort((a, b) => b.z - a.z)[0];
    return best.z >= STANDOUT ? best.key : "allrounder";
  };
}

// ---------- on the server ----------
// The finished seasons' recaps, kept in recaps-<season>.json next to the results file (dir; null: memory-only runs,
// which have none). A file, once written, never changes: links people shared keep working.
export function openRecaps(dir, { results, games }) {
  const seasons = new Map(); // season → Map id → recap
  const codes = new Map(); // share code → { id, recap }
  const fileOf = (n) => path.join(dir, `recaps-${n}.json`);
  const load = (n) => {
    const all = new Map(JSON.parse(readFileSync(fileOf(n), "utf8")));
    seasons.set(n, all);
    for (const [id, recap] of all) codes.set(recap.code, { id, recap });
  };
  if (dir && existsSync(dir))
    for (const f of readdirSync(dir)) {
      const n = /^recaps-(\d+)\.json$/.exec(f)?.[1];
      try { if (n) load(+n); } catch (e) { console.error(`${f} is unreadable:`, e); }
    }
  let child = null, retryAt = 0;
  return {
    of: (season, id) => seasons.get(season)?.get(id) ?? null,
    byCode: (code) => codes.get(code) ?? null,
    // Called after every roll. finals: the season that just ended (leaderboard.js). Works once per season, in a process
    // of its own at the lowest priority, so a live table never waits for it. Resolves when it is done.
    build(finals) {
      if (!dir || !games || !finals || finals.season < FIRST || seasons.has(finals.season) || child || Date.now() < retryAt) return null;
      const n = finals.season;
      child = fork(fileURLToPath(import.meta.url), ["build"], { serialization: "advanced", execArgv: ["--max-old-space-size=256"] });
      try { setPriority(child.pid, 19); } catch { /* it has gone already, or the system says no */ }
      child.send({ results, games, file: fileOf(n), ...finals }, () => {}); // a failed send shows up as its exit
      return new Promise((done) => {
        const end = (why) => {
          if (!child) return;
          child = null;
          try { if (why) throw new Error(why); load(n); } catch (e) { retryAt = Date.now() + RETRY_MS; console.error(`recaps for season ${n} failed:`, e); }
          done();
        };
        child.on("error", (e) => end(String(e)));
        child.on("exit", (code, signal) => end(code === 0 ? null : `exit ${code ?? signal}`));
      });
    },
    close: () => child?.kill(),
  };
}

// What goes out. mine: the player's own copy. Anyone else gets no names but the owner's; ids never leave the server.
export function recapView(recap, mine, lookOf) {
  const face = (o) => {
    if (!o) return o;
    const { id, name, ...rest } = o;
    return { ...rest, ...(mine && { name, look: o.bot ? null : lookOf(id) }) };
  };
  const { people, moment, crate, code, ...rest } = recap;
  return { ...rest, crate: mine && crate, people: people && { most: face(people.most), rival: face(people.rival) }, moment: moment && { ...moment, rival: face(moment.rival) } };
}

// The child: one job, one file (written whole, then renamed, so a crash leaves no half file), done.
if (process.argv[1] === fileURLToPath(import.meta.url) && process.argv[2] === "build" && process.send)
  process.once("message", async ({ results, games, file, season, standing, names }) => {
    try {
      const recaps = await buildRecaps({ results, games, season, nameOf: (id) => names.get(id) ?? null, standing: (id) => standing.get(id) ?? null });
      for (const r of recaps.values()) r.code = randomBytes(9).toString("base64url");
      writeFileSync(file + ".tmp", JSON.stringify([...recaps]));
      renameSync(file + ".tmp", file);
      process.exit(0);
    } catch (e) {
      console.error(e);
      process.exit(1);
    }
  });
