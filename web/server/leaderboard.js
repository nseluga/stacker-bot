// Leaderboard: an append-only JSON-lines file, replayed into ratings at startup. No database, no accounts.
// A person is a random id their browser keeps; a bot is its agent name. Each line is one of
//   { type: "name",  name, id }                     a browser id takes a name (and frees its old one)
//   { type: "match", t, rated, numPlayers, target, players: [{ id, name, bot }], scores }
// Every finished normal match is kept for profiles; only rated ones (rated missing = rated) move ratings.
import { appendFileSync, existsSync, mkdirSync, readFileSync } from "node:fs";
import path from "node:path";

const START = 1000;
const K = 32;
const RECENT = 10;
const key = (name) => name.trim().toLowerCase();

// Elo between every pair at the table, by final score (tie = draw). K is split over the opponents so a
// big table moves a rating about as much as a heads-up match.
export function rateMatch(ratings, players, scores) {
  const r = players.map((p) => ratings.get(p.id) ?? START);
  const k = K / (players.length - 1);
  const delta = r.map(() => 0);
  for (let i = 0; i < players.length; i++)
    for (let j = i + 1; j < players.length; j++) {
      const expect = 1 / (1 + 10 ** ((r[j] - r[i]) / 400));
      const got = scores[i] > scores[j] ? 1 : scores[i] < scores[j] ? 0 : 0.5;
      delta[i] += k * (got - expect);
      delta[j] -= k * (got - expect);
    }
  // Sum per id: a bot in two seats gets both seats' changes (its games against itself cancel out).
  const start = new Map(players.map((p, i) => [p.id, r[i]]));
  players.forEach((p, i) => start.set(p.id, start.get(p.id) + delta[i]));
  start.forEach((v, id) => ratings.set(id, v));
}

// file: where lines go (null keeps everything in memory, as in tests). reserved: names nobody can claim.
export function openLeaderboard(file, reserved = []) {
  const owner = new Map(reserved.map((n) => [key(n), "bot:" + n])); // name → id
  const nameOf = new Map(); // id → the one name it holds
  const ratings = new Map();
  const best = new Map();
  const rows = new Map(); // id → { name, bot, matches, wins }  (rated only)
  const people = new Map(); // id → { played, won, recent }  (rated and casual, people only)

  function apply(line) {
    if (line.type === "name") {
      const o = owner.get(key(line.name));
      if (o && o !== line.id) return;
      const old = nameOf.get(line.id);
      if (old && key(old) !== key(line.name)) owner.delete(key(old));
      owner.set(key(line.name), line.id);
      nameOf.set(line.id, line.name);
      return;
    }
    if (line.type !== "match") return;
    const rated = line.rated !== false;
    const before = line.players.map((p) => ratings.get(p.id) ?? START);
    if (rated) rateMatch(ratings, line.players, line.scores);
    const top = Math.max(...line.scores);
    line.players.forEach((p, i) => {
      const won = line.scores[i] === top;
      // Counted per seat: a bot in three seats played three matches and won at most one, so its win rate
      // compares with a person's.
      if (rated) {
        const row = rows.get(p.id) ?? { name: p.name, bot: p.bot, matches: 0, wins: 0 };
        Object.assign(row, { name: p.name, matches: row.matches + 1, wins: row.wins + (won ? 1 : 0) });
        rows.set(p.id, row);
        best.set(p.id, Math.max(best.get(p.id) ?? START, ratings.get(p.id)));
      }
      if (p.bot) return;
      const me = people.get(p.id) ?? { played: 0, won: 0, recent: [] };
      me.played++;
      if (won) me.won++;
      me.recent.unshift({
        t: line.t,
        rated,
        target: line.target,
        place: 1 + line.scores.filter((s) => s > line.scores[i]).length,
        score: line.scores[i],
        opponents: line.players.filter((_, j) => j !== i).map((q) => q.name),
        change: rated ? Math.round(ratings.get(p.id) - before[i]) : null,
      });
      me.recent.length = Math.min(me.recent.length, RECENT);
      people.set(p.id, me);
    });
  }
  function write(line) {
    apply(line);
    if (file) appendFileSync(file, JSON.stringify(line) + "\n");
  }

  if (file) {
    mkdirSync(path.dirname(file), { recursive: true });
    if (existsSync(file))
      for (const s of readFileSync(file, "utf8").split("\n"))
        try {
          if (s) apply(JSON.parse(s));
        } catch {} // a torn last line from a crash is skipped
  }

  // Sorted by rating. `mine` marks the asking browser's row; ids never leave the server (an id is the login).
  const top = (mine, limit = 100) =>
    [...rows]
      .map(([id, r]) => ({ ...r, rating: Math.round(ratings.get(id)), me: !!mine && id === mine }))
      .sort((a, b) => b.rating - a.rating)
      .slice(0, limit);

  return {
    // True if this id may use the name; takes it, freeing the id's old one. No id (an old client) gets only unclaimed names.
    claim(name, id) {
      const o = owner.get(key(name));
      if (o) return o === id;
      if (id) write({ type: "name", name: name.trim(), id });
      return true;
    },
    record(match) {
      write({ type: "match", t: Date.now(), ...match });
    },
    top,
    matches: (id) => rows.get(id)?.matches ?? 0, // rated matches
    // One browser's stats. rating/best/rank are null until it finishes a rated match.
    profile(id) {
      const me = people.get(id) ?? { played: 0, won: 0, recent: [] };
      const row = rows.get(id);
      return {
        name: nameOf.get(id) ?? null,
        rating: row ? Math.round(ratings.get(id)) : null,
        best: row ? Math.round(best.get(id)) : null,
        rank: row ? top(id, Infinity).findIndex((r) => r.me) + 1 : null,
        ranked: rows.size,
        rated: row ? { matches: row.matches, wins: row.wins } : { matches: 0, wins: 0 },
        played: me.played,
        won: me.won,
        recent: me.recent,
      };
    },
  };
}
