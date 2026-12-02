// Leaderboard: an append-only JSON-lines file, replayed into ratings at startup. No database, no accounts.
// A person is a random id their browser keeps; a bot is its agent name. Each line is one of
//   { type: "name",  name, id }                     a browser id takes a name (and frees its old one)
//   { type: "match", t, rated, numPlayers, target, players: [{ id, name, bot }], scores }
//   { type: "pick",  id, agent, best }              one of a person's moves, scored by agent: was it the top move?
// Every finished normal match is kept for profiles; only rated ones (rated missing = rated) move ratings.
import { appendFileSync, existsSync, mkdirSync, readFileSync } from "node:fs";
import path from "node:path";

const START = 1000;
const K = 32;
const RECENT = 10;
const key = (name) => name.trim().toLowerCase();

// Elo by place in final score. Place p earns a result S: 2nd earns 1/2 (even), 3rd..last fall evenly to 0 for last,
// and 1st takes the rest, so results sum to n/2 like expectations do and the match is zero-sum. At equal ratings
// 1st gains, 2nd stays, the rest lose (4 players: +16, 0, -5, -11). Tied scores share their places' results.
// K = 64/(n-1): a 3-player table moves ratings as a heads-up match would, and a big table no more.
export const placeResults = (n) => {
  const rest = Array.from({ length: n - 2 }, (_, q) => (0.5 * (n - 3 - q)) / Math.max(1, n - 2)); // places 3..n
  return [n / 2 - 0.5 - rest.reduce((a, b) => a + b, 0), 0.5, ...rest];
};
export function rateMatch(ratings, players, scores) {
  const n = players.length;
  const r = players.map((p) => ratings.get(p.id) ?? START);
  const k = (2 * K) / (n - 1);
  const S = placeResults(n);
  const order = scores.map((_, i) => i).sort((a, b) => scores[b] - scores[a]);
  const delta = r.map((ri, i) => {
    const places = order.flatMap((j, p) => (scores[j] === scores[i] ? [p] : []));
    const got = places.reduce((a, p) => a + S[p], 0) / places.length;
    const expect = r.reduce((a, rj, j) => (j === i ? a : a + 1 / (1 + 10 ** ((rj - ri) / 400))), 0) / (n - 1);
    return k * (got - expect);
  });
  // Sum per id: a bot in two seats gets both seats' changes (its games against itself cancel out).
  const start = new Map(players.map((p, i) => [p.id, r[i]]));
  players.forEach((p, i) => start.set(p.id, start.get(p.id) + delta[i]));
  start.forEach((v, id) => ratings.set(id, v));
}

// file: where lines go (null keeps everything in memory, as in tests). reserved: names nobody can claim.
// botNames: bot id → the name it shows now, also over matches recorded under an older name.
export function openLeaderboard(file, reserved = [], botNames = {}) {
  const owner = new Map(reserved.map((n) => [key(n), "bot:" + n])); // name → id
  const nameOf = new Map(); // id → the one name it holds
  const ratings = new Map();
  const best = new Map();
  const rows = new Map(); // id → { name, bot, matches, wins }  (rated only)
  const people = new Map(); // id → { played, won, recent }  (rated and casual)
  // ponytail: every model's picks pool together; key by line.agent once a second net is served.
  const picks = new Map(); // id → { moves, best }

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
    if (line.type === "pick") {
      const p = picks.get(line.id) ?? { moves: 0, best: 0 };
      p.moves++;
      if (line.best) p.best++;
      picks.set(line.id, p);
      return;
    }
    if (line.type !== "match") return;
    const rated = line.rated !== false;
    const before = line.players.map((p) => ratings.get(p.id) ?? START);
    line = { ...line, players: line.players.map((p) => (botNames[p.id] ? { ...p, name: botNames[p.id] } : p)) };
    if (rated) rateMatch(ratings, line.players, line.scores);
    const top = Math.max(...line.scores);
    // A bot in several seats lists the match once in its recent history, at its best seat.
    const shown = new Map();
    line.players.forEach((p, i) => shown.has(p.id) && line.scores[shown.get(p.id)] >= line.scores[i] || shown.set(p.id, i));
    line.players.forEach((p, i) => {
      const won = line.scores[i] === top;
      // Counted per seat: a bot in three seats played three matches and won at most one, so its win rate
      // compares with a person's.
      // A deleted account ("deleted:" id) keeps its seat in the ratings math so the others' results stand, but gets no row.
      if (rated && !p.id.startsWith("deleted:")) {
        const row = rows.get(p.id) ?? { name: p.name, bot: p.bot, matches: 0, wins: 0 };
        Object.assign(row, { name: p.name, matches: row.matches + 1, wins: row.wins + (won ? 1 : 0) });
        rows.set(p.id, row);
        best.set(p.id, Math.max(best.get(p.id) ?? START, ratings.get(p.id)));
      }
      const me = people.get(p.id) ?? { played: 0, won: 0, recent: [] };
      me.played++;
      if (won) me.won++;
      people.set(p.id, me);
      if (shown.get(p.id) !== i) return;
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
    // ponytail: one line per scored move (~100 B) grows results.jsonl ~20x faster than matches alone; write
    // per-hand totals instead if replay time or deploy.sh's backup copy gets slow.
    pick(id, agent, best) {
      write({ type: "pick", id, agent, best });
    },
    top,
    // Someone else's stats by leaderboard name, for clicking a row: same shape as profile(), id kept server-side.
    // ponytail: a renamed player's old row name can briefly match a newcomer's; the higher-rated row wins.
    player(name) {
      const hit = [...rows].filter(([, r]) => r.name === name).sort(([a], [b]) => ratings.get(b) - ratings.get(a))[0];
      return hit ? this.profile(hit[0]) : null;
    },
    // One browser's stats. rating/best/rank are null until it finishes a rated match.
    profile(id) {
      const me = people.get(id) ?? { played: 0, won: 0, recent: [] };
      const row = rows.get(id);
      return {
        name: nameOf.get(id) ?? rows.get(id)?.name ?? null,
        bot: !!rows.get(id)?.bot,
        rating: row ? Math.round(ratings.get(id)) : null,
        best: row ? Math.round(best.get(id)) : null,
        rank: row ? top(id, Infinity).findIndex((r) => r.me) + 1 : null,
        ranked: rows.size,
        rated: row ? { matches: row.matches, wins: row.wins } : { matches: 0, wins: 0 },
        played: me.played,
        won: me.won,
        recent: me.recent,
        picks: picks.get(id) ?? { moves: 0, best: 0 },
      };
    },
  };
}
