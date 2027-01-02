// Leaderboard: an append-only JSON-lines file, replayed into ratings at startup. No database, no accounts.
// A person is a random id their browser keeps; a bot is its agent name. Each line is one of
//   { type: "name",  name, id }                     a browser id takes a name (and frees its old one)
//   { type: "match", t, rated, numPlayers, target, players: [{ id, name, bot }], scores }
//   { type: "code",  code, id }                     a browser id takes a personal table code (and frees its old one)
//   { type: "pick",  id, agent, best, lost, range } one of a person's moves, scored by agent: was it the top move?
//                                                   lost: Q given up against the top move; range: top Q − worst Q
//   { type: "value", id, agent, moves, lost, range } value-score backfill (scripts/backfill-value.js): sums over
//                                                   moves past choices, regraded by agent (none: FIRST_GRADER)
//   { type: "friend", id, other, on }               id adds (on) or drops (!on) other; friends = both directions on
//   { type: "bio",   id, bio }                       a person's short bio (masked, ≤ BIO_MAX); "" clears it. Kept across seasons
//   { type: "fix",   id, quits, before, after }     what scripts/backfill-quits.js did to id this season: quits added, and
//                                                   its { rating, rank } on each side (before: null with no rated match then)
//   { type: "season", n, t }                        season n starts: every rating back to START, the board empties,
//                                                   and every person's name is free again (bot names stay reserved)
// Every finished normal match is kept for profiles; only rated ones (rated missing = rated) move ratings.
// Profiles (played, wins, recent) are all-time; ratings, best, the board and names are this season's.
// A name is picked once a season and holds until the next one. A season runs to the end of the calendar month it
// started in (Pacific time), then the next starts by itself; seasons line up with the Stacker Pass (cosmetics.js).
import { appendFileSync, existsSync, mkdirSync, readFileSync } from "node:fs";
import path from "node:path";

import { seasonEndAfter } from "../client/cosmetics.js";
import { RANK_MIN_MATCHES } from "../client/ranks.js";

const START = 1000;
const K = 16;
const RECENT = 10;
const FIRST_GRADER = "specialist-v0.1"; // the net behind value lines written before they named one
const key = (name) => name.trim().toLowerCase();

// A seat's place result (0 to 1): 4 players (the only rated setup) use 1, 0.5625, 0.25, 0.1875, summing to n/2; other
// sizes an even spread from 1 to 0. Tied scores share their places' results.
export const placeResults = (n) =>
  n === 4 ? [1, 0.5625, 0.25, 0.1875] : Array.from({ length: n }, (_, p) => (n - 1 - p) / (n - 1));
// lost: seats whose player was away 1+ minute of the match (a bot played for them). They rank below every other
// seat whatever their score, and among themselves by score.
export const ahead = (scores, lost, j, i) => (lost.includes(j) === lost.includes(i) ? scores[j] > scores[i] : lost.includes(i));

function byPlace(scores, lost) {
  const S = placeResults(scores.length);
  return scores.map((_, i) => {
    // Tied seats share their places: from the count of seats ahead, one place per tied seat.
    const above = scores.filter((_, j) => ahead(scores, lost, j, i)).length;
    const ties = scores.filter((_, j) => !ahead(scores, lost, j, i) && !ahead(scores, lost, i, j)).length;
    return S.slice(above, above + ties).reduce((a, s) => a + s, 0) / ties;
  });
}
// Points: vs each opponent, your share of the two seats' points (0.5 if both scored none), averaged. Each pair's
// shares sum to 1, so a table's results sum to n/2. Only the seasons before ELO_FROM count them.
function byPoints(scores, lost) {
  return scores.map((_, i) => {
    const vs = (sj, j) => (lost.includes(i) !== lost.includes(j) ? (lost.includes(i) ? 0 : 1) : scores[i] + sj > 0 ? scores[i] / (scores[i] + sj) : 0.5);
    return scores.reduce((a, sj, j) => (j === i ? a : a + vs(sj, j)), 0) / (scores.length - 1);
  });
}
// Adds each seat's change to its id's rating. Summed per id: a bot in two seats gets both seats' changes.
function move(ratings, players, delta) {
  players.forEach((p, i) => ratings.set(p.id, (ratings.get(p.id) ?? START) + delta[i]));
}

// Fixed points (every season before ELO_FROM): change = K × (result − 0.5) whoever you played, where the result is half
// place, half points. Zero-sum: 6-4-2-0 gives about +6, +2, −2, −6. Kept because the file is replayed at every start,
// and finished seasons must not change.
export function rateMatch(ratings, players, scores, lost = []) {
  const points = byPoints(scores, lost);
  move(ratings, players, byPlace(scores, lost).map((place, i) => K * ((place + points[i]) / 2 - 0.5)));
}

// Elo (season ELO_FROM on; players see it as Season 2): change = k × (place result − expected), where expected is the
// mean, over your opponents, of 1 / (1 + 10^((theirs − yours) / ELO_SCALE)). The score doesn't count, only the place.
// An opponent who is a person counts at their rating, a bot at its level (BOT_LEVELS), for people and bots alike.
// Bots climb from START by the same rule as people, and since their opponents' levels are fixed they stop where their
// results put them: near their own level, if it is right. So a bot still climbing never makes a match worth less.
// ELO_SCALE puts the average person near 1000 while v0.1 sits near 1500. It was fitted to Season 1's matches.
// k: 80 for the first RANK_MIN_MATCHES (5) matches of the season, the placement matches, whose ratings nobody is shown
// (placing, below); 24 after, so two or three straight wins move a Silver or Gold player up a division.
// Check all of these between seasons, never during one: a change re-rates every season from ELO_FROM on at the next start.
export const ELO_FROM = 3;
// v0.1 is the bottom of Master. v1.0's gap over it was measured in 2,906 offline matches, two seats each (January 2027).
// A new net needs its level here before its first ranked match; one that isn't listed counts as 1500.
export const BOT_LEVELS = { "bot:specialist-v0.1": 1500, "bot:specialist-v1.0": 1650 };
const ELO_SCALE = 1450;
const kOf = (played) => (played < RANK_MIN_MATCHES ? 80 : 24);
// played: id → rated matches this season before this one, counted per seat as the board does. Updated here.
export function rateElo(ratings, players, scores, lost = [], played = new Map()) {
  const own = players.map((p) => ratings.get(p.id) ?? START);
  const level = players.map((p, i) => (p.id.startsWith("bot:") ? BOT_LEVELS[p.id] ?? 1500 : own[i]));
  const delta = byPlace(scores, lost).map((got, i) => {
    const against = level.filter((_, j) => j !== i);
    const expected = against.reduce((a, r) => a + 1 / (1 + 10 ** ((r - own[i]) / ELO_SCALE)), 0) / against.length;
    return kOf(played.get(players[i].id) ?? 0) * (got - expected);
  });
  move(ratings, players, delta);
  for (const { id } of players) played.set(id, (played.get(id) ?? 0) + 1);
}

// file: where lines go (null keeps everything in memory, as in tests). reserved: names nobody can claim.
// botNames: bot id → the name it shows now, also over matches recorded under an older name.
// season: the lowest season this server runs; a file on an older one gets a season line (a reset) once, at open.
// now: the clock (tests inject one to roll seasons).
// graders: the agents that grade now. The value score counts only their grades, so it always reads as the newest net's
// opinion; older nets' lines stay in the file. null counts every line.
export function openLeaderboard(file, reserved = [], botNames = {}, season = 1, now = Date.now, graders = null) {
  const owner = new Map(reserved.map((n) => [key(n), "bot:" + n])); // name → id
  const nameOf = new Map(); // id → the name it picked this season
  const was = new Map(); // id → its last name in any season: what friends see until it picks again
  const firstSeason = new Map(); // id → the season it first took a name in: when it became an account
  const codeOwner = new Map(); // personal table code → id
  const codeOf = new Map(); // id → its personal table code
  const ratings = new Map();
  const ratedPlayed = new Map(); // id → rated matches this season, for rateElo (rows skips deleted accounts)
  const best = new Map();
  const rows = new Map(); // id → { name, bot, matches, wins }  (rated only)
  const people = new Map(); // id → { played, won, chance, matches, recent }  (rated and casual; played/won per seat)
  const counts = (agent) => !graders || graders.includes(agent);
  const picks = new Map(); // id → { moves, best }, every net's grades pooled (no page shows it)
  const evs = new Map(); // id → { moves, lost, range }: Q given up vs the top move, and top − worst Q, summed
  const bios = new Map(); // id → bio
  const finish = new Map(); // id → { place, of, season }: best final place on a finished season's board (5+ rated matches)
  const medals = new Map(); // id → [{ place, season }]: each finished season where they ended top 3 on that board, oldest first
  const fixes = new Map(); // id → this season's fix line
  const pushTokens = new Map(), MAX_DEVICES = 5;
  const pushOf = (id) => pushTokens.get(id) ?? new Set();
  const androidTokens = new Set(); // every other token is Apple's, including lines saved before platforms were
  let seasonNow = 1, seasonT = null; // seasonT: when this season started; null for a file with no season line (never rolls)
  let finals = null; // how the last finished season ended, for its recaps (recap.js): { season, names: Map id → name, standing: Map id → { place, of, rating, best } }
  const follows = new Map(); // id → Set of ids it added as a friend (one direction; mutual = friends)
  const followsOf = (id) => follows.get(id) ?? new Set();

  // Value score: kept = 1 − Q given up ÷ the most that could have been given up, summed over every choice, then
  // stretched so 0 is greedy (always the lowest legal play) and 100 is stackerbot v0.1. null before VALUE_MIN choices.
  // Both marks are v1.0's grades on live hands, December 2026: measure them again when a newer net grades.
  const VALUE_MIN = 100, GREEDY_KEPT = 0.589, BOT_KEPT = 0.95;
  function valueOf(id) {
    const e = evs.get(id) ?? { moves: 0, lost: 0, range: 0 };
    const kept = e.range > 0 ? 1 - e.lost / e.range : 1;
    const scaled = Math.round((100 * (kept - GREEDY_KEPT)) / (BOT_KEPT - GREEDY_KEPT));
    const score = e.moves < VALUE_MIN ? null : Math.min(100, Math.max(0, scaled));
    return { moves: e.moves, lost: e.moves ? Math.round((e.lost / e.moves) * 1000) / 1000 : null, score, min: VALUE_MIN };
  }

  // A table name stands in for an unclaimed id, unless someone else holds it on the leaderboard.
  const shown = (id, tableName) => nameOf.get(id) ?? (!id.startsWith("bot:") && (owner.get(key(tableName)) ?? id) !== id ? "Player" : tableName);
  // Still in this season's placement matches (from ELO_FROM on): the rating moves, but it never leaves the server.
  const placing = (id) => seasonNow >= ELO_FROM && (ratedPlayed.get(id) ?? 0) < RANK_MIN_MATCHES;
  const shownRating = (id) => (placing(id) ? null : Math.round(ratings.get(id)));
  const shownBest = (id) => (best.has(id) ? Math.round(best.get(id)) : null);
  function apply(line) {
    if (line.type === "name") {
      const o = owner.get(key(line.name));
      if (o && o !== line.id) return;
      const old = nameOf.get(line.id);
      if (old && key(old) !== key(line.name)) owner.delete(key(old));
      owner.set(key(line.name), line.id);
      nameOf.set(line.id, line.name);
      was.set(line.id, line.name);
      if (!firstSeason.has(line.id)) firstSeason.set(line.id, seasonNow);
      return;
    }
    if (line.type === "code") {
      if (codeOwner.has(line.code) && codeOwner.get(line.code) !== line.id) return;
      codeOwner.delete(codeOf.get(line.id));
      codeOwner.set(line.code, line.id);
      codeOf.set(line.id, line.code);
      return;
    }
    if (line.type === "push") {
      const set = pushOf(line.id);
      set.delete(line.token); // re-adding moves it to the newest end
      if (line.on) set.add(line.token);
      if (line.on && line.platform === "android") androidTokens.add(line.token);
      if (set.size > MAX_DEVICES) set.delete(set.values().next().value);
      pushTokens.set(line.id, set);
      return;
    }
    if (line.type === "bio") {
      if (line.bio) bios.set(line.id, line.bio);
      else bios.delete(line.id);
      return;
    }
    if (line.type === "friend") {
      const set = followsOf(line.id);
      if (line.on) set.add(line.other);
      else set.delete(line.other);
      follows.set(line.id, set);
      return;
    }
    if (line.type === "season") {
      // The ending season's final board (the default one: 5+ rated matches) sets each player's best finish.
      const board = [...rows].filter(([, r]) => r.matches >= 5).sort(([a], [b]) => Math.round(ratings.get(b)) - Math.round(ratings.get(a))); // rounded, as top() sorts
      board.forEach(([id], i) => (finish.get(id)?.place ?? Infinity) > i && finish.set(id, { place: i + 1, of: board.length, season: seasonNow }));
      board.slice(0, 3).forEach(([id], i) => medals.set(id, [...(medals.get(id) ?? []), { place: i + 1, season: seasonNow }]));
      const places = new Map(board.map(([id], i) => [id, i + 1]));
      finals = { season: seasonNow, names: new Map(was),
        standing: new Map([...rows.keys()].map((id) => [id, { place: places.get(id) ?? null, of: board.length, rating: shownRating(id), best: shownBest(id) }])) };
      seasonNow = line.n;
      seasonT = line.t;
      for (const [k, id] of owner) if (!id.startsWith("bot:")) owner.delete(k);
      nameOf.clear();
      fixes.clear();
      ratings.clear();
      ratedPlayed.clear();
      best.clear();
      rows.clear();
      return;
    }
    if (line.type === "fix") return void fixes.set(line.id, { quits: line.quits, before: line.before, after: line.after });
    if (line.type === "pick") {
      const p = picks.get(line.id) ?? { moves: 0, best: 0 };
      p.moves++;
      if (line.best) p.best++;
      picks.set(line.id, p);
      // Lines from before range was logged count for picks only (the backfill covers their hands).
      if (counts(line.agent) && Number.isFinite(line.lost) && Number.isFinite(line.range) && line.range >= 0) {
        const e = evs.get(line.id) ?? { moves: 0, lost: 0, range: 0 };
        e.moves++;
        e.lost += Math.min(line.range, Math.max(0, line.lost));
        e.range += line.range;
        evs.set(line.id, e);
      }
      return;
    }
    if (line.type === "value") {
      if (![line.moves, line.lost, line.range].every(Number.isFinite)) return; // a hand-edited bad line adds nothing
      if (!counts(line.agent ?? FIRST_GRADER)) return;
      const e = evs.get(line.id) ?? { moves: 0, lost: 0, range: 0 };
      e.moves += line.moves;
      e.lost += line.lost;
      e.range += line.range;
      evs.set(line.id, e);
      return;
    }
    if (line.type !== "match") return;
    const rated = line.rated !== false;
    const before = line.players.map((p) => ratings.get(p.id) ?? START), hidden = line.players.map((p) => placing(p.id));
    line = { ...line, players: line.players.map((p) => (botNames[p.id] ? { ...p, name: botNames[p.id] } : p)) };
    const lost = line.lost ?? [];
    if (rated && seasonNow >= ELO_FROM) rateElo(ratings, line.players, line.scores, lost, ratedPlayed);
    else if (rated) rateMatch(ratings, line.players, line.scores, lost);
    // A bot in several seats lists the match once in its recent history, at its best seat.
    const shown = new Map();
    line.players.forEach((p, i) => shown.has(p.id) && line.scores[shown.get(p.id)] >= line.scores[i] || shown.set(p.id, i));
    line.players.forEach((p, i) => {
      const won = !lost.includes(i) && line.scores.every((_, j) => !ahead(line.scores, lost, j, i));
      // Counted per seat: a bot in three seats played three matches and won at most one, so its win rate
      // compares with a person's.
      // A deleted account ("deleted:" id) keeps its seat in the ratings math so the others' results stand, but gets no row.
      if (rated && !p.id.startsWith("deleted:")) {
        const row = rows.get(p.id) ?? { name: p.name, bot: p.bot, matches: 0, wins: 0 };
        Object.assign(row, { name: p.name, matches: row.matches + 1, wins: row.wins + (won ? 1 : 0) });
        rows.set(p.id, row);
        if (seasonNow < ELO_FROM) best.set(p.id, Math.max(best.get(p.id) ?? START, ratings.get(p.id)));
        else if (!placing(p.id)) best.set(p.id, Math.max(best.get(p.id) ?? -Infinity, ratings.get(p.id)));
      }
      const me = people.get(p.id) ?? { played: 0, won: 0, chance: 0, matches: 0, recent: [], streak: 0, bestStreak: 0 };
      me.played++;
      if (won) me.won++;
      // A seat's chance of winning if everyone were equal: summed so the profile can show the baseline win rate.
      me.chance += 1 / line.players.length;
      people.set(p.id, me);
      if (shown.get(p.id) !== i) return;
      me.matches++;
      // Win streak per match (a bot's best seat), all-time.
      me.streak = won ? (me.streak ?? 0) + 1 : 0;
      me.bestStreak = Math.max(me.bestStreak ?? 0, me.streak);
      me.recent.unshift({
        t: line.t,
        rated,
        target: line.target,
        place: 1 + line.scores.filter((_, j) => ahead(line.scores, lost, j, i)).length,
        score: line.scores[i],
        opponents: line.players.filter((_, j) => j !== i).map((q) => q.name),
        change: rated && !hidden[i] ? Math.round(ratings.get(p.id) - before[i]) : null, // null on a rated match: a placement match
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
  if (seasonNow < season) write({ type: "season", n: season, t: now() });
  // The next season starts when the month this one started in ends. Called at open, hourly by the server, and before a match is recorded.
  const roll = () => seasonT !== null && now() >= seasonEndAfter(seasonT) && write({ type: "season", n: seasonNow + 1, t: now() });
  roll();

  // Sorted by rating, then those still in their placement matches (rating null), most played first.
  // `mine` marks the asking browser's row; ids never leave the server (an id is the login).
  // minMatches: the board's default hides players with fewer rated matches (filtered before the limit, so a
  // qualifying player past the first `limit` rows by rating is never crowded out by newcomers).
  // lookOf: id → the avatar to show on its row (server/locker.js); the id itself never leaves the server.
  const top = (mine, limit = 100, minMatches = 0, lookOf = null) =>
    [...rows].filter(([, r]) => r.matches >= minMatches)
      .map(([id, r]) => [id, { ...r, name: shown(id, r.name), rating: shownRating(id), me: !!mine && id === mine }])
      .sort(([, a], [, b]) => (a.rating === null && b.rating === null ? b.matches - a.matches : (b.rating ?? -Infinity) - (a.rating ?? -Infinity)))
      .slice(0, limit)
      .map(([id, r]) => (lookOf ? { ...r, look: lookOf(id) } : r));

  return {
    get season() { return seasonNow; },
    get finals() { return finals; },
    get seasonEnds() { return seasonT === null ? null : seasonEndAfter(seasonT); },
    roll,
    // True if this id may use the name, and takes it. One name a season: an id that already picked one is refused
    // (nameOf says so; the caller words it). No id (an old client) gets only unclaimed names.
    claim(name, id) {
      const o = owner.get(key(name));
      if (o && o !== id) return false;
      if (!id) return true;
      if (nameOf.has(id)) return false;
      roll(); // a name taken just past a season's end counts in the next one (firstSeason)
      write({ type: "name", name: name.trim(), id });
      return true;
    },
    // The name this id picked this season, or null: it must pick one before it sits at a table.
    nameOf: (id) => nameOf.get(id) ?? null,
    // The frame a seat's avatar wears: "gold", "silver" or "bronze" for the best place in any finished season's top 3.
    frameOf: (id) => { const m = medals.get(id); return m?.length ? ["gold", "silver", "bronze"][Math.min(...m.map((x) => x.place)) - 1] : null; },
    // Whether id took its first name in season n or before.
    namedBy: (id, n) => (firstSeason.get(id) ?? Infinity) <= n,
    lastNameOf: (id) => nameOf.get(id) ?? was.get(id) ?? null, // what friends see: this season's name, else the last one

    // Bot names stay off-limits at the table too, so a person can't pass as a bot.
    isBotName: (name) => !!owner.get(key(name))?.startsWith("bot:"),
    // Personal table codes: one per id, unique. setCode is false if another id holds it.
    codeOf: (id) => codeOf.get(id) ?? null,
    codeTaken: (code) => codeOwner.has(code),
    setCode(id, code) {
      if (codeOwner.has(code)) return codeOwner.get(code) === id;
      write({ type: "code", code, id });
      return true;
    },
    // Returns each seat's { change, rating } after a rated match (rounded, as the profile shows them), else null. After a
    // placement match change is null and placed says how many are done; rating is null until the last, which reveals it.
    record(match) {
      roll();
      const before = match.players.map((p) => ratings.get(p.id) ?? START), hidden = match.players.map((p) => placing(p.id));
      write({ type: "match", t: now(), ...match });
      if (!match.rated) return null;
      return match.players.map((p, i) => (hidden[i]
        ? { change: null, rating: shownRating(p.id), placed: Math.min(RANK_MIN_MATCHES, ratedPlayed.get(p.id)) }
        : { change: Math.round(ratings.get(p.id) - before[i]), rating: Math.round(ratings.get(p.id)) }));
    },
    // ponytail: one line per scored move (~100 B) grows results.jsonl ~20x faster than matches alone; write
    // per-hand totals instead if replay time or deploy.sh's backup copy gets slow.
    pick(id, agent, best, lost, range) {
      write({ type: "pick", id, agent, best, ...(typeof lost === "number" && { lost, range }) });
    },
    top,
    // Friends, by leaderboard name: you need a name of your own, and so does the other side (it is how you find them).
    // Adding is one direction (a request until they add you back). Dropping removes both directions, so it serves
    // as Remove, Ignore and Cancel alike, and an ex-friend never reappears as a request. Returns an error or null.
    // Who a typed name points at, any case (server-side only): this season's holder, else someone last seen by that
    // name who hasn't picked one this season (as follow does). Bots come back as "bot:<name>".
    ownerOf: (name) => owner.get(key(name)) ?? [...was].find(([o, n]) => !nameOf.has(o) && key(n) === key(name))?.[0] ?? null,
    follow(id, name, on) {
      if (!nameOf.has(id)) return "set your name first";
      // ponytail: someone who hasn't picked a name this season is found by their last name; if someone new took
      // that name first, the new holder is the one found, until the old one picks again.
      const other = this.ownerOf(name);
      if (on && (!other || other.startsWith("bot:"))) return "no player has that name";
      if (other === id) return "that's you";
      if (!other) return null;
      if (on && !followsOf(id).has(other)) write({ type: "friend", id, other, on: true });
      if (!on && followsOf(id).has(other)) write({ type: "friend", id, other, on: false });
      if (!on && followsOf(other).has(id)) write({ type: "friend", id: other, other: id, on: false });
      return null;
    },
    // Device tokens for push, per player (a few devices each; the oldest drops off).
    // A device is one player: registering a token under a new id (a reinstall, a new code) takes it off the old one.
    setPushToken(id, token, on, platform) {
      if (on) for (const [other, set] of pushTokens) if (other !== id && set.has(token)) write({ type: "push", id: other, token, on: false });
      if (pushOf(id).has(token) !== on) write({ type: "push", id, token, on, ...(on && platform === "android" && { platform }) });
    },
    pushIds: () => [...pushTokens.keys()].filter((id) => pushOf(id).size),
    pushTokensOf: (id) => [...pushOf(id)].map((token) => ({ token, platform: androidTokens.has(token) ? "android" : "ios" })),
    fixOf: (id) => fixes.get(id) ?? null,
    setBio(id, bio) {
      if ((bios.get(id) ?? "") !== bio) write({ type: "bio", id, bio });
    },
    isFriend: (id, other) => followsOf(id).has(other) && followsOf(other).has(id),
    // friends: mutual (ids stay server-side; the caller adds status and strips them). incoming: they added you.
    // sent: you added them, not yet back.
    friendsOf(id) {
      const mine = followsOf(id);
      const friends = [], incoming = [], sent = [];
      for (const o of mine) (followsOf(o).has(id) ? friends : sent).push({ id: o, name: nameOf.get(o) ?? was.get(o) ?? "Player" });
      for (const [o, set] of follows) if (set.has(id) && !mine.has(o) && was.has(o)) incoming.push(nameOf.get(o) ?? was.get(o));
      const byName = (a, b) => a.name.localeCompare(b.name);
      return { friends: friends.sort(byName), incoming: incoming.sort(), sent: sent.sort(byName).map((f) => f.name) };
    },
    // Someone else's stats by leaderboard name, for clicking a row: same shape as profile(), id kept server-side.
    // ponytail: a renamed player's old row name can briefly match a newcomer's; the higher-rated row wins.
    player(name) {
      const id = this.idOf(name);
      return id ? this.profile(id) : null;
    },
    // The id behind a leaderboard name, or null (server-side only: never sent).
    idOf(name) {
      const hit = [...rows].filter(([id, r]) => shown(id, r.name) === name).sort(([a], [b]) => ratings.get(b) - ratings.get(a))[0];
      if (hit) return hit[0];
      // Named this season but no rated match yet (no board row): still a profile, unranked.
      const o = owner.get(key(name));
      return o && nameOf.get(o) === name ? o : null;
    },
    // One browser's stats. rating/best/rank are null until it finishes its placement matches.
    profile(id) {
      const me = people.get(id) ?? { played: 0, won: 0, chance: 0, matches: 0, recent: [] };
      const row = rows.get(id);
      return {
        name: nameOf.get(id) ?? (rows.has(id) && (owner.get(key(rows.get(id).name)) ?? id) === id ? rows.get(id).name : null),
        named: nameOf.has(id), // picked a name this season: it is locked until the next
        bot: !!rows.get(id)?.bot,
        code: codeOf.get(id) ?? null,
        rating: row ? shownRating(id) : null,
        best: row ? shownBest(id) : null,
        rank: row && !placing(id) ? top(id, Infinity).findIndex((r) => r.me) + 1 : null,
        ranked: [...rows.keys()].filter((id) => !placing(id)).length,
        rated: row ? { matches: row.matches, wins: row.wins } : { matches: 0, wins: 0 },
        played: me.played, // seats played: a bot in three seats of one match counts three
        won: me.won,
        matches: me.matches, // matches, each counted once
        chance: me.played ? me.chance / me.played : null, // win rate an equal player would have in these seats
        recent: me.recent,
        picks: picks.get(id) ?? { moves: 0, best: 0 },
        value: valueOf(id),
        finish: finish.get(id) ?? null, // best final place in a finished season, or null
        medals: medals.get(id) ?? [], // top-3 season finishes, oldest first
        streak: me.bestStreak ?? 0, // longest run of matches won in a row, all-time
        bio: bios.get(id) ?? "",
      };
    },
  };
}
