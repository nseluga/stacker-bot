// Past games: every finished hand, one JSON line each, replayed into memory at startup, so people can review a
// match after it ends (from their history, or by its table code). Line:
//   { id, code, t, numPlayers, target, hand, names, pids, record, points, scores }
// pids (browser ids, which are logins) stay on the server; only `me` (your seat) goes out.
import { appendFileSync, existsSync, mkdirSync, readFileSync } from "node:fs";
import path from "node:path";

const KEEP = 2000; // matches held in memory; ponytail: the file itself grows forever, rotate it if it ever matters
const RECENT = 20;

export function openGames(file) {
  const matches = new Map(); // id → { id, code, t, numPlayers, target, names, pids, scores, hands: [{ record, points }] }

  function apply(line) {
    const m = matches.get(line.id) ?? { id: line.id, code: line.code, t: line.t, numPlayers: line.numPlayers, target: line.target, hands: [] };
    Object.assign(m, { names: line.names, pids: line.pids, scores: line.scores, last: line.t });
    m.hands.push({ record: line.record, points: line.points });
    matches.delete(line.id); // re-insert: Map order is most recently played last
    matches.set(line.id, m);
    if (matches.size > KEEP) matches.delete(matches.keys().next().value);
  }

  if (file) {
    mkdirSync(path.dirname(file), { recursive: true });
    if (existsSync(file))
      for (const s of readFileSync(file, "utf8").split("\n"))
        try {
          if (s) apply(JSON.parse(s));
        } catch {} // a torn last line from a crash is skipped
  }

  const summary = (m, pid) => ({
    id: m.id, code: m.code, t: m.last, numPlayers: m.numPlayers, target: m.target, names: m.names, scores: m.scores,
    hands: m.hands.length, me: pid ? m.pids.indexOf(pid) : -1,
  });

  return {
    record(line) {
      apply(line);
      if (file) appendFileSync(file, JSON.stringify(line) + "\n");
    },
    // This browser's matches, most recent first.
    mine: (pid) => [...matches.values()].reverse().filter((m) => m.pids.includes(pid)).slice(0, RECENT).map((m) => summary(m, pid)),
    // One match with every hand: by id, or the latest one played at a table code.
    get({ id, code }, pid) {
      const m = id ? matches.get(id) : [...matches.values()].reverse().find((x) => x.code === code);
      return m ? { ...summary(m, pid), hands: m.hands } : null;
    },
  };
}
