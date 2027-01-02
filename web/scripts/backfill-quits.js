// One-off: adds this season's quit ranked solo matches (one person, three ranked bots) to results.jsonl as last place
// for the person who left, as the server does by itself from now on (server/index.js quitSolo). Run it with the server STOPPED:
//   node scripts/backfill-quits.js <state dir> <restarts file> [--write]
// It also puts the apology's Epic crate in every existing player's locker (lockers.jsonl).
// restarts file: one unix time in seconds per line, each server start or stop up to the deploy of quitSolo; matches after the
// last one are left to the server, which records them itself. Without --write it only reports.
// The game log has every finished hand but not the move time, so what can't be told is left out, in the player's favour:
//   - a match a restart may have cut off (a restart within CUT_MS of its last hand, before the player's next match)
//   - every match of someone who has finished a casual solo table of the same shape
import { copyFileSync, mkdtempSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { SORRY } from "../client/cosmetics.js";
import { openLeaderboard } from "../server/leaderboard.js";

const CUT_MS = 15 * 60_000;
const BOTS = { "stackerbot v0.1": "specialist-v0.1", "stackerbot v1.0": "specialist-v1.0" };

// results, hands: parsed lines, file order. restarts: ms. Returns { quits: match lines by time, skipped }.
export function findQuits(results, hands, restarts) {
  if (results.some((x) => x.backfill === "quit")) throw new Error("already backfilled");
  const from = results.filter((x) => x.type === "season").at(-1)?.t ?? 0;
  const casual = new Set(results.filter((x) => x.type === "match" && x.rated === false && x.numPlayers === 4 && x.target === 6 && x.players.filter((p) => !p.bot).length === 1)
    .map((x) => x.players.find((p) => !p.bot).id));
  const last = new Map(), starts = new Map(); // match id → its last hand; pid → when each of their matches logged its first hand
  for (const g of hands) {
    if (!last.has(g.id)) for (const p of g.pids) if (p) starts.set(p, [...(starts.get(p) ?? []), g.t]);
    if (!last.has(g.id) || last.get(g.id).hand < g.hand) last.set(g.id, g);
  }
  const quits = [], skipped = { restart: 0, casual: 0 };
  for (const g of last.values()) {
    const seat = g.pids.findIndex(Boolean), bot = (i) => BOTS[g.names[i].replace(/ #\d+$/, "")];
    if (g.t < from || g.t > Math.max(...restarts) || g.numPlayers !== 4 || g.target !== 6 || g.record.numDecks !== 1 || g.pids.filter(Boolean).length !== 1) continue;
    if (!g.pids.every((p, i) => p || bot(i))) continue;
    const top = Math.max(...g.scores);
    if (top === 0 || (top >= g.target && g.scores.filter((s) => s === top).length === 1)) continue; // void, or finished
    const next = Math.min(...starts.get(g.pids[seat]).filter((t) => t > g.t));
    if (restarts.some((r) => r >= g.t && r <= g.t + CUT_MS && r < next)) { skipped.restart++; continue; }
    if (casual.has(g.pids[seat])) { skipped.casual++; continue; }
    quits.push({ type: "match", t: g.t, rated: true, numPlayers: 4, target: 6,
      players: g.pids.map((p, i) => (p ? { id: p, name: g.names[i], bot: false } : { id: "bot:" + bot(i), name: g.names[i].replace(/ #\d+$/, ""), bot: true })),
      scores: g.scores, lost: [seat], backfill: "quit", game: g.id });
  }
  return { quits: quits.sort((a, b) => a.t - b.t), skipped };
}

// Puts each quit line before the first later match of the season it belongs to. Every other line keeps its exact text and order.
export function merge(texts, quits) {
  const out = [], todo = [...quits], from = texts.findLastIndex((s) => s.includes('"type":"season"'));
  texts.forEach((s, i) => {
    if (i > from && todo.length && s.includes('"type":"match"')) { const t = JSON.parse(s).t; while (todo.length && todo[0].t < t) out.push(JSON.stringify(todo.shift())); }
    out.push(s);
  });
  return [...out, ...todo.map((q) => JSON.stringify(q))];
}

// One line per person on this season's board: their quits, and their rating and place on each side (the notice shows them).
export function fixLines(before, after, quits) {
  const count = new Map(), ids = new Set();
  for (const q of quits) { const { id } = q.players.find((p) => !p.bot); count.set(id, (count.get(id) ?? 0) + 1); }
  for (const s of after) if (s.includes('"type":"match"')) for (const p of JSON.parse(s).players) if (!p.bot && !p.id.startsWith("deleted:")) ids.add(p.id);
  const start = before.map((x) => JSON.parse(x)).findLast((x) => x.type === "season")?.t ?? 0; // the clock stays in the file's season
  const [a, b] = [before, after].map((texts) => { const f = path.join(mkdtempSync(path.join(tmpdir(), "quits-")), "r.jsonl"); writeFileSync(f, texts.join("\n") + "\n"); return openLeaderboard(f, [], {}, 1, () => start); });
  const at = (board, id) => { const { rating, rank } = board.profile(id); return rating === null ? null : { rating, rank }; };
  return [...ids].filter((id) => at(b, id)).map((id) => ({ type: "fix", id, quits: count.get(id) ?? 0, before: at(a, id), after: at(b, id) }));
}

// The apology's crate, once each, for everyone with a locker or a match: lines to add to lockers.jsonl.
export function crateLines(lockers, results, t = Date.now()) {
  const ids = new Set([...lockers.map((x) => x.id), ...results.filter((x) => x.type === "match").flatMap((x) => x.players.filter((p) => !p.bot).map((p) => p.id))]);
  const done = new Set(lockers.filter((x) => x.gift === SORRY.key).map((x) => x.id));
  return [...ids].filter((id) => typeof id === "string" && !id.startsWith("deleted:") && !done.has(id)).map((id) => ({ type: "crate", id, tier: SORRY.tier, gift: SORRY.key, t }));
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const [dir, restartsFile] = process.argv.slice(2), file = path.join(dir, "results.jsonl");
  const read = (f) => readFileSync(f, "utf8").split("\n").filter(Boolean);
  const texts = read(file);
  const { quits, skipped } = findQuits(texts.map((s) => JSON.parse(s)), read(path.join(dir, "games.jsonl")).map((s) => JSON.parse(s)), read(restartsFile).map((s) => Number(s) * 1000));
  console.log(`${quits.length} quits by ${new Set(quits.map((q) => q.players.find((p) => !p.bot).id)).size} people; left out:`, skipped);
  const merged = merge(texts, quits), fixes = fixLines(texts, merged, quits);
  const show = (p) => (p ? `${p.rating} #${p.rank}` : "none");
  for (const f of [...fixes].sort((a, b) => b.quits - a.quits).slice(0, 12)) console.log(`  ${f.quits} quits: ${show(f.before)} -> ${show(f.after)}`);
  console.log(`${fixes.length} people to tell, ${fixes.filter((f) => f.quits).length} with quits`);
  const lockerFile = path.join(dir, "lockers.jsonl"), lockers = read(lockerFile);
  const crates = crateLines(lockers.map((s) => JSON.parse(s)), merged.map((s) => JSON.parse(s)));
  console.log(`${crates.length} epic crates`);
  if (process.argv.includes("--write")) {
    // Lockers first: if this stops in between, a second run skips the crates already given and still adds the quits.
    for (const [f, lines] of [[lockerFile, [...lockers, ...crates.map((x) => JSON.stringify(x))]], [file, [...merged, ...fixes.map((x) => JSON.stringify(x))]]]) {
      copyFileSync(f, `${f}.bak-prequits-${Date.now()}`);
      writeFileSync(f + ".tmp", lines.join("\n") + "\n");
      renameSync(f + ".tmp", f);
    }
    console.log("written; backups end in .bak-prequits-<time>");
  }
}
