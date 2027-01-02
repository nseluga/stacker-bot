// Game server: static files + WebSocket lobbies. Contract: web/PROTOCOL.md.
// The server is the only authority; every client message is validated; hidden hands stay hidden.

import { randomUUID } from "node:crypto";
import { appendFileSync, existsSync, mkdirSync, readFileSync, readdirSync, realpathSync } from "node:fs";
import { readFile, stat } from "node:fs/promises";
import { createServer } from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { WebSocketServer } from "ws";

import { AGENTS } from "../engine/agents.js";
import { CONFIGS, DECK_CHOICE, buildDeck } from "../engine/cards.js";
import { PASS, applyAction, legalActions, newHand, observe, points } from "../engine/game.js";
import { BOMB, isTopSingle, mustPass } from "../engine/patterns.js";
import { scenarioState, validateScenario } from "../engine/scenario.js";
import { BOT_NAMES as TUTOR_NAMES, DEALS as TUTOR_DEALS, SCRIPTS as TUTOR_SCRIPTS } from "../client/tutorial.js";
import { isEmote, isPhrase, isCustom, isText, NUTS, RENAMED } from "../client/emote.js";
import { openGames } from "./games.js";
import { ahead, openLeaderboard } from "./leaderboard.js";
import { openLocker } from "./locker.js";
import { ITEMS, KEEP_SEASON, SORRY, WATCHED, WATCH_MS, XP, dayOf, hourOf, rankedSecs, rollDrop, seasonNo, seasonOf, stockCrates } from "../client/cosmetics.js";
import { makePusher } from "./push.js";
import { openRecaps, recapView } from "./recap.js";
import { unsafeName, maskText } from "./names.js";
import { netAgentsFromManifest } from "./netBot.js";
import { handStrength, percentile } from "./strength.js";
import { controlPrediction, handFacts, opponentQs } from "./control.js";
import { ANY_BOT, SLOW_MS, onDeal, onHandOver, onMistake, onMove, onSlow } from "./troll.js";

const WEB = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const ROOTS = { client: path.join(WEB, "client"), engine: path.join(WEB, "engine"), bundle: path.join(WEB, "bundle") };
const TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".webp": "image/webp",
  ".png": "image/png",
  ".woff2": "font/woff2",
  ".ico": "image/x-icon",
  ".txt": "text/plain; charset=utf-8",
  ".xml": "application/xml; charset=utf-8",
  ".jpg": "image/jpeg",
  ".zip": "application/zip",
};
const CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ";
const IDLE_LOBBY_MS = 30 * 60 * 1000;
// A match with nobody connected is frozen, then closed this long after the last person went (refresh-safe).
const ABANDON_MS = 2 * 60 * 1000;
// One person and only bots: the match waits for them this long (frozen, no disqualification) before it closes, as last place for them (quitSolo).
const SOLO_ABANDON_MS = 5 * 60 * 1000;
const SAID_KEPT = 5; // typed messages kept per seat for a report
// Bots whose matches count, as agent → the names its seats play under. Each name is its own leaderboard row,
// and a new seat takes the name with the fewest rated matches, so the names fill up about evenly.
// Bots whose matches count, as agent → leaderboard name. One row per model: a retrained net (new agent) gets
// its own row and name, "stackerbot v1.1" and so on. Practice positions never count.
const BOT_NAME = "stackerbot"; // reserved, so nobody passes themselves off as the bot
// Seconds a person gets per move (0 = no limit).
const MOVE_SECS = [0, 10, 15, 20, 30, 45, 60];
// How long a bot "thinks" before it plays, in seconds: a uniform draw from [lo, hi]. Picked per table.
export const BOT_WAITS = { "1": [1, 1], "3-5": [3, 5], "6-8": [6, 8] };
// The checks `create` and `setTable` share: the message for the client, or null when the table settings are fine.
// Set-up positions keep their table size's deck count; other tables of 5 to 8 may pick 1 or 2.
function settingsProblem({ numPlayers, target, moveSecs, botWait, numDecks, scenario }) {
  if (!Number.isInteger(target) || target < 1 || target > 1000) return "target must be a whole number from 1 to 1000";
  if (!MOVE_SECS.includes(moveSecs)) return `moveSecs must be one of ${MOVE_SECS.join(", ")}`;
  if (typeof botWait !== "string" || !Object.hasOwn(BOT_WAITS, botWait)) return `botWait must be one of ${Object.keys(BOT_WAITS).join(", ")}`;
  if (numDecks !== CONFIGS[numPlayers].numDecks && (scenario || !DECK_CHOICE.includes(numPlayers) || ![1, 2].includes(numDecks)))
    return "numDecks must be 1 or 2, and only 5 to 8 player tables can change it";
  return null;
}
// The tutorial's bots off the script: the ranked net when served (a real game), else greedy. Its strong hand 2 still wins.
const TUTOR_AGENT = "greedy";
const TUTOR_WAIT = [1, 1]; // tutorial bots: 1 s per move, on the script and off it
// Two play at a time, newest first (as in models.json): the newest net and the one before it. Ratings add up over
// matches, so ranked bot seats are dealt evenly between them (dealBots). When a third arrives, drop the oldest here
// and in models.json, and keep both its names reserved (openLeaderboard's list below).
const RANKED_BOTS = { "specialist-v1.0": "stackerbot v1.0", "specialist-v0.1": "stackerbot v0.1" };
// The season a net starts playing in, so it and the others start level. Until then it only grades and analyses.
// Server season 3 is January 2027, shown as Season 2.
const DEBUTS = { "specialist-v1.0": 3 };
// The one ranked setup, with the season's move time (cosmetics.js rankedSecs); any other table is casual. The client's
// RANKED (render.js) must match. A table keeps the ranked time it opened with (l.rankedSecs) until its next match is
// dealt (dealBots), so a match running when the season turns still counts.
const RANKED = { numPlayers: 4, target: 6 };
const rankedSetup = (l) => !l.scenario && !l.tutorial && l.numPlayers === RANKED.numPlayers && l.target === RANKED.target && l.moveSecs === l.rankedSecs;
const RESULTS_FILE = process.env.STATE_DIRECTORY ? path.join(process.env.STATE_DIRECTORY, "results.jsonl") : null;
const GAMES_FILE = process.env.STATE_DIRECTORY ? path.join(process.env.STATE_DIRECTORY, "games.jsonl") : null;
const REPORTS_FILE = process.env.STATE_DIRECTORY ? path.join(process.env.STATE_DIRECTORY, "reports.jsonl") : null;
const SOURCES_FILE = process.env.STATE_DIRECTORY ? path.join(process.env.STATE_DIRECTORY, "sources.jsonl") : null;
const CLICKS_FILE = process.env.STATE_DIRECTORY ? path.join(process.env.STATE_DIRECTORY, "clicks.jsonl") : null;
// The season a fresh deploy starts: an older results file is reset to it once. Later seasons start by themselves
// (each calendar month, leaderboard.js), so this only moves for a reset by hand.
const SEASON = 2;
// A one-time gift: every player code gets these crates on its next locker ask, once (PROTOCOL.md, "Locker"). Only the
// live server hands it out (startServer's gift option). ponytail: one hard-coded gift; a new key for the next one.
// Keepsakes: items given outright to the one player code holding a season name, shown as a chest that opens to them
// (PROTOCOL.md, "Locker"). Each once ever, to the first pid named that. A PERSONAL item (cosmetics.js) is never listed
// or dropped for anyone else; a crate item (milk) is just given early.
export const KEEPSAKES = [{ key: "w-bug", name: "w", items: ["base:bug"], tier: "legendary", title: "A chest for you", message: "a bug for my bug 😘" },
  { key: "burgerboy-milk", name: "burgerboy", items: ["bomb:milk"], tier: "legendary", title: "A gift for you", message: "milk on them" },
  { key: "macarena-casino", name: "macarena extra slowed", items: ["bg:casino"], tier: "legendary", title: "A gift for you", message: "the Casino, on the house" },
  { key: "macarena-baseball", name: "macarena extra slowed", items: ["deck:cms:2"], tier: "epic", title: "A gift for you", message: "baseball, to go with your track" },
  // Nate's own (Seed 0): the Mudd deck and Myco, keyed to his season name.
  { key: "seed0-mudd", name: "tomwell bagworth", items: ["deck:mudd:0", "deck:mudd:1", "deck:mudd:2", "deck:mudd:3", "base:myco"], tier: "legendary", title: "Seed 0", message: "four years at mudd, one deck" },
  { key: "marsz-sharkcap", name: "marsz", items: ["hat:sharkcap"], tier: "legendary", title: "A gift for you", message: "straight from the North Shore" },
  { key: "ozzie-cinnamon", name: "ozziedafart", items: ["base:cinnamon"], tier: "legendary", title: "A gift for you", message: "fresh out the oven" }];
const REF_CAP = 10; // invites that pay the inviter a crate, per player code ever
// The universal code said at the end of every video: typed where a new player names who invited them, it gives the
// same Legendary crate, with no inviter to pay. Reserved as a name so no player can claim it.
const PROMO = "stack";
// A post's own code: STACK and the post's number (STACK51), said in that video and sent in its comment-to-DM reply. It gives the
// same crate as STACK, and the referral line keeps which post it came from (by "code:stack51"). Players can't take one as a name.
const POST_CODE = /^stack(\d{1,4})?$/;
const GIFT = { key: "xmas-s1", crates: ["common", "rare", "epic"], title: "Season 1 early Christmas gift", message: "Grateful for those who stack." };

// The one-time apology (cosmetics.js SORRY) to every phone, in the crate notice's evening hours and in place of that day's
// (remindCrates), while its season runs. Home shows the same as a popup (client/locker.js, showFix).
export const NOTICE = { key: SORRY.key, season: 2, title: SORRY.title, body: (fix) => [SORRY.bug,
  [SORRY.count(fix), SORRY.effect(fix)].filter(Boolean).join(" ") + SORRY.moves(fix).map(([name, a, b]) => `\n${name}: ${a ? `${a} → ` : ""}${b}`).join(""),
  SORRY.close, SORRY.crate].join("\n\n") };

// The Season 2 opening, to every phone with the app: once each, on the first of these Pacific days it can be delivered
// (remindCrates). Tapping it opens the Stacker Pass.
export const NEW_YEAR = { key: "season-2027-01", from: "2027-01-01", to: "2027-01-03", title: "Happy New Year! Season 2 has started", body: "Check out the new rewards on the Stacker Pass." };

const wire = (action) => (action === PASS ? PASS : action.cards);
const wireKey = (w) => (w === PASS ? PASS : w.join(","));
const clone = (x) => JSON.parse(JSON.stringify(x));
const isCardList = (a) => Array.isArray(a) && a.length > 0 && a.length <= 104 && a.every((c) => Number.isInteger(c) && c >= 0);

// ---- static files ----
// The phone apps' update check (@capgo/capacitor-updater, POSTed on launch): the latest client bundle from
// web/bundle/latest.json (built by web/app/bundle.sh at deploy), or "no update" when there is none.
async function serveAppUpdate(res) {
  let body;
  try {
    body = await readFile(path.join(ROOTS.bundle, "latest.json"), "utf8");
  } catch {
    body = JSON.stringify({ error: "no_new_version_available", message: "no bundle on this server" });
  }
  res.writeHead(200, { "content-type": "application/json" }).end(body);
}

// Tracked links (PROTOCOL.md, "Tracked links"): stackerbot.org/go/TAG, for a bio or a comment-to-DM reply (TAG like ig, tt51).
// An iPhone or iPad goes to the App Store under Apple campaign TAG (App Store Connect, Analytics > Campaigns), which needs the
// provider token (APP_STORE_PT); without it, the plain App Store page. Anything else, link-preview robots included, gets the web
// game tagged src=go-TAG. Each tap (not HEAD) is logged as { at, tag, to, app, bot }: no address and no user agent kept.
export const APP_STORE_ID = "6843182837";
const GO_PATH = /^\/go\/([a-z0-9-]{1,24})\/?$/;
const BOT_UA = /bot\b|bot\/|crawl|spider|preview|facebookexternalhit|facebot|meta-external|embedly|slack|discord|whatsapp|telegram|skype|curl|wget|python|go-http|headless|^$/i;
export function goTarget(tag, ua = "", pt = "") {
  const bot = BOT_UA.test(ua), ios = !bot && /iPhone|iPad|iPod/.test(ua);
  const app = /Instagram/.test(ua) ? "instagram" : /musical_ly|Bytedance|TikTok/i.test(ua) ? "tiktok" : /YouTube|com\.google\.ios\.youtube/.test(ua) ? "youtube" : null;
  const to = ios ? "app-store" : "web";
  const location = !ios ? `/?src=go-${tag}` : /^\d{4,12}$/.test(pt)
    ? `https://apps.apple.com/app/apple-store/id${APP_STORE_ID}?pt=${pt}&ct=${tag}&mt=8` : `https://apps.apple.com/app/id${APP_STORE_ID}`;
  return { location, to, app, bot };
}

// Apple reads this to let the iPhone app (team id + bundle id) open stackerbot.org/t/CODE links itself.
const APP_LINKS = JSON.stringify({ applinks: { details: [{ appIDs: ["4HLSMZG9QC.org.stackerbot.app"], components: [{ "/": "/t/*" }] }] } });

async function serveStatic(req, res) {
  const send = (code, body = "", type = "text/plain; charset=utf-8") => {
    res.writeHead(code, { "content-type": type, "x-content-type-options": "nosniff", ...(code === 200 && pathname?.startsWith("/vendor/") && !pathname.includes("..") ? { "cache-control": "public, max-age=31536000, immutable" } : {}) }); // vendor files carry their version in the name
    res.end(req.method === "HEAD" ? undefined : body);
  };
  let pathname;
  if (req.method !== "GET" && req.method !== "HEAD") return send(405, "method not allowed");
  try {
    pathname = decodeURIComponent(new URL(req.url, "http://x").pathname);
  } catch {
    return send(400, "bad path");
  }
  if (pathname.includes("\0")) return send(400, "bad path");
  // A video's short address (stackerbot.org/12, typed from its end card) opens the site tagged src=v12 (PROTOCOL.md, `source`).
  const video = /^\/(\d{1,4})$/.exec(pathname);
  if (video) { res.writeHead(302, { location: `/?src=v${video[1]}` }); return res.end(); }
  // A table's invite link (PROTOCOL.md, "Table links"): iOS hands it to the app when installed; anything else lands here.
  const table = /^\/t\/([A-Za-z0-9]{3,8})\/?$/.exec(pathname);
  if (table) { res.writeHead(302, { location: `/#lobby=${table[1].toUpperCase()}` }); return res.end(); }
  if (pathname === "/.well-known/apple-app-site-association") return send(200, APP_LINKS, "application/json");
  let root = ROOTS.client;
  let rel = pathname === "/" ? "/index.html" : pathname;
  if (rel === "/models.json") [root, rel] = [WEB, "/models.json"];
  else if (rel.startsWith("/engine/")) [root, rel] = [ROOTS.engine, rel.slice("/engine".length)];
  else if (rel.startsWith("/app/")) [root, rel] = [ROOTS.bundle, rel.slice("/app".length)];
  const file = path.resolve(root, "." + rel);
  if (!file.startsWith(root + path.sep)) return send(403, "forbidden");
  try {
    if (!(await stat(file)).isFile()) return send(404, "not found");
    return send(200, await readFile(file), TYPES[path.extname(file)] ?? "application/octet-stream");
  } catch {
    return send(404, "not found");
  }
}

// web/models.json: the served nets, [{ agent, label, numPlayers, model }]. Missing or unreadable: none.
// web/strength/*.json: hand-strength rulers (scripts/calibrate-strength.js), keyed "agent-<n>p" ->
// { samples, values (ascending) }. Missing folder or unreadable file: no ruler, strength answers null.
function readRulers() {
  const rulers = {};
  try {
    for (const f of readdirSync(path.join(WEB, "strength"))) {
      if (!f.endsWith(".json")) continue;
      try {
        const r = JSON.parse(readFileSync(path.join(WEB, "strength", f), "utf8"));
        rulers[`${r.agent}-${r.numPlayers}p`] = { model: r.model, samples: r.samples, values: r.values };
      } catch {}
    }
  } catch {}
  return rulers;
}

// web/control/control-4p.json: the hand-control model (server/control.js). Missing or unreadable: no control.
function readControl() {
  try {
    return JSON.parse(readFileSync(path.join(WEB, "control", "control-4p.json"), "utf8"));
  } catch {
    return null;
  }
}

function readModels() {
  try {
    return JSON.parse(readFileSync(path.join(WEB, "models.json"), "utf8"));
  } catch {
    return [];
  }
}

// ---- server ----
const MAX_LOBBIES = 500;
const FRIENDS_PUSH_MS = 1000;
// An agent that never answers must not freeze a lobby: after this long the bot plays its first
// legal action (and a rank query answers "no list").
const AGENT_TIMEOUT_MS = 60_000;
// Perfect hand: a person's every real choice this hand (2+ legal moves; forced moves don't count) was the grading
// net's top move, with at least one such choice. The hand's results wait up to PERFECT_WAIT_MS for the last grades.
const PERFECT_WAIT_MS = 3000;
// Away this long in one go mid-match: disqualified (the match is a loss) and stackerbot plays for them until they're
// back. Under it their turns auto-pass, as with no net.
const AWAY_LOSS_MS = 60_000;
const DROP_GRACE = 10; // bot-delay beats (10 s live) a dropped player gets before their turn auto-passes
// Each "Keep it calm" emote at a table adds this to the chance that a bot there plays its lowest move
// instead of asking its agent, up to CALM_MAX per move. Kept for the life of the lobby.
const CALM_PHRASE = "Keep it calm", CALM_STEP = 0.0001, CALM_MAX = 0.01;
// The opposite: each 🥜 (NUTS) adds the same step (same cap) to the chance a bot plays its strongest move.
// After a move picked that way (not a pass) the bot says so, as an emote from its seat.
const CALM_SAYS = "i got us", NUTS_SAYS = "cyp";
// A bot whose fresh hand scores under this (0-100, the hand-score ruler) says CHOPPED_SAYS at the deal.
const CHOPPED_UNDER = 10, CHOPPED_SAYS = "im chopped";
// The lowest play: no bomb if anything else beats the table, then the lowest top card, then the fewest cards.
// Passes only when nothing can be played.
const bombLast = (a) => (a.pattern.kind === BOMB ? 1 : 0);
export const lowestAction = (actions) =>
  actions.filter((a) => a !== PASS).sort((a, b) => bombLast(a) - bombLast(b) || a.pattern.topCard - b.pattern.topCard || a.cards.length - b.cards.length)[0] ?? PASS;
// The strongest play: the biggest bomb (most cards, then highest), else the highest top card, then the most cards.
// Passes only when nothing can be played.
export const strongestAction = (actions) =>
  actions.filter((a) => a !== PASS).sort((a, b) => bombLast(b) - bombLast(a) || bombLast(a) * (b.cards.length - a.cards.length) || b.pattern.topCard - a.pattern.topCard || b.cards.length - a.cards.length)[0] ?? PASS;
const withTimeout = (promise) => {
  let timer;
  const timeout = new Promise((_, reject) => (timer = setTimeout(() => reject(new Error("agent timed out")), AGENT_TIMEOUT_MS)));
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
};

export async function startServer({ port = 0, agents = AGENTS, models = readModels(), random = Math.random, botDelayMs = 1000, resultsFile = RESULTS_FILE, gamesFile = GAMES_FILE, rankedBots = RANKED_BOTS, debuts = DEBUTS, clockMs = 1000, rulers = readRulers(), controlModel = readControl(), abandonMs = ABANDON_MS, push = makePusher(), now = Date.now, reportsFile = REPORTS_FILE, trollChance = 0.4, trollDelayMs = 700, calmRandom = Math.random, awayLossMs = AWAY_LOSS_MS, soloAbandonMs = SOLO_ABANDON_MS, lockerFile, crateRandom = Math.random, crateWatchMs = WATCH_MS, gift = null, notice = null, keepsake = null, sourcesFile = SOURCES_FILE, clicksFile = CLICKS_FILE, appStorePt = process.env.APP_STORE_PT ?? "", heartbeatMs = 20_000 } = {}) {
  const games = openGames(gamesFile);
  const board = openLeaderboard(resultsFile, [...Object.keys(agents), BOT_NAME, PROMO, ...Object.entries(rankedBots).flat()],
    Object.fromEntries(Object.entries(rankedBots).map(([agent, name]) => ["bot:" + agent, name])), SEASON, now,
    // The graders: the first net listed for each table size (see grader below).
    models.filter((m) => m.numPlayers.some((n) => models.find((e) => e.numPlayers.includes(n)) === m)).map((m) => m.agent));
  // Crates, unlocks and looks (server/locker.js). By default next to the results file; none in memory-only runs.
  // An account named by the end of KEEP_SEASON keeps what was free before the Locker (cosmetics.js KEPT).
  const locker = openLocker(lockerFile !== undefined ? lockerFile : resultsFile ? path.join(path.dirname(resultsFile), "lockers.jsonl") : null,
    (id) => board.namedBy(id, KEEP_SEASON));
  // Stacked (recap.js): each season's recaps build by themselves once it has ended.
  const recaps = openRecaps(resultsFile ? path.dirname(resultsFile) : null, { results: resultsFile, games: gamesFile });
  const stackedKey = (n) => "stacked:" + n; // its Epic crate and its phone notice, once per season
  recaps.build(board.finals);
  // A failed write here must not take the server (and every live table) down.
  const seasonTimer = setInterval(() => { try { board.roll(); recaps.build(board.finals); } catch (e) { console.error("season roll failed:", e); } try { remindCrates(); } catch (e) { console.error("crate notices failed:", e); } }, 3600000);
  // First-touch sources (PROTOCOL.md, `source`): one line per new player, read over ssh, never served.
  const sourced = new Set();
  if (sourcesFile && existsSync(sourcesFile)) for (const x of readFileSync(sourcesFile, "utf8").split("\n")) try { if (x) sourced.add(JSON.parse(x).pid); } catch { /* a torn line */ }
  const REPORTS_PER_MIN = 60;
  let reportsFrom = 0, reportsIn = 0;
  seasonTimer.unref?.();
  const seasonMsg = () => ({ season: board.season, seasonEnds: board.seasonEnds });
  // Who the apology is for, while its season runs: everyone given its crate, with what it did to them this season if they were on the board.
  const fixOf = (pid) => (board.season === NOTICE.season && locker.giftDone(pid, SORRY.key) ? board.fixOf(pid) ?? {} : null);
  const profileMsg = (pid) => ({ type: "profile", ...board.profile(pid), fix: fixOf(pid), stacked: stackedOf(pid), ...seasonMsg() }); // your own only
  // Whether last season's recap is ready for them: home opens it on their first visit of the new one.
  const stackedOf = (pid) => { const n = board.season - 1; return recaps.of(n, pid) ? { season: n, claimed: locker.giftDone(pid, stackedKey(n)) } : null; };
  // One name a season, picked before the first table (PROTOCOL.md, "Season names"). No pid is never rated and needs none.
  const NO_NAME = "pick your season name first";
  const lobbies = new Map();
  let closed = false;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const log = (e) => console.error("server error:", e);

  // A manifest agent sits only at the table sizes its entry lists (a net trained on 4p1d sees nothing else).
  // The lobby hides it elsewhere too; this check is the one that holds.
  const seatsAt = (agent, numPlayers) => {
    const entry = models.find((m) => m.agent === agent);
    return entry === undefined || entry.numPlayers.includes(numPlayers);
  };

  // The bots that play at a table of this size, newest first: served, and past their debut season.
  const debuted = (agent) => board.season >= (debuts[agent] ?? 0);
  const onDuty = (numPlayers) => Object.keys(agents).filter((a) => debuted(a) && seatsAt(a, numPlayers));
  // Deals a ranked table's bot seats to the ranked bots, each to the one with the fewest ranked seats this season,
  // tables now in play included (ties and seat order random), so every version plays the same amount. Whoever was picked in the lobby is replaced.
  const versions = (numPlayers) => onDuty(numPlayers).filter((a) => Object.hasOwn(rankedBots, a));
  function dealBots(l) {
    board.roll(); // a new season may bring in a new bot, and a new ranked move time
    if (rankedSetup(l)) l.moveSecs = l.rankedSecs = rankedSecs(board.season);
    if (!rated(l)) return;
    const bots = versions(l.numPlayers);
    const seats = l.seats.map((s, i) => [random(), s, i]).filter(([, s]) => s.kind === "bot").sort((a, b) => a[0] - b[0]);
    if (bots.length < 2 || !seats.length) return;
    const live = [...lobbies.values()].filter((o) => midMatch(o) && rated(o)).flatMap((o) => o.seats.map((s) => s.agent));
    const played = new Map(bots.map((a) => [a, board.profile("bot:" + a).rated.matches + live.filter((b) => b === a).length + random() / 2])); // under 1: breaks ties only
    for (const [, s, i] of seats) {
      const agent = bots.reduce((a, b) => (played.get(b) < played.get(a) ? b : a));
      played.set(agent, played.get(agent) + 1);
      Object.assign(s, { agent, name: `${rankedBots[agent]} #${i + 1}` });
    }
  }

  // A ranked lobby whose bots dealBots will choose: until then their seats are sent as "stackerbot #2", no version.
  const undealt = (l) => l.phase === "lobby" && rankedSetup(l) && versions(l.numPlayers).length > 1;

  // /status: how many matches are mid-play, so a deploy can wait for them instead of dropping them.
  const midMatch = (l) => l.phase === "hand" || l.phase === "handOver";
  const playing = () => [...lobbies.values()].filter(midMatch).length;
  // Nobody connected: the match freezes (no bot moves, no clock, no deals) so it can never finish or move a rating.
  const present = (l) => l.seats.some((s) => s.ws);
  // One person, every other seat a bot: their absence freezes the match (no away clock); it costs them only if the match closes (quitSolo).
  const solo = (l) => l.seats.filter((s) => s.kind === "human").length === 1;
  // Disqualified this match: forfeited, or gone awayLossMs in one go (never at a solo table). Sticky until the match ends.
  const dq = (s) => s.dq || (s.dq = s.kind === "human" && !s.ws && !!s.awayFrom && Date.now() - s.awayFrom >= awayLossMs);
  // Next hand: deals once 3/4 of the people connected (rounded up) have said ready. Bots and absent seats don't count.
  const readyCount = (l) => [...l.ready].filter((i) => l.seats[i].ws).length;
  // Play again, once the match is over: everyone still here, since a new match can move a rating.
  const readyNeeded = (l) => Math.max(1, Math.ceil((l.phase === "matchOver" ? 1 : 0.75) * l.seats.filter((s) => s.kind === "human" && s.ws).length));
  function dealIfReady(l) {
    if (!["handOver", "matchOver"].includes(l.phase) || !present(l) || readyCount(l) < readyNeeded(l)) return false;
    if (l.phase === "matchOver") rematch(l);
    else startHand(l, (l.tutorial && TUTOR_DEALS[l.handNumber]) || null);
    return true;
  }
  // Play again: a new match at the same table, scores from 0. A chair whose person has gone gets a bot, so nobody is
  // entered in a match they didn't ask for; someone who said ready and then lost the connection keeps theirs,
  // however long the others take: their away clock starts at the new deal.
  function rematch(l) {
    const agent = standIn(l) ?? onDuty(l.numPlayers)[0] ?? null;
    l.seats.forEach((s, i) => {
      if (s.kind === "human" && !s.ws && !l.ready.has(i))
        Object.assign(s, { kind: agent ? "bot" : "open", agent, name: agent ? `${rankedBots[agent] ?? agent} #${i + 1}` : "", token: null, pid: null });
      Object.assign(s, { dq: false, awayFrom: 0 }); // time away between matches is not held against the next one
    });
    if (l.seats[l.host].kind !== "human") l.host = l.seats.findIndex((s) => s.ws);
    Object.assign(l, { id: randomUUID(), scores: Array(l.numPlayers).fill(0), handNumber: 0, lastOver: null, xpEarned: null });
    if (l.seats.some((s) => s.kind === "open")) return (l.phase = "lobby"), l.ready.clear(), sendLobby(l); // no bot plays this size: back to filling chairs
    dealBots(l);
    startHand(l, l.scenario);
  }
  // The match in the file: every finished normal one, for profiles; only rated ones move ratings.
  const recordMatch = (l, lost) => board.record({
    rated: rated(l),
    numPlayers: l.numPlayers,
    target: l.target,
    players: l.seats.map((s) => (s.kind === "bot" ? { id: "bot:" + s.agent, name: rankedBots[s.agent] ?? s.agent, bot: true } : { id: s.pid, name: s.name, bot: false })),
    scores: [...l.scores],
    ...(lost.length && { lost }),
  });
  // Walking out on a ranked solo match is last place, unless no hand has finished (every score still 0): then it is void.
  // A server restart never comes through here, so it costs nobody anything.
  const quitSolo = (l) => midMatch(l) && solo(l) && rated(l) && l.scores.some((s) => s > 0);
  function closeLobby(l) {
    if (l.dead) return;
    // A failed write must not take the server down from a timer.
    try { if (quitSolo(l)) recordMatch(l, [l.seats.findIndex((s) => s.kind === "human")]); } catch (e) { log(e); }
    l.dead = true;
    clearTimeout(l.idleTimer);
    clearTimeout(l.clockTimer);
    lobbies.delete(l.code);
    pushFriends();
  }
  // Which run of the server this is: a deploy restarts it, so a browser that sees a new one reloads for the new client.
  const BUILD = randomUUID();
  const serveGo = (req, res, tag) => {
    const hit = goTarget(tag, req.headers["user-agent"] ?? "", appStorePt);
    if (req.method === "GET" && clicksFile) mkdirSync(path.dirname(clicksFile), { recursive: true }), appendFileSync(clicksFile, JSON.stringify({ at: now(), tag, to: hit.to, app: hit.app, bot: hit.bot }) + "\n");
    res.writeHead(302, { location: hit.location, "cache-control": "no-store" }).end();
  };
  const goTag = (url) => { try { return GO_PATH.exec(new URL(url, "http://x").pathname.toLowerCase())?.[1]; } catch { return undefined; } };
  const http = createServer((req, res) =>
    (req.method === "GET" || req.method === "HEAD") && goTag(req.url)
      ? serveGo(req, res, goTag(req.url))
      : req.url === "/status"
      ? res.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify({ playing: playing() }))
      : req.url === "/app/update" && req.method === "POST"
        ? serveAppUpdate(res).catch((e) => (log(e), res.destroy()))
        : serveStatic(req, res).catch((e) => (log(e), res.destroy())),
  );
  const wss = new WebSocketServer({ server: http, path: "/ws", maxPayload: 256 * 1024 });
  // Heartbeat: a phone that loses the network (wifi to cell, a flaky access point) never closes its socket, so its
  // seat looks connected while the game plays on without it. Ping every heartbeatMs (browsers answer on their own);
  // a socket with no answer by the next round is dropped, which marks the seat away like a closed tab.
  const heartbeat = setInterval(() => wss.clients.forEach((ws) => {
    if (ws.alive === false) {
      const b = ws.binding;
      console.log(`ws dropped: no pong${b ? ` (table ${b.l.code} seat ${b.seat})` : ""}`);
      // It likely never saw an invite sent just before: let the next one reach the phone.
      if (ws.pid) for (const l of lobbies.values()) l.invited?.delete(ws.pid);
      return ws.terminate();
    }
    ws.alive = false;
    ws.ping();
  }), heartbeatMs);
  heartbeat.unref?.();
  // Without a listener, an HTTP-level error (e.g. out of file descriptors) would crash the process.
  wss.on("error", log);

  const sendTo = (ws, msg) => ws?.readyState === 1 && ws.send(JSON.stringify(msg));
  const fail = (ws, message) => sendTo(ws, { type: "error", message });

  // ---- messages out ----
  const lobbyMsg = (l) => ({
    type: "lobby",
    code: l.code,
    phase: l.phase,
    numPlayers: l.numPlayers,
    numDecks: l.numDecks,
    scenario: !!l.scenario,
    tutorial: !!l.tutorial,
    target: l.target,
    host: l.host,
    // The host's deck is the table's (cosmetics.js THEMES): everyone plays with it. Backgrounds are not: each player sees their own,
    // unless they turn on "View as host" in the in-game settings (hostBg: the host's, null for the default or no human host).
    deck: (l.seats[l.host]?.kind === "human" && l.seats[l.host].pid && locker.cardsOf(l.seats[l.host].pid)) || null,
    hostBg: (l.seats[l.host]?.kind === "human" && l.seats[l.host].pid && locker.bgOf(l.seats[l.host].pid)) || null,
    rated: rated(l),
    bots: onDuty(l.numPlayers),
    moveSecs: moveSecs(l),
    rankedSecs: l.rankedSecs,
    botWait: l.botWait,
    seats: l.seats.map((s, i) => ({ kind: s.kind, name: s.kind === "bot" && undealt(l) ? `stackerbot #${i + 1}` : s.name, lb: (s.kind === "human" && s.pid && board.nameOf(s.pid)) || null, agent: s.agent ?? null, look: (s.kind === "human" && s.pid && locker.lookOf(s.pid)) || null, bomb: (s.kind === "human" && s.pid && locker.bombOf(s.pid)) || "normal", frame: (s.kind === "human" && s.pid && board.frameOf(s.pid)) || null, connected: s.kind === "bot" ? true : s.kind === "human" && !!s.ws })),
    scores: [...l.scores],
    handNumber: l.handNumber,
    watchers: l.watchers.size,
    ready: [...l.ready].filter((i) => l.seats[i].ws),
    readyNeeded: readyNeeded(l),
  });
  // Watchers (spectate) get everything seats get: lobby, state, handOver.
  const broadcast = (l, msg) => {
    l.seats.forEach((s) => s.kind === "human" && sendTo(s.ws, msg));
    l.watchers.forEach((w) => sendTo(w, msg));
  };
  const sendLobby = (l) => (broadcast(l, lobbyMsg(l)), pushFriends());

  // ---- friends: presence and invites ----
  // A socket says who it is with a `friends` message; from then on it gets its list whenever it changes.
  const online = new Map(); // pid → Set of sockets
  let crateWatchId = 0; // watched crate openings (Epic, Legendary) so far
  const okPid = (p) => typeof p === "string" && p.length >= 8 && p.length <= 64;
  const tableOf = (pid) => [...lobbies.values()].find((l) => !l.dead && l.seats.some((s) => s.kind === "human" && s.pid === pid && s.ws));
  const devicesOf = (pid) => (push ? board.pushTokensOf(pid).filter((d) => push.sends?.[d.platform] ?? true) : []); // the ones a push can reach
  const statusOf = (pid) => {
    const l = tableOf(pid);
    if (l) return { status: "table", code: l.code, phase: l.phase, open: l.phase === "lobby" ? l.seats.filter((s) => s.kind === "open").length : 0 };
    if (online.has(pid)) return { status: "online" };
    return devicesOf(pid).length ? { status: "offline", push: true } : { status: "offline" };
  };
  // What a Locker answer carries (PROTOCOL.md, "Locker"). day: the Pacific day, which decides the items that are out.
  const lockerMsg = (pid) => ({ type: "locker", ...locker.get(pid, seasonOf(now())), day: dayOf(now()) });
  // ---- Phone push: invites to a friend whose app is closed, and crates waiting ----
  // Resolves to whether any device got it.
  const notify = async (pid, msg) => (await Promise.all(devicesOf(pid).map(async ({ token, platform }) => {
    const r = await push(token, msg, platform);
    if (r === "gone" && !closed) board.setPushToken(pid, token, false);
    return r === "ok";
  }))).includes(true);
  // The day's crate notice, at most one a day per player and only from 5 to 9 pm Pacific (US evening, morning in East
  // Asia). The New Year one goes first, from 10 am, even to someone long away. A gift not collected yet takes the daily
  // crate's place, once. Nobody hears about a daily crate they already have, or after a week away. ponytail: one hour for everyone; store each phone's time zone if other regions grow.
  function remindCrates() {
    const t = now(), day = dayOf(t), hour = hourOf(t), newYear = day >= NEW_YEAR.from && day <= NEW_YEAR.to;
    if (!push || hour < (newYear ? 10 : 17) || hour >= 21) return;
    for (const pid of board.pushIds()) {
      if (online.has(pid) || !devicesOf(pid).length || locker.toldOn(pid, day)) continue;
      if (newYear && !locker.toldNotice(pid, NEW_YEAR.key)) {
        locker.told(pid, day, null, t);
        notify(pid, { title: NEW_YEAR.title, body: NEW_YEAR.body, data: { open: "#pass" } })
          .then((ok) => ok && !closed && locker.told(pid, day, null, t, NEW_YEAR.key)); // never arrived: again the next day
        continue;
      }
      if (hour < 17) continue;
      const fix = notice && !locker.toldNotice(pid, notice.key) && fixOf(pid);
      if (fix) {
        locker.told(pid, day, null, t);
        notify(pid, { title: notice.title, body: notice.body(fix) })
          .then((ok) => ok && !closed && locker.told(pid, day, null, t, notice.key)); // never arrived: again the next day
        continue;
      }
      const stacked = stackedOf(pid), key = stacked && stackedKey(stacked.season);
      if (stacked && !stacked.claimed && !locker.toldNotice(pid, key)) {
        locker.told(pid, day, null, t);
        notify(pid, { title: `Your Season ${stacked.season - 1}, Stacked`, body: "See how your season went. Tap to open it.", data: { open: "#stacked" } })
          .then((ok) => ok && !closed && locker.told(pid, day, null, t, key));
        continue;
      }
      const gifted = gift && !locker.giftDone(pid, gift.key) && !locker.toldGift(pid, gift.key);
      if (!gifted && (locker.dailyDone(pid, day) || !((locker.lastDaily(pid) ?? "") >= dayOf(t - 7 * 24 * 3600_000)))) continue;
      locker.told(pid, day, null, t);
      notify(pid, gifted ? { title: "You have gift crates", body: `${gift.title}. Tap to open them.`, data: { open: "#locker" } }
        : { title: "Your daily crate is ready", body: "Tap to open it.", data: { open: "#locker" } })
        .then((ok) => ok && gifted && !closed && locker.told(pid, day, gift.key, t)); // a gift notice that never arrived tries again the next day
    }
  }
  // Friends are shown by name only: a pid is a login and never leaves the server.
  const friendsMsg = (pid) => {
    const f = board.friendsOf(pid);
    return { type: "friends", name: board.nameOf(pid), friends: f.friends.map(({ id, name }) => { const look = locker.lookOf(id); return { name, ...(look && { look }), ...statusOf(id) }; }), incoming: f.incoming, sent: f.sent };
  };
  const sendFriends = (ws) => {
    const msg = JSON.stringify(friendsMsg(ws.pid));
    if (msg !== ws.friendsSent && ws.readyState === 1) ws.send((ws.friendsSent = msg));
  };
  // ponytail: any table or presence change recomputes every identified socket's list (debounced, sent only if it
  // changed); index sockets by friend if the player count ever makes this slow.
  let pushTimer = null;
  function pushFriends() {
    if (pushTimer || closed) return;
    pushTimer = setTimeout(() => {
      pushTimer = null;
      for (const set of online.values()) for (const ws of set) sendFriends(ws);
    }, FRIENDS_PUSH_MS);
    pushTimer.unref?.();
  }
  function identify(ws, pid) {
    if (ws.pid !== pid) {
      forget(ws);
      ws.pid = pid;
      online.set(pid, (online.get(pid) ?? new Set()).add(ws));
      pushFriends();
    }
    ws.friendsSent = null; // asked: always answer
    sendFriends(ws);
  }
  function forget(ws) {
    const set = ws.pid && online.get(ws.pid);
    if (!set) return;
    set.delete(ws);
    if (!set.size) online.delete(ws.pid);
    pushFriends();
  }
  // Friend messages, answered with your fresh list. Errors are short; the client words them.
  function friendMessage(ws, m) {
    if (!okPid(m.pid)) return fail(ws, "bad pid");
    if (m.type === "friends") return identify(ws, m.pid);
    if (m.type === "pushToken") {
      // Apple's tokens are hex in either case; Google's are not hex and are case sensitive. No platform means Apple.
      const android = m.platform === "android";
      if (typeof m.token !== "string" || !(android ? /^[\w:.-]{32,1024}$/ : /^[0-9a-f]{32,200}$/i).test(m.token)) return fail(ws, "bad push token");
      board.setPushToken(m.pid, android ? m.token : m.token.toLowerCase(), m.on !== false, android ? "android" : "ios");
      pushFriends(); // friends can now invite this player while the app is closed
      return identify(ws, m.pid);
    }
    if (typeof m.name !== "string" || m.name.trim().length < 1 || m.name.length > 24) return fail(ws, "name must be 1 to 24 characters");
    if (m.type === "addFriend" || m.type === "dropFriend") {
      const err = board.follow(m.pid, m.name.trim(), m.type === "addFriend");
      if (err) return fail(ws, err);
      pushFriends(); // the other side's requests changed
      return identify(ws, m.pid);
    }
    // invite: from your seat at a table still in its lobby, to a friend who is online.
    const b = ws.binding;
    if (!b || b.l.seats[b.seat].pid !== m.pid) return fail(ws, "not in a lobby");
    if (b.l.phase !== "lobby") return fail(ws, "the game has already started");
    const friend = board.friendsOf(m.pid).friends.find((f) => f.name.toLowerCase() === m.name.trim().toLowerCase());
    if (!friend) return fail(ws, "you can only invite friends");
    const from = board.lastNameOf(m.pid), code = b.l.code;
    if (!online.has(friend.id) && !devicesOf(friend.id).length) return fail(ws, "they're not online");
    // One invite per person per lobby, whoever sends it: later ones answer as sent and stay quiet.
    const invited = (b.l.invited ??= new Set());
    if (!invited.has(friend.id)) {
      invited.add(friend.id);
      if (online.has(friend.id)) for (const w of online.get(friend.id)) sendTo(w, { type: "invited", from, code });
      else notify(friend.id, { title: "Let's stack", body: `${from} invited you to table ${code}.`, data: { open: `#lobby=${code}`, code } })
        .then((ok) => ok || invited.delete(friend.id)); // it never arrived: the next invite may try again
    }
    sendTo(ws, { type: "inviteSent", name: friend.name });
  }

  // ---- trades between friends (PROTOCOL.md, "Trades") ----
  // Offers are by name on the wire, like friends; the locker holds them by pid. Every change goes to both sides'
  // open sockets as a fresh `trades` list; an accepted trade also sends each side its fresh `locker`.
  const tradeName = (pid) => board.lastNameOf(pid) ?? "Someone";
  const showOffer = (o) => ({ tid: o.tid, from: tradeName(o.from), to: tradeName(o.to), give: o.give, get: o.get, giveFrags: o.giveFrags, getFrags: o.getFrags, t: o.t });
  const tradesMsg = (pid) => {
    const { incoming, outgoing } = locker.offersOf(pid);
    return { type: "trades", incoming: incoming.map(showOffer), outgoing: outgoing.map(showOffer), friends: board.friendsOf(pid).friends.map((f) => f.name) };
  };
  const toPid = (pid, msg) => { for (const w of online.get(pid) ?? []) sendTo(w, msg); };
  const friendOf = (pid, name) => typeof name === "string" && board.friendsOf(pid).friends.find((f) => f.name.toLowerCase() === name.trim().toLowerCase());
  // Every table pid sits at gets its look as it is now.
  const showLook = (pid) => { for (const l of lobbies.values()) if (!l.dead && l.seats.some((s) => s.kind === "human" && s.pid === pid)) sendLobby(l); };
  function tradeMessage(ws, m) {
    if (!okPid(m.pid)) return fail(ws, "bad pid");
    const both = (o, traded = null) => {
      for (const pid of [o.from, o.to]) {
        toPid(pid, tradesMsg(pid));
        if (!online.get(pid)?.has(ws) && pid === m.pid) sendTo(ws, tradesMsg(pid)); // this socket never said who it is
        if (traded) {
          const msg = { ...lockerMsg(pid), traded: { with: tradeName(pid === o.from ? o.to : o.from), got: pid === o.from ? o.get : o.give, gotFrags: pid === o.from ? o.getFrags : o.giveFrags } };
          toPid(pid, msg);
          if (pid === m.pid && !online.get(pid)?.has(ws)) sendTo(ws, msg);
          showLook(pid); // something they wore may have left them
        }
      }
    };
    if (m.type === "trades") return sendTo(ws, tradesMsg(m.pid));
    if (m.type === "tradeInv") {
      const f = friendOf(m.pid, m.name);
      if (!f) return fail(ws, "you can only trade with friends");
      return sendTo(ws, { type: "tradeInv", name: f.name, ...locker.tradeInv(m.pid, f.id), frags: locker.get(m.pid).frags });
    }
    if (m.type === "offerTrade") {
      const f = friendOf(m.pid, m.to);
      if (!f) return fail(ws, "you can only trade with friends");
      const counter = typeof m.counter === "string" ? m.counter : null;
      const r = locker.offer(m.pid, f.id, { give: m.give, get: m.get, giveFrags: m.giveFrags ?? 0, getFrags: m.getFrags ?? 0 }, counter, now());
      if (r.error) return fail(ws, r.error);
      both({ from: m.pid, to: f.id });
      sendTo(ws, { type: "tradeSent", tid: r.tid, to: f.name });
      if (!online.has(f.id)) notify(f.id, { title: `${tradeName(m.pid)} sent you a trade offer`, body: "Tap to see it in your Locker.", data: { open: "#locker" } });
      return;
    }
    const tid = typeof m.tid === "string" ? m.tid : "";
    if (m.type === "cancelTrade") {
      const r = locker.cancel(m.pid, tid, now());
      if (r.error) return fail(ws, r.error);
      return both(r.done);
    }
    // answerTrade: only between friends still.
    const pending = locker.offersOf(m.pid).incoming.find((o) => o.tid === tid);
    if (pending && m.accept === true && !board.friendsOf(m.pid).friends.some((f) => f.id === pending.from)) return fail(ws, "you can only trade with friends");
    const r = locker.answer(m.pid, tid, m.accept === true, now());
    if (r.done) both(r.done, !r.error && m.accept === true);
    if (r.error) return fail(ws, r.error);
  }

  const stateMsg = (l, seat) => {
    const g = l.game;
    const obs = clone(observe(g.state, g.history, seat));
    // The opening card sits in the leader's hand; only the seat that must play it is told.
    if (seat !== g.state.turn) obs.openingCard = null;
    // Spectate: a seat already out this hand can no longer play, so it may see every hand.
    if (g.state.finishOrder.includes(seat)) obs.hands = clone(g.state.hands);
    // thinkMs: [ms left, ms in all] of the bot thinking now, so the turn bar can count its turn down too
    const thinkMs = l.thinking !== null && l.thinkEnds ? [Math.max(0, l.thinkEnds - Date.now()), l.thinkTotal] : null;
    return { type: "state", ...obs, turn: g.state.turn, thinking: l.thinking, sweep: !!l.sweeping, clockMs: l.turnEnds ? Math.max(0, l.turnEnds - Date.now()) : null, thinkMs };
  };
  const sendState = (l, seat) => {
    const s = l.seats[seat];
    if (s.kind === "human") sendTo(s.ws, stateMsg(l, seat));
  };
  // A watcher holds no seat: every hand open, no `hand`, and seat null.
  const watchMsg = (l) => ({ ...stateMsg(l, 0), seat: null, hand: null, openingCard: null, hands: clone(l.game.state.hands) });
  const sendStates = (l) => {
    armClock(l);
    l.seats.forEach((_, seat) => sendState(l, seat));
    if (l.watchers.size) {
      const msg = watchMsg(l);
      l.watchers.forEach((w) => sendTo(w, msg));
    }
  };
  // A watcher's emote: the seat rules (what may be sent, masking, one a second) without "Keep it calm"/🥜 effects.
  const watcherEmote = (ws, m) => {
    if (Object.hasOwn(RENAMED, m.emoji)) m.emoji = RENAMED[m.emoji];
    const fixed = isEmote(m.emoji) || isPhrase(m.emoji) || isCustom(m.emoji);
    if (!fixed && !isText(m.emoji)) return fail(ws, "that isn't an emoji or a short message");
    // A watcher's player id comes from `spectate` (none: only the free phrases). Checked trimmed, as for a seat.
    const token = m.emoji.trim();
    if ((isCustom(token) || isPhrase(token)) && !locker.has(ws.watchPid, `emote:${token}`)) return fail(ws, "unlock that emote in your Locker first");
    const t = Date.now();
    if (t - (ws.emoteAt ?? 0) < 1000) return;
    ws.emoteAt = t;
    broadcast(ws.watching, { type: "emote", seat: null, name: ws.watchName, emoji: fixed ? m.emoji : maskText(m.emoji.trim()) });
  };
  const unwatch = (ws) => {
    if (!ws.watching) return;
    const l = ws.watching;
    ws.watching = null;
    l.watchers.delete(ws);
    if (!l.dead) sendLobby(l);
  };

  // The move clock: a person to act gets moveSecs(l); when it runs out they pass (or play their lowest when leading),
  // the same move an away player gets. Re-armed whenever the move count changes.
  const moveSecs = (l) => l.moveSecs;
  function armClock(l) {
    const g = l.game;
    const key = `${l.handNumber}:${g.history.length}`;
    if (l.clockKey === key) return;
    clearTimeout(l.clockTimer);
    l.turnEnds = null;
    // The 2♥ hold: no clock, and the key stays unset so the sweep's end arms it, even when no pass moved the count
    // (a bomb holder sitting right after the 2♥ would otherwise get no clock at all).
    l.clockKey = l.sweeping ? null : key;
    const secs = moveSecs(l);
    if (!secs || l.sweeping || g.state.turn === null || l.seats[g.state.turn].kind !== "human") return;
    const ms = (secs + (g.history.length === 0 ? 2 : 0)) * clockMs; // +2: the deal animation
    l.turnEnds = Date.now() + ms;
    l.clockTimer = setTimeout(() => {
      if (closed || l.dead || l.game !== g || l.clockKey !== key || l.phase !== "hand" || !present(l)) return;
      const actions = legalActions(g.state);
      play(l, actions.find((a) => a === PASS) ?? actions[0]);
      drive(l).catch(log);
    }, ms);
  }

  // Bot banter (troll.js): each rule names a bot seat or ANY_BOT. "once" lines fire at trollChance, at most one per bot
  // per hand; "end" lines likewise, with their own cap; "always" (drop sack) every time. Sent a beat after the move lands.
  const isBotAt = (l) => (s) => l.seats[s]?.kind === "bot";
  function troll(l, lines) {
    const g = l.game;
    for (const [who, emoji, kind] of lines) {
      const bots = l.seats.flatMap((s, i) => (s.kind === "bot" ? [i] : []));
      const seat = who === ANY_BOT ? bots[Math.floor(Math.random() * bots.length)] : who;
      const s = l.seats[seat];
      if (s?.kind !== "bot" || l.scenario || l.tutorial) continue;
      const cap = kind === "end" ? "trolledEnd" : "trolled";
      if (kind !== "always") {
        if (s[cap] === l.handNumber || Math.random() >= trollChance) continue;
        s[cap] = l.handNumber;
      }
      broadcast(l, { type: "typing", seat, on: true }); // the bot "types" for the delay; its emote ends it
      setTimeout(() => { if (!closed && !l.dead && l.game === g) broadcast(l, { type: "emote", seat, emoji }); }, trollDelayMs).unref();
    }
  }

  // Best-move tracker: a person's own move (not a timeout or away pass) at a normal deal, scored by the served
  // net for this table size, the one behind "What the bot would play". Forced moves (one legal action) are skipped.
  // The rank runs after the move is played, so the table never waits; a failed rank just goes unscored.
  const grader = (n) => models.find((e) => typeof agents[e.agent]?.rank === "function" && e.numPlayers.includes(n))?.agent;
  const actionKey = (a) => wireKey(a === PASS || Array.isArray(a) ? a : wire(a));
  function scorePick(l, seat, chosen) {
    const g = l.game;
    const pid = l.seats[seat].pid;
    const by = grader(l.numPlayers);
    const actions = legalActions(g.state);
    if (!by || l.scenario || !pid || actions.length < 2) return;
    const obs = clone(observe(g.state, g.history, seat));
    const mine = actionKey(chosen);
    // Inside then(): a rank that throws synchronously (e.g. a sidecar spawn failing) must not reject the move itself.
    const grade = withTimeout(Promise.resolve().then(() => agents[by].rank(obs, clone(actions))))
      .then((ranked) => {
        const taken = ranked.find((r) => actionKey(r.action) === mine);
        if (taken && typeof taken.value === "number" && typeof ranked[0].value === "number") {
          if (taken.value >= ranked[0].value) g.tops[seat] = (g.tops[seat] ?? 0) + 1;
          board.pick(pid, by, taken.value >= ranked[0].value, ranked[0].value - taken.value, ranked[0].value - ranked.at(-1).value);
          // The net's worst option out of three or more gets the rude line.
          if (taken.value < ranked[0].value) troll(l, onMistake(ranked.length >= 3 && taken === ranked.at(-1)));
        }
      })
      .catch((e) => console.error(`pick ${by}: ${e.message}`));
    g.grading.push(grade);
  }

  // ---- hand flow ----
  function startHand(l, scenario) {
    const state = scenario ? scenarioState(scenario) : newHand(l.numPlayers, random, l.numDecks);
    l.handNumber++;
    l.phase = "hand";
    l.ready.clear();
    l.thinking = null;
    l.lastOver = null;
    l.playedAt = Date.now(); // a staged table's cards count as just played: a forced first seat waits one hold
    // Someone already gone at the deal (dropped in the lobby) starts counting away now.
    for (const s of l.seats) if (s.kind === "human" && !s.ws && !s.awayFrom) s.awayFrom = Date.now();
    l.game = {
      state,
      history: [],
      choices: [], // per seat: a person's turns with 2+ legal moves (their own, timed out or away)
      tops: [], // per seat: those graded as the net's top move (scorePick)
      grading: [], // scorePick ranks still running or done
      record: {
        numPlayers: l.numPlayers,
        numDecks: state.numDecks,
        hands: clone(state.hands),
        aside: [...state.aside],
        start: {
          turn: state.turn,
          table: state.table && [...state.table.cards],
          tableSeat: state.tableSeat,
          passed: [...state.passed],
          finishOrder: [...state.finishOrder],
          openingCard: state.openingCard,
        },
        history: [],
      },
    };
    l.trick = [];
    l.turnAt = now();
    l.seats.forEach((s) => Object.assign(s, { passRun: 0, trickRun: 0 }));
    troll(l, onDeal(state.turn, isBotAt(l)));
    sendLobby(l);
    sendStates(l);
    drive(l).catch(log);
    // A bot dealt a hand scoring under CHOPPED_UNDER (0-100, the hand-score ruler) says so. Fresh deals only.
    if (!scenario && !l.tutorial) l.seats.forEach((s, seat) => {
      if (s.kind !== "bot") return;
      const g = l.game;
      scoreHand(s.agent, l.numPlayers, [...state.hands[seat]]).then((r) => {
        if (r && r.score !== null && r.score < CHOPPED_UNDER && !closed && !l.dead && l.game === g) broadcast(l, { type: "emote", seat, emoji: CHOPPED_SAYS });
      }, log);
    });
    // Warm the end-of-hand Starting hands table: score every seat now, with the net the browsers ask
    // (the first in hello's list), so the answers are cached by the time the hand ends.
    if (!scenario && !l.tutorial) {
      // A copy: state.hands loses cards as the hand is played, and these jobs run later.
      const shown = Object.keys(agents)[0], dealt = clone(state.hands);
      dealt.forEach((hand, seat) => {
        scoreHand(shown, l.numPlayers, hand).catch(log);
        if (l.numPlayers === 4 && state.numDecks === 1) controlScore(shown, dealt, seat).catch(log);
      });
    }
  }

  function play(l, action) {
    const g = l.game;
    const seat = g.state.turn;
    const entry = { seat, action: wire(action) };
    const { table, tableSeat } = g.state;
    const handBefore = g.state.hands[seat].length;
    if (l.seats[seat].kind === "human" && legalActions(g.state).length > 1) g.choices[seat] = (g.choices[seat] ?? 0) + 1;
    if (table === null) l.trick = [];
    applyAction(g.state, action);
    g.history.push(entry);
    g.record.history.push(entry);
    l.turnAt = now();
    if (action !== PASS) l.playedAt = Date.now(); // forced passes hold off until this play has been seen (drive)
    // Banter bookkeeping: this trick's moves, each person's passes in a row, each bot's tricks won in a row.
    l.trick.push({ seat, action });
    l.seats[seat].passRun = action === PASS ? (l.seats[seat].passRun ?? 0) + 1 : 0;
    const trickOver = table !== null && g.state.table === null;
    if (trickOver) l.seats.forEach((s, i) => (s.trickRun = i === tableSeat ? (s.trickRun ?? 0) + 1 : 0));
    troll(l, onMove({
      seat, action, table: table?.pattern ?? null, tableSeat, handBefore, handAfter: g.state.hands[seat].length,
      trickOver, winner: tableSeat, trick: l.trick, isBot: isBotAt(l), passRun: l.seats[seat].passRun, trickRun: l.seats[tableSeat]?.trickRun ?? 0,
    }));
    // The top single 2♥: show it for a beat, then every seat without a bomb passes at once (no pass going round
    // the table). The sweep stops at a seat holding a bomb, which gets a normal turn to play it or pass.
    if (action !== PASS && isTopSingle(action.pattern) && g.state.turn !== null) {
      l.sweeping = true;
      sendStates(l);
      return void setTimeout(() => {
        l.sweeping = false;
        if (closed || l.dead || l.game !== g) return;
        while (g.state.table === action && g.state.turn !== null && legalActions(g.state).length === 1) {
          const pass = { seat: g.state.turn, action: wire(PASS) };
          applyAction(g.state, PASS);
          g.history.push(pass);
          g.record.history.push(pass);
        }
        sendStates(l);
        drive(l).catch(log);
      }, 2 * botDelayMs); // the 2♥ animation runs about 2s
    }
    if (g.state.turn !== null) return sendStates(l);
    const pts = points(g.state);
    pts.forEach((p, i) => (l.scores[i] += p));
    const top = Math.max(...l.scores);
    const leaders = l.scores.flatMap((s, i) => (s === top ? [i] : []));
    const matchWinner = top >= l.target && leaders.length === 1 ? leaders[0] : null;
    l.phase = matchWinner === null ? "handOver" : "matchOver";
    troll(l, onHandOver({ hands: g.state.hands, numDecks: g.state.numDecks, isBot: isBotAt(l), matchWinner, scores: l.scores }));
    l.lastOver = { type: "handOver", record: clone(g.record), points: pts, scores: [...l.scores], matchWinner };
    // Kept for review after the match ("Past games"), for any table with a person at it.
    if (l.seats.some((s) => s.kind === "human" && s.pid))
      games.record({
        id: l.id, code: l.code, t: Date.now(), numPlayers: l.numPlayers, target: l.target, hand: l.handNumber,
        names: l.seats.map((s) => s.name), pids: l.seats.map((s) => (s.kind === "human" && s.pid) || null),
        record: l.lastOver.record, points: pts, scores: [...l.scores],
      });
    // Every finished normal match goes in the file for profiles; only rated ones move ratings.
    if (matchWinner !== null) l.lastOver.ratings = null; // unrated unless the record below says otherwise
    // Disqualified this match: a loss, whatever stackerbot scored for them.
    const lost = matchWinner === null ? [] : l.seats.flatMap((s, i) => (dq(s) ? [i] : []));
    if (lost.length) l.lastOver.lost = lost;
    if (matchWinner !== null) for (const s of l.seats) (s.dq = false), (s.awayFrom = 0); // the next match counts afresh
    // Crates: first place gets a crate of a rolled quality (cosmetics.js DROP_ODDS; ties each roll) holding avatar items,
    // scenes, emotes or deck suits, for people with a pid, in a finished normal match. A disqualified seat gets none.
    // lastOver.crates tells the table who got what.
    if (matchWinner !== null && !l.scenario && !l.tutorial) {
      const crates = l.seats.flatMap((s, i) => {
        if (s.kind !== "human" || !s.pid || lost.includes(i)) return [];
        const above = l.scores.filter((_, j) => ahead(l.scores, lost, j, i)).length;
        if (above > 0) return [];
        const tier = rollDrop(crateRandom);
        locker.grant(s.pid, tier, now());
        return [{ seat: i, tier }];
      });
      if (crates.length) l.lastOver.crates = crates;
    }
    // Stacker Pass XP (cosmetics.js XP), for people with a pid at a normal table, bots included: every hand played,
    // then at match end a placing bonus and, for first place, the day's first-win bonus. lastOver.xp tells the table;
    // on a match end, matchXp is the whole match's XP (the popup shows it).
    if (!l.scenario && !l.tutorial) {
      const t = now(), season = seasonOf(t), day = dayOf(t);
      const xp = l.seats.flatMap((s, i) => {
        if (s.kind !== "human" || !s.pid) return [];
        let got = XP.hand, firstWin = null;
        if (matchWinner !== null && !lost.includes(i)) {
          const place = l.scores.filter((_, j) => ahead(l.scores, lost, j, i)).length;
          got += XP.place[place] ?? 0;
          if (place === 0 && !locker.firstWinDone(s.pid, day)) (got += XP.firstWin), (firstWin = day);
        }
        locker.addXp(s.pid, season, got, { firstWin, t });
        const total = ((l.xpEarned ??= {})[s.pid] = (l.xpEarned[s.pid] ?? 0) + got); // this match's (rematch clears it)
        return [{ seat: i, xp: got, ...(matchWinner !== null ? { matchXp: total } : {}), ...(firstWin ? { firstWin: true } : {}) }];
      });
      if (xp.length) l.lastOver.xp = xp;
    }
    if (matchWinner !== null && !l.scenario && l.seats.some((s) => s.kind === "human" && s.pid)) {
      l.lastOver.ratings = recordMatch(l, lost);
    }
    // Perfect hands: once the last moves are graded (or PERFECT_WAIT_MS passes), the results go out.
    const over = l.lastOver;
    const send = () => {
      if (closed || l.dead || l.lastOver !== over) return;
      const perfect = g.choices.flatMap((n, i) => (n > 0 && g.tops[i] === n ? [{ seat: i, moves: n }] : []));
      if (perfect.length) over.perfect = perfect;
      sendLobby(l);
      broadcast(l, over);
    };
    if (!g.grading.length) return send();
    let timer;
    Promise.race([Promise.allSettled(g.grading), new Promise((r) => (timer = setTimeout(r, PERFECT_WAIT_MS)))])
      .then(() => (clearTimeout(timer), send()));
  }


  // Tutorial: this hand's scripted next step (client/tutorial.js), or null off the script.
  const tutorStep = (l) => (l.tutorial ? TUTOR_SCRIPTS[l.handNumber - 1]?.[l.game.history.length] ?? null : null);
  // The scripted next action, or null off the script.
  function scriptedAction(l) {
    const step = tutorStep(l);
    if (!step || step.seat !== l.game.state.turn) return null;
    const key = wireKey(step.action);
    return legalActions(l.game.state).find((a) => wireKey(wire(a)) === key) ?? null;
  }

  // Who plays for an away person: the ranked net, if it is served and sits at this table size.
  const standIn = (l) => Object.keys(rankedBots).find((a) => onDuty(l.numPlayers).includes(a)) ?? null;

  // A match counts when it is a normal deal in the ranked setup and every seat is a person (one seat per browser) or a ranked bot.
  function rated(l) {
    if (!rankedSetup(l)) return false;
    const ids = l.seats.filter((s) => s.kind === "human").map((s) => s.pid);
    return (
      ids.every(Boolean) && new Set(ids).size === ids.length &&
      l.seats.every((s) => s.kind === "human" || (s.kind === "bot" && Object.hasOwn(rankedBots, s.agent)))
    );
  }

  // Runs bot seats until a human is to act (or the hand ends). One loop per lobby; never blocks others.
  async function drive(l) {
    if (l.driving) return;
    l.driving = true;
    try {
      while (!closed && !l.dead && !l.sweeping && l.phase === "hand" && l.game.state.turn !== null && present(l)) {
        const g = l.game;
        const seat = g.state.turn;
        // Card count alone rules out a beat: pass now, bot or person, auto-pass on or off (no tell, no wait).
        // The play that forced it stays on the table 1.5 beats from when it landed (covers the bomb effect), however
        // fast the passes before this one came (a premove or auto-pass), then the rest of the chain passes at once.
        // Likewise a seat with no bomb under the 2♥ (after a bomb holder passed on it): its only action is PASS.
        const stuckUnderTop = g.state.table !== null && isTopSingle(g.state.table.pattern) && legalActions(g.state).length === 1;
        if (stuckUnderTop || mustPass(g.state.hands[seat].length, g.state.table, g.state.numDecks)) {
          const n = g.history.length;
          const wait = l.playedAt + 1.5 * botDelayMs - Date.now();
          if (wait > 0) {
            await sleep(wait);
            if (l.game !== g || g.history.length !== n) continue; // the person passed themselves meanwhile
          }
          play(l, PASS);
          continue;
        }
        const bot = l.seats[seat];
        // A person who is gone auto-passes (or plays their lowest when leading). Once disqualified (dq), stackerbot
        // (the served net for this size) plays for them instead until they rejoin, if one is served.
        const away = () => bot.kind === "human" && !bot.ws;
        if (bot.kind !== "bot" && !away()) break;
        let agent = bot.kind === "bot" ? bot.agent : null;
        if (away()) {
          // A dropped connection (app backgrounded, tab closed) gets DROP_GRACE beats to come back before its turn passes.
          // The beat before a pass is not added for the stand-in, which thinks for one below.
          await sleep(Math.max(dq(bot) && standIn(l) ? 0 : botDelayMs, (bot.droppedAt ?? 0) + DROP_GRACE * botDelayMs - Date.now()));
          if (closed || l.dead || l.game !== g || !away() || g.state.turn !== seat) continue;
          agent = dq(bot) ? standIn(l) : null;
          if (!agent) {
            const actions = legalActions(g.state);
            play(l, actions.find((a) => a === PASS) ?? actions[0]);
            continue;
          }
        }
        // Right after the deal, give people a beat to see their hand before the first bot plays.
        if (g.history.length === 0) {
          await sleep(2 * botDelayMs); // the deal animation runs about 2s
          if (closed || l.dead || l.game !== g || g.state.turn !== seat) continue;
        }
        // A stand-in always takes 1 s, whatever the table picked for its bots.
        const [lo, hi] = l.tutorial ? TUTOR_WAIT : bot.kind === "human" ? BOT_WAITS["1"] : BOT_WAITS[l.botWait] ?? BOT_WAITS["1"];
        const wait = (lo + Math.random() * (hi - lo)) * botDelayMs; // Math.random, not random: that one feeds the deals
        l.thinking = seat;
        l.thinkEnds = Date.now() + wait;
        l.thinkTotal = Math.round(wait);
        sendStates(l);
        await sleep(wait);
        const actions = legalActions(g.state);
        let chosen = actions[0];
        const roll = calmRandom();
        let said = null; // the bot owns up when a calm or 🥜 roll picked its move
        const scripted = scriptedAction(l);
        if (scripted) chosen = scripted;
        else if (roll < (l.calm ?? 0)) (chosen = lowestAction(actions)), (said = CALM_SAYS);
        else if (roll < (l.calm ?? 0) + (l.heat ?? 0)) (chosen = strongestAction(actions)), (said = NUTS_SAYS);
        else try {
          const obs = clone(observe(g.state, g.history, seat));
          // AGENTS: the tutorial's greedy bots, which the live site does not serve.
          const answer = await withTimeout((agents[agent] ?? AGENTS[agent]).act(obs, clone(actions), random));
          const key = answer === PASS || answer?.cards ? wireKey(wire(answer)) : null;
          chosen = actions.find((a) => wireKey(wire(a)) === key) ?? chosen;
        } catch {}
        if (closed || l.dead || l.game !== g || !present(l)) break;
        l.thinking = null;
        if (bot.kind === "human" && bot.ws) { sendStates(l); continue; } // they came back while it thought: their move
        play(l, chosen);
        if (said && chosen !== PASS) broadcast(l, { type: "emote", seat, emoji: said });
      }
    } finally {
      l.driving = false;
    }
  }

  // A seat's person is gone (closed tab or Leave). The seat stays theirs (rejoin with the token);
  // drive() auto-passes for them meanwhile. free: give the seat up instead (a guest leaving before the deal).
  // dropped: the socket closed rather than a Leave or forfeit, so the first auto-pass waits DROP_GRACE beats.
  function away(l, seat, free = false, dropped = false) {
    const counted = !!l.seats[seat].ws || l.ready.has(seat); // false: gone already, now giving up the seat
    if (free) Object.assign(l.seats[seat], { kind: "open", name: "", token: null, agent: null });
    Object.assign(l.seats[seat], { ws: null, droppedAt: dropped ? Date.now() : 0 });
    if (!dropped) l.ready.delete(seat); // they chose to go: Play again does not hold the chair
    if (l.phase !== "lobby" && !solo(l) && !l.seats[seat].awayFrom) l.seats[seat].awayFrom = Date.now(); // for the away-loss rule
    // Someone who had not said "play again" (or took it back by leaving) is gone: the new match is off for everyone,
    // and whoever is left can ask again. A dropped connection after saying it keeps its chair, so it cancels nothing.
    if (l.phase === "matchOver" && counted && !l.ready.has(seat)) l.ready.clear();
    // Fewer people here: between hands, the ones still waiting may now be enough.
    if (!dealIfReady(l)) sendLobby(l);
    if (l.phase === "hand") drive(l).catch(log);
    if (!present(l)) {
      // ponytail: a frozen match closes after abandonMs (soloAbandonMs at a solo table), other tables after 30 min; persist if restarts matter
      clearTimeout(l.idleTimer); // away() can run again with nobody connected (forfeit); one timer only
      l.idleTimer = setTimeout(() => closeLobby(l), !midMatch(l) ? IDLE_LOBBY_MS : solo(l) ? soloAbandonMs : abandonMs);
      l.idleTimer.unref();
    }
  }

  // Before the deal anyone can walk away. If the host goes, the next person at the table hosts;
  // with nobody left, the table closes.
  function walkAway(l, seat) {
    if (seat === l.host) {
      const next = l.seats.findIndex((s, i) => i !== seat && s.kind === "human");
      if (next < 0) return closeLobby(l);
      l.host = next;
    }
    away(l, seat, true);
  }

  // ---- per-socket handlers ----
  function attach(ws, l, seat) {
    // A reclaimed seat drops its old socket's claim.
    const old = l.seats[seat].ws;
    if (old && old !== ws) {
      old.binding = null;
      sendTo(old, { type: "replaced", code: l.code }); // else that tab looks live but gets nothing
    }
    const s = l.seats[seat];
    dq(s); // back after the limit: still disqualified this match
    s.awayFrom = 0;
    s.ws = ws;
    ws.binding = { l, seat };
    clearTimeout(l.idleTimer);
    sendTo(ws, { type: "joined", code: l.code, token: l.seats[seat].token, seat });
  }

  // A random code no live table and no player's personal code uses.
  const freeCode = () => {
    let code;
    do code = Array.from({ length: 4 }, () => CODE_ALPHABET[Math.floor(Math.random() * CODE_ALPHABET.length)]).join("");
    while (lobbies.has(code) || board.codeTaken(code));
    return code;
  };
  // want: the host's personal code. If a live table still holds it (their last one, not yet closed), a random one.
  function newLobby(numPlayers, target, moveSecs = 0, numDecks = CONFIGS[numPlayers].numDecks, want = null, botWait = "1") {
    const code = want && !lobbies.has(want) ? want : freeCode();
    const l = {
      code,
      numPlayers,
      numDecks,
      target,
      moveSecs,
      rankedSecs: rankedSecs(board.season),
      botWait,
      phase: "lobby",
      host: 0,
      handNumber: 0,
      id: randomUUID(), // a code is reused once its table is gone; past games are kept by this
      scores: Array(numPlayers).fill(0),
      seats: Array.from({ length: numPlayers }, () => ({ kind: "open", name: "", ws: null })),
      scenario: null,
      thinking: null,
      driving: false,
      dead: false,
      game: null,
      lastOver: null,
      ready: new Set(), // seats that said ready for the next hand
      watchers: new Set(), // spectating sockets; they never hold a seat and never keep a table alive
    };
    lobbies.set(code, l);
    return l;
  }

  // The seat a player code holds at a table, still reclaimable (not forfeited); -1 if none.
  const seatOf = (l, pid) => (typeof pid === "string" ? l.seats.findIndex((s) => s.kind === "human" && s.token && s.pid === pid) : -1);
  const takeHuman = (s, name, pid) => Object.assign(s, { kind: "human", name, pid, token: randomUUID(), agent: null, said: [], emoteAt: 0, reportAt: 0, reported: new Set() });

  const handlers = {
    create(ws, m) {
      // The first-visit tutorial (engine/tutorial.js): you against three easy bots, first to 3, dealt at once. A guest
      // seat (no pid), so no season name, never rated, no profile or past-games record.
      if (m.tutorial === true) {
        if (lobbies.size >= MAX_LOBBIES) return fail(ws, "server full, try again later");
        const l = newLobby(4, 3, 0, 1, null, "1");
        l.tutorial = true;
        takeHuman(l.seats[0], m.name, undefined);
        const agent = standIn(l) ?? TUTOR_AGENT;
        TUTOR_NAMES.forEach((name, i) => Object.assign(l.seats[i + 1], { kind: "bot", agent, name }));
        attach(ws, l, 0);
        return startHand(l, TUTOR_DEALS[0]);
      }
      let { numPlayers, target = 6, scenario, moveSecs = 0, botWait = "1" } = m;
      if (scenario !== undefined && scenario !== null) {
        if (numPlayers === undefined) numPlayers = scenario?.numPlayers;
        let problems;
        try {
          problems = validateScenario(scenario);
        } catch {
          problems = ["unreadable scenario"];
        }
        if (problems.length) return fail(ws, `bad scenario: ${problems.join("; ")}`);
        if (scenario.numPlayers !== numPlayers) return fail(ws, "scenario player count does not match numPlayers");
      }
      if (!Number.isInteger(numPlayers) || numPlayers < 3 || numPlayers > 8) return fail(ws, "numPlayers must be 3 to 8");
      const numDecks = m.numDecks ?? CONFIGS[numPlayers].numDecks;
      const problem = settingsProblem({ numPlayers, target, moveSecs, botWait, numDecks, scenario });
      if (problem) return fail(ws, problem);
      // Bounds memory and keeps free lobby codes plentiful.
      if (lobbies.size >= MAX_LOBBIES) return fail(ws, "server full, try again later");
      // The table name is just for this table; the leaderboard name is the season name (rename).
      if (board.isBotName(m.name)) return fail(ws, "that name is taken");
      if (m.pid && !board.nameOf(m.pid)) return fail(ws, NO_NAME);
      // Hosts always open at their personal code; the first table they host picks one for them.
      let mine = m.pid ? board.codeOf(m.pid) : null;
      if (m.pid && !mine) board.setCode(m.pid, (mine = freeCode()));
      // Your own stale table at your code (nobody else connected) closes so the new one gets the code.
      const old = mine && lobbies.get(mine);
      // Not if it is someone else's match against the bots, still waiting for them: closing would cost them last place.
      if (old && old.seats.every((s) => !s.ws || s.pid === m.pid) && !(quitSolo(old) && !old.seats.some((s) => s.kind === "human" && s.pid === m.pid))) {
        old.seats.forEach((s) => s.ws && ((s.ws.binding = null), sendTo(s.ws, { type: "replaced", code: old.code })));
        old.watchers.forEach((w) => (w.watching = null));
        closeLobby(old);
      }
      const l = newLobby(numPlayers, target, moveSecs, numDecks, mine, botWait);
      l.scenario = scenario ?? null;
      // A ranked table asked for with an older ranked time (a page open since last season, a phone build that sends no
      // rankedSecs: 30) is still meant as ranked: it gets the time that counts now.
      if (rankedSetup({ ...l, rankedSecs: m.rankedSecs ?? 30 })) l.moveSecs = l.rankedSecs;
      takeHuman(l.seats[0], m.name, m.pid);
      attach(ws, l, 0);
      sendLobby(l);
    },
    join(ws, m) {
      const l = lobbies.get(m.code);
      if (!l) return fail(ws, "no such lobby");
      // Your player code is your seat key too: another device of yours takes the seat back.
      const mine = seatOf(l, m.pid);
      if (mine >= 0) return handlers.rejoin(ws, { code: m.code, token: l.seats[mine].token });
      if (l.phase !== "lobby") return fail(ws, "the game has already started");
      if (m.pid && !board.nameOf(m.pid)) return fail(ws, NO_NAME);
      const seat = l.seats.findIndex((s) => s.kind === "open");
      if (seat < 0) return fail(ws, "lobby is full");
      if (board.isBotName(m.name)) return fail(ws, "that name is taken");
      takeHuman(l.seats[seat], m.name, m.pid);
      attach(ws, l, seat);
      sendLobby(l);
    },
    rejoin(ws, m) {
      const l = lobbies.get(m.code);
      const seat = l ? l.seats.findIndex((s) => s.kind === "human" && s.token === m.token) : -1;
      if (seat < 0) return fail(ws, "unknown lobby or token");
      const frozen = !present(l);
      attach(ws, l, seat);
      if (dealIfReady(l)) return; // they had said ready, and the one everyone waited for has gone
      sendLobby(l);
      // Back at a frozen match: restart the turn clock and let the bots carry on.
      if (l.phase === "hand" && frozen) (l.clockKey = null), sendStates(l), drive(l).catch(log);
      else if (l.phase === "hand") sendState(l, seat);
      else if (l.lastOver) sendTo(ws, l.lastOver);
    },
    setSeat(ws, m, { l, seat }) {
      // If the host is away (tab closed, phone asleep), anyone still at the table can run the lobby.
      if (seat !== l.host && l.seats[l.host].ws) return fail(ws, "only the host can do that");
      if (l.phase !== "lobby") return fail(ws, "seats can only change in the lobby");
      if (!Number.isInteger(m.seat) || m.seat < 0 || m.seat >= l.numPlayers) return fail(ws, "bad seat");
      const target = l.seats[m.seat];
      // A person who is connected keeps the seat; a seat whose person left can be reassigned.
      if (target.kind === "human" && target.ws) return fail(ws, "that seat is taken by a person");
      if (m.seat === l.host) return fail(ws, "the host's seat stays theirs");
      // A net before its debut season gives its seat to one that plays: the iOS app lists every served net.
      if (typeof m.agent === "string" && Object.hasOwn(agents, m.agent) && !debuted(m.agent)) m.agent = onDuty(l.numPlayers)[0] ?? m.agent;
      target.token = null;
      if (m.agent === null) Object.assign(target, { kind: "open", name: "", agent: null });
      else if (typeof m.agent === "string" && Object.hasOwn(agents, m.agent) && !seatsAt(m.agent, l.numPlayers))
        return fail(ws, `${m.agent} plays only at ${models.find((e) => e.agent === m.agent).numPlayers.join(", ")}-player tables`);
      else if (typeof m.agent === "string" && Object.hasOwn(agents, m.agent))
        Object.assign(target, { kind: "bot", agent: m.agent, name: `${rankedBots[m.agent] ?? m.agent} #${m.seat + 1}` });
      else return fail(ws, "unknown agent");
      sendLobby(l);
    },
    // setSize: change the table size before the deal. People keep their order; open and bot seats go first
    // when it shrinks, from the end. Decks reset to the new size's house rule, like the create form.
    setSize(ws, m, { l, seat }) {
      if (seat !== l.host && l.seats[l.host].ws) return fail(ws, "only the host can do that");
      if (l.phase !== "lobby") return fail(ws, "seats can only change in the lobby");
      if (l.scenario) return fail(ws, "a set-up position keeps its table size");
      const n = m.numPlayers;
      if (!Number.isInteger(n) || n < 3 || n > 8) return fail(ws, "numPlayers must be 3 to 8");
      const people = l.seats.filter((s) => s.kind === "human").length;
      if (people > n) return fail(ws, `${people} people are seated; free a chair first`);
      let seats = [...l.seats];
      for (let i = seats.length - 1; seats.length > n && i >= 0; i--) if (seats[i].kind !== "human") seats.splice(i, 1);
      while (seats.length < n) seats.push({ kind: "open", name: "", ws: null });
      const hostSeat = l.seats[l.host];
      seats = seats.map((s, i) => (s.kind === "bot" && !seatsAt(s.agent, n) ? { kind: "open", name: "", ws: null } : s.kind === "bot" ? { ...s, name: `${rankedBots[s.agent] ?? s.agent} #${i + 1}` } : s));
      Object.assign(l, { numPlayers: n, numDecks: CONFIGS[n].numDecks, seats, scores: Array(n).fill(0), host: seats.indexOf(hostSeat) });
      // A person whose seat number moved is told their new one (the browser keys its view off it).
      seats.forEach((s, i) => s.ws?.binding && s.ws.binding.seat !== i && ((s.ws.binding.seat = i), sendTo(s.ws, { type: "joined", code: l.code, token: s.token, seat: i })));
      sendLobby(l);
    },
    // setTable: the host changes play-to, time per move, bot thinking time or decks before the deal. Any of the four
    // may be sent; the rest stay. Same guards as setSize, and the checks `create` runs. The table size is setSize's.
    setTable(ws, m, { l, seat }) {
      if (seat !== l.host && l.seats[l.host].ws) return fail(ws, "only the host can do that");
      if (l.tutorial) return fail(ws, "the tutorial table keeps its settings");
      if (l.phase !== "lobby") return fail(ws, "table settings can only change in the lobby");
      if (l.scenario) return fail(ws, "a set-up position keeps its settings");
      const next = { target: m.target ?? l.target, moveSecs: m.moveSecs ?? l.moveSecs, botWait: m.botWait ?? l.botWait, numDecks: m.numDecks ?? l.numDecks };
      const problem = settingsProblem({ ...next, numPlayers: l.numPlayers });
      if (problem) return fail(ws, problem);
      Object.assign(l, next);
      sendLobby(l);
    },
    // emote: one emoji, a fixed phrase (PHRASES), a picture token (CUSTOM) or a short typed message, shown over your
    // seat to everyone at the table. Typed text is masked for slurs and profanity. One a second per seat; extras drop quietly.
    emote(ws, m, { l, seat }) {
      if (Object.hasOwn(RENAMED, m.emoji)) m.emoji = RENAMED[m.emoji]; // an older client's name for a phrase
      const fixed = isEmote(m.emoji) || isPhrase(m.emoji) || isCustom(m.emoji);
      if (!fixed && !isText(m.emoji)) return fail(ws, "that isn't an emoji or a short message");
      const s = l.seats[seat], t = Date.now();
      // Pictures and phrases are unlocked in the Locker (cosmetics.js EMOTES); some are free.
      // Checked trimmed: typed text goes out trimmed, so " beech" would otherwise slip a locked phrase through.
      const token = typeof m.emoji === "string" ? m.emoji.trim() : m.emoji;
      if ((isCustom(token) || isPhrase(token)) && !locker.has(s.pid, `emote:${token}`)) return fail(ws, "unlock that emote in your Locker first");
      if (t - (s.emoteAt ?? 0) < 1000) return;
      s.emoteAt = t;
      if (m.emoji === CALM_PHRASE) l.calm = Math.min(CALM_MAX, (l.calm ?? 0) + CALM_STEP);
      if (m.emoji === NUTS) l.heat = Math.min(CALM_MAX, (l.heat ?? 0) + CALM_STEP);
      const emoji = fixed ? m.emoji : maskText(m.emoji.trim());
      // The last few typed messages stay with the seat, for a report.
      if (!fixed) s.said = [...(s.said ?? []), emoji].slice(-SAID_KEPT);
      s.typing = false; // the emote ends a typing indicator (browsers drop it on the emote)
      // A phrase typed out by hand: browsers show it without its avatar animation.
      broadcast(l, { type: "emote", seat, emoji, ...(m.typed === true && isPhrase(emoji) && { typed: true }) });
    },
    // typing: this seat has text in its message box (on) or not (off). Relayed to the table only when it changes, so
    // the browsers can show a typing bubble over the seat.
    typing(ws, m, { l, seat }) {
      const s = l.seats[seat], on = m.on === true;
      if (!!s.typing === on) return;
      s.typing = on;
      broadcast(l, { type: "typing", seat, on });
    },
    // report: a seated player flags another seat's messages. One line in reports.jsonl and in the journal; read by hand.
    report(ws, m, { l, seat }) {
      const s = Number.isInteger(m.seat) ? l.seats[m.seat] : null, me = l.seats[seat], t = Date.now();
      if (!s || m.seat === seat || s.kind !== "human") return fail(ws, "no such player");
      if (me.reported.has(s.token)) return sendTo(ws, { type: "reported", seat: m.seat }); // one line per reporter per player
      if (t - (me.reportAt ?? 0) < 10000) return fail(ws, "wait a few seconds before you report again");
      me.reportAt = t;
      me.reported.add(s.token);
      // ponytail: at most REPORTS_PER_MIN lines a minute for the whole server bounds the file and the journal; extra ones are dropped
      if (t - reportsFrom >= 60000) reportsFrom = t, reportsIn = 0;
      if (++reportsIn > REPORTS_PER_MIN) { if (reportsIn === REPORTS_PER_MIN + 1) console.log("report: over the limit, dropping until the minute ends"); return sendTo(ws, { type: "reported", seat: m.seat }); }
      const who = (x) => ({ name: x.name, lb: (x.pid && board.nameOf(x.pid)) || null });
      const line = JSON.stringify({ t, code: l.code, by: who(me), about: who(s), messages: s.said ?? [] });
      console.log("report:", line);
      if (reportsFile) mkdirSync(path.dirname(reportsFile), { recursive: true }), appendFileSync(reportsFile, line + "\n");
      sendTo(ws, { type: "reported", seat: m.seat });
    },
    start(ws, m, { l, seat }) {
      if (seat !== l.host && l.seats[l.host].ws) return fail(ws, "only the host can do that");
      if (l.phase !== "lobby") return fail(ws, "already started");
      if (l.seats.some((s) => s.kind === "open")) return fail(ws, "every seat must be a person or a bot");
      dealBots(l);
      startHand(l, l.scenario);
    },
    nextHand(ws, m, { l, seat }) {
      if (l.phase !== "handOver" && (l.phase !== "matchOver" || l.tutorial)) return fail(ws, "no next hand to start");
      l.ready.add(seat);
      if (!dealIfReady(l)) sendLobby(l);
    },
    leave(ws, m, { l, seat }) {
      ws.binding = null;
      if (l.seats[seat].ws !== ws) return;
      if (l.phase !== "lobby") return away(l, seat);
      walkAway(l, seat);
    },
    // spectate: watch a table by code, in any phase, seeing every hand. No seat, no token, no moves.
    spectate(ws, m) {
      const l = lobbies.get(m.code);
      if (!l || l.dead) return fail(ws, "no such lobby");
      unwatch(ws);
      ws.watching = l;
      // The name a watcher's messages go out under; optional, "Watcher" when missing or not allowed.
      const name = typeof m.name === "string" ? m.name.trim() : "";
      ws.watchName = name.length >= 1 && name.length <= 24 && !unsafeName(name) ? name : "Watcher";
      ws.watchPid = okPid(m.pid) ? m.pid : undefined; // the watcher's own emotes (Locker)
      l.watchers.add(ws);
      sendTo(ws, { type: "watching", code: l.code });
      sendLobby(l);
      if (l.phase === "hand") sendTo(ws, watchMsg(l));
      else if (l.lastOver) sendTo(ws, l.lastOver);
    },
    // forfeit: give the seat up for good, from any socket holding its token. Mid-match the seat
    // is disqualified (stackerbot plays it) and can no longer be rejoined; before the deal it opens.
    forfeit(ws, m) {
      const l = lobbies.get(m.code);
      const seat = l ? l.seats.findIndex((s) => s.kind === "human" && s.token === m.token) : -1;
      if (seat < 0) return sendTo(ws, { type: "forfeited", code: m.code }); // already gone: nothing to give up
      const old = l.seats[seat].ws;
      if (old) { old.binding = null; sendTo(old, { type: "rejoinFailed" }); }
      if (l.phase === "lobby") walkAway(l, seat);
      else { Object.assign(l.seats[seat], { token: null, dq: true }); away(l, seat); }
      sendTo(ws, { type: "forfeited", code: m.code });
    },
    move(ws, m, { l, seat }) {
      if (l.phase !== "hand") return fail(ws, "no hand in progress");
      if (l.game.state.turn !== seat || l.sweeping) return fail(ws, "not your turn");
      if (m.action !== PASS && !isCardList(m.action)) return fail(ws, "bad action");
      const key = wireKey(m.action === PASS ? PASS : [...m.action].sort((a, b) => a - b));
      const chosen = legalActions(l.game.state).find((a) => wireKey(wire(a)) === key);
      if (!chosen) return fail(ws, "illegal move");
      const step = tutorStep(l);
      if (step && wireKey(step.action) !== key) return fail(ws, "tutorial: play the highlighted cards");
      if (now() - (l.turnAt ?? now()) > SLOW_MS) troll(l, onSlow());
      scorePick(l, seat, chosen);
      play(l, chosen);
      drive(l).catch(log);
    },
  };

  // Moves played before a reviewed position, as a game record keeps them: { seat, action } with action
  // "pass" or card ids. Only the shape is checked; a history that does not lead to the scenario only
  // skews that asker's own numbers.
  // ponytail: shape check only; replay it against the scenario if rank ever feeds anything shared.
  const MAX_HISTORY = 500;
  const isHistory = (h, n) =>
    Array.isArray(h) && h.length <= MAX_HISTORY &&
    h.every((e) => e && Number.isInteger(e.seat) && e.seat >= 0 && e.seat < n &&
      (e.action === PASS || (Array.isArray(e.action) && e.action.length > 0 && e.action.every(Number.isInteger))));

  // rank is not tied to a lobby: score the legal moves of a scenario with one agent. history (optional)
  // is the moves before it, which a net needs to know which cards are gone; without it a net guesses.
  async function rank(ws, m) {
    if (typeof m.agent !== "string" || !Object.hasOwn(agents, m.agent)) return fail(ws, "unknown agent");
    let state;
    try {
      if (validateScenario(m.scenario).length) return fail(ws, "bad scenario");
      state = scenarioState(m.scenario);
    } catch {
      return fail(ws, "bad scenario");
    }
    const history = m.history ?? [];
    if (!isHistory(history, state.hands.length)) return fail(ws, "bad history");
    const agent = agents[m.agent];
    // A net scores only the table sizes it was trained on; elsewhere its numbers would mean nothing.
    if (typeof agent.rank !== "function" || !seatsAt(m.agent, state.hands.length)) return sendTo(ws, { type: "ranked", id: m.id, moves: null });
    const actions = legalActions(state);
    let moves;
    try {
      moves = await withTimeout(agent.rank(clone(observe(state, history, state.turn)), clone(actions)));
    } catch (error) {
      console.error(`rank ${m.agent}: ${error.message}`);
      return sendTo(ws, { type: "ranked", id: m.id, moves: null });
    }
    sendTo(ws, {
      type: "ranked",
      id: m.id,
      moves: moves.map((r) => ({ action: r.action === PASS || Array.isArray(r.action) ? r.action : wire(r.action), value: r.value })),
    });
  }

  // strength is not tied to a lobby: a freshly dealt hand's blind strength, 0-100 against the agent's
  // ruler of random hands. Scored with the ruler's own sample count so both are measured alike.
  // Scoring costs up to ~128 sidecar calls, on the same sidecar that plays live bots, so: answers are
  // cached (they are deterministic), one score runs at a time, at most STRENGTH_QUEUE wait, and a score
  // not finished STRENGTH_MS after it was asked for stops and answers null.
  // ponytail: one global queue, per-socket fairness if many people use it at once.
  const STRENGTH_QUEUE = 8;
  const STRENGTH_MS = 10_000;
  const strengthCache = new Map();
  let strengthTail = Promise.resolve();
  let strengthWaiting = 0;
  async function strength(ws, m) {
    if (typeof m.agent !== "string" || !Object.hasOwn(agents, m.agent)) return fail(ws, "unknown agent");
    if (!Number.isInteger(m.numPlayers) || !Object.hasOwn(CONFIGS, m.numPlayers)) return fail(ws, "bad hand");
    const config = CONFIGS[m.numPlayers];
    const deck = new Set(buildDeck(config.numDecks));
    const hand = m.hand;
    if (!Array.isArray(hand) || hand.length !== config.handSize || new Set(hand).size !== hand.length || !hand.every((c) => deck.has(c))) return fail(ws, "bad hand");
    const r = await scoreHand(m.agent, m.numPlayers, hand);
    sendTo(ws, { type: "strength", id: m.id, points: r?.points ?? null, score: r?.score ?? null });
  }
  // A valid hand's { points, score } against agentName's ruler, or null (no ruler, busy, timed out).
  async function scoreHand(agentName, numPlayers, hand) {
    const agent = agents[agentName];
    const ruler = rulers[`${agentName}-${numPlayers}p`];
    // A ruler built for another checkpoint would rank against the wrong net: show nothing instead.
    const model = models.find((e) => e.agent === agentName)?.model;
    if (typeof agent?.rank !== "function" || !seatsAt(agentName, numPlayers) || !ruler || (ruler.model && model && ruler.model !== model)) return null;
    const key = `${agentName}|${numPlayers}|${[...hand].sort((a, b) => a - b)}`;
    const points = await cachedNetJob(key, `strength ${agentName}`, async (deadline) => (await handStrength(agent, numPlayers, hand, { samples: ruler.samples, deadline })).points);
    return points === null ? null : { points, score: percentile(points, ruler.values) };
  }
  // job(deadline)'s answer, cached under key; it waits its turn in the strength queue, with the same
  // cap and deadline. Busy, failed or timed out: null. A key already being worked on shares that run, so
  // every browser at a table (and the deal-time warm-up) asking for the same seat queues one job, not one each.
  const netJobsRunning = new Map();
  function cachedNetJob(key, label, job) {
    if (strengthCache.has(key)) return Promise.resolve(strengthCache.get(key));
    if (!netJobsRunning.has(key)) netJobsRunning.set(key, runNetJob(key, label, job).finally(() => netJobsRunning.delete(key)));
    return netJobsRunning.get(key);
  }
  async function runNetJob(key, label, job) {
    if (strengthWaiting >= STRENGTH_QUEUE) return null;
    const deadline = Date.now() + STRENGTH_MS;
    strengthWaiting++;
    // The timer also covers a sidecar call that never returns, so a stall cannot jam the queue.
    let timer;
    const late = new Promise((_, reject) => (timer = setTimeout(() => reject(new Error(`${label} timed out`)), deadline - Date.now())));
    const run = Promise.race([strengthTail.then(() => job(deadline)), late]).finally(() => clearTimeout(timer));
    strengthTail = run.catch(() => {}).finally(() => strengthWaiting--);
    let value;
    try {
      value = await run;
    } catch (error) {
      console.error(`${label}: ${error.message}`);
      return null;
    }
    if (strengthCache.size >= 10_000) strengthCache.clear();
    strengthCache.set(key, value);
    return value;
  }

  // control: how much your play is expected to matter on a known deal, 0-100 against the control
  // model's ruler (server/control.js). 4 players only (the model's fit); needs the strength ruler too.
  async function control(ws, m) {
    if (typeof m.agent !== "string" || !Object.hasOwn(agents, m.agent)) return fail(ws, "unknown agent");
    const deck = new Set(buildDeck(1));
    const hands = m.hands;
    const ok = Array.isArray(hands) && hands.length === 4 && hands.every((h) => Array.isArray(h) && h.length === 13) && Number.isInteger(m.seat) && m.seat >= 0 && m.seat < 4;
    if (!ok || new Set(hands.flat()).size !== 52 || !hands.flat().every((c) => deck.has(c))) return fail(ws, "bad deal");
    const r = await controlScore(m.agent, hands, m.seat);
    sendTo(ws, { type: "control", id: m.id, prediction: r?.prediction ?? null, score: r?.score ?? null });
  }
  // A valid 4-player, 1-deck deal's control for seat: { prediction, score }, or null (no model, busy, timed out).
  async function controlScore(agentName, hands, seat) {
    if (!controlModel) return null;
    const strength = await scoreHand(agentName, 4, hands[seat]);
    if (!strength) return null;
    const sorted = hands.map((h) => [...h].sort((a, b) => a - b));
    const opp = await cachedNetJob(`control|${agentName}|${seat}|${sorted.join("/")}`, `control ${agentName}`, (deadline) => opponentQs(agents[agentName], sorted, seat, { deadline }));
    if (!opp) return null;
    const prediction = controlPrediction({ intercept: 1, strength_q: strength.points, ...handFacts(hands[seat]), ...opp }, controlModel);
    return { prediction, score: percentile(prediction, controlModel.ruler) };
  }

  // The oldest client (client/net.js CLIENT_VERSION) still let in. The iOS app carries its own copy of the client,
  // so raise this only after the newer app is live in the App Store (README, "Releasing the app").
  const MIN_CLIENT_VERSION = 1;
  // The leaderboard lists players with this many rated matches unless the browser asks for everyone (`all`).
  const BOARD_MIN_MATCHES = 5;
  const needsName = new Set(["create", "join", "rename"]);
  const BIO_MAX = 120;
  const CODE_RE = /^[A-Z0-9]{3,8}$/;
  wss.on("connection", (ws, req) => {
    // /ws?v=N. No v is a client from before versions existed, which is version 1.
    const v = Number(new URL(req.url, "http://x").searchParams.get("v") ?? 1);
    if (!(v >= MIN_CLIENT_VERSION)) { sendTo(ws, { type: "outdated", min: MIN_CLIENT_VERSION }); return ws.close(); }
    ws.binding = null;
    ws.on("pong", () => (ws.alive = true));
    const opened = Date.now();
    sendTo(ws, { type: "hello", agents: Object.keys(agents), models, build: BUILD, locker: true, season: board.season });
    ws.on("error", () => {});
    ws.on("close", (code) => {
      if (ws.binding) console.log(`ws closed: table ${ws.binding.l.code} seat ${ws.binding.seat}, code ${code}, after ${Math.round((Date.now() - opened) / 1000)}s`);
      unwatch(ws);
      forget(ws);
      const b = ws.binding;
      if (b && b.l.seats[b.seat].ws === ws) away(b.l, b.seat, false, true);
    });
    ws.on("message", async (data) => {
      try {
        board.roll(); // one comparison; the season turns on time, not at the next hourly tick
        stockCrates(dayOf(now())); // likewise: a dated item is in the crates from midnight
        recaps.build(board.finals);
        let m;
        try {
          m = JSON.parse(data.toString());
        } catch {
          return fail(ws, "bad JSON");
        }
        if (!m || typeof m !== "object" || typeof m.type !== "string") return fail(ws, "bad message");
        if (m.type === "ping") return sendTo(ws, { type: "pong" });
        // Ids the server makes: a bot's, a deleted account's. Nobody may act under one (a match as "bot:…" would move that bot's rating).
        if (typeof m.pid === "string" && /^(bot|deleted):/.test(m.pid)) return fail(ws, "bad pid");
        if (needsName.has(m.type)) {
          if (typeof m.name !== "string" || m.name.trim().length < 1 || m.name.length > 24) return fail(ws, "name must be 1 to 24 characters");
          m.name = m.name.trim();
          if (unsafeName(m.name)) return fail(ws, "that name isn't allowed");
          // pid: the browser's random leaderboard id. Optional; without one a player is never rated.
          if (m.pid !== undefined && (typeof m.pid !== "string" || m.pid.length < 8 || m.pid.length > 64)) return fail(ws, "bad pid");
        }
        if (m.type === "leaderboard") return sendTo(ws, { type: "leaderboard", ...seasonMsg(), rows: board.top(typeof m.pid === "string" ? m.pid : null, 100, m.all === true ? 0 : BOARD_MIN_MATCHES, locker.lookOf) });
        if (m.type === "player") {
          const id = typeof m.name === "string" && board.idOf(m.name), p = id && board.profile(id);
          // Their Locker, read-only (Player page): what they own and wear; never crates, fragments, pass or scene.
          const lk = p && !p.bot ? locker.get(id) : null;
          return sendTo(ws, { type: "player", ask: m.name, ...(p ? { ...p, locker: lk && { owned: lk.owned, look: lk.look, cards: lk.cards, bomb: lk.bomb, picked: lk.picked } } : { missing: true }) });
        }
        if (m.type === "profile") return typeof m.pid === "string" ? sendTo(ws, profileMsg(m.pid)) : fail(ws, "bad pid");
        // Stacked (PROTOCOL.md): your last season's recap by pid, or the one a shared link points at. Then its crate.
        if (m.type === "stacked") {
          if (!okPid(m.pid)) return fail(ws, "bad pid");
          const n = board.season - 1, hit = typeof m.code === "string" ? recaps.byCode(m.code) : { id: m.pid, recap: recaps.of(n, m.pid) };
          if (!hit?.recap) return sendTo(ws, { type: "stacked", recap: null });
          const { id, recap } = hit, mine = id === m.pid, { look, cards, bomb } = locker.get(id), key = stackedKey(recap.season);
          if (mine && recap.season === n && !locker.toldNotice(id, key)) locker.told(id, dayOf(now()), null, now(), key); // seen: no phone notice about it
          return sendTo(ws, { type: "stacked", mine, recap: { ...recapView(recap, mine, locker.lookOf), look, cards, bomb }, ...(mine && { code: recap.code, claimed: recap.season !== n || locker.giftDone(id, key) }) });
        }
        if (m.type === "claimStacked") {
          if (!okPid(m.pid)) return fail(ws, "bad pid");
          const n = board.season - 1, due = !!recaps.of(n, m.pid)?.crate && !locker.giftDone(m.pid, stackedKey(n));
          if (due) locker.grant(m.pid, "epic", now(), null, stackedKey(n));
          return sendTo(ws, { ...lockerMsg(m.pid), stacked: due });
        }
        // Referrals (PROTOCOL.md, "Locker"): a new player names who invited them; both get a Legendary crate.
        if (m.type === "refer") {
          if (typeof m.pid !== "string" || m.pid.length < 8 || m.pid.length > 64) return fail(ws, "bad pid");
          const typed = typeof m.name === "string" ? m.name.trim().toLowerCase() : "", promo = POST_CODE.test(typed);
          const by = promo ? "code:" + typed : typeof m.name === "string" && board.ownerOf(m.name);
          if (!by || by.startsWith("bot:")) return fail(ws, "no player goes by that name");
          if (by === m.pid) return fail(ws, "you can't invite yourself");
          if (locker.referredBy(m.pid) || board.profile(m.pid).played) return fail(ws, "invites are for new players");
          const paid = locker.refer(m.pid, by, promo ? 0 : REF_CAP, now()), name = promo ? "" : board.lastNameOf(by) ?? m.name.trim();
          sendTo(ws, { ...lockerMsg(m.pid), referred: true, gift: { title: "Welcome to Stacker", message: promo ? `Code ${typed.toUpperCase()} worked. Here's a Legendary crate.` : `${name} invited you. Here's a Legendary crate.`, crates: ["legendary"] } });
          if (paid && !online.has(by)) notify(by, { title: "You have a gift crate", body: "A new player joined with your link. Tap to open your Legendary crate.", data: { open: "#locker" } });
          if (paid) for (const s of online.get(by) ?? []) sendTo(s, { ...lockerMsg(by), gift: { title: "Your invite worked", message: "A new player joined with your link. Here's a Legendary crate.", crates: ["legendary"] } });
          return;
        }
        // Where a new player came from (?src= tag, "ios-app", "android-app" or "direct"); first touch only, no reply.
        if (m.type === "source") {
          if (typeof m.pid !== "string" || m.pid.length < 8 || m.pid.length > 64 || typeof m.src !== "string" || !/^[a-z0-9-]{1,32}$/.test(m.src)) return;
          if (sourced.has(m.pid) || board.profile(m.pid).played) return;
          sourced.add(m.pid);
          if (sourcesFile) mkdirSync(path.dirname(sourcesFile), { recursive: true }), appendFileSync(sourcesFile, JSON.stringify({ at: now(), pid: m.pid, src: m.src }) + "\n");
          return;
        }
        if (["trades", "tradeInv", "offerTrade", "answerTrade", "cancelTrade"].includes(m.type)) return tradeMessage(ws, m);
        // Locker (PROTOCOL.md, "Locker"): your crates, unlocks, fragments, pass and look; open a crate; unlock a missing item
        // with fragments; claim a pass tier; wear a look.
        if (m.type === "locker" || m.type === "openCrate" || m.type === "craft" || m.type === "claimTier" || m.type === "setLook") {
          if (typeof m.pid !== "string" || m.pid.length < 8 || m.pid.length > 64) return fail(ws, "bad pid");
          const season = seasonOf(now());
          const reply = (extra = {}) => sendTo(ws, { ...lockerMsg(m.pid), ...extra });
          if (m.type === "openCrate") {
            const r = locker.open(m.pid, m.tier, crateRandom, now());
            if (r.error) return fail(ws, r.error);
            const seed = Math.floor(Math.random() * 2 ** 32); // the reel's filler and stop, the same on every screen
            const opened = { tier: m.tier, items: r.items, frags: r.frags, seed };
            if (!WATCHED.has(m.tier) || !crateWatchMs || !r.items.length) return reply({ opened });
            // Epic and Legendary: written already; everyone else online hears of it now and sees the spin with the
            // opener once the window to tap Watch is up.
            const id = ++crateWatchId, others = () => [...online].filter(([pid]) => pid !== m.pid).flatMap(([, set]) => [...set]);
            const from = board.lastNameOf(m.pid) ?? "Someone", look = locker.get(m.pid, season).look;
            for (const w of others()) sendTo(w, { type: "crateWatch", id, from, look, tier: m.tier, in: crateWatchMs });
            const t = setTimeout(() => {
              if (closed) return;
              reply({ opened });
              for (const w of others()) sendTo(w, { type: "crateSpin", id, tier: m.tier, item: r.items[0], frags: r.frags, seed });
            }, crateWatchMs);
            t.unref?.();
            return;
          }
          if (m.type === "craft") {
            const r = locker.craft(m.pid, m.item, now());
            return r.error ? fail(ws, r.error) : reply({ crafted: r.item });
          }
          if (m.type === "claimTier") {
            const r = locker.claim(m.pid, season, m.tier, now());
            return r.error ? fail(ws, r.error) : reply({ claimed: { tier: m.tier, ...r } });
          }
          if (m.type === "setLook") {
            if ((m.look != null && (typeof m.look !== "object" || JSON.stringify(m.look).length > 2000)) || (m.cards != null && (typeof m.cards !== "object" || JSON.stringify(m.cards).length > 500)) || (m.bg != null && typeof m.bg !== "string") || (m.bomb != null && typeof m.bomb !== "string")) return fail(ws, "bad look");
            locker.setLook(m.pid, m.look, m.cards, m.bg, m.bomb);
            // Tables this person sits at show the new look now.
            showLook(m.pid);
          }
          // The day's first locker ask (any page load does one) brings that day's daily crate, quality by DROP_ODDS.
          const extra = {};
          if (m.type === "locker" && !locker.dailyDone(m.pid, dayOf(now()))) {
            extra.daily = rollDrop(crateRandom);
            locker.grant(m.pid, extra.daily, now(), dayOf(now()));
          }
          // The gift, once per player code.
          if (m.type === "locker" && gift && !locker.giftDone(m.pid, gift.key)) {
            for (const tier of gift.crates) locker.grant(m.pid, tier, now(), null, gift.key);
            extra.gift = { title: gift.title, message: gift.message, crates: gift.crates };
          }
          // Pass rewards reached last season and never claimed: they go in by themselves, told in the same popup as a gift.
          const rest = m.type === "locker" && !extra.gift && locker.claimRest(m.pid, season, now());
          if (rest) {
            const names = rest.items.map((id) => ITEMS.get(id).name), n = rest.crates.length;
            if (n) names.push(n === 1 ? "a crate" : `${n} crates`);
            const got = names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names.at(-1)}` : names[0] ?? "fragments";
            extra.gift = { title: `Your Season ${seasonNo(season) - 1} rewards`, message: `You left some on the Stacker Pass, so we added them: ${got}.`, crates: rest.crates };
          }
          // keepsake: one or a list; a reply carries at most one chest, the next comes on the next ask.
          const named = m.type === "locker" && board.nameOf(m.pid)?.trim().toLowerCase();
          for (const k of [keepsake ?? []].flat())
            if (named && !extra.chest && k.name === named && locker.keepsake(m.pid, k.key, k.items, now())) extra.chest = { title: k.title, message: k.message, tier: k.tier, items: k.items };
          return reply(extra);
        }
        // Profile edits: your season name (once a season) and your personal table code. Both answer with the fresh profile.
        if (m.type === "rename") {
          if (typeof m.pid !== "string") return fail(ws, "bad pid");
          if (board.nameOf(m.pid)) return fail(ws, "your name is locked until next season");
          if (POST_CODE.test(m.name.toLowerCase()) || !board.claim(m.name, m.pid)) return fail(ws, "that name is taken");
          return sendTo(ws, profileMsg(m.pid));
        }
        // A short bio on your profile, seen by anyone who opens it. "" clears it. Masked like a typed table message.
        if (m.type === "setBio") {
          if (typeof m.pid !== "string" || m.pid.length < 8 || m.pid.length > 64) return fail(ws, "bad pid");
          const bio = typeof m.bio === "string" ? m.bio.trim() : null;
          if (bio === null || /[\p{Cc}\p{Zl}\p{Zp}\u200E\u200F\u061C\u202A-\u202E\u2066-\u2069]/u.test(bio)) return fail(ws, "a bio is one line of plain text");
          if ([...bio].length > BIO_MAX) return fail(ws, `a bio is at most ${BIO_MAX} characters`);
          board.setBio(m.pid, bio && maskText(bio));
          return sendTo(ws, profileMsg(m.pid));
        }
        if (m.type === "setCode") {
          if (typeof m.pid !== "string" || m.pid.length < 8 || m.pid.length > 64) return fail(ws, "bad pid");
          const code = typeof m.code === "string" ? m.code.trim().toUpperCase() : "";
          if (!CODE_RE.test(code)) return fail(ws, "table code must be 3 to 8 letters or digits");
          if (unsafeName(code)) return fail(ws, "that table code isn't allowed");
          if (!board.setCode(m.pid, code)) return fail(ws, "that table code is taken");
          return sendTo(ws, profileMsg(m.pid));
        }
        if (["friends", "addFriend", "dropFriend", "invite", "pushToken"].includes(m.type)) return friendMessage(ws, m);
        if (m.type === "rank") return await rank(ws, m);
        if (m.type === "strength") return await strength(ws, m);
        if (m.type === "control") return await control(ws, m);
        // Past games: your recent matches (by pid), or one match by id or table code. pid only marks your seat.
        const pidOf = typeof m.pid === "string" ? m.pid : null;
        if (m.type === "games") return pidOf ? sendTo(ws, { type: "games", list: games.mine(pidOf) }) : fail(ws, "bad pid");
        if (m.type === "game") {
          const id = typeof m.id === "string" ? m.id : null;
          const code = typeof m.code === "string" ? m.code.trim().toUpperCase() : null;
          return sendTo(ws, { type: "game", code, match: id || code ? games.get({ id, code }, pidOf) : null });
        }
        // peek: the public lobby message for a code, without joining; null if there is no such table.
        if (m.type === "peek") {
          const l = typeof m.code === "string" ? lobbies.get(m.code.toUpperCase()) : undefined;
          const live = l && !l.dead;
          // held: whether the seat this browser saved is still kept for them. Once the match is over, that takes having said ready.
          const saved = live ? l.seats.findIndex((s) => s.kind === "human" && s.token === m.token) : -1;
          return sendTo(ws, { type: "peek", code: m.code, lobby: live ? lobbyMsg(l) : null, yours: live ? seatOf(l, m.pid) : -1,
            ...(typeof m.token === "string" ? { held: saved >= 0 && (l.phase !== "matchOver" || l.ready.has(saved)) } : {}) });
        }
        if (!Object.hasOwn(handlers, m.type)) return fail(ws, "unknown message type");
        if (m.type === "forfeit") {
          if (typeof m.code !== "string" || typeof m.token !== "string") return fail(ws, "code (and token) required");
          return handlers.forfeit(ws, { ...m, code: m.code.toUpperCase() });
        }
        if (m.type === "leave" && ws.watching) return unwatch(ws);
        if (m.type === "create" || m.type === "join" || m.type === "rejoin" || m.type === "spectate") {
          if (ws.binding) return fail(ws, "already in a lobby");
          if (typeof m.code === "string" && m.type === "spectate") return handlers.spectate(ws, { code: m.code.toUpperCase(), name: m.name, pid: m.pid });
          if (m.type === "spectate") return fail(ws, "code required");
          unwatch(ws);
          if (m.type !== "create" && (typeof m.code !== "string" || (m.type === "rejoin" && typeof m.token !== "string")))
            return fail(ws, "code (and token) required");
          if (m.type !== "create") m.code = m.code.toUpperCase();
          return handlers[m.type](ws, m);
        }
        // A watcher may emote too (no seat: it goes out with seat null and its name). Typing isn't shown for watchers.
        if (ws.watching && m.type === "emote") return watcherEmote(ws, m);
        if (ws.watching && m.type === "typing") return;
        if (!ws.binding) return fail(ws, "not in a lobby");
        handlers[m.type](ws, m, ws.binding);
      } catch (e) {
        log(e);
        fail(ws, "server error");
      }
    });
  });

  await new Promise((resolve, reject) => {
    http.once("error", reject);
    http.listen(port, resolve);
  });
  return {
    port: http.address().port,
    remindCrates, // the hourly check, for tests
    close() {
      closed = true;
      recaps.close();
      clearInterval(seasonTimer);
      clearInterval(heartbeat);
      for (const l of lobbies.values()) (l.dead = true), clearTimeout(l.idleTimer), clearTimeout(l.clockTimer);
      wss.clients.forEach((c) => c.terminate());
      return new Promise((r) => (wss.close(), http.close(() => r()), http.closeAllConnections?.()));
    },
  };
}

// Run as main: `node web/server` or `node web/server/index.js`.
const entry = process.argv[1] && realpathSync(process.argv[1]);
if (entry === fileURLToPath(import.meta.url) || entry === path.dirname(fileURLToPath(import.meta.url))) {
  // The live site offers only the served nets; the scripted bots (engine/agents.js) stay for tests.
  const models = readModels();
  const agents = netAgentsFromManifest(models, path.resolve(WEB, ".."));
  const { port } = await startServer({ port: Number(process.env.PORT) || 8080, agents, models, gift: GIFT, notice: NOTICE, keepsake: KEEPSAKES });
  console.log(`Big Two server listening on http://localhost:${port}`);
}
