// Game server: static files + WebSocket lobbies. Contract: web/PROTOCOL.md.
// The server is the only authority; every client message is validated; hidden hands stay hidden.

import { randomUUID } from "node:crypto";
import { readFileSync, realpathSync } from "node:fs";
import { readFile, stat } from "node:fs/promises";
import { createServer } from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { WebSocketServer } from "ws";

import { AGENTS } from "../engine/agents.js";
import { CONFIGS } from "../engine/cards.js";
import { PASS, applyAction, legalActions, newHand, observe, points } from "../engine/game.js";
import { scenarioState, validateScenario } from "../engine/scenario.js";

const WEB = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const ROOTS = { client: path.join(WEB, "client"), engine: path.join(WEB, "engine") };
const TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".ico": "image/x-icon",
  ".txt": "text/plain; charset=utf-8",
};
const CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ";
const IDLE_LOBBY_MS = 30 * 60 * 1000;

const wire = (action) => (action === PASS ? PASS : action.cards);
const wireKey = (w) => (w === PASS ? PASS : w.join(","));
const clone = (x) => JSON.parse(JSON.stringify(x));
const isCardList = (a) => Array.isArray(a) && a.length > 0 && a.length <= 104 && a.every((c) => Number.isInteger(c) && c >= 0);

// ---- static files ----
async function serveStatic(req, res) {
  const send = (code, body = "", type = "text/plain; charset=utf-8") => {
    res.writeHead(code, { "content-type": type, "x-content-type-options": "nosniff" });
    res.end(req.method === "HEAD" ? undefined : body);
  };
  if (req.method !== "GET" && req.method !== "HEAD") return send(405, "method not allowed");
  let pathname;
  try {
    pathname = decodeURIComponent(new URL(req.url, "http://x").pathname);
  } catch {
    return send(400, "bad path");
  }
  if (pathname.includes("\0")) return send(400, "bad path");
  let root = ROOTS.client;
  let rel = pathname === "/" ? "/index.html" : pathname;
  if (rel === "/models.json") [root, rel] = [WEB, "/models.json"];
  else if (rel.startsWith("/engine/")) [root, rel] = [ROOTS.engine, rel.slice("/engine".length)];
  const file = path.resolve(root, "." + rel);
  if (!file.startsWith(root + path.sep)) return send(403, "forbidden");
  try {
    if (!(await stat(file)).isFile()) return send(404, "not found");
    return send(200, await readFile(file), TYPES[path.extname(file)] ?? "application/octet-stream");
  } catch {
    return send(404, "not found");
  }
}

// ---- server ----
const MAX_LOBBIES = 500;
// An agent that never answers must not freeze a lobby: after this long the bot plays its first
// legal action (and a rank query answers "no list").
const AGENT_TIMEOUT_MS = 60_000;
const withTimeout = (promise) => {
  let timer;
  const timeout = new Promise((_, reject) => (timer = setTimeout(() => reject(new Error("agent timed out")), AGENT_TIMEOUT_MS)));
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
};

export async function startServer({ port = 0, agents = AGENTS, random = Math.random, botDelayMs = 400 } = {}) {
  const lobbies = new Map();
  let closed = false;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const log = (e) => console.error("server error:", e);

  let models = [];
  try {
    models = JSON.parse(readFileSync(path.join(WEB, "models.json"), "utf8"));
  } catch {}

  const http = createServer((req, res) => serveStatic(req, res).catch((e) => (log(e), res.destroy())));
  const wss = new WebSocketServer({ server: http, path: "/ws", maxPayload: 256 * 1024 });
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
    numDecks: CONFIGS[l.numPlayers].numDecks,
    target: l.target,
    host: 0,
    seats: l.seats.map((s) => ({ kind: s.kind, name: s.name, connected: s.kind === "bot" ? true : s.kind === "human" && !!s.ws })),
    scores: [...l.scores],
    handNumber: l.handNumber,
  });
  const broadcast = (l, msg) => l.seats.forEach((s) => s.kind === "human" && sendTo(s.ws, msg));
  const sendLobby = (l) => broadcast(l, lobbyMsg(l));

  const stateMsg = (l, seat) => {
    const g = l.game;
    const obs = clone(observe(g.state, g.history, seat));
    // The opening card sits in the leader's hand; only the seat that must play it is told.
    if (seat !== g.state.turn) obs.openingCard = null;
    return { type: "state", ...obs, turn: g.state.turn, thinking: l.thinking };
  };
  const sendState = (l, seat) => {
    const s = l.seats[seat];
    if (s.kind === "human") sendTo(s.ws, stateMsg(l, seat));
  };
  const sendStates = (l) => l.seats.forEach((_, seat) => sendState(l, seat));

  // ---- hand flow ----
  function startHand(l, scenario) {
    const state = scenario ? scenarioState(scenario) : newHand(l.numPlayers, random);
    l.handNumber++;
    l.phase = "hand";
    l.thinking = null;
    l.lastOver = null;
    l.game = {
      state,
      history: [],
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
    sendLobby(l);
    sendStates(l);
    drive(l).catch(log);
  }

  function play(l, action) {
    const g = l.game;
    const entry = { seat: g.state.turn, action: wire(action) };
    applyAction(g.state, action);
    g.history.push(entry);
    g.record.history.push(entry);
    if (g.state.turn !== null) return sendStates(l);
    const pts = points(g.state);
    pts.forEach((p, i) => (l.scores[i] += p));
    const top = Math.max(...l.scores);
    const leaders = l.scores.flatMap((s, i) => (s === top ? [i] : []));
    const matchWinner = top >= l.target && leaders.length === 1 ? leaders[0] : null;
    l.phase = matchWinner === null ? "handOver" : "matchOver";
    l.lastOver = { type: "handOver", record: clone(g.record), points: pts, scores: [...l.scores], matchWinner };
    sendLobby(l);
    broadcast(l, l.lastOver);
  }

  // Runs bot seats until a human is to act (or the hand ends). One loop per lobby; never blocks others.
  async function drive(l) {
    if (l.driving) return;
    l.driving = true;
    try {
      while (!closed && !l.dead && l.phase === "hand" && l.game.state.turn !== null) {
        const g = l.game;
        const seat = g.state.turn;
        const bot = l.seats[seat];
        if (bot.kind !== "bot") break;
        l.thinking = seat;
        sendStates(l);
        await sleep(botDelayMs);
        const actions = legalActions(g.state);
        let chosen = actions[0];
        try {
          const obs = clone(observe(g.state, g.history, seat));
          const answer = await withTimeout(agents[bot.agent].act(obs, clone(actions), random));
          const key = answer === PASS || answer?.cards ? wireKey(wire(answer)) : null;
          chosen = actions.find((a) => wireKey(wire(a)) === key) ?? chosen;
        } catch {}
        if (closed || l.dead || l.game !== g) break;
        l.thinking = null;
        play(l, chosen);
      }
    } finally {
      l.driving = false;
    }
  }

  // ---- per-socket handlers ----
  function attach(ws, l, seat) {
    // A reclaimed seat drops its old socket's claim.
    const old = l.seats[seat].ws;
    if (old && old !== ws) old.binding = null;
    l.seats[seat].ws = ws;
    ws.binding = { l, seat };
    clearTimeout(l.idleTimer);
    sendTo(ws, { type: "joined", code: l.code, token: l.seats[seat].token, seat });
  }

  function newLobby(numPlayers, target) {
    let code;
    do code = Array.from({ length: 4 }, () => CODE_ALPHABET[Math.floor(Math.random() * CODE_ALPHABET.length)]).join("");
    while (lobbies.has(code));
    const l = {
      code,
      numPlayers,
      target,
      phase: "lobby",
      handNumber: 0,
      scores: Array(numPlayers).fill(0),
      seats: Array.from({ length: numPlayers }, () => ({ kind: "open", name: "", ws: null })),
      scenario: null,
      thinking: null,
      driving: false,
      dead: false,
      game: null,
      lastOver: null,
    };
    lobbies.set(code, l);
    return l;
  }

  const takeHuman = (s, name) => Object.assign(s, { kind: "human", name, token: randomUUID(), agent: null });

  const handlers = {
    create(ws, m) {
      let { numPlayers, target = 6, scenario } = m;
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
      if (!Number.isInteger(target) || target < 1 || target > 1000) return fail(ws, "target must be a whole number from 1 to 1000");
      // Bounds memory and keeps free lobby codes plentiful.
      if (lobbies.size >= MAX_LOBBIES) return fail(ws, "server full, try again later");
      const l = newLobby(numPlayers, target);
      l.scenario = scenario ?? null;
      takeHuman(l.seats[0], m.name);
      attach(ws, l, 0);
      sendLobby(l);
    },
    join(ws, m) {
      const l = lobbies.get(m.code);
      if (!l) return fail(ws, "no such lobby");
      if (l.phase !== "lobby") return fail(ws, "the game has already started");
      const seat = l.seats.findIndex((s) => s.kind === "open");
      if (seat < 0) return fail(ws, "lobby is full");
      takeHuman(l.seats[seat], m.name);
      attach(ws, l, seat);
      sendLobby(l);
    },
    rejoin(ws, m) {
      const l = lobbies.get(m.code);
      const seat = l ? l.seats.findIndex((s) => s.kind === "human" && s.token === m.token) : -1;
      if (seat < 0) return fail(ws, "unknown lobby or token");
      attach(ws, l, seat);
      sendLobby(l);
      if (l.phase === "hand") sendState(l, seat);
      else if (l.lastOver) sendTo(ws, l.lastOver);
    },
    setSeat(ws, m, { l, seat }) {
      if (seat !== 0) return fail(ws, "only the host can do that");
      if (l.phase !== "lobby") return fail(ws, "seats can only change in the lobby");
      if (!Number.isInteger(m.seat) || m.seat < 1 || m.seat >= l.numPlayers) return fail(ws, "bad seat");
      const target = l.seats[m.seat];
      // A person who is connected keeps the seat; a seat whose person left can be reassigned.
      if (target.kind === "human" && target.ws) return fail(ws, "that seat is taken by a person");
      target.token = null;
      if (m.agent === null) Object.assign(target, { kind: "open", name: "", agent: null });
      else if (typeof m.agent === "string" && Object.hasOwn(agents, m.agent))
        Object.assign(target, { kind: "bot", name: `${m.agent} ${m.seat + 1}`, agent: m.agent });
      else return fail(ws, "unknown agent");
      sendLobby(l);
    },
    start(ws, m, { l, seat }) {
      if (seat !== 0) return fail(ws, "only the host can do that");
      if (l.phase !== "lobby") return fail(ws, "already started");
      if (l.seats.some((s) => s.kind === "open")) return fail(ws, "every seat must be a person or a bot");
      startHand(l, l.scenario);
    },
    nextHand(ws, m, { l, seat }) {
      if (seat !== 0) return fail(ws, "only the host can do that");
      if (l.phase !== "handOver") return fail(ws, "no next hand to start");
      startHand(l, null);
    },
    move(ws, m, { l, seat }) {
      if (l.phase !== "hand") return fail(ws, "no hand in progress");
      if (l.game.state.turn !== seat) return fail(ws, "not your turn");
      if (m.action !== PASS && !isCardList(m.action)) return fail(ws, "bad action");
      const key = wireKey(m.action === PASS ? PASS : [...m.action].sort((a, b) => a - b));
      const chosen = legalActions(l.game.state).find((a) => wireKey(wire(a)) === key);
      if (!chosen) return fail(ws, "illegal move");
      play(l, chosen);
      drive(l).catch(log);
    },
  };

  // rank is not tied to a lobby: score the legal moves of a scenario with one agent.
  async function rank(ws, m) {
    if (typeof m.agent !== "string" || !Object.hasOwn(agents, m.agent)) return fail(ws, "unknown agent");
    let state;
    try {
      if (validateScenario(m.scenario).length) return fail(ws, "bad scenario");
      state = scenarioState(m.scenario);
    } catch {
      return fail(ws, "bad scenario");
    }
    const agent = agents[m.agent];
    if (typeof agent.rank !== "function") return sendTo(ws, { type: "ranked", id: m.id, moves: null });
    const actions = legalActions(state);
    let moves;
    try {
      moves = await withTimeout(agent.rank(clone(observe(state, [], state.turn)), clone(actions)));
    } catch {
      return sendTo(ws, { type: "ranked", id: m.id, moves: null });
    }
    sendTo(ws, {
      type: "ranked",
      id: m.id,
      moves: moves.map((r) => ({ action: r.action === PASS || Array.isArray(r.action) ? r.action : wire(r.action), value: r.value })),
    });
  }

  const needsName = new Set(["create", "join"]);
  wss.on("connection", (ws) => {
    ws.binding = null;
    sendTo(ws, { type: "hello", agents: Object.keys(agents), models });
    ws.on("error", () => {});
    ws.on("close", () => {
      const b = ws.binding;
      if (!b || b.l.seats[b.seat].ws !== ws) return;
      const { l } = b;
      l.seats[b.seat].ws = null;
      sendLobby(l);
      if (!l.seats.some((s) => s.ws)) {
        // ponytail: idle lobbies are dropped after 30 min with nobody connected; persist if restarts matter
        l.idleTimer = setTimeout(() => ((l.dead = true), lobbies.delete(l.code)), IDLE_LOBBY_MS);
        l.idleTimer.unref();
      }
    });
    ws.on("message", async (data) => {
      try {
        let m;
        try {
          m = JSON.parse(data.toString());
        } catch {
          return fail(ws, "bad JSON");
        }
        if (!m || typeof m !== "object" || typeof m.type !== "string") return fail(ws, "bad message");
        if (needsName.has(m.type)) {
          if (typeof m.name !== "string" || m.name.trim().length < 1 || m.name.length > 24) return fail(ws, "name must be 1 to 24 characters");
          m.name = m.name.trim();
        }
        if (m.type === "rank") return await rank(ws, m);
        if (!Object.hasOwn(handlers, m.type)) return fail(ws, "unknown message type");
        if (m.type === "create" || m.type === "join" || m.type === "rejoin") {
          if (ws.binding) return fail(ws, "already in a lobby");
          if (m.type !== "create" && (typeof m.code !== "string" || (m.type === "rejoin" && typeof m.token !== "string")))
            return fail(ws, "code (and token) required");
          if (m.type !== "create") m.code = m.code.toUpperCase();
          return handlers[m.type](ws, m);
        }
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
    close() {
      closed = true;
      for (const l of lobbies.values()) (l.dead = true), clearTimeout(l.idleTimer);
      wss.clients.forEach((c) => c.terminate());
      return new Promise((r) => (wss.close(), http.close(() => r()), http.closeAllConnections?.()));
    },
  };
}

// Run as main: `node web/server` or `node web/server/index.js`.
const entry = process.argv[1] && realpathSync(process.argv[1]);
if (entry === fileURLToPath(import.meta.url) || entry === path.dirname(fileURLToPath(import.meta.url))) {
  const { port } = await startServer({ port: Number(process.env.PORT) || 8080 });
  console.log(`Big Two server listening on http://localhost:${port}`);
}
