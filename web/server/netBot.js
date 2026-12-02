// The server's side of the net bot (stage plan `dashboard`, pieces 3 and 5). A net seat's move is
// chosen by a Python sidecar (web/net/net_bot.py); this file turns a position into the message the
// sidecar reads, and runs the sidecar as an agent. Plays travel as card ids only (decision log
// 2026-12-01): Python re-derives each pattern itself, so a JS pattern object never crosses the
// boundary.
//
// The agent never plays a fallback move itself. When the sidecar cannot answer (error reply, dead
// process, restart not yet allowed), act() rejects at once and the server plays its own fallback,
// the first legal action. Rejecting at once matters: a promise left waiting would hold the table
// for the server's 60 s agent timeout.

import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import { createInterface } from "node:readline";

import { PASS } from "../engine/game.js";

// A forced turn has one legal action; the agent plays it without asking the sidecar.
const FORCED_ACTIONS = 1;
// After a start, the next start waits at least this long. A sidecar that can never start (net
// refused, file missing) would otherwise be started again, about 1 s each, on every net move.
const DEFAULT_RESTART_DELAY_MS = 10_000;
// Where the sidecar and its Python live, relative to the repo root. The same layout holds on the
// laptop and on the droplet (/opt/stackerbot), so web/models.json names one path for both.
const NET_DIR = path.join("web", "net");
const VENV_PYTHON = path.join(NET_DIR, ".venv", "bin", "python");
const SIDECAR_SCRIPT = "net_bot.py";
const PYTHON_SOURCE = "src";

// One action in wire form (web/PROTOCOL.md): "pass", or the play's card ids, which the engine
// keeps lowest first.
export function wireAction(action) {
  if (action === PASS) {
    return PASS;
  }
  return action.cards;
}

/**
 * Builds the sidecar message for one decision.
 * observation: what observe() in engine/game.js returns for the seat to act, given the server's
 * game history, whose entries are already { seat, action } in wire form (server/index.js play()).
 * actions: legalActions(state), in the engine's order; the sidecar answers with an index into it.
 * Returns { observation, actions }: the observation's fields unchanged except that the table is
 * its card ids, and the actions as a list of wire actions.
 */
export function sidecarMessage(observation, actions) {
  // An empty table stays null; a play on the table becomes its card ids.
  let table = null;
  if (observation.table !== null) {
    table = wireAction(observation.table);
  }

  const wireActions = [];
  for (const action of actions) {
    wireActions.push(wireAction(action));
  }

  return {
    observation: { ...observation, table },
    actions: wireActions,
  };
}

/**
 * Runs a net sidecar as an agent for the server (engine/agents.js interface).
 * name: the agent's name. command, args, cwd, env: how to start the sidecar process, e.g. the venv's
 * python with ["net_bot.py", "<model .onnx>"]. restartDelayMs: least time between two starts.
 * Returns { name, act, rank, close }. act(observation, actions) resolves with one of actions, or rejects
 * at once when the sidecar cannot answer. close() stops the sidecar for good.
 * The sidecar starts on the first act that needs it, and again after it dies (lazy restart).
 */
export function startNetBot({ name, command, args, cwd, env, restartDelayMs = DEFAULT_RESTART_DELAY_MS }) {
  let sidecar = null;
  let lastStartMs = null;
  let closed = false;
  let nextId = 0;
  // Requests sent and not yet answered: id -> { resolve, reject, actions, rank }.
  const pending = new Map();

  // Ends every waiting request with an error, so each of those moves falls back now.
  function rejectAll(reason) {
    for (const request of pending.values()) {
      request.reject(new Error(reason));
    }
    pending.clear();
  }

  // One reply line from the sidecar: {id, index} or {id, error}. A line that matches no waiting
  // request (null id, or an id already given up) is logged and dropped.
  function onReply(line) {
    let reply;
    try {
      reply = JSON.parse(line);
    } catch {
      console.error(`net bot ${name}: unreadable reply: ${line}`);
      return;
    }
    const request = pending.get(reply.id);
    if (request === undefined) {
      console.error(`net bot ${name}: reply to no waiting request: ${line}`);
      return;
    }
    pending.delete(reply.id);

    if (reply.error !== undefined) {
      request.reject(new Error(`sidecar: ${reply.error}`));
    } else if (request.rank) {
      if (!Array.isArray(reply.q) || reply.q.length !== request.actions.length) {
        request.reject(new Error(`sidecar q missing or wrong length: ${line}`));
        return;
      }
      // Best first; on equal Q the lower row first, as the sidecar's argmax picks.
      const ranked = request.actions.map((action, i) => ({ action, value: reply.q[i], i }));
      ranked.sort((a, b) => b.value - a.value || a.i - b.i);
      request.resolve(ranked.map(({ action, value }) => ({ action, value })));
    } else if (Number.isInteger(reply.index) && reply.index >= 0 && reply.index < request.actions.length) {
      request.resolve(request.actions[reply.index]);
    } else {
      request.reject(new Error(`sidecar index out of range: ${line}`));
    }
  }

  // Starts the sidecar. Its stderr goes straight to the server's log (journalctl); its stdout is
  // read one reply per line.
  function start() {
    lastStartMs = Date.now();
    const child = spawn(command, args, { cwd, env, stdio: ["pipe", "pipe", "inherit"] });

    // Writing to a sidecar that has just died raises EPIPE on stdin. Without a handler Node treats
    // it as uncaught and the whole server crashes; the exit handler below does the real cleanup.
    child.stdin.on("error", () => {});

    createInterface({ input: child.stdout }).on("line", onReply);

    // The process ended, or never started (e.g. the command does not exist). Either way the
    // requests still waiting can never be answered.
    let ended = false;
    const onEnd = (description) => {
      if (ended) {
        return;
      }
      ended = true;
      const lost = pending.size;
      rejectAll(`sidecar ${description}`);
      if (sidecar === child) {
        sidecar = null;
      }
      if (!closed) {
        console.error(`net bot ${name}: sidecar ${description}; ${lost} moves fell back`);
      }
    };
    child.on("exit", (code, signal) => onEnd(`exited (code ${code}, signal ${signal})`));
    child.on("error", (error) => onEnd(`failed to start: ${error.message}`));
    return child;
  }

  // The running sidecar, started now if none is running and the restart wait has passed; null
  // if the agent is closed or the wait has not passed.
  function running() {
    if (closed) {
      return null;
    }
    if (sidecar !== null) {
      return sidecar;
    }
    if (lastStartMs !== null && Date.now() - lastStartMs < restartDelayMs) {
      return null;
    }
    sidecar = start();
    return sidecar;
  }

  // Sends one request; resolves with the move, or with the ranked list when rank is true.
  function ask(observation, actions, rank) {
    const child = running();
    if (child === null) {
      return Promise.reject(new Error(`net bot ${name}: no sidecar running`));
    }

    // Send the request under a fresh id; the reply handler finds it by that id.
    const id = nextId;
    nextId += 1;
    const answered = new Promise((resolve, reject) => {
      pending.set(id, { resolve, reject, actions, rank });
    });
    child.stdin.write(JSON.stringify({ id, ...sidecarMessage(observation, actions), ...(rank && { rank: true }) }) + "\n");
    return answered;
  }

  function act(observation, actions) {
    if (actions.length === FORCED_ACTIONS) {
      return actions[0];
    }
    return ask(observation, actions, false);
  }

  // rank(observation, actions): every action with its Q, best first (engine/agents.js interface).
  function rank(observation, actions) {
    return ask(observation, actions, true);
  }

  // Stops the sidecar for good: no more restarts, nothing left waiting.
  function close() {
    closed = true;
    rejectAll("net bot closed");
    if (sidecar !== null) {
      sidecar.kill();
      sidecar = null;
    }
  }

  return { name, act, rank, close };
}

/**
 * Builds the site's net agents from web/models.json (stage plan `dashboard`, piece 6).
 * models: the parsed manifest, a list of { agent, label, numPlayers, model }; model is the .onnx
 * path relative to repoRoot. repoRoot: the folder holding web/, src/ and runs/.
 * Returns { agentName: agent }. An entry whose .onnx or venv python is missing is skipped with one
 * log line, so a checkout without the file shows no bot that would fall back on every move.
 */
export function netAgentsFromManifest(models, repoRoot) {
  const python = path.join(repoRoot, VENV_PYTHON);
  const agents = {};
  for (const entry of models) {
    const modelPath = path.join(repoRoot, entry.model);
    if (!existsSync(modelPath) || !existsSync(python)) {
      console.error(`net bot ${entry.agent}: skipped, ${modelPath} or ${python} is missing`);
      continue;
    }
    // net_bot.py imports the stacker package from src/ and the adapter from its own folder.
    agents[entry.agent] = startNetBot({
      name: entry.agent,
      command: python,
      args: [SIDECAR_SCRIPT, modelPath],
      cwd: path.join(repoRoot, NET_DIR),
      env: { ...process.env, PYTHONPATH: path.join(repoRoot, PYTHON_SOURCE) },
    });
  }
  return agents;
}
