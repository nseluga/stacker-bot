// The only file that opens the WebSocket. Reconnects with backoff and rejoins the seat this tab holds.

// The seat ({code, token, name}) lives in localStorage so any tab can offer "Rejoin". Only the tab
// that holds it (sessionStorage "live") rejoins on its own after a dropped connection.
// Where the server is. A browser tab talks to the host that served it. The apps' pages are bundled
// (capacitor://localhost on iOS, https://localhost on Android), so they talk to the live site. app/sync.sh rewrites SITE for a dev build.
const SITE = "https://stackerbot.org";
export const inApp = (loc = location) => !/^https?:$/.test(loc.protocol) || loc.origin === "https://localhost";
// "ios", "android" or "web" (Capacitor's own names).
export const PLATFORM = globalThis.Capacitor?.getPlatform?.() ?? "web";
// "1.10" is newer than "1.9": compares dotted numbers part by part.
export const newerVersion = (a, b) => { const x = `${a}`.split(".").map(Number), y = `${b}`.split(".").map(Number);
  for (let i = 0; i < Math.max(x.length, y.length); i++) if ((x[i] || 0) !== (y[i] || 0)) return (x[i] || 0) > (y[i] || 0);
  return false; };
export const serverOrigin = (loc = location) => (inApp(loc) ? SITE : loc.origin);
// Sent as /ws?v=N. Bump when an older client would break against the new server (a changed message, a
// rules change). The server's MIN_CLIENT_VERSION follows once the new app is live (README, "Releasing the app").
export const CLIENT_VERSION = 3; // 3: two decks score 3-2-1 (engine placePoints)
export const wsUrl = (loc = location) => `${serverOrigin(loc).replace(/^http/, "ws")}/ws?v=${CLIENT_VERSION}`;

const KEY = "session";
const tryStore = (f, fallback) => { try { return f(); } catch { return fallback; } };
export const loadSession = () => tryStore(() => JSON.parse(localStorage.getItem(KEY)), null);
export const saveSession = (s) => tryStore(() => { localStorage.setItem(KEY, JSON.stringify(s)); sessionStorage.setItem("live", s.code); });
export const clearSession = () => tryStore(() => { localStorage.removeItem(KEY); sessionStorage.removeItem("live"); });
export const unlive = () => tryStore(() => sessionStorage.removeItem("live"));
export const isLive = () => { const s = loadSession(); return !!s && tryStore(() => sessionStorage.getItem("live"), null) === s.code; };

// onMessage(msg) gets every server message except `ranked`, `strength` and `control` (`outdated` is the last one it gets); a failed rejoin arrives as { type: "rejoinFailed" }.
// onStatus("connected" | "reconnecting").
export function createNet({ onMessage, onStatus, pingMs = 15000, pongWaitMs = 8000 }) {
  let ws = null;
  let retry = 0;
  let rejoining = false;
  let nextId = 1;
  const ranks = new Map();
  let stall = null; // watchdog after a move or a ping: no answer at all means a dead socket the browser still calls open

  // Drop the socket and dial again (rejoining re-sends the state).
  function lost() {
    clearTimeout(stall);
    stall = null;
    onStatus("reconnecting");
    for (const done of ranks.values()) done(null);
    ranks.clear();
    setTimeout(open, Math.min(5000, 500 * 2 ** retry++));
  }

  const send = (msg) => {
    if (!ws || ws.readyState !== WebSocket.OPEN) return false;
    if (msg.type === "rejoin") rejoining = true;
    ws.send(JSON.stringify(msg));
    const wait = msg.type === "move" ? 4000 : msg.type === "ping" ? pongWaitMs : 0;
    if (wait && !stall) stall = setTimeout(() => { ws.onclose = ws.onmessage = null; ws.close(); lost(); }, wait);
    return true;
  };

  function open() {
    ws = new WebSocket(wsUrl());
    ws.onopen = () => {
      retry = 0;
      onStatus("connected");
      const s = loadSession();
      if (isLive()) send({ type: "rejoin", code: s.code, token: s.token });
    };
    ws.onmessage = (e) => {
      clearTimeout(stall);
      stall = null;
      const m = JSON.parse(e.data);
      if (m.type === "pong") return;
      if (m.type === "outdated") { ws.onclose = null; onMessage(m); return; } // too old for this server: stop redialling
      if (m.type === "ranked") { ranks.get(m.id)?.(m.moves); ranks.delete(m.id); return; }
      if (m.type === "control") { ranks.get(m.id)?.(m.score === null ? null : { prediction: m.prediction, score: m.score }); ranks.delete(m.id); return; }
      if (m.type === "strength") { ranks.get(m.id)?.(m.score === null ? null : { points: m.points, score: m.score }); ranks.delete(m.id); return; }
      if (m.type === "joined") rejoining = false;
      if (m.type === "error" && rejoining) { rejoining = false; clearSession(); onMessage({ type: "rejoinFailed" }); return; }
      onMessage(m);
    };
    ws.onclose = lost;
  }

  // Resolves with the moves, or null when the agent cannot rank or the connection drops.
  const askRank = (scenario, agent, history = []) =>
    new Promise((resolve) => {
      const id = nextId++;
      ranks.set(id, resolve);
      if (!send({ type: "rank", id, scenario, agent, history })) { ranks.delete(id); resolve(null); }
    });

  // Resolves with { points, score } for a freshly dealt hand, or null (no ruler, wrong size, dropped).
  const askStrength = (numPlayers, hand, agent) =>
    new Promise((resolve) => {
      const id = nextId++;
      ranks.set(id, resolve);
      if (!send({ type: "strength", id, numPlayers, hand, agent })) { ranks.delete(id); resolve(null); }
    });

  // Resolves with { prediction, score } for a full 4-player deal from seat's view, or null (no model, busy, dropped).
  const askControl = (hands, seat, agent) =>
    new Promise((resolve) => {
      const id = nextId++;
      ranks.set(id, resolve);
      if (!send({ type: "control", id, hands, seat, agent })) { ranks.delete(id); resolve(null); }
    });

  // Heartbeat: a network switch can kill the socket with no close event, freezing the table while the game plays on.
  // A ping every pingMs, and at once when the page is back in view or back online; no answer redials and rejoins.
  const ping = () => send({ type: "ping" });
  setInterval(ping, pingMs).unref?.();
  globalThis.addEventListener?.("online", ping);
  globalThis.document?.addEventListener("visibilitychange", () => document.visibilityState === "visible" && ping());

  open();
  return { send, askRank, askStrength, askControl };
}
