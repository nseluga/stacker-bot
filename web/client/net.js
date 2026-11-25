// The only file that opens the WebSocket. Reconnects with backoff and rejoins from sessionStorage.

const KEY = "session";
export const loadSession = () => { try { return JSON.parse(sessionStorage.getItem(KEY)); } catch { return null; } };
export const saveSession = (s) => { try { sessionStorage.setItem(KEY, JSON.stringify(s)); } catch { /* private mode */ } };
export const clearSession = () => { try { sessionStorage.removeItem(KEY); } catch { /* private mode */ } };

// onMessage(msg) gets every server message except `ranked`; a failed rejoin arrives as { type: "rejoinFailed" }.
// onStatus("connected" | "reconnecting").
export function createNet({ onMessage, onStatus }) {
  let ws = null;
  let retry = 0;
  let rejoining = false;
  let nextId = 1;
  const ranks = new Map();

  const send = (msg) => {
    if (!ws || ws.readyState !== WebSocket.OPEN) return false;
    ws.send(JSON.stringify(msg));
    return true;
  };

  function open() {
    ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
    ws.onopen = () => {
      retry = 0;
      onStatus("connected");
      const s = loadSession();
      if (s?.code && s?.token) { rejoining = true; send({ type: "rejoin", code: s.code, token: s.token }); }
    };
    ws.onmessage = (e) => {
      const m = JSON.parse(e.data);
      if (m.type === "ranked") { ranks.get(m.id)?.(m.moves); ranks.delete(m.id); return; }
      if (m.type === "joined") rejoining = false;
      if (m.type === "error" && rejoining) { rejoining = false; clearSession(); onMessage({ type: "rejoinFailed" }); }
      onMessage(m);
    };
    ws.onclose = () => {
      onStatus("reconnecting");
      for (const done of ranks.values()) done(null);
      ranks.clear();
      setTimeout(open, Math.min(5000, 500 * 2 ** retry++));
    };
  }

  // Resolves with the moves, or null when the agent cannot rank or the connection drops.
  const askRank = (scenario, agent) =>
    new Promise((resolve) => {
      const id = nextId++;
      ranks.set(id, resolve);
      if (!send({ type: "rank", id, scenario, agent })) { ranks.delete(id); resolve(null); }
    });

  open();
  return { send, askRank };
}
