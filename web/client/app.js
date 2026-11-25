// State and wiring. Views are in render.js, the socket is in net.js.
import { legalPlays } from "/engine/moves.js";
import { decodeScenario } from "/engine/scenario.js";
import { CARD_CSS } from "./cards-svg.js";
import { clearSession, createNet, loadSession, saveSession } from "./net.js";
import { handOverHtml, homeHtml, joinHtml, lobbyHtml, tableHtml } from "./render.js";

document.head.insertAdjacentHTML("beforeend", `<style>${CARD_CSS}</style>`);

const S = { agents: [], joined: null, lobby: null, st: null, over: null, selected: new Set(), error: "", pending: false, status: "", reviewing: false, rejoining: !!loadSession() };
const $ = (id) => document.getElementById(id);
const screen = $("screen");
const store = { get: () => { try { return localStorage.getItem("name") ?? ""; } catch { return ""; } }, set: (v) => { try { localStorage.setItem("name", v); } catch { /* ignore */ } } };

const net = createNet({
  onStatus(s) { S.status = s === "connected" ? "" : "Reconnecting…"; render(); },
  onMessage(m) {
    S.pending = false;
    if (m.type === "hello") S.agents = m.agents;
    else if (m.type === "joined") {
      S.joined = { code: m.code, seat: m.seat }; S.rejoining = false; S.error = "";
      saveSession({ code: m.code, token: m.token });
      if (location.hash !== `#lobby=${m.code}`) location.hash = `lobby=${m.code}`;
    } else if (m.type === "lobby") {
      S.lobby = m;
      if (m.phase === "hand" || m.phase === "lobby") { S.over = null; S.reviewing = false; }
      if (m.phase === "lobby") S.st = null;
      S.error = "";
    } else if (m.type === "state") {
      S.st = m; S.error = "";
      S.selected = new Set([...S.selected].filter((c) => m.hand.includes(c)));
    } else if (m.type === "handOver") { S.over = m; S.selected.clear(); S.error = ""; }
    else if (m.type === "error") S.error = m.message;
    else if (m.type === "rejoinFailed") { S.rejoining = false; S.joined = null; S.lobby = null; S.st = null; S.error = ""; }
    render();
  },
});

const route = () => {
  const h = location.hash;
  if (h.startsWith("#scenario=")) return { scenario: h.slice(10) };
  return { lobbyCode: h.startsWith("#lobby=") ? h.slice(7) : null };
};

// Legal plays for the selection, from the engine (never re-implemented here).
function legality() {
  const { st } = S;
  if (!st || st.turn !== st.seat) return { canPlay: false, canPass: false };
  const plays = legalPlays(st.hand, st.numDecks, st.table ? st.table.pattern : null, st.openingCard);
  const pick = [...S.selected].sort((a, b) => a - b).join(",");
  return { canPlay: plays.some((p) => [...p.cards].sort((a, b) => a - b).join(",") === pick), canPass: st.table !== null };
}

let shown = null; // key of the mounted scenario editor, so it is not rebuilt on every message

// review.js and scenario-editor.js come from another module set; a missing one must not break play.
function mountExtra(name, el, opts, fn) {
  el.textContent = "Loading…";
  import(`./${name}.js`).then(
    (mod) => { el.textContent = ""; mod[fn](el, opts); },
    () => { el.textContent = `${name.replace("-", " ")} is not available.`; },
  );
}

function bar() {
  $("status").textContent = S.status;
  $("error").hidden = !S.error;
  $("error").textContent = S.error;
}

function render() {
  bar();
  const r = route();
  const askRank = net.askRank;
  if (r.scenario !== undefined) {
    const key = `scenario:${r.scenario}`;
    if (shown === key) return;
    shown = key;
    let scenario = null;
    try { scenario = r.scenario ? decodeScenario(r.scenario) : null; } catch { S.error = "That scenario link could not be read."; bar(); }
    screen.innerHTML = "";
    mountExtra("scenario-editor", screen, {
      scenario, agents: S.agents, askRank,
      onPlay(sc) {
        S.pending = true;
        if (!net.send({ type: "create", name: store.get() || "Player", target: 6, scenario: sc })) { S.pending = false; S.error = "Not connected."; bar(); }
      },
    }, "mountScenarioEditor");
    return;
  }
  shown = null;
  const { lobby, st, over, joined } = S;
  if (joined && lobby) {
    const phase = lobby.phase;
    if (phase === "lobby") {
      screen.innerHTML = lobbyHtml({ lobby, seat: joined.seat, agents: S.agents, link: `${location.origin}/#lobby=${lobby.code}`, pending: S.pending });
    } else if ((phase === "handOver" || phase === "matchOver") && over) {
      screen.innerHTML = handOverHtml({ lobby, over, seat: joined.seat, reviewing: S.reviewing, pending: S.pending });
      if (S.reviewing) mountExtra("review", $("review"), { record: over.record, names: lobby.seats.map((s) => s.name), agents: S.agents, askRank }, "mountReview");
    } else if (st) {
      screen.innerHTML = tableHtml({ lobby, st, selected: S.selected, ...legality(), pending: S.pending });
    } else screen.innerHTML = "<p>Loading the table…</p>";
    return;
  }
  if (S.rejoining) { screen.innerHTML = "<p>Reconnecting to your seat…</p>"; return; }
  const name = $("name")?.value ?? store.get();
  screen.innerHTML = r.lobbyCode ? joinHtml({ code: r.lobbyCode, name, pending: S.pending }) : homeHtml({ name, pending: S.pending });
}

function send(msg) {
  S.error = "";
  S.pending = true;
  if (!net.send(msg)) { S.pending = false; S.error = "Not connected."; }
  render();
}

screen.addEventListener("click", (e) => {
  const cardEl = e.target.closest("button[data-card]");
  if (cardEl) {
    const id = Number(cardEl.dataset.card);
    S.selected.has(id) ? S.selected.delete(id) : S.selected.add(id);
    render();
    return;
  }
  const act = e.target.closest("[data-act]")?.dataset.act;
  if (!act) return;
  const val = (id) => $(id)?.value.trim() ?? "";
  if (act === "create" || act === "join") {
    const name = val("name");
    if (!name) { S.error = "Enter a name first."; return render(); }
    store.set(name);
    if (act === "create") send({ type: "create", name, numPlayers: Number($("numPlayers").value), target: Math.max(1, Number($("target").value) || 6) });
    else if (!val("code")) { S.error = "Enter a lobby code."; render(); }
    else send({ type: "join", code: val("code").toUpperCase(), name });
  } else if (act === "start") send({ type: "start" });
  else if (act === "nextHand") send({ type: "nextHand" });
  else if (act === "play") send({ type: "move", action: [...S.selected].sort((a, b) => a - b) });
  else if (act === "pass") send({ type: "move", action: "pass" });
  else if (act === "review") { S.reviewing = !S.reviewing; render(); }
  else if (act === "leave") {
    clearSession();
    Object.assign(S, { joined: null, lobby: null, st: null, over: null, reviewing: false, error: "" });
    location.hash = "";
    render();
  }
});

screen.addEventListener("change", (e) => {
  if (e.target.dataset.seat !== undefined) send({ type: "setSeat", seat: Number(e.target.dataset.seat), agent: e.target.value || null });
});
screen.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && e.target.matches("input#name, input#code")) screen.querySelector("[data-act=create],[data-act=join]")?.click();
});
window.addEventListener("hashchange", () => { S.error = ""; render(); });
render();
