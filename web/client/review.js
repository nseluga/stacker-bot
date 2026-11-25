// Hand review stepper. replay() and positionScenario() are pure (Node-testable); the UI lives in
// mountReview(). cards-svg.js is imported lazily so this module loads in Node too.
// All server contact goes through the askRank callback the caller passes in.

import { CONFIGS, cardText } from "../engine/cards.js";
import { PASS, applyAction, legalActions, points } from "../engine/game.js";
import { classify } from "../engine/patterns.js";
import { encodeScenario } from "../engine/scenario.js";

const toWire = (action) => (action === PASS ? PASS : [...action.cards].sort((a, b) => a - b));
const sameWire = (a, b) => (a === PASS || b === PASS ? a === b : a.length === b.length && a.every((c, i) => c === b[i]));
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

function startState(record) {
  const { start } = record;
  const numDecks = record.numDecks ?? CONFIGS[record.numPlayers].numDecks;
  const cards = start.table == null ? null : [...start.table].sort((a, b) => a - b);
  return {
    hands: record.hands.map((h) => [...h].sort((a, b) => a - b)),
    numDecks,
    aside: [...(record.aside ?? [])],
    turn: start.turn,
    table: cards === null ? null : { cards, pattern: classify(cards, numDecks, true) },
    tableSeat: start.tableSeat ?? null,
    passed: [...start.passed],
    finishOrder: [...(start.finishOrder ?? [])],
    openingCard: start.openingCard ?? null,
  };
}

// Plays the record through the engine; returns the positions and the final state.
function walk(record) {
  const state = startState(record);
  const positions = [];
  for (const entry of record.history) {
    const legal = legalActions(state);
    const wire = legal.map(toWire);
    const index = wire.findIndex((w) => sameWire(w, entry.action));
    if (index < 0) throw new Error(`history action ${JSON.stringify(entry.action)} is not legal at move ${positions.length + 1}`);
    positions.push({
      seat: state.turn,
      hands: state.hands.map((h) => [...h]),
      table: state.table === null ? null : [...state.table.cards],
      tableSeat: state.tableSeat,
      passed: [...state.passed],
      finishOrder: [...state.finishOrder],
      openingCard: state.openingCard,
      legal: wire,
      action: wire[index],
    });
    applyAction(state, legal[index]);
  }
  return { positions, end: state };
}

export const replay = (record) => walk(record).positions;

// The scenario that opens the editor / goes to askRank for one position.
export function positionScenario(position, numPlayers) {
  return {
    numPlayers,
    hands: position.hands.map((h) => [...h]),
    turn: position.seat,
    table: position.table === null ? null : [...position.table],
    tableSeat: position.tableSeat,
    passed: [...position.passed],
    finishOrder: [...position.finishOrder],
    openingCard: position.openingCard,
  };
}

export const NO_MODEL = "no model yet";

// The "rank moves" panel shared with the scenario editor. draw = cards-svg module.
// getScenario() returns the scenario to rank, or null when there is none to rank right now.
// Returns { refresh() }: asks again for the current scenario (stale answers are dropped).
export function mountRankPanel(el, { agents = [], askRank, getScenario, draw, auto }) {
  const list = agents.filter((a) => typeof a === "string");
  el.innerHTML =
    `<h3>Model ranking</h3><label>Agent <select class="rv-agent">${list.map((a) => `<option>${esc(a)}</option>`).join("")}</select></label> ` +
    `${auto ? "" : `<button type="button" class="rv-rank-go">Rank moves</button>`}<div class="rv-rank-out"></div>`;
  const out = el.querySelector(".rv-rank-out");
  const select = el.querySelector("select");
  let ticket = 0;
  const show = (html) => (out.innerHTML = html);
  async function refresh() {
    const mine = ++ticket;
    const scenario = getScenario();
    if (list.length === 0 || !askRank) return show(`<p class="rv-none">${NO_MODEL}</p>`);
    if (scenario === null) return show(`<p class="rv-none">fix the problems above to rank moves</p>`);
    show(`<p class="rv-none">asking…</p>`);
    let ranked = null;
    try {
      ranked = await askRank(scenario, select.value);
    } catch {
      ranked = null;
    }
    if (mine !== ticket) return;
    if (!Array.isArray(ranked) || ranked.length === 0) return show(`<p class="rv-none">${NO_MODEL}</p>`);
    show(
      `<ol class="rv-ranked">${ranked
        .map(({ action, value }) => {
          const what = action === PASS ? "pass" : draw.cardsSvg(action, { small: true });
          const v = typeof value === "number" ? value.toFixed(3) : esc(value);
          return `<li><span class="rv-cards">${what}</span><span class="rv-value">${v}</span></li>`;
        })
        .join("")}</ol>`,
    );
  }
  select.addEventListener("change", refresh);
  el.querySelector(".rv-rank-go")?.addEventListener("click", refresh);
  if (auto) refresh();
  else show("");
  return { refresh };
}

const actionText = (a) => (a === PASS ? "pass" : a.map(cardText).join(" "));

export async function mountReview(container, { record, names = [], agents = [], askRank }) {
  container._rvAbort?.abort();
  const abort = (container._rvAbort = new AbortController());
  const draw = await import("./cards-svg.js");
  const n = record.numPlayers;
  const seatName = (s) => names[s] || `Seat ${s}`;
  const { positions, end } = walk(record);
  const finalPoints = points(end);
  const last = positions.length - 1;
  let at = 0;

  container.innerHTML =
    `<style>${draw.CARD_CSS}</style><div class="rv-root">` +
    `<div class="rv-controls"><button data-go="first" aria-label="first move">⏮</button><button data-go="back" aria-label="back">◀</button>` +
    `<span class="rv-count"></span><button data-go="next" aria-label="forward">▶</button><button data-go="last" aria-label="last move">⏭</button></div>` +
    `<div class="rv-body"></div><div class="rv-net"></div></div>`;
  const body = container.querySelector(".rv-body");
  const countEl = container.querySelector(".rv-count");
  const panel = mountRankPanel(container.querySelector(".rv-net"), {
    agents,
    askRank,
    draw,
    auto: true,
    getScenario: () => (positions.length ? positionScenario(positions[at], n) : null),
  });

  function render() {
    countEl.textContent = positions.length ? `move ${at + 1} of ${positions.length}` : "no moves";
    if (!positions.length) return void (body.innerHTML = "<p>This hand has no recorded moves.</p>");
    const p = positions[at];
    const seats = p.hands
      .map((hand, s) => {
        const marks = [];
        if (s === p.seat) marks.push(`<b class="rv-turn">to act</b>`);
        if (p.passed[s]) marks.push(`<span class="rv-pass">passed</span>`);
        const place = p.finishOrder.indexOf(s);
        if (place >= 0) marks.push(`<span class="rv-out">out (${place + 1})</span>`);
        if (s === p.tableSeat) marks.push(`<span class="rv-led">played the table</span>`);
        return (
          `<div class="rv-seat${s === p.seat ? " rv-active" : ""}${p.passed[s] || place >= 0 ? " rv-idle" : ""}">` +
          `<div class="rv-seat-head"><span class="rv-name">${esc(seatName(s))}</span> ${marks.join(" ")}</div>` +
          `<div class="rv-hand">${hand.length ? draw.cardsSvg(hand, { small: true }) : `<em>no cards</em>`}</div></div>`
        );
      })
      .join("");
    const table = p.table === null ? `<em>empty, ${esc(seatName(p.seat))} leads</em>` : `${draw.cardsSvg(p.table)} <span>by ${esc(seatName(p.tableSeat))}</span>`;
    const legal = p.legal
      .map((a) => {
        const taken = a === p.action;
        return `<li class="rv-move${taken ? " rv-taken" : ""}">${a === PASS ? "pass" : draw.cardsSvg(a, { small: true })}${taken ? ` <b>taken</b>` : ""}</li>`;
      })
      .join("");
    const link = `/#scenario=${encodeScenario(positionScenario(p, n))}`;
    const final =
      at === last
        ? `<div class="rv-final"><h3>Final points</h3>${finalPoints.map((v, s) => `<span>${esc(seatName(s))}: <b>${v}</b></span>`).join(" ")}</div>`
        : "";
    body.innerHTML =
      `<div class="rv-seats">${seats}</div><div class="rv-table"><h3>Table</h3>${table}</div>` +
      `<p class="rv-action"><b>${esc(seatName(p.seat))}</b> ${p.action === PASS ? "passed" : `played ${esc(actionText(p.action))}`}</p>` +
      `<h3>Legal moves (${p.legal.length})</h3><ul class="rv-legal">${legal}</ul>` +
      `<p><a class="rv-open" href="${link}">open as scenario</a></p>${final}`;
  }

  function go(to) {
    if (!positions.length) return;
    const next = Math.max(0, Math.min(last, to));
    if (next === at) return;
    at = next;
    render();
    panel.refresh();
  }
  container.querySelector(".rv-controls").addEventListener("click", (e) => {
    const how = e.target.closest("[data-go]")?.dataset.go;
    if (how) go(how === "first" ? 0 : how === "last" ? last : how === "back" ? at - 1 : at + 1);
  });
  document.addEventListener(
    "keydown",
    (e) => {
      if (/^(SELECT|INPUT|TEXTAREA)$/.test(e.target.tagName)) return;
      if (e.key === "ArrowLeft") go(at - 1);
      else if (e.key === "ArrowRight") go(at + 1);
    },
    { signal: abort.signal },
  );
  render();
}
