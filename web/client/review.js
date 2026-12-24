// Hand review stepper. replay() and positionScenario() are pure (Node-testable); the UI lives in
// mountReview(). cards-svg.js is imported lazily so this module loads in Node too.
// All server contact goes through the askRank callback the caller passes in.

import { CONFIGS } from "../engine/cards.js";
import { PASS, applyAction, legalActions, points } from "../engine/game.js";
import { classify } from "../engine/patterns.js";
import { encodeScenario } from "../engine/scenario.js";
import { helpTip } from "./help.js";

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
      // The moves before this one: the net reads them (cards gone, who played what).
      history: record.history.slice(0, positions.length),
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

export const NO_MODEL = "The bot can't score this position: it only knows the table setups it was trained on, and it has to be loaded.";

const signed = (v) => `${v > 0 ? "+" : v < 0 ? "−" : "±"}${Math.abs(v).toFixed(2)}`;

// The "what the bot would play" panel shared with the scenario editor. draw = cards-svg module.
// getScenario() returns the scenario to rank, or null when there is none to rank right now.
// getHistory() (optional) returns the moves played before the position, as the record keeps them.
// getTaken() (optional) returns { action, who } for the move actually made, to compare against.
// Values are the bot's expected points for the hand after each move (manifest score_meaning).
// Returns { refresh() }: asks again for the current scenario (stale answers are dropped).
export function mountRankPanel(el, { agents = [], askRank, getScenario, getHistory, getTaken, draw, auto }) {
  const list = agents.filter((a) => typeof a === "string");
  const [pointsBtn, pointsPop] = helpTip("help-points", "Points", ["Points are what the bot expects to score from this hand after each move. Higher is better."]);
  el.innerHTML =
    `<h3>What the bot would play ${pointsBtn}</h3>${pointsPop}<label class="rv-agentpick"${list.length ? "" : " hidden"}>Bot <select class="rv-agent">${list.map((a) => `<option>${esc(a)}</option>`).join("")}</select></label>` +
    `${auto ? "" : `<button type="button" class="btn rv-rank-go">Ask the bot</button>`}<div class="rv-rank-out" aria-live="polite"></div>`;
  const out = el.querySelector(".rv-rank-out");
  const select = el.querySelector("select");
  let ticket = 0;
  // The panel grows or shrinks to a new answer, so the cards below it slide instead of jumping.
  let glide;
  const show = (html) => {
    const from = el.offsetHeight;
    glide?.cancel(); // or the height read below is its height
    out.classList.remove("thinking");
    out.innerHTML = html;
    const to = el.offsetHeight;
    if (from && Math.abs(to - from) > 1 && !matchMedia("(prefers-reduced-motion: reduce)").matches)
      glide = el.animate([{ height: `${from}px`, overflow: "clip" }, { height: `${to}px`, overflow: "clip" }], { duration: 240, easing: "cubic-bezier(.3, 0, .1, 1)" });
  };
  // moved: ends when the cards of this step have landed. Both moves at once pulled the cards off their rows.
  async function refresh(moved) {
    const mine = ++ticket;
    const scenario = getScenario();
    if (list.length === 0 || !askRank) return show(`<p class="rv-none">${NO_MODEL}</p>`);
    if (scenario === null) return show(`<p class="rv-none">Fix the problems above, then the bot will weigh every legal move.</p>`);
    if (out.querySelector(".rv-ranked")) out.classList.add("thinking"); // the last answer stays, dimmed if the next one is slow
    else show(`<p class="rv-none">Thinking it over…</p>`);
    let ranked = null;
    try {
      ranked = await askRank(scenario, select.value, getHistory?.() ?? []);
    } catch {
      ranked = null;
    }
    await moved;
    if (mine !== ticket) return;
    if (!Array.isArray(ranked) || ranked.length === 0) return show(`<p class="rv-none">${NO_MODEL}</p>`);
    const numDecks = CONFIGS[scenario.numPlayers]?.numDecks ?? 1;
    const say = (a) => (a === PASS ? "pass" : draw.describePlay(a, classify([...a].sort((x, y) => x - y), numDecks, true)));
    const nums = ranked.map((r) => r.value).filter((v) => typeof v === "number");
    const best = nums.length ? Math.max(...nums) : null;
    const lo = nums.length ? Math.min(...nums) : 0;
    const span = best === null || best === lo ? 1 : best - lo;
    const top = ranked[0];
    const taken = getTaken?.();
    const tk = taken ? ranked.find((r) => r.action === PASS || taken.action === PASS ? r.action === taken.action : sameWire([...r.action].sort((a, b) => a - b), taken.action)) : null;
    let verdict = `<b>${esc(cap(say(top.action)))}</b> is the bot's pick` + (typeof top.value === "number" ? `, worth ${signed(top.value)} points this hand on average.` : ".");
    if (taken && tk) {
      const gap = typeof tk.value === "number" && best !== null ? best - tk.value : null;
      verdict += tk === top
        ? ` ${esc(taken.who)} found it.`
        : ` ${esc(taken.who)} chose to ${taken.action === PASS ? "pass" : `play ${esc(say(taken.action))}`}${gap === null ? "" : `, about ${gap.toFixed(2)} points behind`}.`;
    }
    show(
      `<p class="rv-verdict">${verdict}</p><ol class="rv-ranked">${ranked
        .map((r, k) => {
          const what = r.action === PASS ? `<span class="rv-passchip">pass</span>` : draw.cardsSvg(r.action, { small: true });
          const num = typeof r.value === "number";
          const gap = num && best !== null && k > 0 ? `${(r.value - best).toFixed(2).replace("-", "−")} vs best` : k === 0 ? "best" : "";
          const w = num ? Math.max(4, ((r.value - lo) / span) * 100) : 0;
          return (
            `<li class="${k === 0 ? "rv-best" : ""}${r === tk ? " rv-yours" : ""}"><span class="rv-cards">${what}</span>` +
            `<span class="rv-say">${esc(say(r.action))}${r === tk ? ` <em>· ${esc(taken.who)}</em>` : ""}</span>` +
            `<span class="rv-value">${num ? signed(r.value) : esc(r.value)}<small>${gap}</small></span>` +
            `<span class="rv-bar" aria-hidden="true"><i style="width:${w.toFixed(0)}%"></i></span></li>`
          );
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

// The blind hand-strength line: a freshly dealt hand scored 0-100 against random hands (server
// `strength`). Returns show(numPlayers, hand): asks for that hand, or clears the line when hand is
// null. A newer ask makes an older answer stale, and stale answers are dropped.
export function mountStrength(el, { askStrength, agents = [] }) {
  const agent = agents.find((a) => typeof a === "string");
  let ticket = 0;
  return async (numPlayers, hand) => {
    const mine = ++ticket;
    if (!askStrength || !agent || !hand) return void (el.innerHTML = "");
    el.innerHTML = `<p class="rv-strength rv-none">Sizing up the hand…</p>`;
    let r = null;
    try {
      r = await askStrength(numPlayers, hand, agent);
    } catch {}
    if (mine !== ticket) return;
    el.innerHTML = r
      ? `<p class="rv-strength">Hand strength <b>${r.score}</b>/100 · better than ${r.score}% of random hands · the bot expects ${signed(r.points)} points from it</p>`
      : "";
  };
}

// The control line for a known 4-player deal, seen from seat 0 (server `control`). Returns
// show(hands, note): asks for that deal; with hands null, shows note (or nothing). Stale answers dropped.
export function mountControl(el, { askControl, agents = [] }) {
  const agent = agents.find((a) => typeof a === "string");
  let ticket = 0;
  return async (hands, note = "") => {
    const mine = ++ticket;
    if (!askControl || !agent) return void (el.innerHTML = "");
    if (!hands) return void (el.innerHTML = note ? `<p class="rv-strength rv-none">${esc(note)}</p>` : "");
    el.innerHTML = `<p class="rv-strength rv-none">Working out control…</p>`;
    let r = null;
    try {
      r = await askControl(hands, 0, agent);
    } catch {}
    if (mine !== ticket) return;
    const [btn, pop] = helpTip("help-control-line", "Control", CONTROL_HELP);
    el.innerHTML = r ? `<p class="rv-strength">Control <b>${r.score}</b>/100 ${btn}</p>${pop}` : "";
  };
}

const CONTROL_HELP = ["How much your play is expected to matter on this deal, given every hand: a percentile of 100,000 deals. High means good or bad play swings the result a lot."];
const STRENGTH_HELP = [
  "Strength: each starting hand scored 0 to 100 against random hands. 60 means it beats 60% of them.",
  "Expects: the points the bot expects that hand to score.",
];

// Every seat's blind strength for a fresh deal, one row each (yours first). The server queues the
// scores one at a time, so rows fill in as they arrive; a seat it could not score shows a dash.
// A 4-player deal also gets each seat's control (the model covers 4 players, 1 deck only).
function showTableStrength(el, { askStrength, askControl, agents = [], numPlayers, hands, label, me }) {
  const agent = agents.find((a) => typeof a === "string");
  if (!askStrength || !agent || !hands) return void (el.innerHTML = "");
  const withControl = !!askControl && numPlayers === 4;
  const order = hands.map((_, s) => s).sort((x, y) => (y === me) - (x === me));
  const [btn, pop] = helpTip("help-strengths", "Starting hands", withControl ? STRENGTH_HELP.concat(`Control: ${CONTROL_HELP[0][0].toLowerCase()}${CONTROL_HELP[0].slice(1)}`) : STRENGTH_HELP);
  const head = `<tr><th scope="col">Player</th><th scope="col">Strength</th><th scope="col">Expects</th>${withControl ? `<th scope="col">Control</th>` : ""}</tr>`;
  el.innerHTML = `<table class="rv-strengths"><caption>How good each deal was ${btn}</caption><thead>${head}</thead><tbody>${order
    .map((s) => `<tr${s === me ? ' class="me"' : ""}><th scope="row">${esc(label(s))}${s === me ? " (you)" : ""}</th><td data-s="${s}" class="rv-none">…</td><td data-e="${s}" class="rv-none">…</td>${withControl ? `<td data-c="${s}" class="rv-none">…</td>` : ""}</tr>`)
    .join("")}</tbody></table>${pop}`;
  if (withControl)
    for (const s of order)
      askControl(hands.map((h) => [...h]), s, agent)
        .catch(() => null)
        .then((r) => {
          const cell = el.querySelector(`td[data-c="${s}"]`);
          if (!cell) return;
          cell.classList.toggle("rv-none", !r);
          cell.innerHTML = r ? `<b>${r.score}</b>` : "—";
        });
  for (const s of order)
    askStrength(numPlayers, [...hands[s]], agent)
      .catch(() => null)
      .then((r) => {
        const cell = el.querySelector(`td[data-s="${s}"]`), expects = el.querySelector(`td[data-e="${s}"]`);
        if (!cell) return; // a newer review replaced this one
        cell.classList.toggle("rv-none", !r);
        expects.classList.toggle("rv-none", !r);
        cell.innerHTML = r ? `<b>${r.score}</b>` : "—";
        expects.textContent = r ? signed(r.points) : "—";
      });
}

// The hand-over screen's starting-hands table: every seat's strength, when the record starts at a fresh deal
// (not a practice position). names[s]: seat s's name; me: your seat (its row comes first, marked "you").
export function mountStartingHands(el, { record, names = [], agents = [], askStrength, askControl, me = null }) {
  const n = record.numPlayers, start = record.start ?? {};
  const fresh = start.table == null && !(start.finishOrder ?? []).length && record.hands.every((h) => h.length === CONFIGS[n].handSize);
  showTableStrength(el, { askStrength, askControl, agents, numPlayers: n, hands: fresh ? record.hands : null, label: (s) => names[s] || `Seat ${s}`, me });
}

const cap = (t) => t.charAt(0).toUpperCase() + t.slice(1);
// Stepper button: icon + label (label hides on narrow screens; aria-label keeps it named).
const STEP = (go, label, d, after = false) => {
  const icon = `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="${d}" fill="currentColor" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/></svg>`;
  return `<button type="button" data-go="${go}" aria-label="${label}">${after ? "" : icon}<span>${label}</span>${after ? icon : ""}</button>`;
};

export async function mountReview(container, { record, names = [], agents = [], askRank, askStrength, askControl, editorLink = true, me = null }) {
  // The bot and the position editor know only each table size's standard deck count. A 5-8 player
  // table may have picked the other count: its review gets no bot panel and no editor link.
  if ((record.numDecks ?? CONFIGS[record.numPlayers].numDecks) !== CONFIGS[record.numPlayers].numDecks) [agents, editorLink] = [[], false];
  container._rvAbort?.abort();
  const abort = (container._rvAbort = new AbortController());
  const draw = await import("./cards-svg.js");
  const n = record.numPlayers;
  const seatName = (s) => names[s] || `Seat ${s}`;
  const { positions, end } = walk(record);
  const finalPoints = points(end);
  const last = positions.length - 1;
  let at = 0;
  // The moves the stepper walks: every move, or only yours ("Only my moves"). k indexes it; at = view[k].
  const all = positions.map((_, i) => i);
  const minePos = all.filter((i) => positions[i].seat === me);
  // Starts on: you mostly want your own decisions.
  let view = minePos.length ? minePos : all;
  let k = 0;
  at = view[0] ?? 0;

  container.innerHTML =
    `<style>${draw.CARD_CSS}</style><div class="rv-root">` +
    `<div class="rv-side"><div class="rv-controls"><div class="rv-steps">${STEP("first", "Start", "M4 3v10M13 3 7 8l6 5z")}${STEP("back", "Back", "M11 3 5 8l6 5z")}` +
    `<div class="rv-where"><b class="rv-count"></b><span class="rv-said"></span></div>` +
    `${STEP("next", "Next", "M5 3l6 5-6 5z", true)}${STEP("last", "End", "M12 3v10M3 3l6 5-6 5z", true)}</div>` +
    `<input type="range" class="rv-scrub" min="1" max="${Math.max(1, positions.length)}" value="1" aria-label="Move"${positions.length ? "" : " disabled"}>` +
    `<div class="rv-opts">${minePos.length ? `<label class="rv-mine"><input type="checkbox" checked> Only my moves</label>` : ""}<p class="rv-hint">← → keys step through the hand</p></div></div>` +
    // .rv-side (controls, seat to act, bot's moves) pins on the right on wide screens; .rv-main (the position) scrolls
    // on the left. Narrow screens show one column: controls, the bot's view, then the position (extras.css).
    `<div class="rv-net"></div></div><div class="rv-main"><div class="rv-body"></div></div></div>`;
  container.classList.toggle("decks2", (record.numDecks ?? CONFIGS[n].numDecks) === 2);
  const body = container.querySelector(".rv-body");
  const countEl = container.querySelector(".rv-count");
  const saidEl = container.querySelector(".rv-said");
  const scrub = container.querySelector(".rv-scrub");
  const say = (a) => (a === PASS ? "passed" : `played ${draw.describePlay(a, classify(a, record.numDecks ?? CONFIGS[n].numDecks, true))}`);
  const panel = mountRankPanel(container.querySelector(".rv-net"), {
    agents,
    askRank,
    draw,
    auto: true,
    getScenario: () => (positions.length ? positionScenario(positions[at], n) : null),
    getHistory: () => (positions.length ? positions[at].history : []),
    getTaken: () => (positions.length ? { action: positions[at].action, who: seatName(positions[at].seat) } : null),
  });

  function render() {
    countEl.textContent = !positions.length ? "No moves" : view === all ? `Move ${at + 1} of ${positions.length}` : `Your move ${k + 1} of ${view.length}`;
    saidEl.textContent = positions.length ? `Move ${at + 1}: ${seatName(positions[at].seat)} ${say(positions[at].action)}` : "";
    scrub.max = Math.max(1, view.length);
    scrub.value = k + 1;
    container.querySelectorAll("[data-go]").forEach((b) => (b.disabled = !positions.length || (["first", "back"].includes(b.dataset.go) ? k === 0 : k === view.length - 1)));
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
    const link = `/#scenario=${encodeScenario(positionScenario(p, n))}`;
    const final =
      at === last
        ? `<div class="rv-final"><h3>Final points</h3>${finalPoints.map((v, s) => `<span>${esc(seatName(s))}: <b>${v}</b></span>`).join(" ")}</div>`
        : "";
    body.innerHTML =
      `<div class="rv-seats">${seats}</div><div class="rv-table"><h3>Table</h3>${table}</div>` +
      `${editorLink ? `<p><a class="btn ghost rv-open" href="${link}">Open in position editor</a></p>` : ""}${final}`;
    // Each card gets its own transition name, so stepping slides cards from a hand to the table.
    body.querySelectorAll(".rv-seats .card, .rv-table .card").forEach((c) => (c.style.viewTransitionName = `rv${c.dataset.card}`));
  }

  // to: a place in view.
  function go(to) {
    if (!positions.length) return;
    const next = Math.max(0, Math.min(view.length - 1, to));
    if (view[next] === at && next === k) return;
    k = next;
    if (view[k] === at) return render();
    at = view[k];
    const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const step = document.startViewTransition && !calm ? document.startViewTransition(render) : render();
    step?.ready.catch(() => {});
    panel.refresh(step?.finished);
  }
  scrub.addEventListener("input", () => go(Number(scrub.value) - 1));
  container.querySelector(".rv-controls").addEventListener("click", (e) => {
    const how = e.target.closest("[data-go]")?.dataset.go;
    if (how) go(how === "first" ? 0 : how === "last" ? view.length - 1 : how === "back" ? k - 1 : k + 1);
  });
  // Turning the filter on jumps to your next move from here (or your last one); off keeps the move you're on.
  container.querySelector(".rv-mine input")?.addEventListener("change", (e) => {
    view = e.target.checked ? minePos : all;
    const from = view.findIndex((i) => i >= at);
    go(from < 0 ? view.length - 1 : from);
  });
  document.addEventListener(
    "keydown",
    (e) => {
      if (!container.isConnected) return abort.abort(); // a redraw replaced this review
      if (/^(SELECT|INPUT|TEXTAREA)$/.test(e.target.tagName)) return;
      if (e.key === "ArrowLeft") go(k - 1);
      else if (e.key === "ArrowRight") go(k + 1);
    },
    { signal: abort.signal },
  );
  render();
}
