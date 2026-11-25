// Scenario editor. State is the scenario's own fields (plus the table as an array), so any
// initial scenario, valid or not, shows exactly as given. All server contact goes through askRank.

import { CONFIGS, buildDeck, cardText, deal } from "../engine/cards.js";
import { encodeScenario, validateScenario } from "../engine/scenario.js";
import { mountRankPanel } from "./review.js";

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const min = (cards) => (cards.length ? Math.min(...cards) : null);

function blank(n) {
  return { numPlayers: n, hands: Array.from({ length: n }, () => []), turn: null, table: [], tableSeat: null, passed: Array(n).fill(false), finishOrder: [], openingCard: null };
}

export async function mountScenarioEditor(container, { scenario, agents = [], askRank, onPlay }) {
  const draw = await import("./cards-svg.js");
  const arr = (x) => (Array.isArray(x) ? x : []);
  let s = blank(CONFIGS[scenario?.numPlayers] ? scenario.numPlayers : 4);
  if (scenario) {
    const raw = JSON.parse(JSON.stringify(scenario));
    s = { ...s, ...raw, table: arr(raw.table), hands: s.hands.map((_, i) => arr(raw.hands?.[i])), passed: s.passed.map((_, i) => !!raw.passed?.[i]), finishOrder: arr(raw.finishOrder) };
    s.turn = Number.isInteger(raw.turn) ? raw.turn : null;
    s.tableSeat = Number.isInteger(raw.tableSeat) ? raw.tableSeat : null;
    s.openingCard = Number.isInteger(raw.openingCard) ? raw.openingCard : null;
  }
  const loadProblems = scenario ? validateScenario(scenario) : null; // shown until the first edit
  let dirty = false;
  let target = "seat:0";

  const out = () => ({
    numPlayers: s.numPlayers,
    hands: s.hands.map((h) => [...h]),
    turn: s.turn,
    table: s.table.length ? [...s.table] : null,
    tableSeat: s.table.length ? s.tableSeat : null,
    passed: [...s.passed],
    finishOrder: [...s.finishOrder],
    openingCard: s.openingCard,
  });
  const problems = () => (dirty || loadProblems === null ? validateScenario(out()) : loadProblems);

  container._seAbort?.abort();
  container.innerHTML = `<style>${draw.CARD_CSS}</style><div class="se-root"><div class="se-form"></div><div class="se-net"></div></div>`;
  const form = container.querySelector(".se-form");
  const panel = mountRankPanel(container.querySelector(".se-net"), {
    agents,
    askRank,
    draw,
    auto: false,
    getScenario: () => (problems().length ? null : out()),
  });

  // Where a card lives now: "table", "seat:N", or null.
  const where = (c) => (s.table.includes(c) ? "table" : s.hands.findIndex((h) => h.includes(c)) >= 0 ? `seat:${s.hands.findIndex((h) => h.includes(c))}` : null);
  const list = (zone) => (zone === "table" ? s.table : s.hands[Number(zone.slice(5))]);

  function take(c) {
    // remove every copy of the card id, so a duplicate loaded from a bad URL is cleaned up too
    s.table = s.table.filter((x) => x !== c);
    s.hands.forEach((h, seat) => {
      if (h.includes(c)) {
        s.hands[seat] = h.filter((x) => x !== c);
        if (s.hands[seat].length === 0 && !s.finishOrder.includes(seat)) s.finishOrder.push(seat);
      }
    });
  }
  function clickCard(c) {
    dirty = true;
    const here = where(c) === target;
    take(c);
    if (!here) {
      const zone = list(target);
      zone.push(c);
      if (target !== "table") s.finishOrder = s.finishOrder.filter((x) => x !== Number(target.slice(5)));
    }
    s.finishOrder = s.finishOrder.filter((seat) => s.hands[seat].length === 0);
    render();
  }

  function render() {
    const n = s.numPlayers;
    const cfg = CONFIGS[n] ?? CONFIGS[4];
    const probs = problems();
    const opt = (v, label, cur) => `<option value="${v}"${String(cur) === String(v) ? " selected" : ""}>${label}</option>`;
    const seatsRange = [...Array(n).keys()];
    const url = probs.length ? "" : `${location.origin}/#scenario=${encodeScenario(out())}`;
    const placed = (zone) => draw.cardsSvg(list(zone), { small: true }) || "<em>empty</em>";
    const targetBtn = (zone, label, count) =>
      `<button type="button" class="se-target${target === zone ? " se-on" : ""}" data-target="${zone}">${label} (${count})</button>`;

    form.innerHTML =
      `<section><label>Players <select class="se-n">${[3, 4, 5, 6, 7, 8].map((k) => opt(k, k, n)).join("")}</select></label> ` +
      `<span class="se-info">${cfg.numDecks} deck${cfg.numDecks > 1 ? "s" : ""}, most ${cfg.handSize} cards per hand</span> ` +
      `<button type="button" class="se-deal">Random deal</button></section>` +
      `<section><h3>Place cards</h3><p class="se-help">Pick where cards go, then click cards. Click a placed card to take it back.</p>` +
      `<div class="se-targets">${seatsRange.map((k) => targetBtn(`seat:${k}`, `Seat ${k}`, s.hands[k].length)).join("")}${targetBtn("table", "Table", s.table.length)}</div>` +
      `<div class="se-zones">${seatsRange
        .map((k) => `<div class="se-zone${target === `seat:${k}` ? " se-on" : ""}"><b>Seat ${k}</b><div class="se-cards">${placed(`seat:${k}`)}</div></div>`)
        .join("")}<div class="se-zone${target === "table" ? " se-on" : ""}"><b>Table</b><div class="se-cards">${placed("table")}</div></div></div>` +
      `<div class="se-grid">${buildDeck(cfg.numDecks)
        .map((c) => {
          const w = where(c);
          return draw.cardSvg(c, { selected: w === target, dim: w !== null && w !== target });
        })
        .join("")}</div></section>` +
      `<section><h3>Position</h3>` +
      `<label>Seat to act <select class="se-turn">${opt("", "choose…", s.turn ?? "")}${seatsRange.map((k) => opt(k, `Seat ${k}`, s.turn)).join("")}</select></label> ` +
      `<label>Table played by <select class="se-tseat"${s.table.length ? "" : " disabled"}>${opt("", "choose…", s.tableSeat ?? "")}${seatsRange.map((k) => opt(k, `Seat ${k}`, s.tableSeat)).join("")}</select></label> ` +
      `<label><input type="checkbox" class="se-open"${s.openingCard !== null ? " checked" : ""}> opening play must include ${s.openingCard !== null ? cardText(s.openingCard) : "the leader's lowest card"}</label>` +
      `<div class="se-seatrows">${seatsRange
        .map((k) => {
          const place = s.finishOrder.indexOf(k);
          return (
            `<div class="se-seatrow"><b>Seat ${k}</b> <label><input type="checkbox" class="se-pass" data-seat="${k}"${s.passed[k] ? " checked" : ""}> passed</label> ` +
            `<label><input type="checkbox" class="se-out" data-seat="${k}"${place >= 0 ? " checked" : ""}> out${place >= 0 ? ` (${place + 1})` : ""}</label>` +
            `${place > 0 ? ` <button type="button" class="se-up" data-seat="${k}" aria-label="finished earlier">▲ earlier</button>` : ""}</div>`
          );
        })
        .join("")}</div></section>` +
      `<section class="se-problems">${probs.length ? `<h3>Problems</h3><ul>${probs.map((p) => `<li>${esc(p)}</li>`).join("")}</ul>` : `<p class="se-ok">Valid position.</p>`}</section>` +
      `<section><button type="button" class="se-play"${probs.length ? " disabled" : ""}>Play</button> ` +
      `<input class="se-url" readonly aria-label="share link" value="${esc(url)}" placeholder="share link appears when the position is valid"> ` +
      `<button type="button" class="se-copy"${probs.length ? " disabled" : ""}>Copy</button></section>`;
  }

  const change = (fn) => {
    dirty = true;
    fn();
    render();
  };
  form.addEventListener("click", (e) => {
    const t = e.target;
    const card = t.closest("[data-card]");
    if (card) return clickCard(Number(card.dataset.card));
    const tgt = t.closest("[data-target]");
    if (tgt) {
      target = tgt.dataset.target;
      return render();
    }
    if (t.closest(".se-deal")) {
      return change(() => {
        const d = deal(s.numPlayers);
        Object.assign(s, { hands: d.hands, turn: d.leaderSeat, table: [], tableSeat: null, passed: Array(s.numPlayers).fill(false), finishOrder: [], openingCard: d.openingCard });
      });
    }
    const up = t.closest(".se-up");
    if (up) {
      return change(() => {
        const i = s.finishOrder.indexOf(Number(up.dataset.seat));
        [s.finishOrder[i - 1], s.finishOrder[i]] = [s.finishOrder[i], s.finishOrder[i - 1]];
      });
    }
    if (t.closest(".se-play")) return onPlay?.(out());
    if (t.closest(".se-copy")) {
      const input = form.querySelector(".se-url");
      input.select();
      (navigator.clipboard?.writeText(input.value) ?? Promise.reject()).catch(() => document.execCommand?.("copy"));
    }
  });
  form.addEventListener("change", (e) => {
    const t = e.target;
    const seat = Number(t.dataset.seat);
    const seatOrNull = (v) => (v === "" ? null : Number(v));
    if (t.matches(".se-n")) {
      dirty = true;
      s = blank(Number(t.value));
      target = "seat:0";
      return render();
    }
    change(() => {
      if (t.matches(".se-turn")) s.turn = seatOrNull(t.value);
      else if (t.matches(".se-tseat")) s.tableSeat = seatOrNull(t.value);
      else if (t.matches(".se-open")) s.openingCard = t.checked && s.turn !== null ? min(s.hands[s.turn]) : null;
      else if (t.matches(".se-pass")) s.passed[seat] = t.checked;
      else if (t.matches(".se-out")) s.finishOrder = t.checked ? [...s.finishOrder.filter((x) => x !== seat), seat] : s.finishOrder.filter((x) => x !== seat);
    });
  });
  render();
}
