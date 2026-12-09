// Scenario editor. State is the scenario's own fields (plus the table as an array), so any
// initial scenario, valid or not, shows exactly as given. All server contact goes through askRank.
// Blind mode (the default for a new position): you place only your own hand and the table; every
// other seat gets a card count, and the rest of the deck is dealt to them at random, like a real game.

import { CONFIGS, buildDeck, cardText, deal } from "../engine/cards.js";
import { encodeScenario, validateScenario } from "../engine/scenario.js";
import { serverOrigin } from "./net.js";
import { mountControl, mountRankPanel, mountStrength } from "./review.js";

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const seatLabel = (k) => (k === 0 ? "You" : `Player ${k + 1}`);
const seatTag = (k) => (k === 0 ? "You" : String(k + 1));

function blank(n) {
  return { numPlayers: n, hands: Array.from({ length: n }, () => []), turn: 0, table: [], tableSeat: null, passed: Array(n).fill(false), finishOrder: [], openingCard: null, played: [] };
}

export async function mountScenarioEditor(container, { scenario, agents = [], askRank, askStrength, askControl, onPlay }) {
  const draw = await import("./cards-svg.js");
  const arr = (x) => (Array.isArray(x) ? x : []);
  let s = blank(CONFIGS[scenario?.numPlayers] ? scenario.numPlayers : 4);
  if (scenario) {
    const raw = JSON.parse(JSON.stringify(scenario));
    s = { ...s, ...raw, table: arr(raw.table), hands: s.hands.map((_, i) => arr(raw.hands?.[i])), passed: s.passed.map((_, i) => !!raw.passed?.[i]), finishOrder: arr(raw.finishOrder), played: [] };
    s.turn = Number.isInteger(raw.turn) ? raw.turn : null;
    s.tableSeat = Number.isInteger(raw.tableSeat) ? raw.tableSeat : null;
    s.openingCard = Number.isInteger(raw.openingCard) ? raw.openingCard : null;
  }
  const loadProblems = scenario ? validateScenario(scenario) : null; // shown until the first edit
  let dirty = false;
  let target = "seat:0";
  let blind = !scenario; // a loaded link shows every hand as given
  const size = () => CONFIGS[s.numPlayers].handSize;
  const fullCounts = () => s.hands.map((_, k) => (k === 0 ? 0 : size()));
  let counts = fullCounts();
  let countsEdited = false; // until someone types a count, the hidden counts follow the cards left
  // The cards still held by the other seats, split evenly: whatever was dealt, less your hand, the
  // table and the played pile.
  const autoCounts = () => {
    const dealt = Math.min(buildDeck(CONFIGS[s.numPlayers].numDecks).length, size() * s.numPlayers);
    let left = Math.max(0, dealt - s.hands[0].length - s.table.length - s.played.length);
    const c = s.hands.map(() => 0);
    for (let k = 1; left > 0 && c.some((x, i) => i > 0 && x < size()); k = (k % (s.numPlayers - 1)) + 1)
      if (c[k] < size()) c[k]++, left--;
    return c;
  };
  let hidden = null; // { key, hands }: the random fill for blind seats, kept until its inputs change

  const blindHands = () => {
    const key = JSON.stringify([s.numPlayers, s.hands[0], s.table, s.played, counts]);
    if (hidden?.key !== key) {
      const used = new Set([...s.hands[0], ...s.table, ...s.played]);
      const free = buildDeck(CONFIGS[s.numPlayers].numDecks).filter((c) => !used.has(c));
      for (let i = free.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [free[i], free[j]] = [free[j], free[i]];
      }
      let at = 0;
      hidden = { key, hands: counts.map((c, k) => (k === 0 ? [] : free.slice(at, (at += c)))) };
    }
    return hidden.hands;
  };
  const handsNow = () => (blind ? s.hands.map((h, k) => [...(k === 0 ? h : blindHands()[k])]) : s.hands.map((h) => [...h]));
  const blindShort = () => {
    if (!blind) return 0;
    const free = buildDeck(CONFIGS[s.numPlayers].numDecks).length - s.hands[0].length - s.table.length - s.played.length;
    return Math.max(0, counts.reduce((a, b) => a + b, 0) - free);
  };
  const out = () => ({
    numPlayers: s.numPlayers,
    hands: handsNow(),
    turn: s.turn,
    table: s.table.length ? [...s.table] : null,
    tableSeat: s.table.length ? s.tableSeat : null,
    passed: [...s.passed],
    finishOrder: [...s.finishOrder],
    openingCard: s.openingCard,
  });
  const problems = () => {
    if (!dirty && loadProblems !== null) return loadProblems;
    const short = blindShort();
    if (short) return [`not enough cards left to deal the hidden hands (${short} short); lower a count`];
    return validateScenario(out()).map((p) =>
      p
        .replace(/seat 0 (has|holds|is)\b/g, (_, v) => `You ${{ has: "have", holds: "hold", is: "are" }[v]}`)
        .replace(/seat (\d+)/g, (_, k) => seatLabel(Number(k))),
    );
  };
  // Seats with no cards are out; seats with cards are not.
  const held = (k) => (blind && k > 0 ? counts[k] : s.hands[k].length);
  const syncOut = () => {
    s.finishOrder = s.finishOrder.filter((k) => held(k) === 0);
    for (let k = 0; k < s.numPlayers; k++) if (held(k) === 0 && !s.finishOrder.includes(k)) s.finishOrder.push(k);
  };

  container._seAbort?.abort();
  container.innerHTML =
    `<style>${draw.CARD_CSS}</style><div class="scengrid se-root"><section class="panel se-form"></section>` +
    `<aside class="panel"><h3>Check</h3><div class="se-check" aria-live="polite"></div><div class="se-strength" aria-live="polite"></div><div class="se-control" aria-live="polite"></div><div class="se-net"></div>` +
    `<div class="se-actions"><button type="button" class="btn ghost se-play">Play from here</button><button type="button" class="btn ghost se-copy">Copy link</button></div></aside></div>`;
  const form = container.querySelector(".se-form");
  const check = container.querySelector(".se-check");
  const playBtn = container.querySelector(".se-play");
  const copyBtn = container.querySelector(".se-copy");
  // Blind strength shows only for a fresh deal: your full hand placed, nothing on the table or played.
  // Control (4 players only) needs every hand: shown in "Deal them" once all four are full, else a note in Blind.
  const showStrength = mountStrength(container.querySelector(".se-strength"), { askStrength, agents });
  const showControl = mountControl(container.querySelector(".se-control"), { askControl, agents });
  let strengthKey = null;
  let controlKey = null;
  const refreshStrength = () => {
    const fresh = !s.table.length && !s.played.length && !s.finishOrder.length && s.hands[0].length === size();
    const key = fresh ? `${s.numPlayers}:${[...s.hands[0]].sort((a, b) => a - b)}` : null;
    if (key !== strengthKey) {
      strengthKey = key;
      showStrength(s.numPlayers, fresh ? [...s.hands[0]] : null);
    }
    const four = fresh && s.numPlayers === 4;
    const full = four && !blind && s.hands.every((h) => h.length === size());
    const cKey = full ? JSON.stringify(s.hands.map((h) => [...h].sort((a, b) => a - b))) : four && blind ? "note" : null;
    if (cKey === controlKey) return;
    controlKey = cKey;
    showControl(full ? s.hands.map((h) => [...h]) : null, cKey === "note" ? "Control needs all 4 hands: pick Deal them to place everyone's cards." : "");
  };
  mountRankPanel(container.querySelector(".se-net"), {
    agents,
    askRank,
    draw,
    auto: false,
    getScenario: () => (problems().length ? null : out()),
  });

  const where = (c) => {
    if (s.table.includes(c)) return "table";
    if (s.played.includes(c)) return "played";
    const k = s.hands.findIndex((h) => h.includes(c));
    return k >= 0 ? `seat:${k}` : null;
  };
  const list = (zone) => (zone === "table" ? s.table : zone === "played" ? s.played : s.hands[Number(zone.slice(5))]);

  function clickCard(c) {
    dirty = true;
    const here = where(c) === target;
    // remove every copy of the card id, so a duplicate loaded from a bad URL is cleaned up too
    s.table = s.table.filter((x) => x !== c);
    s.played = s.played.filter((x) => x !== c);
    s.hands = s.hands.map((h) => h.filter((x) => x !== c));
    if (!here) list(target).push(c);
    if (here && s.openingCard === c) s.openingCard = null;
    syncOut();
    render();
  }

  function render() {
    if (blind && !countsEdited) (counts = autoCounts()), syncOut();
    // Cards on the table with nobody named as their player: the nearest seat before the one to
    // act that still holds cards.
    if (s.table.length && s.tableSeat === null && s.turn !== null)
      for (let i = 1; i < s.numPlayers; i++) {
        const k = (s.turn - i + s.numPlayers) % s.numPlayers;
        if (held(k) > 0) {
          s.tableSeat = k;
          break;
        }
      }
    const n = s.numPlayers;
    const cfg = CONFIGS[n];
    container.classList.toggle("decks2", cfg.numDecks === 2);
    const probs = problems();
    const seats = [...Array(n).keys()];
    const opt = (v, label, cur) => `<option value="${v}"${String(cur) === String(v) ? " selected" : ""}>${esc(label)}</option>`;
    const zones = blind ? ["seat:0", "table", "played"] : [...seats.map((k) => `seat:${k}`), "table", "played"];
    const zoneName = (z) => (z === "table" ? "Table" : z === "played" ? "Played" : seatLabel(Number(z.slice(5))));
    if (!zones.includes(target)) target = "seat:0";
    const leadHand = s.turn !== null && !s.table.length && !(blind && s.turn > 0) ? s.hands[s.turn] : [];

    form.innerHTML =
      `<h2>Set up a position</h2><p class="se-help">Pick who you're dealing to, then tap cards to give them. Tap a placed card to take it back.</p>` +
      `<div class="row se-top">` +
      `<label class="field"><span>Players</span><select class="se-n">${[3, 4, 5, 6, 7, 8].map((k) => opt(k, k, n)).join("")}</select></label>` +
      `<label class="field"><span>To play</span><select class="se-turn">${s.turn === null ? opt("", "choose…", "") : ""}${seats.map((k) => opt(k, seatLabel(k), s.turn)).join("")}</select></label>` +
      `<label class="field"><span>Must include</span><select class="se-open"${leadHand.length ? "" : " disabled"}>${opt("", "—", s.openingCard ?? "")}${leadHand.map((c) => opt(c, cardText(c), s.openingCard)).join("")}</select></label></div>` +
      `<fieldset class="field se-mode"><legend>Other players' hands</legend><div class="seg seg2">` +
      `<label><input type="radio" name="se-mode" value="blind"${blind ? " checked" : ""}><span>Blind</span></label>` +
      `<label><input type="radio" name="se-mode" value="deal"${blind ? "" : " checked"}><span>Deal them</span></label></div>` +
      `<p class="aside">${blind ? "Like a real game: you see only your own cards. The rest are dealt to the others at random." : "Place every player's cards yourself."} ` +
      `${cfg.numDecks} deck${cfg.numDecks > 1 ? "s" : ""}, up to ${cfg.handSize} cards each.</p></fieldset>` +
      `<div class="zones" role="group" aria-label="Deal cards to">${zones
        .map((z) => `<button type="button" data-target="${z}" class="${target === z ? "on" : ""}" aria-pressed="${target === z}">${esc(zoneName(z))} · ${list(z).length}</button>`)
        .join("")}</div>` +
      `<div class="zonecards">${list(target).length ? draw.cardsSvg(list(target)) : `<span class="aside">No cards yet. Tap cards below to deal them to ${esc(zoneName(target))}.</span>`}</div>` +
      `<div class="picker">${buildDeck(cfg.numDecks)
        .map((c) => {
          const w = where(c);
          const tag = w === null ? "" : w === "table" ? "T" : w === "played" ? "P" : seatTag(Number(w.slice(5)));
          const label = `${draw.cardName(c)}${w === "played" ? ", already played" : w ? `, with ${w === "table" ? "the table" : zoneName(w)}` : ""}`;
          return `<button type="button" class="pk${w !== null ? " used" : ""}${w === target ? " here" : ""}" data-card="${c}" aria-pressed="${w === target}" aria-label="${esc(label)}">${draw.cardSvg(c)}${tag ? `<span class="tag">${tag}</span>` : ""}</button>`;
        })
        .join("")}</div>` +
      `<h3>Who's still in</h3><div class="se-seatrows">${seats
        .map((k) => {
          const place = s.finishOrder.indexOf(k);
          const count =
            blind && k > 0
              ? `<label class="se-count"><input type="number" class="se-cnt" data-seat="${k}" min="0" max="${cfg.handSize}" value="${counts[k]}" aria-label="${esc(seatLabel(k))} cards"> cards</label>`
              : `<span class="se-count">${held(k)} card${held(k) === 1 ? "" : "s"}</span>`;
          const up = place > 0 ? `<button type="button" class="se-up" data-seat="${k}" aria-label="${esc(seatLabel(k))} went out earlier">▲</button>` : "";
          return (
            `<div class="se-seatrow${s.turn === k ? " se-acting" : ""}"><b>${esc(seatLabel(k))}</b>${count}` +
            `<label><input type="checkbox" class="se-pass" data-seat="${k}"${s.passed[k] ? " checked" : ""}> passed</label>` +
            `${place >= 0 ? `<span class="se-place">out ${place + 1}${["st", "nd", "rd"][place] ?? "th"}</span>${up}` : ""}</div>`
          );
        })
        .join("")}</div>` +
      `<div class="row se-tablerow"><label class="field"><span>Table played by</span><select class="se-tseat"${s.table.length ? "" : " disabled"}>${opt("", "choose…", s.tableSeat ?? "")}${seats.map((k) => opt(k, seatLabel(k), s.tableSeat)).join("")}</select></label>` +
      `<button type="button" class="btn ghost se-deal">Random deal</button>${blind ? `<button type="button" class="btn ghost se-shuffle">Reshuffle hidden</button>` : ""}</div>`;

    check.innerHTML = !dirty && !scenario
      ? `<p class="aside">Deal yourself some cards to start, or hit Random deal.</p>`
      : probs.length
      ? `<ul class="problems">${probs.map((p) => `<li>${esc(p.charAt(0).toUpperCase() + p.slice(1))}.</li>`).join("")}</ul>`
      : `<p class="se-ok">Ready. ${esc(seatLabel(s.turn))} to play.</p>`;
    playBtn.disabled = copyBtn.disabled = probs.length > 0 || (!dirty && !scenario);
    refreshStrength();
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
        Object.assign(s, { hands: d.hands, turn: d.leaderSeat, table: [], tableSeat: null, passed: Array(s.numPlayers).fill(false), finishOrder: [], openingCard: d.openingCard, played: [] });
        counts = d.hands.map((h, k) => (k === 0 ? 0 : h.length));
        countsEdited = false;
        hidden = null;
        if (blind) {
          s.hands = s.hands.map((h, k) => (k === 0 ? h : []));
          if (d.leaderSeat !== 0) s.openingCard = null; // the leader's real cards are reshuffled away
        }
      });
    }
    if (t.closest(".se-shuffle")) return change(() => (hidden = null));
    const up = t.closest(".se-up");
    if (up) {
      return change(() => {
        const i = s.finishOrder.indexOf(Number(up.dataset.seat));
        [s.finishOrder[i - 1], s.finishOrder[i]] = [s.finishOrder[i], s.finishOrder[i - 1]];
      });
    }
  });
  playBtn.addEventListener("click", () => onPlay?.(out()));
  copyBtn.addEventListener("click", () => {
    const url = `${serverOrigin()}/#scenario=${encodeScenario(out())}`;
    (navigator.clipboard?.writeText(url) ?? Promise.reject())
      .then(() => {
        copyBtn.textContent = "Copied";
        setTimeout(() => (copyBtn.textContent = "Copy link"), 1500);
      })
      .catch(() => prompt("Copy this link", url));
  });
  form.addEventListener("change", (e) => {
    const t = e.target;
    const seat = Number(t.dataset.seat);
    if (t.matches(".se-n")) {
      dirty = true;
      s = blank(Number(t.value));
      counts = fullCounts();
      countsEdited = false;
      hidden = null;
      target = "seat:0";
      return render();
    }
    change(() => {
      const v = t.value === "" ? null : Number(t.value);
      if (t.matches(".se-turn")) (s.turn = v), (s.openingCard = null);
      else if (t.matches(".se-tseat")) s.tableSeat = v;
      else if (t.matches(".se-open")) s.openingCard = v;
      else if (t.matches(".se-pass")) s.passed[seat] = t.checked;
      else if (t.matches(".se-cnt")) (countsEdited = true), (counts[seat] = Math.max(0, Math.min(size(), Math.floor(v ?? 0)))), syncOut();
      else if (t.name === "se-mode") {
        if (t.value === "blind") {
          // what you dealt becomes the hidden counts
          counts = s.hands.map((h, k) => (k === 0 ? 0 : h.length || size()));
          countsEdited = true; // the hands you placed decide the counts
          s.hands = s.hands.map((h, k) => (k === 0 ? h : []));
          if (s.turn > 0) s.openingCard = null;
        } else s.hands = handsNow(); // the random fill becomes real, editable hands
        blind = t.value === "blind";
        hidden = null;
        syncOut();
      }
    });
  });
  render();
}
