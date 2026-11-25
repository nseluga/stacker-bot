// Pure view functions: plain data in, HTML string out. No game or network state here.
import { cardText } from "/engine/cards.js";
import { cardBackSvg, cardSvg, cardsSvg } from "./cards-svg.js";

export const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

const ordinal = (n) => ["1st", "2nd", "3rd"][n] ?? `${n + 1}th`;
const actionText = (a) => (a === "pass" ? "passed" : `played ${a.map(cardText).join(" ")}`);

// A button; `pending` shows a working state and disables it.
const btn = (act, label, { disabled = false, pending = false, cls = "" } = {}) =>
  `<button type="button" data-act="${act}" class="${cls}"${disabled || pending ? " disabled" : ""}>${pending ? esc(label) + "…" : esc(label)}</button>`;

export function homeHtml({ name, pending }) {
  const nums = [3, 4, 5, 6, 7, 8].map((n) => `<option value="${n}"${n === 4 ? " selected" : ""}>${n}</option>`).join("");
  return `
<section><h2>Your name</h2>
<label>Name <input id="name" value="${esc(name)}" maxlength="24" autocomplete="nickname"></label></section>
<section><h2>Create a lobby</h2>
<label>Players <select id="numPlayers">${nums}</select></label>
<label>Match target (points) <input id="target" type="number" min="1" value="6"></label>
${btn("create", "Create lobby", { pending })}</section>
<section><h2>Join a lobby</h2>
<label>Code <input id="code" maxlength="12" autocapitalize="characters" autocomplete="off"></label>
${btn("join", "Join", { pending })}</section>
<section><a href="#scenario=">Scenario editor</a></section>`;
}

// Join form for /#lobby=CODE when this browser has no seat in it.
export const joinHtml = ({ code, name, pending }) => `
<section><h2>Join lobby ${esc(code)}</h2>
<label>Name <input id="name" value="${esc(name)}" maxlength="24" autocomplete="nickname"></label>
<input id="code" type="hidden" value="${esc(code)}">
${btn("join", "Join", { pending })}</section>`;

export function lobbyHtml({ lobby, seat, agents, link, pending }) {
  const isHost = lobby.host === seat;
  const rows = lobby.seats.map((s, i) => {
    let who = s.kind === "open" ? "<em>open</em>" : esc(s.name) + (s.kind === "bot" ? " (bot)" : s.connected ? "" : " (disconnected)");
    if (i === seat) who += " (you)";
    if (i === lobby.host) who += " (host)";
    let control = "";
    if (isHost && s.kind !== "human") {
      const opts = [`<option value=""${s.kind === "open" ? " selected" : ""}>open</option>`]
        .concat(agents.map((a) => `<option value="${esc(a)}"${s.kind === "bot" && s.name.split(" ")[0] === a ? " selected" : ""}>${esc(a)}</option>`));
      control = `<select data-seat="${i}" aria-label="Seat ${i + 1}">${opts.join("")}</select>`;
    }
    return `<li><span class="seatno">${i + 1}</span> ${who} ${control}</li>`;
  }).join("");
  const full = lobby.seats.every((s) => s.kind !== "open");
  return `
<section><h2>Lobby ${esc(lobby.code)}</h2>
<p>${lobby.numPlayers} players, first to ${lobby.target} points.</p>
<p>Share: <input readonly value="${esc(link)}" class="link" aria-label="Share link" onfocus="this.select()"></p>
<ol class="seats">${rows}</ol>
${isHost ? btn("start", "Start", { disabled: !full, pending }) + (full ? "" : " <small>Fill every open seat first.</small>") : "<p>Waiting for the host to start.</p>"}
<p>${btn("leave", "Leave", { cls: "secondary" })}</p></section>`;
}

function scoreList(lobby) {
  return `<ul class="scores">${lobby.seats.map((s, i) => `<li>${esc(s.name || "seat " + (i + 1))}: <b>${lobby.scores[i] ?? 0}</b></li>`).join("")}</ul>`;
}

export function tableHtml({ lobby, st, selected, canPlay, canPass, pending, history = 5 }) {
  const names = lobby.seats.map((s, i) => s.name || `Seat ${i + 1}`);
  const mine = st.turn === st.seat;
  const others = names.map((name, i) => {
    if (i === st.seat) return "";
    const marks = [];
    const place = st.finishOrder.indexOf(i);
    if (place >= 0) marks.push(`out (${ordinal(place)})`);
    else if (st.passed[i]) marks.push("passed");
    if (st.thinking === i) marks.push("thinking…");
    return `<li class="${st.turn === i ? "turn" : ""}"><b>${esc(name)}</b> ${st.cardsLeft[i]} left${marks.length ? `<br><small>${marks.join(", ")}</small>` : ""}${st.turn === i ? `<br><small>to play</small>` : ""}</li>`;
  }).join("");
  const felt = st.table
    ? `<div class="played">${cardsSvg(st.table.cards, { small: false })}</div><p>${esc(names[st.tableSeat])} played this (${esc(st.table.pattern?.kind ?? "")})</p>`
    : `<p>${st.turn === null ? "" : `${esc(names[st.turn])} ${mine ? "(you) lead" : "leads"} — nothing on the table`}</p>`;
  const hist = st.history.slice(-history).map((h) => `<li>${esc(names[h.seat])} ${esc(actionText(h.action))}</li>`).join("");
  const hand = st.hand.map((id) =>
    `<button type="button" class="cardbtn" data-card="${id}" aria-pressed="${selected.has(id)}" aria-label="${cardText(id)}">${cardSvg(id, { selected: selected.has(id) })}</button>`).join("");
  const note = mine
    ? st.openingCard !== null ? `Your turn. Your play must include ${cardText(st.openingCard)}.` : "Your turn."
    : st.turn === null ? "" : `Waiting for ${esc(names[st.turn])}.`;
  const out = st.finishOrder.includes(st.seat) ? "<p>You are out of this hand.</p>" : "";
  return `
<section class="topbar"><span>${esc(names[st.seat])} (you), first to ${lobby.target}</span>${scoreList(lobby)}</section>
<section><ul class="others">${others}</ul></section>
<section class="felt" aria-label="Table">${felt}</section>
<section><ul class="history">${hist}</ul></section>
<section><p class="note"><b>${note}</b></p>${out}
<div class="hand">${hand}</div>
<p>${btn("play", "Play", { disabled: !canPlay, pending })} ${btn("pass", "Pass", { disabled: !canPass, pending })}</p>
<p>${btn("leave", "Leave match", { cls: "secondary" })}</p></section>`;
}

export function handOverHtml({ lobby, over, seat, reviewing, pending }) {
  const names = lobby.seats.map((s, i) => s.name || `Seat ${i + 1}`);
  const rows = names.map((n, i) => `<tr><td>${esc(n)}</td><td>+${over.points[i]}</td><td>${over.scores[i]}</td></tr>`).join("");
  const win = over.matchWinner !== null
    ? `<p class="winner"><b>${esc(names[over.matchWinner])} wins the match!</b></p>`
    : lobby.seats && over.scores.some((s) => s >= lobby.target) ? "<p>Tied at the top: play another hand.</p>" : "";
  const next = over.matchWinner === null
    ? lobby.host === seat ? btn("nextHand", "Next hand", { pending }) : "<span>Waiting for the host to deal the next hand.</span>"
    : btn("leave", "Back to home", { cls: "secondary" });
  return `
<section><h2>Hand over</h2>${win}
<table><thead><tr><th>Player</th><th>This hand</th><th>Total (to ${lobby.target})</th></tr></thead><tbody>${rows}</tbody></table>
<p>${next} ${btn("review", reviewing ? "Hide review" : "Review hand", { cls: "secondary" })}</p>
<div id="review"></div></section>`;
}
