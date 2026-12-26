// Fragment roulette (#roulette, from the Locker): stake fragments on red, black or green and spin. The server spins
// (PROTOCOL.md `bet`, cosmetics.js WHEEL); this page only shows where it landed. Red and black pay 2x, green 14x,
// and the skull pocket (Bust) takes every fragment you hold, not just the stake.
// The spin is a CSS animation whose start time is kept here: a redraw leaves a wheel that is turning alone (patch.js),
// and a page opened again mid-spin picks it up where it is (a negative animation-delay). A frame loop reads the wheel's
// angle to click as each pocket passes the pointer.
import { PAYS, WHEEL } from "./cosmetics.js";
import { rouletteBust, rouletteLose, tick as click, win } from "./sfx.js";
import { lockerFrags, lockerSend } from "./locker.js";

const SPIN_MS = 5200, SLICE = 360 / WHEEL.length;
const COLOR = { red: "#c8343e", black: "#211f27", green: "#1f9d55", skull: "#4a1f6e" };
const NAME = { red: "Red", black: "Black", green: "Green", skull: "Bust" };
const reduce = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
// stake: what the next bet puts on; rest: the wheel's angle at rest; spin: the spin under way ({ from, to, at, pocket,
// on, stake, change, before }); waiting: a bet sent, no answer yet; last: the last result; history: recent pockets.
const R = { stake: 10, rest: 0, spin: null, waiting: false, last: null, history: [] };

// The wheel: one wedge per pocket, clockwise from the top; the green says its payout, the skull is a skull.
const WHEEL_SVG = (() => {
  const c = 110, r = 100, pt = (deg, rr) => [c + rr * Math.sin((deg * Math.PI) / 180), c - rr * Math.cos((deg * Math.PI) / 180)];
  const wedges = WHEEL.map((p, i) => {
    const a0 = i * SLICE - SLICE / 2, a1 = a0 + SLICE, [x0, y0] = pt(a0, r), [x1, y1] = pt(a1, r), [lx, ly] = pt(i * SLICE, 76);
    const label = p === "skull" ? "💀" : p === "green" ? `${PAYS.green}×` : "";
    return `<path d="M${c} ${c}L${x0.toFixed(2)} ${y0.toFixed(2)}A${r} ${r} 0 0 1 ${x1.toFixed(2)} ${y1.toFixed(2)}Z" fill="${COLOR[p]}" stroke="#e4ae39" stroke-width="1.2"/>` +
      (label ? `<text x="${lx.toFixed(2)}" y="${ly.toFixed(2)}" transform="rotate(${i * SLICE} ${lx.toFixed(2)} ${ly.toFixed(2)})" text-anchor="middle" dominant-baseline="central" font-size="${p === "skull" ? 17 : 12}" font-weight="900" fill="#fff">${label}</text>` : "");
  }).join("");
  return `<svg viewBox="0 0 220 220" aria-hidden="true"><circle cx="${c}" cy="${c}" r="${r + 7}" fill="#2e2c33" stroke="#e4ae39" stroke-width="3"/>${wedges}` +
    `<circle cx="${c}" cy="${c}" r="34" fill="#2e2c33" stroke="#e4ae39" stroke-width="3"/><circle cx="${c}" cy="${c}" r="12" fill="#e4ae39"/></svg>`;
})();

const spinning = () => !!R.spin;
// What the page shows you hold: while it spins, your stake is on the table (and a Bust's loss isn't known yet).
const shown = () => (R.spin ? R.spin.before - R.spin.stake : lockerFrags());

export function rouletteHtml() {
  const frags = shown(), stake = Math.max(1, Math.min(R.stake, Math.max(1, frags)));
  const busy = spinning() || R.waiting, broke = frags < 1;
  const wheelStyle = R.spin
    ? `--from:${R.spin.from}deg;--to:${R.spin.to}deg;--ms:${SPIN_MS}ms;animation-delay:${-Math.round(performance.now() - R.spin.at)}ms`
    : `transform:rotate(${R.rest}deg)`;
  const chip = (d, label) => `<button type="button" class="btn ghost chipbtn" data-act="rlStake" data-d="${d}"${busy || broke ? " disabled" : ""}>${label}</button>`;
  const bet = (on) => `<button type="button" class="btn rlbet rl-${on}" data-act="rlBet" data-on="${on}"${busy || broke ? " disabled" : ""}><b>${NAME[on]}</b><span>pays ${PAYS[on]}×</span></button>`;
  const l = R.last;
  const result = R.spin ? `<p class="rlres">Spinning…</p>`
    : !l ? `<p class="rlres aside">Pick a stake, then a colour.</p>`
    : WHEEL[l.pocket] === "skull" ? `<p class="rlres bust"><b>💀 BUST</b> You lost all ${-l.change} fragment${l.change === -1 ? "" : "s"}.</p>`
    : l.change > 0 ? `<p class="rlres win"><b>${NAME[WHEEL[l.pocket]]}!</b> You won ${l.change + l.stake} (+${l.change}).</p>`
    : `<p class="rlres lose"><b>${NAME[WHEEL[l.pocket]]}.</b> You lost ${l.stake}.</p>`;
  const hist = R.history.map((p) => `<i class="rl-${WHEEL[p]}" title="${NAME[WHEEL[p]]}"></i>`).join("");
  return `<div class="lkback"><a class="backlink" href="#locker"><span aria-hidden="true">‹</span>Locker</a></div>
<div class="narrow roulette"><section class="panel"><h2>Fragment roulette</h2>
<p class="rlbal"><b>${frags}</b> fragment${frags === 1 ? "" : "s"}</p>
<div class="rlstage"><i class="rlptr" aria-hidden="true"></i><div class="rlwheel${R.spin ? " spinning" : ""}" style="${wheelStyle}">${WHEEL_SVG}</div></div>
${result}<div class="rlhist" aria-label="Recent spins">${hist}</div>
<div class="rlstake"><span class="aside">Stake</span><b>${broke ? 0 : stake}</b>${chip("min", "1")}${chip("-10", "−10")}${chip("+10", "+10")}${chip("+100", "+100")}${chip("half", "½")}${chip("all", "All in")}</div>
<div class="rlbets">${bet("red")}${bet("black")}${bet("green")}</div>
<p class="aside rlrules">Red and black pay 2×, green pays 14×. Land on 💀 <b>Bust</b> (1 pocket in ${WHEEL.length}) and you lose <b>every fragment you have</b>, not just your bet.${broke ? " You have no fragments to bet: repeats from crates give you more." : ""}</p>
</section></div>`;
}

// A tap on the page. Returns true when it handled it (app.js redraws).
export function onRouletteClick(act, el) {
  if (act === "rlStake") {
    const have = lockerFrags(), d = el.dataset.d;
    R.stake = d === "min" ? 1 : d === "half" ? Math.floor(have / 2) : d === "all" ? have : R.stake + Number(d);
    R.stake = Math.max(1, Math.min(have, R.stake));
    return true;
  }
  if (act === "rlBet") {
    const have = lockerFrags(), stake = Math.max(1, Math.min(R.stake, have));
    if (spinning() || R.waiting || have < 1) return false;
    R.waiting = true;
    R.pending = { stake, before: have };
    clearTimeout(R.waitTimer);
    R.waitTimer = setTimeout(() => { R.waiting = false; dispatchEvent(new Event("lockerchange")); }, 6000); // an error reply never comes back here
    lockerSend({ type: "bet", stake, on: el.dataset.on });
    return true;
  }
  return false;
}

// The server's answer (a `locker` reply with `bet`): spin to its pocket, then show the result.
export function onBet(m) {
  const b = m.bet;
  if (!b || !Number.isInteger(b.pocket)) return;
  clearTimeout(R.waitTimer);
  R.waiting = false;
  const before = R.pending?.before ?? m.frags - b.change;
  R.pending = null;
  const jitter = (Math.random() - 0.5) * SLICE * 0.7;
  const land = (((-b.pocket * SLICE - R.rest) % 360) + 360) % 360;
  const from = R.rest, to = R.rest + 360 * 6 + land + jitter;
  R.spin = { from, to, at: performance.now(), pocket: b.pocket, on: b.on, stake: b.stake, change: b.change, before };
  const spin = R.spin;
  if (!reduce()) tick(spin);
  setTimeout(() => {
    if (R.spin !== spin) return;
    R.rest = to % 360;
    R.spin = null;
    R.last = { pocket: b.pocket, stake: b.stake, change: b.change };
    R.history = [b.pocket, ...R.history].slice(0, 14);
    R.stake = Math.max(1, Math.min(R.stake, lockerFrags()));
    const p = WHEEL[b.pocket];
    if (location.hash === "#roulette") {
      if (p === "skull") rouletteBust();
      else if (b.change > 0) win(p === "green" ? "legendary" : "rare");
      else rouletteLose();
    }
    dispatchEvent(new Event("lockerchange")); // app.js redraws the page
  }, reduce() ? 0 : SPIN_MS);
  dispatchEvent(new Event("lockerchange"));
}

// A click each time a pocket passes the pointer, read from whichever wheel element is on the page now.
function tick(spin) {
  let at = null;
  const step = () => {
    if (R.spin !== spin) return;
    const w = document.querySelector(".rlwheel");
    if (w) {
      const m = new DOMMatrixReadOnly(getComputedStyle(w).transform);
      const deg = (Math.atan2(m.b, m.a) * 180) / Math.PI;
      const under = ((Math.round(-deg / SLICE) % WHEEL.length) + WHEEL.length) % WHEEL.length;
      if (at !== null && under !== at && location.hash === "#roulette") click();
      at = under;
    }
    requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

