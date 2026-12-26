// The backgrounds added after the first four: Light and Dark (plain, free), and the scene ones (Casino, Moon,
// Pool), all seen from above. Catches a background with no look, no Locker tile or a missing scene file; the dart leaking
// out of Casino; seats or the Pool bob losing their place on a re-render; and the two
// pile behaviours the scenes rely on: Casino's dart stays stuck in its cards, and the plays under the top carry the clock
// Pool sinks them by.
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { register } from "node:module";
import { test } from "node:test";

register("./qa-ui-hooks.mjs", import.meta.url);
const { tableHtml } = await import("../client/render.js");
const { BACKGROUNDS, ITEMS, LOOT } = await import("../client/cosmetics.js");
const read = (f) => readFileSync(new URL(`../${f}`, import.meta.url), "utf8");
const skins = read("client/skins.css"), locker = read("client/locker.css");

test("every background but Patio has a skin block and a Locker tile; each scene it names exists", () => {
  for (const [k] of BACKGROUNDS.filter(([k]) => k !== "patio")) {
    assert.match(skins, new RegExp(`\\[data-skin="${k}"\\] \\{ --bg: #`), `${k}: skin tokens`);
    assert.match(locker, new RegExp(`\\.sc-${k} \\{`), `${k}: Locker tile`);
    for (const m of skins.matchAll(new RegExp(`\\[data-skin="${k}"\\][^{]*\\{[^}]*url\\(/skins/([a-z-]+\\.svg)\\)`, "g")))
      assert.ok(existsSync(new URL(`../client/skins/${m[1]}`, import.meta.url)), `${k}: ${m[1]} exists`);
  }
  assert.ok(existsSync(new URL("../client/skins/dart.svg", import.meta.url)), "the dart landing's picture");
});

test("Light and Dark: free to everyone, so never crate loot, and no scene behind the page", () => {
  for (const k of ["light", "dark"]) {
    assert.equal(ITEMS.get(`bg:${k}`).rarity, "free");
    assert.ok(!LOOT.some((it) => it.id === `bg:${k}`));
    assert.doesNotMatch(skins, new RegExp(`\\[data-skin="${k}"\\]::after`), `${k} draws no scene`);
  }
  for (const k of ["casino", "moon", "pool"]) assert.ok(LOOT.some((it) => it.id === `bg:${k}`), `${k} comes from crates`);
});

test("Casino's dart: rolled only while you wear Casino; ?playfx=dart forces it there and nowhere else", () => {
  const app = read("client/app.js");
  assert.match(app, /const SKIN_FX = \{ casino: \[\["dart", 0\.\d+\]\] \};/);
  assert.match(app, /const mine = \[\.\.\.\(SKIN_FX\[root\.dataset\.skin\] \?\? \[\]\), \.\.\.RARE_FX\];/);
  assert.match(app, /const forced = FORCE_FX\.filter\(\(k\) => mine\.some\(\(\[n\]\) => n === k\)\);/);
  assert.match(app, /for \(const \[k, p\] of SKIN_FX\[root\.dataset\.skin\] \?\? \[\]\)/);
  // a dart play seen in another background (a friend's Casino threw it) is drawn as an ordinary play
  const css = read("client/extras.css").replace(/\/\*[\s\S]*?\*\//g, "");
  const sels = css.match(/[^,{}]*\.play\.fx-dart[^,{}]*(?=[,{])/g);
  assert.ok(sels.length >= 7, "the dart's rules");
  for (const sel of sels) assert.match(sel, /\[data-skin="casino"\] \.play\.fx-dart/, sel.trim());
});

test("top-down scenes: Moon is centred, not anchored to a horizon at the bottom; Casino is a red carpet, one table, two lamps and a roulette table", () => {
  for (const k of ["moon"]) assert.match(skins, new RegExp(`\\[data-skin="${k}"\\]::after \\{[^}]*background-position: center;`), k);
  // Casino: the carpet and the lamplight on it on the body's ::after (z-index -3; the page's ::before is the loading veil,
  // motion.css, hidden once the page is up: the room went with it); the dark over it, the lit places cut out (the
  // body's ::before, -2); the lamps, the dust in their light and the turning roulette table on the ::after (-2, later)
  const room = skins.match(/html\[data-skin="casino"\] body::after \{([^}]*)\}/)[1];
  assert.doesNotMatch(skins, /(^|\n)(html)?\[data-skin="casino"\]::before/, "nothing of the room on the loading veil's layer");
  assert.match(room, /z-index: -3;[^]*casino-glow\.svg\)[^]*casino-glow\.svg\)[^]*casino-carpet\.svg\)[^]*var\(--red\)/);
  // one blend mode per layer: a missing one repeats the list from the top, and a lamp or the carpet would blend
  let depth = 0, layers = 1;
  for (const c of room.match(/background: ([^;]*);/)[1]) { depth += c === "(" ? 1 : c === ")" ? -1 : 0; if (c === "," && !depth) layers++; }
  assert.equal(room.match(/background-blend-mode: ([^;]*);/)[1].split(",").length, layers);
  const dark = skins.match(/html\[data-skin="casino"\] body::before \{([^}]*)\}/)[1];
  assert.match(dark, /z-index: -2;/);
  // the mask is the whole screen less the lit places: three of them, one more layer than composite steps it needs
  assert.equal(dark.match(/--lit: ([^;]*);/)[1].match(/radial-gradient/g).length, 3);
  assert.match(dark, /\bmask: linear-gradient\(#000 0 0\), var\(--lit\); mask-composite: subtract, add, add, add;/);
  assert.match(dark, /-webkit-mask: linear-gradient\(#000 0 0\), var\(--lit\); -webkit-mask-composite: source-out, source-over, source-over, source-over;/);
  assert.match(skins, /\[data-skin="casino"\] \{ --tablex: [\d.]+%; --tabley: [\d.]+%; --lamps: url\(\/skins\/casino-lamp\.svg\)[^;]*url\(\/skins\/casino-lamp\.svg\)[^;]*; \}/);
  // the table's light follows the table: off the middle on a desktop, where the scores stand beside it
  assert.match(skins, /@media \(min-width: 961px\) and \(min-height: 501px\) \{ \[data-skin="casino"\] \{ --tablex: [\d.]+%; --tabley: [\d.]+%; \} \}/);
  assert.equal((skins.match(/at var\(--tablex\) var\(--tabley\)/g) ?? []).length, 2, "the table's pool of light and its cut in the dark");
  assert.match(skins, /\[data-skin="casino"\]::after \{ z-index: -2; background: var\(--lamps\), url\(\/skins\/casino-dust\.svg\)[^;]*url\(\/skins\/casino-dust\.svg\)[^;]*url\(\/skins\/casino-roulette\.svg\) left var\(--wheelx\)/);
  // where motion is reduced only the still lamps stay: no floating dust, no turning wheel
  assert.match(skins, /@media \(prefers-reduced-motion: reduce\) \{ \[data-skin="casino"\]::after \{ background: var\(--lamps\); \} \}/);
  const casino = skins.slice(skins.indexOf("/* ============ Casino:"), skins.indexOf("/* ============ Moon:"));
  assert.deepEqual([...new Set([...casino.matchAll(/url\(\/skins\/([a-z-]+\.svg)\)/g)].map((m) => m[1]))].sort(), ["casino-card.svg", "casino-carpet.svg", "casino-dust.svg", "casino-felt.svg", "casino-glow.svg", "casino-lamp.svg", "casino-rail.svg", "casino-roulette.svg", "seat-casino.svg"]);
  // one red: every red Casino paints with is --red or a dark/warm layer over it
  assert.doesNotMatch(casino, /#(?:b42638|8a1626|7d1424|9e1b2c|6b101c)/i, "no second red");
  // that red is the first Casino's carpet crimson, and the carpet tile is laid on it
  assert.match(casino, /--red: #861521;/);
  assert.match(read("client/skins/casino-carpet.svg"), /<rect width="120" height="120" fill="#861521"\/>/);
  // your hand's tray (the column's ::after, z-index -1) lies over the carpet (-3)
  const tray = skins.match(/@supports \(anchor-name: --a\) \{([\s\S]*?)\n\}/)[1];
  assert.match(tray, /\.tablecol > \.handtop \{ anchor-name: --tray; \}/);
  assert.match(tray, /\.tablecol::after \{[^}]*z-index: -1;[^}]*top: calc\(anchor\(--tray top\)/);
  // the empty space behind the Moon is not busy: its play buttons need no backing panel
  assert.doesNotMatch(skins.split("\n").find((l) => l.includes(".actions:not(.start)")), /"moon"/);
  // nor Casino's: its controls sit on its flat tray, unshaded
  assert.doesNotMatch(skins.match(/\[data-skin\]:is\(([^)]*)\) \.actions:not\(\.start\)/)[1], /"casino"/);
});

test("Casino's roulette wheel and dust: every SMIL timing is valid, so they move, and the ball comes to rest in a pocket", () => {
  const smil = (f) => [...read(`client/skins/${f}`).matchAll(/<animate(?:Transform)? ([^>]*)values="([^"]+)" keyTimes="([^"]+)"(?: keySplines="([^"]+)")?/g)];
  const anims = smil("casino-roulette.svg"), dust = smil("casino-dust.svg");
  assert.equal(anims.length, 4, "the rotor; the ball's run round, its drop and its fade");
  assert.ok(dust.length >= 2, "the dust drifts");
  // SMIL drops an animation whose keyTimes do not run 0..1 in order, or do not pair with its values (or a spline's with
  // its keySplines): the piece would never move
  for (const [, head, v, kt, ks] of [...anims, ...dust]) {
    const t = kt.split(";").map(Number);
    assert.equal(t.length, v.split(";").length); assert.equal(t[0], 0); assert.equal(t.at(-1), 1);
    assert.ok(t.every((x, i) => !i || x >= t[i - 1]), "keyTimes in order");
    if (head.includes('calcMode="spline"')) assert.equal(ks.split(";").length, t.length - 1);
  }
  // the ball rides in the rotor's frame: where its angle holds still it sits in the middle of a pocket (37 of them), not on a fret
  const ball = anims.find(([, head]) => head.includes('calcMode="spline"'))[2].split(";").map((x) => Number(x.split(" ")[0]));
  const rests = ball.filter((a, i) => i && a === ball[i - 1]);
  assert.ok(rests.length >= 2);
  for (const a of rests) assert.ok(Math.abs(((a / (360 / 37)) % 1) - 0.5) < 0.01, `${a} is a pocket's middle`);
});

test("rare landings are the same for everyone: rolled from the play itself, not Math.random", () => {
  const app = read("client/app.js");
  const rare = app.slice(app.indexOf("function seedRoll"), app.indexOf("const podOf"));
  assert.doesNotMatch(rare, /Math\.random/);
  const seedRoll = new Function(`${rare.slice(0, rare.indexOf("function rareFx"))}; return seedRoll;`)();
  assert.equal(seedRoll("ABCD:1:7:2:40"), seedRoll("ABCD:1:7:2:40"), "same play, same roll in every browser");
  assert.notEqual(seedRoll("ABCD:1:7:2:40"), seedRoll("ABCD:1:8:2:40"));
  const rolls = Array.from({ length: 20000 }, (_, i) => seedRoll(`ABCD:1:${i}:2:40`));
  assert.ok(rolls.every((r) => r >= 0 && r < 1));
  const spin = rolls.filter((r) => r < 0.015).length / rolls.length; // spin's 1.5%
  assert.ok(spin > 0.01 && spin < 0.02, `about 1.5% of plays roll the first rare landing (${spin})`);
  // every call site hands it the play's table, hand, move number, seat and cards
  assert.match(app, /rareFx\(`\$\{S\.lobby\?\.code\}:\$\{S\.lobby\?\.handNumber\}:\$\{playNo\}:\$\{seat\}:\$\{key\(cards\)\}`\)/);
});

test("Casino's tray slides away when you go out and back when you're dealt in or watch a hand; a redraw resumes the slide", () => {
  const col = (tray) => tableHtml({ lobby, st, selected: new Set(), canPlay: true, canPass: false, pile: [], land: null, tray }).match(/<div class="tablecol([^"]*)"( style="[^"]*")?>/);
  assert.deepEqual(col(undefined).slice(1), ["", undefined], "a table drawn without a tray says nothing");
  assert.deepEqual(col({ up: true, el: null }).slice(1), ["", undefined]);
  assert.deepEqual(col({ up: false, el: null }).slice(1), [" trayaway", undefined]);
  assert.deepEqual(col({ up: true, el: 120.4 }).slice(1), [" trayin", ' style="--tel:120ms"']);
  assert.deepEqual(col({ up: false, el: 80 }).slice(1), [" trayout", ' style="--tel:80ms"']);
  // the slides run back from --tel and hold their end, and only the top edge moves (to the column's foot: nothing to scroll)
  const ms = {};
  for (const k of ["trayin", "trayout"]) ms[k] = Number(skins.match(new RegExp(`\\.tablecol\\.${k}::after \\{ animation: ${k} ([.\\d]+)s [^;]*calc\\(var\\(--tel, 0ms\\) \\* -1\\) both; \\}`))[1]) * 1000;
  assert.match(skins, /@keyframes trayin \{ from \{ top: 100%;[^}]*\} \}/); assert.match(skins, /@keyframes trayout \{ to \{ top: 100%;[^}]*\} \}/);
  assert.match(skins, /\.tablecol\.trayaway::after \{ top: 100%;/);
  // app.js keeps the slide's clock at least as long as either slide runs; up while you hold a hand or watch one
  const app = read("client/app.js");
  assert.ok(Number(app.match(/const TRAY_MS = (\d+);/)[1]) >= Math.max(ms.trayin, ms.trayout));
  assert.match(app, /const trayUp = !st\.finishOrder\.includes\(joined\.seat\) \|\| \(S\.view !== null && !!st\.hands\);/);
});

test("Casino's wordmark is a roulette reel: each letter lands on its colour, mixed or (now and then) all gold; reduced motion only lands", () => {
  const app = read("client/app.js");
  const reel = app.slice(app.indexOf("const REEL_GOLD"), app.indexOf("new MutationObserver(reelLogo)"));
  // the landing colours: the same three in app.js (the spin) and skins.css (where they rest)
  const ink = JSON.parse(reel.match(/const REEL_INK = (\{[^}]*\});/)[1].replace(/(\w):/g, '"$1":'));
  for (const [k, c] of Object.entries(ink)) assert.match(skins, new RegExp(`\\[data-skin="casino"\\] \\.rl\\.${k} \\{ color: ${c}; \\}`));
  // the face a letter stops on wears its landing colour: count back from it over the faces it turns through
  const start = new Function("cycle", "land", "faces", `return ${reel.match(/start = (\(cycle\.indexOf\(land\)[^;]*% 3);/)[1]};`);
  const cycle = ["r", "g", "y"];
  for (let i = 0; i < 7; i++) for (const land of cycle) { const faces = 2 * (5 + i); assert.equal(cycle[(start(cycle, land, faces) + faces) % 3], land, `letter ${i} lands ${land}`); }
  assert.match(reel, /const turns = 5 \+ i, A = 360 \* turns/);
  // a mixed landing is rerolled if it comes up all gold: only the jackpot looks like that
  assert.match(reel, /while \(!gold && lands\.every\(\(c\) => c === "y"\)\);/);
  assert.match(reel, /done = calm\.matches \|\| el >= reelDur\(word\.length - 1\)/);
  // it spins again when home opens and when you tap any wordmark, and a tap never selects its text
  assert.match(reel, /if \(skin === "casino" && \(REEL\.skin !== "casino" \|\| \(home && !REEL\.home\)\)\) spinReel\(\);/);
  assert.match(app, /document\.addEventListener\("click", \(e\) => \{ if \(root\.dataset\.skin === "casino" && e\.target\.closest\?\.\("\.wordmark, \.hero h1"\)\) \{ spinReel\(\); reelLogo\(\); \} \}\);/);
  assert.match(skins, /:is\(\.wordmark, \.hero h1\):has\(\.rl\) \{ cursor: pointer; user-select: none; -webkit-user-select: none; pointer-events: auto; \}/); // the game header's logo lets taps through otherwise
  assert.match(read("client/mobile.css"), /\.mbrand \{[^}]*pointer-events: none;/);
  // its letters stay on one line, and all gold they glint after the last one stops
  assert.match(skins, /\[data-skin="casino"\] :is\(\.wordmark, \.hero h1\):has\(\.rl\) \{ white-space: nowrap; \}/);
  assert.match(skins, /\[data-skin="casino"\] \.jackpot \.rl \{ animation: reelglint [^;]*calc\(var\(--i\) \* \d+ms - var\(--jel, 0ms\)\) both; \}/);
});

test("Pool: a sunk play never fades out of sight, however deep", () => {
  const to = skins.match(/@keyframes sink \{[\s\S]*?\bto \{[^}]*opacity: calc\(1 - var\(--k\) \* ([.\d]+)\)/);
  assert.ok(to, "the sink keyframes");
  assert.ok(3 * Number(to[1]) <= 0.6, "three steps down (the deepest) keeps at least 40% opacity");
});

test("Casino, in a game and its lobby: seats are placed by the room there is, clear of the rail and the tray; the furniture stands clear too", () => {
  const mobile = read("client/mobile.css");
  const rule = (sel) => { const i = mobile.indexOf(sel + " {"); assert.ok(i >= 0, sel); return mobile.slice(i, mobile.indexOf("}", i)); };
  const col = 'html:root[data-skin="casino"] .tablegrid.tablegrid .tablecol';
  // the table is what the seats above and below leave of the height between the top bar and the tray, or of the width
  assert.match(rule(col), /--seats: calc\(var\(--gp\) \* 2 \+ var\(--sup\) \* 2 \+ var\(--sdn\) \+ var\(--sme\)\);\s*--r: max\(var\(--rmin\), min\(var\(--rw\), \(var\(--hall\) - var\(--seats\)\) \/ 2\)\);/);
  // the rail is 35% of the ring (style.css .disc inset 15%), a seat's own spot 44% (render.js flat): --off starts there
  assert.match(rule(`${col} .ring`), /width: calc\(var\(--r\) \/ \.35\);/);
  assert.match(rule(`${col} .ring .pod.pod`), /--off: calc\(var\(--r\) \+ var\(--gp\) \+ [^;]* - 44cqw\);\s*margin: calc\(var\(--uy\) \* var\(--off\)\) 0 0 calc\(var\(--ux\) \* var\(--off\)\);/);
  // on a phone on its side the tray is under your hand only: the table stands beside it
  assert.match(mobile, /html\[data-skin="casino"\] \.tablecol::after \{ left: calc\(anchor\(--tray left\) - \d+px\); \}/);
  assert.match(rule('html[data-skin="casino"]:has(.tablegrid)'), /--wheely: 200vh;/);
  assert.match(skins, /casino-roulette\.svg\) left var\(--wheelx\) top var\(--wheely\)/);
});

test("seats: Casino has a chair behind each player, the seats back from the rail (on a phone up and down only, the side seats centred in their gap); Pool players bob on a phase kept across re-renders", () => {
  assert.match(skins, /html:root\[data-skin="casino"\] \.ring \.pod \.av::before \{ display: block;[^}]*url\(\/skins\/seat-casino\.svg\)/);
  assert.match(skins, /\[data-skin="casino"\] \{ --seatout: [\d.]+cqw; \}/);
  const mobile = read("client/mobile.css");
  assert.match(mobile, /\.ring \.pod \{ margin-left: calc\(var\(--ux, 0\) \* \(16px - 1\.5cqw\)\);\s*margin-top: calc\(var\(--uy, 0\) \* \(10px \+ var\(--seatout, 0px\)\)\); \}/);
  const out = [...tableHtml({ lobby, st, selected: new Set(), canPlay: true, canPass: false, pile: [], land: null }).matchAll(/--ux:(-?[\d.]+);--uy:(-?[\d.]+)/g)].map((m) => [Number(m[1]), Number(m[2])]);
  assert.deepEqual(out.map(([x, y]) => [Math.round(x) + 0, Math.round(y) + 0]), [[0, 1], [-1, 0], [0, -1], [1, 0]], "you below, then round the table");
  // the bob's period in the CSS and the phase render.js hands each seat must agree, or a re-render jumps the bob
  const bob = skins.match(/\[data-skin="pool"\] \.ring \.pod \.av \{ animation: bob (\d+)s ease-in-out var\(--bph, 0ms\) infinite; \}/);
  assert.ok(bob, "the bob rule");
  const pods = [...tableHtml({ lobby, st, selected: new Set(), canPlay: true, canPass: false, pile: [], land: null }).matchAll(/--bph:(-?\d+)ms/g)].map((m) => Number(m[1]));
  assert.equal(pods.length, n);
  for (const b of pods) assert.ok(b <= 0 && b > -Number(bob[1]) * 1000, `--bph ${b} within one ${bob[1]}s period`);
  assert.equal(new Set(pods).size, n, "each seat bobs on its own beat");
});

const n = 4;
const lobby = { code: "ABCD", phase: "hand", host: 0, numPlayers: n, numDecks: 1, target: 6, moveSecs: 0, botWait: "1", rated: false, scores: Array(n).fill(0),
  seats: Array.from({ length: n }, (_, i) => ({ kind: i === 0 ? "human" : "bot", name: i === 0 ? "Host" : "", connected: true, agent: null })) };
const st = { seat: 0, turn: 0, hand: [17], hands: null, table: { cards: [40], pattern: { kind: "single" } }, tableSeat: 2, finishOrder: [], passed: Array(n).fill(false),
  cardsLeft: [1, 3, 3, 3], history: [], timeLeft: null, numDecks: 1 };
const plays = (html) => [...html.matchAll(/<div class="(play[^"]*)" style="([^"]*)"/g)].map((m) => ({ cls: m[1], style: m[2] }));
const pile = [{ seat: 1, cards: [9], fx: "dart" }, { seat: 3, cards: [20], fx: "spin" }, { seat: 2, cards: [40], fx: "dart" }];

test("pile: a dart stays on its play landed or not; any other landing only while the top play lands", () => {
  const landing = plays(tableHtml({ lobby, st, selected: new Set(), canPlay: true, canPass: false, pile, land: 300 }));
  assert.deepEqual(landing.map((p) => p.cls), ["play old fx-dart", "play old", "play top land fx-dart"]);
  const settled = plays(tableHtml({ lobby, st, selected: new Set(), canPlay: true, canPass: false, pile, land: null }));
  assert.deepEqual(settled.map((p) => p.cls), ["play old fx-dart", "play old", "play top fx-dart"]);
});

test("pile: the plays under the top carry its landing clock as --sk (Pool sinks them by it); none once it has landed", () => {
  const landing = plays(tableHtml({ lobby, st, selected: new Set(), canPlay: true, canPass: false, pile, land: 300 }));
  for (const p of landing.slice(0, -1)) { assert.match(p.style, /--sk:300ms/); assert.doesNotMatch(p.style, /--el|--fx/); }
  assert.match(landing.at(-1).style, /--el:300ms/); assert.doesNotMatch(landing.at(-1).style, /--sk/);
  const settled = plays(tableHtml({ lobby, st, selected: new Set(), canPlay: true, canPass: false, pile, land: null }));
  for (const p of settled) assert.doesNotMatch(p.style, /--sk|--el/);
  // Pool counts depth from the end of the pile, so the milk drawn first in it never shifts a play's depth
  assert.match(skins, /\[data-skin="pool"\] \.pile > \.play\.old:nth-last-child\(3\) \{ --k: 2; \}/);
});

