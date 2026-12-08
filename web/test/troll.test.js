// Bot banter rules (server/troll.js): which moments make a bot emote, and which bot.
import assert from "node:assert/strict";
import { test } from "node:test";

import { card } from "../engine/cards.js";
import { PASS } from "../engine/game.js";
import { classify } from "../engine/patterns.js";
import { ANY_BOT, onDeal, onHandOver, onMove } from "../server/troll.js";
import { isCustom, isEmote, isText } from "../client/emote.js";

const play = (cards, leading = false) => ({ cards, pattern: classify(cards, 1, leading) });
const bots = (...seats) => (s) => seats.includes(s);
const said = (out) => out.map(([, e]) => e);
const base = { isBot: bots(1, 2), passRun: 0, trickRun: 0, trickOver: false, handBefore: 10, handAfter: 9, trick: [] };
// rank indices: 0 = "3" ... 11 = "A", 12 = "2".

// catches: drop sack missed on a 6+ rank jump or fired on exactly 5; its kind not "always".
test("troll: a bot beating the table by more than 5 ranks drops sack, every time", () => {
  const over = onMove({ ...base, seat: 1, action: play([card(7, 0)]), table: play([card(1, 0)]).pattern, tableSeat: 0 });
  assert.deepEqual(over.find(([, e]) => e === "drop-sack"), [1, "drop-sack", "always"]);
  const five = onMove({ ...base, seat: 1, action: play([card(6, 0)]), table: play([card(1, 0)]).pattern, tableSeat: 0 });
  assert.ok(!said(five).includes("drop-sack"));
  const person = onMove({ ...base, seat: 0, action: play([card(9, 0)]), table: play([card(1, 0)]).pattern, tableSeat: 1 });
  assert.ok(!said(person).includes("drop-sack"));
});

// catches: a bot beating a person's 2 or bomb unremarked, a bomb or last card unremarked, a person's 2 unremarked.
test("troll: bot plays and people's 2s", () => {
  const two = play([card(12, 0)]).pattern;
  assert.ok(said(onMove({ ...base, seat: 1, action: play([card(12, 3)]), table: two, tableSeat: 0 })).includes("thank you for your service"));
  const quad = [0, 1, 2, 3].map((s) => card(4, s));
  const bomb = onMove({ ...base, seat: 1, action: play(quad), table: two, tableSeat: 0, handAfter: 0 });
  assert.ok(said(bomb).includes("💣") && said(bomb).includes("👋"));
  assert.ok(said(onMove({ ...base, seat: 1, action: play([card(9, 0)]), table: null, handAfter: 1 })).includes("1 card. No pressure."));
  const early = onMove({ ...base, seat: 0, action: play([card(12, 0)], true), table: null, handBefore: 12 });
  assert.deepEqual(early, [[ANY_BOT, "🫡", "once"], [ANY_BOT, "was that the plan?", "once"]]);
});

// catches: trick-end lines given to the wrong seat or to a person; popcorn when the bot itself was trading.
test("troll: tricks", () => {
  const led = play([card(2, 0)], true), won = play([card(4, 0)]);
  const trick = [{ seat: 0, action: led }, { seat: 1, action: won }, { seat: 2, action: PASS }, { seat: 0, action: PASS }];
  const out = onMove({ ...base, seat: 0, action: PASS, table: won.pattern, tableSeat: 1, trickOver: true, winner: 1, trick, trickRun: 2, passRun: 3 });
  assert.deepEqual(out.filter(([w]) => w === 1).map(([, e]) => e), ["that was a test. you failed", "🤡", "😴"]);
  assert.ok(said(out).includes("you can pass, it's allowed"));
  // Seats 0 and 1 traded plays; bot 2 sits out: popcorn. Bot 1 passing on a trick it played in: none.
  const watch = onMove({ ...base, seat: 2, action: PASS, table: won.pattern, tableSeat: 1, trick: trick.slice(0, 3) });
  assert.ok(said(watch).includes("🍿"));
  const again = [...trick.slice(0, 2), { seat: 0, action: play([card(9, 0)]) }, { seat: 1, action: PASS }];
  assert.ok(!said(onMove({ ...base, seat: 1, action: PASS, table: again[2].action.pattern, tableSeat: 0, trick: again })).includes("🍿"));
});

// catches: end-of-hand lines for bots' own cards, gg ez to a non-winner, rematch to the last-placed bot.
test("troll: deal, hand over and match over", () => {
  assert.equal(onDeal(1, bots(1))[0][0], 1);
  assert.deepEqual(onDeal(0, bots(1)), []);
  const hands = [[card(12, 0)], [], Array.from({ length: 10 }, (_, i) => card(i, 0))];
  const out = onHandOver({ hands, numDecks: 1, isBot: bots(1), matchWinner: 1, scores: [3, 7, 2] });
  assert.deepEqual(said(out), ["bold of you to hold that", "🧂", "gg ez"]);
  const second = onHandOver({ hands: [[], [], []], numDecks: 1, isBot: bots(1, 2), matchWinner: 0, scores: [7, 4, 2] });
  assert.deepEqual(second, [[1, "rematch? I need the practice (I don't)", "end"]]);
});

// catches: a line the client would refuse or truncate (over 60 characters, not an emoji or picture token).
test("troll: every line is a valid emote", async () => {
  const src = (await import("node:fs")).readFileSync(new URL("../server/troll.js", import.meta.url), "utf8");
  const lines = [...src.matchAll(/, "([^"]+)", "(?:once|end|always)"\]/g)].map((m) => m[1]);
  assert.equal(lines.length, 21);
  for (const l of lines) assert.ok(isEmote(l) || isCustom(l) || isText(l), l);
});
