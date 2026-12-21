// Emotes: which strings count as one emoji, and the server relays them to the table with a one-a-second limit.
import assert from "node:assert/strict";
import { after, test } from "node:test";
import WebSocket from "ws";

import { existsSync, mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

import { emoteMs, isCustom, isEmote, isPhrase, isSaid, isText, lastEmote, parseFavs, serializeFavs, toggleFav } from "../client/emote.js";
import { maskText } from "../server/names.js";
import { startServer } from "../server/index.js";

// catches: skin tones / ZWJ families / flags / keycaps refused, or text, digits, two emoji, a half flag let through.
test("emote: one emoji of any kind passes; text, digits and pairs don't", () => {
  for (const ok of ["😀", "👍🏽", "👨‍👩‍👧", "🇺🇸", "❤️", "❤", "🏳️‍🌈", "#️⃣", "🫠"]) assert.ok(isEmote(ok), ok);
  for (const bad of ["a", "1", "#", "😀😀", "😀a", "🇺", "", "x".repeat(500), "😀".repeat(20), 5, null, undefined, {}]) assert.ok(!isEmote(bad), JSON.stringify(bad));
  assert.equal(lastEmote("haha 😂"), "😂");
  assert.equal(lastEmote("haha"), null);
});

// catches: a phrase or picture token missed, an unknown token taken for a picture, text over 60 characters or with a
// newline / control character let through, the filter not masking a listed word (or masking clean text).
test("emote: phrases, the picture token and typed text", () => {
  for (const p of ["Keep it calm", "Lay it down", "beech"]) assert.ok(isPhrase(p) && isSaid(p) && !isCustom(p), p);
  assert.ok(isCustom("drop-sack") && !isSaid("drop-sack"));
  for (const bad of ["drop-bag", "toString", "constructor", "", null]) assert.ok(!isCustom(bad), String(bad));
  for (const ok of ["gg", "nice hand!", "x".repeat(60), "  padded  ", "😀".repeat(60), "héllo wörld"]) assert.ok(isText(ok), ok);
  for (const bad of ["", "   ", "x".repeat(61), "a\nb", "a\rb", "a\tb", "a\u0000b", "a\u007fb", "a\u0085b", "a\u2028b", "a\u2029b", "a\u202Eb", "a\u2066b", 5, null, undefined, ["hi"]]) assert.ok(!isText(bad), JSON.stringify(bad));
  assert.equal(emoteMs("😀"), 2500);
  assert.equal(emoteMs("Lay it down"), 2500);
  assert.equal(emoteMs("drop-sack"), 2500);
  assert.equal(emoteMs("nice hand"), 4000);
  assert.equal(maskText("you fucking donkey"), "you ****ing donkey");
  assert.equal(maskText("nice hand, well played"), "nice hand, well played");
});

const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
function client(port) {
  const ws = new WebSocket(`ws://localhost:${port}/ws`), msgs = [];
  ws.on("message", (d) => msgs.push(JSON.parse(d)));
  const until = (pred, ms = 5000) => new Promise((res, rej) => {
    const t0 = Date.now(), tick = () => { const m = msgs.find(pred); if (m) return res(m); if (Date.now() - t0 > ms) return rej(new Error(`timeout; got ${JSON.stringify(msgs.slice(-3))}`)); setTimeout(tick, 10); };
    tick();
  });
  return { ws, msgs, until, send: (m) => ws.send(JSON.stringify(m)), open: new Promise((r) => ws.once("open", r)) };
}

// catches: emote not relayed to other seats, wrong seat attached, rate limit missing, bad input relayed, a phrase or
// picture token refused, typed text not trimmed or not masked.
test("emote: relayed with the sender's seat; one a second per seat; phrases, the picture and typed text pass; long, multi-line, control and non-string input do not", async () => {
  const server = await startServer({ botDelayMs: 0 });
  servers.push(server);
  const [host, guest, c2, c3] = [0, 1, 2, 3].map(() => client(server.port));
  await Promise.all([host, guest, c2, c3].map((c) => c.open));
  host.send({ type: "create", name: "host", numPlayers: 4 });
  const { code } = await host.until((m) => m.type === "joined");
  for (const [i, c] of [guest, c2, c3].entries()) {
    c.send({ type: "join", code, name: `p${i + 1}` });
    assert.equal((await c.until((m) => m.type === "joined")).seat, i + 1);
  }
  const errors = () => guest.msgs.filter((m) => m.type === "error").length;

  guest.send({ type: "emote", emoji: "👍🏽" });
  for (const c of [host, guest]) assert.deepEqual(await c.until((m) => m.type === "emote"), { type: "emote", seat: 1, emoji: "👍🏽" });
  guest.send({ type: "emote", emoji: "😂" }); // inside the second: dropped
  // 61 characters, a newline, a control character, an empty message, and tokens that are not strings: each an error.
  for (const [n, bad] of ["x".repeat(61), "two\nlines", "bell\u0007", "   ", 42, { token: "drop-sack" }, null].entries()) {
    guest.send({ type: "emote", emoji: bad });
    await guest.until(() => errors() === n + 1);
  }
  host.send({ type: "emote", emoji: "🎉" }); // another seat has its own limit
  await guest.until((m) => m.emoji === "🎉");
  c2.send({ type: "emote", emoji: "Go high" }); // an older client's name: goes out as "Lay it down"
  assert.deepEqual(await guest.until((m) => m.emoji === "Lay it down"), { type: "emote", seat: 2, emoji: "Lay it down" });
  c3.send({ type: "emote", emoji: "not calm enough" });
  assert.deepEqual(await guest.until((m) => m.emoji === "not calm enough"), { type: "emote", seat: 3, emoji: "not calm enough" });
  assert.deepEqual(guest.msgs.filter((m) => m.type === "emote").map((m) => m.emoji), ["👍🏽", "🎉", "Lay it down", "not calm enough"]);

  await new Promise((r) => setTimeout(r, 1100));
  guest.send({ type: "emote", emoji: "  nice hand  " }); // typed text: trimmed
  assert.deepEqual(await host.until((m) => m.emoji === "nice hand"), { type: "emote", seat: 1, emoji: "nice hand" });
  host.send({ type: "emote", emoji: "x".repeat(60) }); // 60 is the most
  await guest.until((m) => m.emoji === "x".repeat(60));
  c2.send({ type: "emote", emoji: "you fucking donkey" }); // a listed word is masked before anyone gets it
  assert.equal((await guest.until((m) => m.seat === 2 && m.emoji !== "Lay it down")).emoji, "you ****ing donkey");
  assert.ok(!JSON.stringify(c2.msgs).includes("fucking"));
  for (const c of [host, guest, c2, c3]) c.ws.close();
});

// catches: a report not written, written without the names or the reported seat's messages, or with a message the
// filter should have masked; reporting yourself, a bot or an empty chair; report spam.
test("report: appends both names, the reported seat's last messages and t to reports.jsonl; not yourself, not a bot; one per player; a new person in the chair starts clean", async () => {
  const dir = mkdtempSync(path.join(tmpdir(), "stacker-report-"));
  const reportsFile = path.join(dir, "state", "reports.jsonl");
  const server = await startServer({ botDelayMs: 0, reportsFile, resultsFile: path.join(dir, "results.jsonl") });
  servers.push(server);
  const host = client(server.port), guest = client(server.port);
  await Promise.all([host.open, guest.open]);
  guest.send({ type: "rename", pid: "pid-guest-1", name: "Gus" });
  await guest.until((m) => m.type === "profile");
  host.send({ type: "create", name: "host", numPlayers: 4 });
  const { code } = await host.until((m) => m.type === "joined");
  host.send({ type: "setSeat", seat: 2, agent: "random" });
  guest.send({ type: "join", code, name: "guest", pid: "pid-guest-1" });
  await guest.until((m) => m.type === "joined");
  guest.send({ type: "emote", emoji: "shit play" });
  await host.until((m) => m.type === "emote");
  for (const seat of [0, 2, 3, 9, "1"]) { // yourself, a bot, an empty chair, no such seat, not a number
    host.send({ type: "report", seat });
    await host.until(() => host.msgs.filter((m) => m.type === "error").length === [0, 2, 3, 9, "1"].indexOf(seat) + 1);
  }
  assert.ok(!existsSync(reportsFile));
  const t0 = Date.now();
  host.send({ type: "report", seat: 1 });
  assert.deepEqual(await host.until((m) => m.type === "reported"), { type: "reported", seat: 1 });
  host.send({ type: "report", seat: 1 }); // the same player again: answered, nothing more written
  await host.until(() => host.msgs.filter((m) => m.type === "reported").length === 2);
  const read = () => readFileSync(reportsFile, "utf8").trim().split("\n").map((l) => JSON.parse(l));
  assert.equal(read().length, 1);
  const { t, ...rest } = read()[0];
  assert.ok(t >= t0 && t <= Date.now());
  assert.deepEqual(rest, { code, by: { name: "host", lb: null }, about: { name: "guest", lb: "Gus" }, messages: ["**** play"] });
  // The chair changes hands: a report on the new person carries none of the old person's messages.
  const third = client(server.port), next = client(server.port);
  await Promise.all([third.open, next.open]);
  third.send({ type: "join", code, name: "third" });
  await third.until((m) => m.type === "joined");
  guest.send({ type: "leave" });
  await host.until((m) => m.type === "lobby" && m.seats[1].kind === "open");
  next.send({ type: "join", code, name: "next" });
  await next.until((m) => m.type === "joined");
  third.send({ type: "report", seat: 1 });
  await third.until((m) => m.type === "reported");
  const { t: _, ...second } = read()[1];
  assert.deepEqual(second, { code, by: { name: "third", lb: null }, about: { name: "next", lb: null }, messages: [] });
  for (const c of [host, guest, third, next]) c.ws.close();
});

// catches: a new phrase missing from PHRASES; a pinned favorite lost across a reload; invalid or duplicate saved entries kept.
test("emote: new phrases, and favorites survive a pref round-trip", () => {
  for (const p of ["nudie watch", "not calm enough", "chajo", "cyp", "water"]) assert.ok(isPhrase(p) && isSaid(p), p);
  let favs = toggleFav(toggleFav(toggleFav([], "water"), "🥜"), "drop-sack");
  assert.deepEqual(parseFavs(serializeFavs(favs)), ["water", "🥜", "drop-sack"]);
  assert.deepEqual(toggleFav(favs, "🥜"), ["water", "drop-sack"]);
  assert.deepEqual(toggleFav(favs, "random text"), favs);
  assert.deepEqual(parseFavs(JSON.stringify(["water", "water", "nope", 5, null, "😀😀"])), ["water"]);
  for (const bad of [null, "", "{", "{}", '"x"', "5"]) assert.deepEqual(parseFavs(bad), [], String(bad));
});

// catches: the Favorites fold button missing, not hiding All, or All staying hidden while pinning (Edit).
test("emote picker: − folds All away under Favorites, + brings it back, Edit shows it again", () => {
  const html = readFileSync(new URL("../client/index.html", import.meta.url), "utf8");
  const css = readFileSync(new URL("../client/extras.css", import.meta.url), "utf8");
  const app = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
  assert.match(html, /id="emoteedit"[^>]*>Edit<\/button><button type="button" id="emotefold"[^>]*>−<\/button>/);
  assert.match(html, /class="pk-hd pk-all"><span id="emoteallhd">/);
  assert.match(css, /\.emotepop\.folded:not\(\.editing\) :is\(\.pk-all, #emoterecent\)[^{]*\{ display: none; \}/);
  assert.match(app, /\$\("emotefold"\)\.textContent = folded \? "\+" : "−";/);
  assert.match(app, /pref\.set\("emoteFold"/);
});
