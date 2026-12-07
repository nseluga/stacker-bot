// Emotes: which strings count as one emoji, and the server relays them to the table with a one-a-second limit.
import assert from "node:assert/strict";
import { after, test } from "node:test";
import WebSocket from "ws";

import { isEmote, lastEmote } from "../client/emote.js";
import { startServer } from "../server/index.js";

// catches: skin tones / ZWJ families / flags / keycaps refused, or text, digits, two emoji, a half flag let through.
test("emote: one emoji of any kind passes; text, digits and pairs don't", () => {
  for (const ok of ["😀", "👍🏽", "👨‍👩‍👧", "🇺🇸", "❤️", "❤", "🏳️‍🌈", "#️⃣", "🫠"]) assert.ok(isEmote(ok), ok);
  for (const bad of ["a", "1", "#", "😀😀", "😀a", "🇺", "", "x".repeat(500), "😀".repeat(20), 5, null, undefined, {}]) assert.ok(!isEmote(bad), JSON.stringify(bad));
  assert.equal(lastEmote("haha 😂"), "😂");
  assert.equal(lastEmote("haha"), null);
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

// catches: emote not relayed to other seats, wrong seat attached, rate limit missing, bad emoji relayed.
test("emote: relayed to everyone with the sender's seat; a second within 1 s and a non-emoji are not; the fixed phrase is", async () => {
  const server = await startServer({ botDelayMs: 0 });
  servers.push(server);
  const host = client(server.port), guest = client(server.port);
  await Promise.all([host.open, guest.open]);
  host.send({ type: "create", name: "host", numPlayers: 4 });
  const { code } = await host.until((m) => m.type === "joined");
  guest.send({ type: "join", code, name: "guest" });
  assert.equal((await guest.until((m) => m.type === "joined")).seat, 1);

  guest.send({ type: "emote", emoji: "👍🏽" });
  for (const c of [host, guest]) assert.deepEqual(await c.until((m) => m.type === "emote"), { type: "emote", seat: 1, emoji: "👍🏽" });
  guest.send({ type: "emote", emoji: "😂" }); // inside the second: dropped
  guest.send({ type: "emote", emoji: "hello" });
  await guest.until((m) => m.type === "error");
  host.send({ type: "emote", emoji: "🎉" }); // another seat has its own limit
  await guest.until((m) => m.emoji === "🎉");
  assert.deepEqual(guest.msgs.filter((m) => m.type === "emote").map((m) => m.emoji), ["👍🏽", "🎉"]);
  // catches: the fixed phrase refused, or any other text let through as a "phrase".
  await new Promise((r) => setTimeout(r, 1100));
  guest.send({ type: "emote", emoji: "keep it calm" });
  await guest.until((m) => m.type === "error" && guest.msgs.filter((x) => x.type === "error").length === 2);
  host.send({ type: "emote", emoji: "Keep it calm" });
  assert.deepEqual(await guest.until((m) => m.emoji === "Keep it calm"), { type: "emote", seat: 0, emoji: "Keep it calm" });
  host.ws.close(); guest.ws.close();
});
