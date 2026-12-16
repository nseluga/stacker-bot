// "View as host": the lobby carries the host's background (hostBg) so a player who turns the settings toggle on sees
// the table as the host does. Nobody sees it unless they opt in; it is never saved as their own.
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import { register } from "node:module";
import WebSocket from "ws";

import { startServer } from "../server/index.js";

register("./qa-ui-hooks.mjs", import.meta.url);
const { tableHtml } = await import("../client/render.js");

const tmp = () => path.join(mkdtempSync(path.join(tmpdir(), "hostview-")), "r.jsonl");
const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
async function client(server) {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  const msgs = [];
  ws.on("message", (d) => msgs.push(JSON.parse(d)));
  await new Promise((r) => ws.once("open", r));
  return {
    ws,
    async ask(m, t) {
      const from = msgs.length;
      ws.send(JSON.stringify(m));
      for (let i = 0; i < 300; i++) {
        const hit = msgs.slice(from).find((x) => x.type === "error" || x.type === t);
        if (hit) return hit;
        await new Promise((r) => setTimeout(r, 10));
      }
      throw new Error("no reply " + JSON.stringify(m));
    },
  };
}

// catches: hostBg missing, carrying a guest's background, or not following the host's change.
test("lobby.hostBg: the host's background, null by default, fresh when the host changes it", async () => {
  const s = await startServer({ botDelayMs: 0, models: [], resultsFile: tmp(), gamesFile: tmp(), now: () => Date.parse("2026-12-20T12:00:00-08:00") });
  servers.push(s);
  const h = await client(s), g = await client(s);
  const H = "hostview-host-1", G = "hostview-guest-1";
  await h.ask({ type: "rename", pid: H, name: "Hosty" }, "profile"); // named in Season 1: keeps rooftop
  await g.ask({ type: "rename", pid: G, name: "Guesty" }, "profile");
  await g.ask({ type: "setLook", pid: G, bg: "rooftop" }, "locker");
  const made = await h.ask({ type: "create", name: "Hosty", pid: H, numPlayers: 3 }, "lobby");
  assert.equal(made.hostBg, null);
  const joined = await g.ask({ type: "join", code: made.code, name: "Guesty", pid: G }, "lobby");
  assert.equal(joined.hostBg, null, "a guest's background is not the table's");
  assert.equal((await h.ask({ type: "setLook", pid: H, bg: "rooftop" }, "lobby")).hostBg, "rooftop");
  h.ws.close(); g.ws.close();
});

// catches: the toggle missing for a guest, shown to the host, or the client saving the host's background as yours.
test("settings sheet: View as host toggle for guests only; host view never written to your skin pref", () => {
  const sheet = (hostView) => tableHtml({ lobby: { code: "ABCD", phase: "hand", numPlayers: 3, numDecks: 1, target: 6, host: 0, seats: [{ kind: "human", name: "A" }, { kind: "human", name: "B" }, { kind: "bot", name: "C" }], scores: [0, 0, 0], handNumber: 1, ready: [], readyNeeded: 0 },
    st: { seat: 1, hand: [0, 1], numDecks: 1, table: null, tableSeat: null, passed: [], cardsLeft: [2, 2, 2], finishOrder: [], history: [], turn: 0 }, selected: new Set(), pile: [], sheet: "settings", prefs: { skins: [["", "Patio"]], skin: "", sound: true, hostView } });
  assert.match(sheet(true), /id="hostview" checked/);
  assert.match(sheet(false), /id="hostview"(?! checked)/);
  assert.doesNotMatch(sheet(null), /id="hostview"/);
  const app = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
  assert.match(app, /if \(host === null\) pref\.set\("skin", k\)/);
});

// catches: a watcher not getting hostBg, an unowned background leaking through as the host's, or hostBg staying with a host who left.
test("lobby.hostBg: watchers get it; a bogus pick shows as patio; it follows the host when they leave", async () => {
  const s = await startServer({ botDelayMs: 0, models: [], resultsFile: tmp(), gamesFile: tmp(), now: () => Date.parse("2026-12-20T12:00:00-08:00") });
  servers.push(s);
  const h = await client(s), g = await client(s), w = await client(s);
  const H = "hostview-host-2", G = "hostview-guest-2";
  await h.ask({ type: "rename", pid: H, name: "Hosty2" }, "profile");
  await g.ask({ type: "rename", pid: G, name: "Guesty2" }, "profile");
  await g.ask({ type: "setLook", pid: G, bg: "rooftop" }, "locker");
  const made = await h.ask({ type: "create", name: "Hosty2", pid: H, numPlayers: 3 }, "lobby");
  await g.ask({ type: "join", code: made.code, name: "Guesty2", pid: G }, "lobby");
  await h.ask({ type: "setLook", pid: H, bg: "rooftop" }, "lobby");
  assert.equal((await w.ask({ type: "spectate", code: made.code }, "lobby")).hostBg, "rooftop", "a watcher gets it too");
  assert.equal((await h.ask({ type: "setLook", pid: H, bg: "nope" }, "lobby")).hostBg, "patio", "a background that does not exist is never shown");
  const after = await h.ask({ type: "leave" }, "lobby").catch(() => null);
  const lobby = after ?? (await g.ask({ type: "setLook", pid: G, bg: "rooftop" }, "lobby"));
  assert.notEqual(lobby.host, 0, "host moved off the leaver");
  assert.equal(lobby.hostBg, "rooftop", "hostBg is now the new host's (the guest, who wears rooftop)");
  h.ws.close(); g.ws.close(); w.ws.close();
});

// catches: the My deck toggle missing for a guest, shown to the host, or not swapping the table's deck for yours.
test("settings sheet: My deck toggle for guests only; on, the table is drawn in your own deck", () => {
  const sheet = (myDeck) => tableHtml({ lobby: { code: "ABCD", phase: "hand", numPlayers: 3, numDecks: 1, target: 6, host: 0, seats: [{ kind: "human", name: "A" }, { kind: "human", name: "B" }, { kind: "bot", name: "C" }], scores: [0, 0, 0], handNumber: 1, ready: [], readyNeeded: 0 },
    st: { seat: 1, hand: [0, 1], numDecks: 1, table: null, tableSeat: null, passed: [], cardsLeft: [2, 2, 2], finishOrder: [], history: [], turn: 0 }, selected: new Set(), pile: [], sheet: "settings", prefs: { skins: [["", "Patio"]], skin: "", sound: true, hostView: false, myDeck } });
  assert.match(sheet(true), /id="mydeck" checked/);
  assert.match(sheet(false), /id="mydeck"(?! checked)/);
  assert.doesNotMatch(sheet(null), /id="mydeck"/);
  const app = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
  assert.match(app, /lobby: S\.myDeck && joined\.seat !== lobby\.host \? \{ \.\.\.lobby, deck: myCards\(\) \} : lobby/);
});
