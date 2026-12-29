// Edge cases of the v1.0 / v0.1 switch: the season turning under a waiting or running table, every other way into a
// seat, ranked <-> casual and table size changes, long runs and overlapping tables. Scripted stand-ins play the two
// nets and record who was asked to move. All data here is made up.
import assert from "node:assert/strict";
import { after, test } from "node:test";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { register } from "node:module";
import { tmpdir } from "node:os";
import path from "node:path";
import WebSocket from "ws";

import { greedyAgent } from "../engine/agents.js";
import { legalPlays } from "../engine/moves.js";
import { CLIENT_VERSION } from "../client/net.js";
import { startServer } from "../server/index.js";

const OLD = "specialist-v0.1", NEW = "specialist-v1.0";
const DEC = Date.UTC(2026, 11, 24, 12), JAN = Date.UTC(2027, 0, 5, 12);
const pid = (i) => `qa-made-up-pid-${i}`, who = (i) => `Made Up ${i}`;

// A server whose clock the test moves. december: true seeds a season-2 file; false also starts season 3.
async function boot({ january = false, names = 4, served = [NEW, OLD], ...options } = {}) {
  const clock = { t: january ? JAN + 1000 : DEC + 1000 }, acts = { [NEW]: 0, [OLD]: 0 };
  const agents = {};
  for (const a of served) agents[a] = { act: (...args) => (acts[a]++, greedyAgent.act(...args)), rank: async (obs, actions) => actions.map((action, i) => ({ action, value: -i })) };
  const resultsFile = path.join(mkdtempSync(path.join(tmpdir(), "qa-edge-")), "r.jsonl");
  const lines = [{ type: "season", n: 2, t: DEC }];
  if (january) lines.push({ type: "season", n: 3, t: JAN });
  for (let i = 0; i < names; i++) lines.push({ type: "name", name: who(i), id: pid(i) });
  writeFileSync(resultsFile, lines.map((l) => JSON.stringify(l)).join("\n") + "\n");
  const server = await startServer({ botDelayMs: 0, now: () => clock.t, resultsFile, gamesFile: null, agents, rulers: {}, ...options });
  after(() => server.close());
  const read = () => readFileSync(resultsFile, "utf8").trim().split("\n").map((l) => JSON.parse(l));
  // Bot seats of each version in every match recorded since season 3 began.
  const seats = () => {
    const all = read(), from = all.findIndex((l) => l.type === "season" && l.n === 3);
    const players = all.slice(from < 0 ? all.length : from).filter((l) => l.type === "match" && l.rated).flatMap((l) => l.players);
    return { [NEW]: players.filter((p) => p.id === "bot:" + NEW).length, [OLD]: players.filter((p) => p.id === "bot:" + OLD).length };
  };
  return { server, clock, acts, read, seats };
}

async function connect(server) {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws?v=${CLIENT_VERSION}`);
  const c = { ws, log: [], waiters: [], lobby: null, over: null, joined: null, autoplay: false };
  ws.on("message", (d) => {
    const m = JSON.parse(d);
    c.log.push(m);
    if (m.type === "lobby") c.lobby = m;
    if (m.type === "joined") c.joined = m;
    if (c.autoplay && m.type === "state" && m.turn === m.seat && !m.sweep) {
      const plays = legalPlays(m.hand, m.numDecks, m.table ? m.table.pattern : null, m.openingCard);
      ws.send(JSON.stringify({ type: "move", action: plays.length ? plays[0].cards : "pass" }));
    }
    if (c.autoplay && m.type === "handOver" && m.matchWinner === null) ws.send(JSON.stringify({ type: "nextHand" }));
    c.waiters = c.waiters.filter((w) => !w(m));
  });
  c.until = (pred) => new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`timeout; last ${JSON.stringify(c.log.slice(-2))}`)), 30000);
    c.waiters.push((m) => (pred(m) ? (clearTimeout(timer), resolve(m), true) : false));
  });
  c.ask = (msg, type) => {
    const got = c.until((m) => m.type === type || m.type === "error");
    ws.send(JSON.stringify(msg));
    return got;
  };
  await c.until((m) => m.type === "hello");
  return c;
}

const RANKED = { numPlayers: 4, target: 6, moveSecs: 30 };
// Player i hosts; `humans - 1` more players join; every other seat is a bot asked for as `pick`.
async function table(server, { i = 0, humans = 1, pick = NEW, settings = {} } = {}) {
  const host = await connect(server);
  const made = await host.ask({ type: "create", name: who(i), pid: pid(i), ...RANKED, ...settings }, "lobby");
  assert.equal(made.type, "lobby", made.message);
  const people = [host];
  for (let h = 1; h < humans; h++) {
    const c = await connect(server);
    assert.equal((await c.ask({ type: "join", code: made.code, name: who(i + h), pid: pid(i + h) }, "lobby")).type, "lobby");
    people.push(c);
  }
  for (let seat = humans; seat < 4; seat++) await host.ask({ type: "setSeat", seat, agent: pick }, "lobby");
  return { host, people, code: made.code };
}
async function start(t) {
  const dealt = t.host.until((m) => m.type === "lobby" && m.phase !== "lobby");
  t.host.ws.send(JSON.stringify({ type: "start" }));
  return dealt;
}
const over = (t) => t.host.until((m) => m.type === "handOver" && m.matchWinner !== null);
async function playOut(t) {
  const done = over(t);
  for (const c of t.people) c.autoplay = true;
  // The deal's own state may already be in: answer it.
  for (const c of t.people) {
    const m = c.log.filter((x) => x.type === "state").at(-1);
    if (m && m.turn === m.seat) {
      const plays = legalPlays(m.hand, m.numDecks, m.table ? m.table.pattern : null, m.openingCard);
      c.ws.send(JSON.stringify({ type: "move", action: plays.length ? plays[0].cards : "pass" }));
    }
  }
  await done;
  for (const c of t.people) c.ws.close();
}
async function match(server, options) {
  const t = await table(server, options);
  for (const c of t.people) c.autoplay = true;
  const done = over(t);
  const dealt = await start(t);
  await done;
  for (const c of t.people) c.ws.close();
  return dealt;
}
const botSeats = (lobby) => lobby.seats.filter((s) => s.kind === "bot");
const versions = (lobby) => botSeats(lobby).map((s) => s.agent);
const namesFollow = (lobby) => {
  for (const [i, s] of lobby.seats.entries())
    if (s.kind === "bot") assert.equal(s.name, `stackerbot ${s.agent === NEW ? "v1.0" : "v0.1"} #${i + 1}`);
};

// catches: a lobby opened in December keeping v0.1 only when it starts in January.
test("season turns while a lobby waits: the deal uses both versions and the seat names follow", async () => {
  const s = await boot();
  const t = await table(s.server);
  assert.deepEqual(t.host.lobby.bots, [OLD]);
  assert.deepEqual(versions(t.host.lobby), [OLD, OLD, OLD]);
  s.clock.t = JAN;
  const dealt = await start(t);
  assert.deepEqual(dealt.bots, [NEW, OLD]);
  assert.deepEqual([...new Set(versions(dealt))].sort(), [OLD, NEW]);
  namesFollow(dealt);
  await playOut(t);
  assert.ok(s.acts[NEW] > 0 && s.acts[OLD] > 0, JSON.stringify(s.acts));
});

// catches: bots swapped under a running match; December bots missing from the January count.
test("season turns during a match: its bots stay, they count in the new season and the next deal compensates", async () => {
  const s = await boot();
  const t = await table(s.server);
  assert.deepEqual(versions(await start(t)), [OLD, OLD, OLD]);
  s.clock.t = JAN;
  await playOut(t);
  assert.equal(s.acts[NEW], 0);
  assert.deepEqual(s.seats(), { [NEW]: 0, [OLD]: 3 });
  // a new season: the season name is picked again
  const c = await connect(s.server);
  await c.ask({ type: "rename", pid: pid(0), name: who(0) }, "profile");
  c.ws.close();
  assert.deepEqual(versions(await match(s.server)), [NEW, NEW, NEW]);
  assert.deepEqual(s.seats(), { [NEW]: 3, [OLD]: 3 });
});

// catches: v1.0 reaching a December seat by the tutorial, the away stand-in, a bot-to-bot change or a size change.
test("December: v1.0 plays no seat by any road (tutorial, away stand-in, reseat, size change, no-pid client)", async () => {
  const s = await boot({ awayLossMs: 0 });
  // tutorial
  const tut = await connect(s.server);
  const first = tut.until((m) => m.type === "state");
  const lobby = await tut.ask({ type: "create", tutorial: true, name: "Newcomer" }, "lobby");
  await first;
  assert.deepEqual(versions(lobby), [OLD, OLD, OLD]);
  tut.ws.close();
  // reseat and size changes, ranked and casual
  const t = await table(s.server, { pick: OLD });
  await t.host.ask({ type: "setSeat", seat: 1, agent: NEW }, "lobby");
  await t.host.ask({ type: "setSeat", seat: 2, agent: null }, "lobby");
  await t.host.ask({ type: "setSeat", seat: 2, agent: NEW }, "lobby");
  assert.deepEqual(versions(t.host.lobby), [OLD, OLD, OLD]);
  let sized = await t.host.ask({ type: "setSize", numPlayers: 6 }, "lobby");
  assert.deepEqual([versions(sized), sized.bots], [[], []]);
  assert.match((await t.host.ask({ type: "setSeat", seat: 1, agent: NEW }, "error")).message, /4-player/);
  sized = await t.host.ask({ type: "setSize", numPlayers: 4 }, "lobby");
  assert.deepEqual([versions(sized), sized.bots], [[], [OLD]]);
  t.host.ws.close();
  // a client with no pid that only knows hello's list: asks for v1.0, gets v0.1
  const bare = await connect(s.server);
  await bare.ask({ type: "create", name: "Guest", ...RANKED }, "lobby");
  for (const seat of [1, 2, 3]) await bare.ask({ type: "setSeat", seat, agent: NEW }, "lobby");
  assert.deepEqual(versions(bare.lobby), [OLD, OLD, OLD]);
  bare.ws.close();
  // away stand-in: the second person drops and is disqualified at once
  const two = await table(s.server, { i: 1, humans: 2 });
  await start(two);
  two.people[1].ws.close();
  two.people.length = 1;
  const before = s.acts[OLD];
  await playOut(two);
  assert.ok(s.acts[OLD] > before);
  assert.equal(s.acts[NEW], 0, "v1.0 was never asked to move");
});

test("January: the tutorial and the away stand-in play v1.0", async () => {
  const s = await boot({ january: true, awayLossMs: 0 });
  const tut = await connect(s.server);
  const lobby = await tut.ask({ type: "create", tutorial: true, name: "Newcomer" }, "lobby");
  assert.deepEqual(versions(lobby), [NEW, NEW, NEW]);
  tut.ws.close();
  // casual, so the two bots stay v0.1 and any v1.0 move comes from the stand-in for the person who dropped
  const two = await table(s.server, { i: 1, humans: 2, pick: OLD, settings: { target: 3 } });
  assert.deepEqual(versions(await start(two)), [OLD, OLD]);
  two.people[1].ws.close();
  two.people.length = 1;
  const before = s.acts[NEW];
  await playOut(two);
  assert.ok(s.acts[NEW] > before);
});

// catches: a casual table re-dealt, or a table switched to ranked keeping the casual pick.
test("January: ranked and casual switched with bots seated, and a size round trip", async () => {
  const s = await boot({ january: true });
  // picked as ranked, switched to casual: keeps the pick
  const casual = await table(s.server, { i: 0, pick: OLD });
  await casual.host.ask({ type: "setTable", target: 3 }, "lobby");
  assert.deepEqual(versions(await start(casual)), [OLD, OLD, OLD]);
  await playOut(casual);
  assert.deepEqual(s.seats(), { [NEW]: 0, [OLD]: 0 }, "a casual table is not counted");
  // picked casual, switched to ranked: dealt
  const ranked = await table(s.server, { i: 1, pick: OLD, settings: { target: 3, moveSecs: 20 } });
  await ranked.host.ask({ type: "setTable", target: 6 }, "lobby");
  let dealt = await start(ranked);
  assert.deepEqual([...new Set(versions(dealt))].sort(), [OLD, NEW]);
  namesFollow(dealt);
  for (const c of ranked.people) c.ws.close();
  // untimed: not ranked
  const slow = await table(s.server, { i: 2, pick: NEW });
  await slow.host.ask({ type: "setTable", moveSecs: 0 }, "lobby");
  assert.deepEqual(versions(await start(slow)), [NEW, NEW, NEW]);
  for (const c of slow.people) c.ws.close();
  // 4 -> 5 -> 4 with both seated
  const sized = await table(s.server, { i: 3, pick: NEW });
  await sized.host.ask({ type: "setSeat", seat: 2, agent: OLD }, "lobby");
  let lobby = await sized.host.ask({ type: "setSize", numPlayers: 5 }, "lobby");
  assert.deepEqual([versions(lobby), lobby.bots], [[], []]);
  lobby = await sized.host.ask({ type: "setSize", numPlayers: 4 }, "lobby");
  assert.deepEqual([versions(lobby), lobby.bots], [[], [NEW, OLD]]);
  sized.host.ws.close();
});

// catches: drift over a long run; the two versions sharing a board row; casual results landing on them.
test("January: 45 ranked matches with 1, 2 or 3 bot seats stay within 2 seats, on two separate board rows", async () => {
  const s = await boot({ january: true });
  let worst = 0, total = 0;
  for (let k = 0; k < 45; k++) {
    const humans = 1 + ((k * 7 + (k % 4)) % 3);
    await match(s.server, { humans, pick: k % 2 ? NEW : OLD }); // whatever was picked is replaced
    const n = s.seats();
    total += 4 - humans;
    assert.equal(n[NEW] + n[OLD], total, `match ${k}`);
    worst = Math.max(worst, Math.abs(n[NEW] - n[OLD]));
  }
  const n = s.seats();
  console.log(`# sequential: ${JSON.stringify(n)}, largest gap after any match ${worst}`);
  assert.ok(worst <= 2, `gap ${worst}`);
  const c = await connect(s.server);
  const { rows } = await c.ask({ type: "leaderboard", all: true }, "leaderboard");
  const bots = rows.filter((r) => r.name.startsWith("stackerbot"));
  assert.deepEqual(bots.map((r) => [r.name, r.matches]).sort(), [["stackerbot v0.1", n[OLD]], ["stackerbot v1.0", n[NEW]]]);
  c.ws.close();
});

// catches: tables dealt while others are still running all going to the version that is behind.
test("January: overlapping 1-bot tables split evenly while they run, and after", async () => {
  const s = await boot({ january: true, names: 40 });
  await match(s.server, { humans: 3 }); // one seat: one version is now ahead by 1
  const open = [];
  for (let k = 0; k < 8; k++) open.push(await table(s.server, { i: 3 + 3 * k, humans: 3 }));
  const dealt = [];
  for (const t of open) dealt.push(...versions(await start(t)));
  for (const t of open) await playOut(t);
  const n = s.seats(), gap = Math.abs(n[NEW] - n[OLD]);
  assert.equal(gap, 1, "9 seats dealt, 8 of them at tables open at once");
  for (let k = 0; k < 8; k++) await match(s.server, { humans: 3 });
  const m = s.seats();
  assert.ok(Math.abs(m[NEW] - m[OLD]) <= 1, JSON.stringify(m));
});

// catches: a player taking a bot's name or id at the table, on the board or as a season name.
test("bot names and agent ids are refused for season names and table names", async () => {
  const s = await boot();
  const c = await connect(s.server);
  const taken = ["stackerbot v1.0", "stackerbot v0.1", "specialist-v1.0", "specialist-v0.1", "stackerbot", "  StackerBot V1.0  ", "SPECIALIST-V1.0"];
  for (const [i, name] of taken.entries()) {
    assert.equal((await c.ask({ type: "rename", pid: `qa-other-pid-${i}`, name }, "profile")).type, "error", `rename ${name}`);
    assert.equal((await c.ask({ type: "create", pid: pid(0), name, ...RANKED }, "lobby")).message, "that name is taken", `create ${name}`);
  }
  const t = await table(s.server, { i: 1, pick: null });
  for (const name of taken) assert.equal((await c.ask({ type: "join", code: t.code, pid: pid(2), name }, "lobby")).message, "that name is taken", `join ${name}`);
  c.ws.close();
  t.host.ws.close();
});

// catches: moves graded by the wrong net, or a grade not saying which net made it.
test("December moves are graded by v1.0 and the value lines say so", async () => {
  const s = await boot();
  await match(s.server);
  await new Promise((r) => setTimeout(r, 100));
  const graded = s.read().filter((l) => l.type === "value" || l.type === "pick");
  assert.ok(graded.length > 0);
  assert.deepEqual([...new Set(graded.map((l) => l.agent))], [NEW]);
  assert.equal(s.acts[NEW], 0);
});

// catches: tapping "stackerbot #2" before the deal opening the card of a version the deal may not seat.
test("a dealt ranked lobby's seat card names no version before the deal", async () => {
  register("./qa-ui-hooks.mjs", import.meta.url); // client code imports "/engine/..." the way the browser does
  const { lobbyHtml } = await import("../client/render.js");
  const models = JSON.parse(readFileSync(new URL("../models.json", import.meta.url), "utf8"));
  const bot = (seat) => ({ kind: "bot", name: `stackerbot v1.0 #${seat + 1}`, connected: true, agent: NEW });
  const host = { kind: "human", name: who(0), connected: true, agent: null };
  const lobby = { code: "ABCD", phase: "lobby", host: 0, numPlayers: 4, numDecks: 1, target: 6, moveSecs: 30, botWait: "1",
    rated: true, scores: [0, 0, 0, 0], bots: [NEW, OLD], seats: [host, bot(1), bot(2), bot(3)] };
  const menu = { seat: 1, muted: false, report: false, reported: false, kind: "bot", name: bot(1).name, ask: "stackerbot v1.0", player: null };
  const html = (over) => lobbyHtml({ lobby: { ...lobby, ...over }, seat: 0, agents: [NEW, OLD], models, link: "x", pending: false, menu });
  assert.doesNotMatch(html({}), /seatcard|seatMenu/);
  assert.match(html({ target: 3 }), /seatcard/, "a casual table's bot is settled, so its card opens");
});

// catches: any screen (lobby, invite page) being told a version the deal may not seat; the name staying neutral after it.
test("a ranked lobby and its invite page are sent bot names without a version until the deal; casual ones keep it", async () => {
  const s = await boot({ january: true });
  const t = await table(s.server, { humans: 1 });
  const guest = await connect(s.server);
  const names = (l) => l.seats.filter((x) => x.kind === "bot").map((x) => x.name);
  const seen = async () => names((await guest.ask({ type: "peek", code: t.code }, "peek")).lobby);
  assert.deepEqual(names(t.host.lobby), ["stackerbot #2", "stackerbot #3", "stackerbot #4"]);
  assert.deepEqual(await seen(), ["stackerbot #2", "stackerbot #3", "stackerbot #4"]);
  for (const n of names(await start(t))) assert.match(n, /^stackerbot v(1\.0|0\.1) #[234]$/);
  const casual = await table(s.server, { i: 1, humans: 1, settings: { target: 3 } });
  for (const n of names(casual.host.lobby)) assert.match(n, /^stackerbot v(1\.0|0\.1) #[234]$/);
  guest.ws.close();
});

// catches: a guest or a watcher being told a version the host is not, or a ranked <-> casual switch leaving stale names.
test("host, guest, watcher and peek see the same names through ranked <-> casual switches and the deal", async () => {
  const s = await boot({ january: true });
  const t = await table(s.server, { humans: 2 });
  const [host, guest] = t.people;
  const watcher = await connect(s.server);
  await watcher.ask({ type: "spectate", code: t.code }, "lobby");
  const names = (l) => l.seats.filter((x) => x.kind === "bot").map((x) => x.name);
  const all = async () => {
    await new Promise((r) => setTimeout(r, 50));
    const peek = (await (await connect(s.server)).ask({ type: "peek", code: t.code }, "peek")).lobby;
    return [names(host.lobby), names(guest.lobby), names(watcher.lobby), names(peek)];
  };
  const neutral = ["stackerbot #3", "stackerbot #4"];
  assert.deepEqual(await all(), [neutral, neutral, neutral, neutral]);
  host.ws.send(JSON.stringify({ type: "setTable", target: 5 }));
  for (const seen of await all()) assert.deepEqual(seen, ["stackerbot v1.0 #3", "stackerbot v1.0 #4"], "casual keeps the picked version");
  host.ws.send(JSON.stringify({ type: "setTable", target: 6 }));
  assert.deepEqual(await all(), [neutral, neutral, neutral, neutral]);
  const dealt = names(await start(t));
  for (const n of dealt) assert.match(n, /^stackerbot v(1\.0|0\.1) #[34]$/);
  assert.deepEqual(await all(), [dealt, dealt, dealt, dealt]);
  for (const c of [host, guest, watcher]) c.ws.close();
});

// catches: the neutral name leaking into December, where only v0.1 plays and is named before the deal.
test("December: the ranked lobby and its invite page name v0.1", async () => {
  const s = await boot();
  const t = await table(s.server);
  const peek = (await (await connect(s.server)).ask({ type: "peek", code: t.code }, "peek")).lobby;
  for (const l of [t.host.lobby, peek])
    assert.deepEqual(l.seats.filter((x) => x.kind === "bot").map((x) => x.name), ["stackerbot v0.1 #2", "stackerbot v0.1 #3", "stackerbot v0.1 #4"]);
  t.host.ws.close();
});
