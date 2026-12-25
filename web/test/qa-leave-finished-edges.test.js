// Edge cases for leaving a finished table by going somewhere else. app.js is browser-only, so its own
// seat helpers and click branches are cut out of the source and run against stubs; then the server side.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { after, test } from "node:test";
import WebSocket from "ws";
import { greedyAgent } from "../engine/agents.js";
import { card } from "../engine/cards.js";
import { startServer } from "../server/index.js";

const src = readFileSync(new URL("../client/app.js", import.meta.url), "utf8");
const cut = (from, to) => {
  const a = src.indexOf(from), b = src.indexOf(to, a);
  assert.ok(a >= 0 && b > a, `app.js no longer has ${from} ... ${to}`);
  return src.slice(a, b);
};
const click = new Function("env", `
  const { S, net, loadSession, clearSession, send, rejoin, render, route, store, $, pid, quickBot, act } = env;
  ${cut("const oneTable =", "// Your dealt hand's")}
  ${cut("function sitAt(", "\nfunction rejoin() {")}
  const val = (id) => $(id)?.value.trim() ?? "";
  if (act === "spectate") { ${cut("if (S.joined && matchDone(S.lobby)) dropSeat();", "\n  }")} }
  else { ${cut('if (act === "create" || act === "join" || act === "quick") {', '} else if (act === "rejoin") rejoin();')} } }
`);

// A player with a seat at OLDT, "joined" in this tab or only saved from an earlier visit, doing `act` toward NEWT.
function run({ act, phase, how, humans = 2, code = "NEWT", name = "me" }) {
  const lobby = { phase, seats: Array.from({ length: 4 }, (_, i) => ({ kind: i < humans ? "human" : "bot" })) };
  const S = how === "joined" ? { joined: { code: "OLDT", seat: 0 }, lobby, seated: null } : { joined: null, lobby: null, seated: lobby };
  S.setup = { numPlayers: 4, numDecks: 1, target: 6, clock: 30, botWait: "1" };
  if (how === "saved") lobby.code = S.seated.code = "OLDT";
  let session = { code: "OLDT", token: "t" };
  const out = [], fields = { name, jname: name, code, target: "6", clock: "30", botwait: "1" };
  click({
    act, S, pid: "p", store: { set() {}, get: () => name }, render() {}, rejoin: () => out.push({ type: "rejoin" }),
    net: { send: (m) => out.push(m) }, send: (m) => out.push(m), loadSession: () => session, clearSession: () => (session = null),
    route: () => ({ lobbyCode: code }), $: (id) => (id in fields ? { value: fields[id] } : null), quickBot: () => "greedy",
  });
  return { S, out, kept: !!session, types: out.map((m) => m.type) };
}

for (const how of ["joined", "saved"]) {
  const give = how === "joined" ? "leave" : "forfeit";
  test(`${how} seat, match over: create and join give the seat up first, then go`, () => {
    for (const act of ["create", "join", "quick"]) {
      const r = run({ act, how, phase: "matchOver" });
      assert.deepEqual(r.types, [give, act === "quick" ? "create" : act]);
      assert.equal(r.kept, false);
      assert.equal(r.S.joined, null);
      assert.equal(r.S.seated, null);
      assert.ok(!r.S.error);
    }
  });
  test(`${how} seat, match not over: create and join are refused and the seat is kept`, () => {
    for (const phase of ["hand", "handOver", "lobby"])
      for (const act of ["create", "join", "quick"]) {
        const r = run({ act, how, phase });
        assert.deepEqual(r.types, [], `${phase} ${act}`);
        assert.equal(r.kept, true);
        assert.match(r.S.error, /table OLDT\. One table at a time/);
      }
  });
  test(`${how} seat, match not over: watching never drops it`, () => {
    for (const phase of ["hand", "handOver", "lobby"]) {
      const r = run({ act: "spectate", how, phase });
      assert.deepEqual(r.types, ["spectate"], phase);
      assert.equal(r.kept, true);
    }
  });
}

test("watching from a finished joined seat leaves first", () => {
  const r = run({ act: "spectate", how: "joined", phase: "matchOver" });
  assert.deepEqual(r.types, ["leave", "spectate"]);
  assert.equal(r.kept, false);
});

test("a finished seat is not given up by your own table's code or a missing code", () => {
  for (const [over, types] of [[{ code: "OLDT" }, ["rejoin"]], [{ code: "" }, []]]) {
    const r = run({ act: "join", how: "joined", phase: "matchOver", ...over });
    assert.deepEqual(r.types, types, JSON.stringify(over));
    assert.equal(r.kept, true);
  }
});

test("no name yet is no reason to refuse: the server asks a new player for one", () => {
  assert.equal(run({ act: "join", how: "joined", phase: "matchOver", name: "" }).out[1].name, "Player");
});

// rejoin() and the `joined` branch, run from the source the same way.
const doRejoin = new Function("env", `
  const { S, net, loadSession, clearSession, send, route, pid } = env;
  const location = env.location;
  ${cut("const oneTable =", "// Your dealt hand's")}
  ${cut("function rejoin() {", "\n// Card selection")}
  rejoin();
`);
function pressRejoin({ phase, link, yours, joined = true }) {
  const S = { joined: joined ? { code: "OLDT", seat: 0 } : null, lobby: joined ? { phase } : null, peek: { yours, seats: [{ name: "other device" }] } };
  let session = { code: "OLDT", token: "t" };
  const out = [], location = { hash: `#lobby=${link}` };
  doRejoin({ S, pid: "p", location, net: { send: (m) => out.push(m) }, send: (m) => out.push(m), loadSession: () => session, clearSession: () => (session = null), route: () => ({ lobbyCode: link }) });
  return { out, location, kept: !!session };
}

test("Rejoin your seat from a finished table: leaves it, then takes the seat this player code holds at the link", () => {
  const r = pressRejoin({ phase: "matchOver", link: "NEWT", yours: 0 });
  assert.deepEqual(r.out, [{ type: "leave" }, { type: "join", code: "NEWT", name: "other device", pid: "p" }]);
});

test("Rejoin never drops a seat that is unfinished, or when the link holds no seat of yours", () => {
  for (const c of [{ phase: "hand", yours: 0 }, { phase: "handOver", yours: 0 }, { phase: "lobby", yours: 0 }, { phase: "matchOver", yours: -1 }]) {
    const r = pressRejoin({ ...c, link: "NEWT" });
    assert.deepEqual(r.out, [], JSON.stringify(c));
    assert.equal(r.location.hash, "lobby=OLDT");
    assert.equal(r.kept, true);
  }
  assert.deepEqual(pressRejoin({ phase: "matchOver", link: "OLDT", yours: 0 }).out, []);
});

const onJoined = new Function("env", `
  const { S, m, route, location, loadSession, saveSession, store, invites } = env;
  ${cut("if (S.watch) S.watch", '} else if (m.type === "watching")')}
`);
function joinedAt(hash, state) {
  const S = { joined: null, rejoining: false, lastAct: null, handScores: new Map(), invited: new Set(), invites: [], ...state };
  const location = { hash };
  let saved;
  onJoined({ S, location, m: { code: "OLDT", token: "t", seat: 0 }, loadSession: () => null, saveSession: (s) => (saved = s), store: { get: () => "me" }, invites() {},
    route: () => ({ lobbyCode: location.hash.startsWith("#lobby=") ? location.hash.slice(7).toUpperCase() : null }) });
  return { S, location, saved };
}

test("joined: an automatic reconnect keeps another table's link (any letter case) and still seats this tab", () => {
  for (const state of [{ rejoining: true }, { joined: { code: "OLDT", seat: 0 }, lastAct: "join" }, { joined: { code: "OLDT", seat: 0 }, lastAct: "rejoin" }])
    for (const hash of ["#lobby=NEWT", "#lobby=newt"]) {
      const r = joinedAt(hash, state);
      assert.equal(r.location.hash, hash);
      assert.deepEqual(r.S.joined, { code: "OLDT", seat: 0 });
      assert.equal(r.S.rejoining, false);
      assert.equal(r.saved.code, "OLDT");
    }
});

test("joined: home, other pages, pressed Rejoin and a fresh join still go to the table", () => {
  for (const [hash, state] of [["", { rejoining: true }], ["#", { rejoining: true }], ["#leaderboard", { rejoining: true }], ["#lobby=NEWT", { rejoining: true, lastAct: "rejoin" }], ["#lobby=NEWT", { lastAct: "join" }], ["#", { lastAct: "create" }]])
    assert.equal(joinedAt(hash, state).location.hash, "lobby=OLDT", `${hash} ${JSON.stringify(state)}`);
});

test("joined: sitting down at the table you were watching ends the watching", () => {
  const { S } = joinedAt("#lobby=OLDT", { watch: "OLDT", view: 2, lastAct: "join" });
  assert.deepEqual([S.watch, S.view], [null, null]);
});

const server = await startServer({ port: 0, botDelayMs: 0, agents: { greedy: greedyAgent } });
after(() => server.close());

async function client() {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`), msgs = [];
  ws.on("message", (d) => msgs.push(JSON.parse(d)));
  await new Promise((r) => ws.once("open", r));
  // Send, then wait for the first reply of a wanted type that arrives after it.
  const ask = async (m, ...types) => {
    const from = msgs.length;
    ws.send(JSON.stringify(m));
    for (let i = 0; i < 500; i++) { const got = msgs.slice(from).find((x) => types.includes(x.type)); if (got) return got; await new Promise((r) => setTimeout(r, 10)); }
    throw new Error(`timeout; last: ${JSON.stringify(msgs.slice(-2))}`);
  };
  return { ws, ask, send: (m) => ws.send(JSON.stringify(m)), msgs };
}

async function finishedMatch() {
  const c = await client();
  const scenario = { numPlayers: 3, hands: [[card(12, 3)], [card(1, 0), card(2, 0)], [card(3, 0), card(4, 0)]], turn: 0, table: null, tableSeat: null, passed: [false, false, false], finishOrder: [], openingCard: null };
  const { code, token } = await c.ask({ type: "create", name: "me", target: 1, scenario }, "joined");
  for (const seat of [1, 2]) c.send({ type: "setSeat", seat, agent: "greedy" });
  await c.ask({ type: "start" }, "state");
  c.send({ type: "move", action: [card(12, 3)] });
  for (let i = 0; i < 500 && !c.msgs.some((m) => m.phase === "matchOver"); i++) await new Promise((r) => setTimeout(r, 10));
  assert.ok(c.msgs.some((m) => m.phase === "matchOver"));
  return { c, code, token };
}

test("a finished seat saved from an earlier visit: forfeit by token, then join or create on a new socket", async () => {
  const host = await client();
  const { code } = await host.ask({ type: "create", name: "host", numPlayers: 4 }, "joined");
  for (const msg of [{ type: "join", code, name: "me" }, { type: "create", name: "me", numPlayers: 4 }]) {
    const old = await finishedMatch();
    old.c.ws.close();
    const c = await client();
    c.send({ type: "forfeit", code: old.code, token: old.token });
    const reply = await c.ask(msg, "joined", "error");
    assert.equal(reply.type, "joined", JSON.stringify(reply));
    assert.notEqual(reply.code, old.code);
  }
});

test("a join that fails after leaving a finished table leaves the socket free for another try", async () => {
  const { c } = await finishedMatch();
  c.send({ type: "leave" });
  assert.equal((await c.ask({ type: "join", code: "ZZZZ", name: "me" }, "joined", "error")).type, "error");
  assert.equal((await c.ask({ type: "create", name: "me", numPlayers: 4 }, "joined", "error")).type, "joined");
});

// Join on an invite sits you down at once. Leaving the table you were watching happens when the address changes, so sitting
// has to come after it: before, that "leave" gave up the chair just taken, and only the host could see it.
const inviteFns = new Function("env", `
  const { S, route, tableCode, freeToGo, sitAt, store, window, location, invites, net, pid } = env;
  ${cut("function takeInvite(code) {", "\n// Patio floor")}
  return {
    tap(b, e) { ${cut("const { code } = b.dataset;", "\n});")} },
    peeked(m) { ${cut("if (m.code === S.asked) {", "\n    } else if (m.type ===")} },
  };
`);
// `peek` is the server's answer about NEWT, asked for only when you have a table of your own to lose.
function invite({ act = "takeInvite", at = "", seat = null, free = false, name, peek }) {
  const log = [], later = [], S = { invites: [{ code: "NEWT" }, { code: "ELSE" }], profile: { name } };
  const { tap, peeked } = inviteFns({
    S, pid: "p", net: { send: (m) => { log.push(`${m.type} ${m.code}`); return true; } }, route: () => ({ lobbyCode: at }), tableCode: () => seat, freeToGo: () => free,
    sitAt: (code, who) => log.push(`sit ${code} ${who}`), store: { get: () => "" }, invites() {}, window: { addEventListener: (_t, f, o) => { assert.ok(o.once); later.push(f); } }, location: { set hash(h) { log.push(`go ${h}`); } },
  });
  tap({ dataset: { act, code: "NEWT" } }, { preventDefault: () => log.push("no link") });
  if (peek) { peeked({ code: "OLDT", yours: 0, lobby: null }); peeked({ code: "NEWT", yours: -1, ...peek }); peeked({ code: "NEWT", yours: -1, ...peek }); } // another table's answer, or a second one, does nothing
  later.forEach((f) => { log.push("page changed"); f(); });
  assert.deepEqual(S.invites, [{ code: "ELSE" }]);
  return log;
}
test("Join on an invite takes a chair once the page has changed", () => {
  assert.deepEqual(invite({ name: "Bo" }), ["no link", "go lobby=NEWT", "page changed", "sit NEWT Bo"]);
});
test("Join from a table of your own asks first, and only a table with a chair for you costs you yours", () => {
  const seats = (...kinds) => kinds.map((kind) => ({ kind })), asked = ["no link", "peek NEWT", "go lobby=NEWT"], sat = [...asked, "page changed", "sit NEWT Player"];
  const from = (peek) => invite({ seat: "OLDT", free: true, peek });
  assert.deepEqual(from({ lobby: { phase: "lobby", seats: seats("human", "open") } }), sat);
  assert.deepEqual(from({ lobby: { phase: "hand", seats: seats("human", "human") }, yours: 1 }), sat, "a seat there is already yours");
  assert.deepEqual(from({ lobby: { phase: "lobby", seats: seats("human", "bot") } }), asked, "full");
  assert.deepEqual(from({ lobby: { phase: "hand", seats: seats("human", "open") } }), asked, "started");
  assert.deepEqual(from({ lobby: null }), asked, "gone");
});
test("Join on an invite to the table you are looking at sits down there", () => assert.deepEqual(invite({ at: "NEWT", name: "Bo" }), ["no link", "sit NEWT Bo"]));
test("Join mid-match elsewhere only follows the link, and Dismiss does nothing more", () => {
  assert.deepEqual(invite({ seat: "OLDT" }), []);
  assert.deepEqual(invite({ act: "dismissInvite" }), []);
});
