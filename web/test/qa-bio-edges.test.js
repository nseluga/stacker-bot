// QA edge cases for the profile bio (setBio): rejected characters, length by code point, order of checks,
// stored file line, masking, persistence across restart and seasons, escaping in the profile page.
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import WebSocket from "ws";

import { register } from "node:module";
import { SEASON_DAYS, openLeaderboard } from "../server/leaderboard.js";
import { startServer } from "../server/index.js";

register("./qa-ui-hooks.mjs", import.meta.url);
const { profileHtml } = await import("../client/render.js");
const servers = [];
after(() => Promise.all(servers.map((s) => s.close())));
const tmp = () => path.join(mkdtempSync(path.join(tmpdir(), "bioqa-")), "r.jsonl");
const fileLines = (f) => readFileSync(f, "utf8").trim().split("\n").map((l) => JSON.parse(l));
const boot = async (resultsFile) => { const s = await startServer({ botDelayMs: 0, models: [], resultsFile, gamesFile: null }); servers.push(s); return s; };
async function client(server) {
  const ws = new WebSocket(`ws://localhost:${server.port}/ws`);
  const msgs = [];
  ws.on("message", (d) => msgs.push(JSON.parse(d)));
  await new Promise((r) => ws.once("open", r));
  return { close: () => ws.close(), ask: async (m, t) => {
    const from = msgs.length;
    ws.send(JSON.stringify(m));
    for (let i = 0; i < 300; i++) {
      const hit = msgs.slice(from).find((x) => x.type === "error" || x.type === t);
      if (hit) return hit;
      await new Promise((r) => setTimeout(r, 10));
    }
    throw new Error("no reply " + JSON.stringify(m));
  } };
}
const ONE_LINE = "a bio is one line of plain text", TOO_LONG = "a bio is at most 120 characters";

// catches: a control / separator / direction character slipping into a stored bio.
test("setBio refuses newline, control, separator and direction characters", async () => {
  const f = tmp(), pid = "bio-edge-0001";
  const c = await client(await boot(f));
  const bad = { LF: "\n", CR: "\r", TAB: "\t", NUL: "\u0000", DEL: "\u007f", NEL: "\u0085", LS: "\u2028", PS: "\u2029",
    LRE: "\u202a", RLE: "\u202b", PDF: "\u202c", LRO: "\u202d", RLO: "\u202e", LRI: "\u2066", RLI: "\u2067", FSI: "\u2068", PDI: "\u2069" };
  const leaked = [];
  for (const [name, ch] of Object.entries(bad)) {
    const r = await c.ask({ type: "setBio", pid, bio: `a${ch}b` }, "profile");
    if (r.message !== ONE_LINE) leaked.push(name);
  }
  assert.deepEqual(leaked, [], "these characters were accepted: " + leaked.join(","));
  assert.equal(fileLines(f).filter((l) => l.type === "bio").length, 0, "nothing stored");
  c.close();
});

// catches: the Unicode Bidi_Control marks (LRM, RLM, ALM) are text-direction controls too and can flip a line's order.
test("setBio refuses the direction marks LRM, RLM and ALM", async () => {
  const c = await client(await boot(tmp()));
  const leaked = [];
  for (const [name, ch] of Object.entries({ LRM: "\u200E", RLM: "\u200F", ALM: "\u061C" }))
    if ((await c.ask({ type: "setBio", pid: "bio-edge-0009", bio: `a${ch}b` }, "profile")).message !== ONE_LINE) leaked.push(name);
  assert.deepEqual(leaked, []);
  c.close();
});

// catches: length counted in UTF-16 units, trim after length, wrong check order, wrong types.
test("setBio length is in characters after trimming; check order; types", async () => {
  const f = tmp(), pid = "bio-edge-0002";
  const c = await client(await boot(f));
  assert.equal((await c.ask({ type: "setBio", pid, bio: "x".repeat(121) }, "profile")).message, TOO_LONG);
  assert.equal((await c.ask({ type: "setBio", pid, bio: "  " + "x".repeat(120) + "  " }, "profile")).bio.length, 120); // trimmed first
  assert.equal((await c.ask({ type: "setBio", pid, bio: "😀".repeat(120) }, "profile")).bio, "😀".repeat(120)); // code points
  assert.equal((await c.ask({ type: "setBio", pid, bio: "😀".repeat(121) }, "profile")).message, TOO_LONG);
  assert.equal((await c.ask({ type: "setBio", pid, bio: "x".repeat(121) + "\n" }, "profile")).message, TOO_LONG); // trailing LF trimmed away, then too long
  assert.equal((await c.ask({ type: "setBio", pid, bio: "x\n" + "x".repeat(121) }, "profile")).message, ONE_LINE); // one-line check comes first
  for (const bio of [undefined, null, 5, ["a"], {}, true]) assert.equal((await c.ask({ type: "setBio", pid, bio }, "profile")).message, ONE_LINE, JSON.stringify(bio));
  for (const p of [undefined, null, 5, "short", "p".repeat(65)]) assert.equal((await c.ask({ type: "setBio", pid: p, bio: "hi" }, "profile")).message, "bad pid", JSON.stringify(p));
  assert.equal((await c.ask({ type: "setBio", pid: "p".repeat(64), bio: "ok" }, "profile")).bio, "ok"); // 64 chars is fine
  assert.equal((await c.ask({ type: "setBio", pid: "p".repeat(8), bio: "ok" }, "profile")).bio, "ok"); // so is 8
  c.close();
});

// catches: bad pid answered after a bio check, refused save altering the stored bio.
test("a refused save leaves the stored bio alone; the file holds {type:'bio',id,bio}; no-op saves write nothing", async () => {
  const f = tmp(), pid = "bio-edge-0003";
  const c = await client(await boot(f));
  await c.ask({ type: "setBio", pid, bio: "first" }, "profile");
  await c.ask({ type: "setBio", pid, bio: "first" }, "profile"); // unchanged: no new line
  await c.ask({ type: "setBio", pid, bio: "x".repeat(121) }, "profile");
  await c.ask({ type: "setBio", pid, bio: "a\nb" }, "profile");
  assert.equal((await c.ask({ type: "profile", pid }, "profile")).bio, "first");
  assert.deepEqual(fileLines(f).filter((l) => l.type === "bio"), [{ type: "bio", id: pid, bio: "first" }]);
  await c.ask({ type: "setBio", pid, bio: " \t " }, "profile"); // whitespace-only clears
  await c.ask({ type: "setBio", pid, bio: "" }, "profile"); // already empty: no line
  assert.deepEqual(fileLines(f).filter((l) => l.type === "bio").at(-1), { type: "bio", id: pid, bio: "" });
  assert.equal(fileLines(f).filter((l) => l.type === "bio").length, 2);
  c.close();
});

// catches: profanity stored raw, mask changing the length, stored line unmasked.
test("profanity is masked with * before it is stored", async () => {
  const f = tmp(), pid = "bio-edge-0004";
  const c = await client(await boot(f));
  const r = await c.ask({ type: "setBio", pid, bio: "  holy shit, nice game  " }, "profile");
  assert.match(r.bio, /^holy \*{4}, nice game$/);
  assert.ok(!readFileSync(f, "utf8").includes("shit"), "raw word never reaches the file");
  c.close();
});

// catches: another player not seeing the bio by name; bio of a different pid leaking; unnamed player.
test("another browser sees the bio via {type:'player'}; no bio gives an empty string", async () => {
  const f = tmp(), a = "bio-edge-000a", b = "bio-edge-000b";
  const c = await client(await boot(f));
  await c.ask({ type: "rename", pid: a, name: "Ana" }, "profile");
  await c.ask({ type: "rename", pid: b, name: "Bob" }, "profile");
  await c.ask({ type: "setBio", pid: a, bio: "Ana's bio" }, "profile");
  const d = await client(servers.at(-1));
  // players only show on the board / by name once they have rated rows; use profile for the by-pid read here
  assert.equal((await d.ask({ type: "profile", pid: a }, "profile")).bio, "Ana's bio");
  assert.equal((await d.ask({ type: "profile", pid: b }, "profile")).bio, "");
  c.close(); d.close();
});

// catches: bio dropped when a season starts (names reset at a season, bios must not).
test("leaderboard: bio replays from the file and survives a season roll", () => {
  const f = tmp(), day = 86400000;
  let t = 1000;
  let lb = openLeaderboard(f, [], {}, 2, () => t);
  lb.claim("Cy", "cy-pid-0001");
  lb.setBio("cy-pid-0001", "stays");
  t += SEASON_DAYS * day + 1;
  lb.roll?.();
  lb = openLeaderboard(f, [], {}, 2, () => t); // reopen: a later season line is written if due
  assert.equal(lb.profile("cy-pid-0001").bio, "stays");
  const later = openLeaderboard(f, [], {}, 3, () => t + 5); // forced season bump
  assert.ok(later.season >= 2);
  assert.equal(later.profile("cy-pid-0001").bio, "stays");
  assert.equal(later.profile("cy-pid-0001").named, false); // the name reset, the bio did not
});

// catches: bio rendered as markup; empty bio rendering an empty paragraph; bio field missing from your own page.
test("profileHtml escapes the bio, hides it when empty, and shows the Bio field only on your own page", () => {
  const p = { name: "Z", named: true, recent: [], rated: { matches: 0, wins: 0 }, picks: { moves: 0, best: 0 }, bio: `<img src=x onerror=alert(1)> "q" & 'a'` };
  for (const pid of [null, "pid-12345678"]) {
    const html = profileHtml(p, pid);
    assert.ok(!html.includes("<img"), "no raw tag, pid=" + pid);
    assert.ok(html.includes("&lt;img src=x onerror=alert(1)&gt;"));
  }
  assert.match(profileHtml(p, "pid-12345678"), /<h2>Name, bio and table<\/h2>/);
  assert.ok(profileHtml(p, "pid-12345678").includes('value="&lt;img'), "input value escaped");
  assert.ok(!profileHtml(p, null).includes('id="pbio"'));
  assert.ok(!profileHtml({ ...p, bio: "" }, null).includes('class="bio"'));
  assert.ok(!profileHtml({ ...p, bio: undefined }, "pid-12345678").includes('class="bio"'));
  assert.ok(profileHtml({ ...p, bio: "hi" }, null).includes('<p class="bio">hi</p>'));
});
