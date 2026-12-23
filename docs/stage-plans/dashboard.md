# Stage plan — `dashboard` (now stackerbot.org)

Milestone: M7 `dashboard` · re-scoped and planned 2026-12-01 · one or two sittings

M7 was a GitHub Pages dashboard serving the strongest model through ONNX in the browser. It is
replaced by stackerbot.org (decision log 2026-12-01): the playable site in `web/` on branch
`web-app` (checkout `~/stacker-bot-web`), live on the droplet. **Software add-on, not research:**
the research rules in `CLAUDE.md` do not apply to `web/`, nothing it produces is evidence, and it
never reads `data/sealed-deals/` or uses seeds 0–2. Slug kept as `dashboard` (manifest slug map).

This stage puts a **placeholder net** in a bot seat. It is swapped for the confirmed specialist
after M4, and later bots (M5 search, M6 generalist) plug into the same path.

## Decisions settled with Nate (2026-12-01; logged)
- M7 is stackerbot.org, not a GitHub Pages dashboard.
- Placeholder net: M3 final config (width 1024, Adam 3e-4, rest at base), seed 23,
  `checkpoint_037500` (120M samples). Best of the 3 dev seeds vs heuristic (+0.035) and nets
  (+0.030); the gap is probably within noise, so the pick is mild best-of-3 and claims nothing.
  Seeds 20 and 21 copied as well, so a seed ensemble (average the 3 nets' Q) stays possible; not
  built, not measured.
- Inference path A′: a Python sidecar process running the net exported to ONNX, on ONNX Runtime.
  Node sends the raw observation; Python adapts, encodes with `encode.py`, scores, and returns an
  index. Chosen over ONNX in Node (B): the boundary sits at the observation, which changes only
  with the rules, so the M4 specialist, M5 search and M6 generalist (maybe a transformer, with its
  own encoder) reuse the adapter and the sidecar with no JS encoder port. Torch on the droplet (A)
  ruled out on memory (270 MB measured on the laptop, about 580 MB free, no swap). ONNX in the
  browser (C) ruled out: the tab would need the bot's hidden hand.
- The placeholder is labelled as such in the UI, makes no strength claims, and stays off
  `RANKED_BOTS` (the leaderboard).
- Only 4-player, 1-deck tables offer it: the net was trained on 4p1d only.

## How a bot move flows
```
Node (web/server) ── JSON line {id, observation, actions} ──► python web/net/net_bot.py
  agent.act() awaits                                          adapt → Observation + actions
                    ◄── JSON line {id, index} ──────────────  encode_decision → ORT(qnet.onnx) → argmax
```
- Observation fields map one to one (JS `observe` ↔ Python `Observation`: seat, hand, numDecks,
  table, tableSeat, passed, cardsLeft, finishOrder, openingCard, history). Cards are integer ids
  `rank*8 + suit*2 + deck` in JS; the adapter turns them back into Python cards.
- Forced turn (one legal action): the JS wrapper answers without calling the sidecar.
- Sidecar dead or wrong: the server's existing fallback (first legal action) keeps the hand going.

## Where code lives
`web/net/` on branch `web-net` (checkout `~/stacker-bot-web-net`): `export_onnx.py`, `adapter.py`, `net_bot.py`, and their tests.
Research `scripts/` stays for evidence producers only. `qnet.onnx` is built into `runs/` (gitignored)
and shipped by `deploy.sh`. `onnx` and `onnxruntime` are dev dependencies; the droplet gets
`onnxruntime` and `numpy` in a venv.

## Pieces (one function or edit each; Claude writes, Nate checkpoints)
0. **Branch `web-net` = `main` + `web-app`.** `web-app` was 30 commits behind `main`, its net code
   predating stage 5. Trunk plan (Nate, 2026-12-01): `web/` moves onto `main` and the site deploys
   from `main`; this stage's pieces go on the feature branch `web-net`, merged into `main` at the
   gate. `main` was busy (an M4 window, uncommitted `train_dmc.py`), so `web-net` was cut from
   `main` at `206de97` in its own checkout `~/stacker-bot-web-net` and `web-app` merged into it
   (`44578ac`); `main` untouched. **Done 2026-12-01:** suite 657 passed, 3 skipped; `npm test`
   28/28; seed 23 loads (6,619,649 weights, window 15). Until the gate merge, the live site still
   deploys from `~/stacker-bot-web` (`web-app`), then `web-app` is retired.
1. **ONNX export:** `export_onnx(net, history_window, path)`. Traces QNet's forward with one sample
   decision; inputs state, history, history_mask, actions, action_mask; K (legal moves) is a
   dynamic axis. Check: on real 4p1d decisions with K from 1 to the largest seen,
   max |Q_torch − Q_ort| < 1e-5; file about 26 MB. Built slower, one sub-piece per approval
   (Nate, 2026-12-01): 1a `web/net/pyproject.toml`, Python 3.14 env (onnxruntime has no 3.15
   wheel; decision log) — **done `eb29f72`**; 1b `export_onnx`; 1c `__main__`; 1d parity test.
   **Done 2026-12-01** (Nate's commits `d61d818`, `cac98aa`, `9a81ec3`; relative-tolerance edit
   uncommitted). The parity test uses a random-weight net (width 1024) and passes at a largest
   relative difference of 7.5e-7 (74 decisions, K 1–46). The tolerance is relative, 1e-5 of the
   decision's largest |Q|: an absolute 1e-5 barely caught a zeroed LSTM matrix on the random
   net's small Q. Mutation check: K left fixed, input names swapped, and the LSTM recurrent weights
   zeroed all fail it, the last at 4.1e-4. Seed 23 one-off: 3.6e-7 at |Q| up to 2.02, same move
   74/74. File `runs/web/<run>_checkpoint_037500.onnx`, 26.5 MB. Learned: torch 2.15's exporter
   wants `dynamic_shapes` keyed by argument name (its translation of `dynamic_axes` hit the wrong
   inputs).
2. **Droplet probe:** venv with `onnxruntime` + `numpy`; load `qnet.onnx`, score real decisions.
   Check: added memory and ms per move printed; fits beside the server with margin.
   Bar (Nate, 2026-12-01): peak RSS < ⅓ of the droplet's available memory; slowest move < 100 ms.
   **Done 2026-12-01.** Probe `web/net/droplet_probe.py` (kept, not scratch: rerun for each new net
   before it goes live; once piece 4 exists it should import net_bot's scoring, not copy it). Net
   in all 4 seats, 20 hands, seed 10, 921 decisions. Droplet (961 MB, 580 available, 1 CPU, Node
   48 MB): peak 107 MB (bar 193), median 5.0 ms, slowest after the first 24.3 ms, net load 0.13 s;
   site stayed active. Laptop: 100 MB, median 0.5 ms (one run showed a 107 ms OS pause, gone on
   rerun). Droplet now has uv 0.13.12 + its Python 3.14.10 in `/root/.local`; probe folder deleted.
   **For piece 7:** plain `uv run` syncs the dev group (torch); use `uv sync --no-dev` and
   `uv run --no-dev` on the droplet. Env cost: venv 135 MB + uv's Python/cache 110 MB.
3. **Observation adapter:** JS observation JSON + wire actions → Python `Observation` + engine
   actions. Check: on the replayed fixture hands (`web/fixtures/hands_4p.json`), the adapted Node
   message equals Python's own `observe` and `legal_actions` at every turn (compared directly, not
   through `encode_decision`: stronger, since the encoder is a fixed function, and a failure names
   the field). **Done 2026-12-01.** `web/net/adapter.py` (`card_from_id`, `action_from_wire`,
   `adapt`); JS converter `sidecarMessage` in `web/server/netBot.js` (piece 5 adds the wrapper
   there); `web/net/dump_sidecar_messages.js` prints Node's message per decision; the test runs
   node itself (skips without it; a committed dump would be 4.8 MB). `test_adapter.py` 4 passed:
   4,157 decisions match. Mutation check: 3 id-bit, 4 wire-action and 6 message mutations all
   fail it; the one survivor (`return wire` for a pass) is the same string, so equivalent. Cards
   only on the wire, patterns re-derived in Python (decision log). Learned: clear `__pycache__`
   before a mutation run, or a same-second same-size restore runs the stale bytecode.
4. **`net_bot.py`:** long-running loop: read one JSON line, adapt, encode, run ORT, argmax, write
   `{id, index}`. Check: all 4,157 Node fixture messages piped through the running sidecar return
   the same index as `choose_action` (epsilon 0) on the torch net. **Done 2026-12-01**, in 4 chunks
   (Nate). `web/net/net_bot.py`: `encoder_fingerprint`, `load_net`, `choose_index`, `answer`,
   `main`. Encoder fingerprint (decision log): `export_onnx` stamps the sha256 of `encode.py` into
   the .onnx metadata (`encoder_sha256`); `load_net` refuses a missing or different one, so a later
   `encode.py` edit cannot silently feed an old net wrong numbers. Window read from the file's
   history input. Forced turn returns 0 without the net. A bad request gets `{id, error}` plus a
   stderr line and the loop keeps going; a refused net stops it at startup. `test_net_bot.py` 4
   passed (web/net suite 9): the end-to-end test runs the real process on a random width-1024 net
   at window 7, one line at a time with a 10 s reply timeout, all 4,157 match. Mutation check:
   fingerprint check skipped, window from axis 2, window hard-coded 15, request error escaping,
   error reply without id, bad JSON uncaught, reply not flushed, window not passed to the encoder,
   reply id replaced: all 9 fail. Seed 23 re-exported with the fingerprint (26.5 MB, window 15);
   one-off through the sidecar: 4,157/4,157 same move as torch, 0 errors (1,462 forced). Probe now
   imports `load_net`/`choose_index`; laptop rerun 103 MB, median 0.5 ms, slowest 7.3 ms. Droplet
   numbers (107 MB, 24.3 ms) not rerun: skipping the net on forced turns can only lower them.
5. **JS agent wrapper:** spawns the sidecar, matches replies by id, restarts it if it dies.
   Check: server test where a bot seat plays a full hand, and killing the sidecar mid-hand does
   not stop the game. **Done 2026-12-01**, 3 chunks planned and built in one go (Nate, this piece
   only). `startNetBot` in `web/server/netBot.js`: lazy start, replies matched by id, an error
   reply or a dead sidecar rejects at once (the server's first-legal fallback plays; a hung
   promise would hold the table 60 s), restart at most once per 10 s (Nate, option b: a net that
   can never start would otherwise cost about 1 s and a log line per move), forced turns answered
   in JS, `close()`. `npm test` uses a fake Node sidecar `web/fixtures/fake_sidecar.js` (Nate,
   option a), which picks the **last** action so a real reply is told apart from the fallback;
   it lives outside `test/` because `node --test` runs every `.js` there. 3 tests in
   `server.test.js`; suite 31/31. Mutation check: index mapped to the first action, pending not
   rejected on exit, no restart, error reply ignored, stdin error handler removed (EPIPE crashes
   the server): all 5 fail. Seed 23 one-off on the real sidecar: one 4-player hand, 52 moves, 19
   forced, 0 fallbacks. Restart wait by hand (missing .onnx): first move rejected in 115 ms, the
   next 4 in 0 ms, one log line.
6. **`models.json` entry and labels:** placeholder label in the lobby, 4p only, not in
   `RANKED_BOTS`. Check: lobby shows the label at 4p only; its matches never reach the leaderboard.
   **Done 2026-12-01.** Nate: agent `specialist-v0.1` (the M4 specialist becomes `specialist-v1`),
   label "Specialist v0.1 · early training, not the final bot"; greedy and random removed from the
   site (engine and tests keep them: only `node web/server`'s main block swaps in the manifest
   agents); other table sizes are humans only and say bots are coming soon. `models.json` entry
   `{agent, label, numPlayers: [4], model}` (path relative to the repo root, same on the droplet).
   `netAgentsFromManifest` in `netBot.js` skips an entry whose .onnx or venv python is missing;
   `setSeat` refuses a manifest bot at a size it does not list; `client/bots.js` (`offeredBots`,
   `botLabel`; apart from `render.js`, which node cannot load) filters the seat dropdown and shows
   the label. Leaderboard needs no code: `rated()` already requires `RANKED_BOTS`, so no test
   (no mutation of this piece could fail it). 3 new tests, `npm test` 34/34; 5 mutations (gate
   removed, gate inverted, missing-file check removed, filter removed, label unused) all fail.
   **Bug found by the local real-server hand:** the server's game history is already in wire form,
   but `sidecarMessage` re-wired it (`.cards` of a list → undefined), so from the second move on
   every request errored and fell back. Missed because the piece 3 dump built history from engine
   objects and the piece 5 fake sidecar ignored history. Fixed: `sidecarMessage` passes history
   through; the dump now keeps history as the server does; the fake sidecar errors on a history
   entry without an action. Replanting the bug fails 2 server tests and 2 adapter tests. Local
   hand after the fix: 0 sidecar errors.
7. **Deploy:** `deploy.sh` ships `src/stacker`, `web/net/` and `qnet.onnx`; `setup.sh` builds the
   venv. Check: deploy finishes; `journalctl` shows the sidecar loaded. Changed (Nate,
   2026-12-01): deployed from `~/stacker-bot-web-net` (`web-net`) ahead of the main merge.
   `deploy.sh` rsyncs `src/stacker` and `runs/web/`, then `uv sync --no-dev --frozen` in
   `web/net` with Python under `/opt/stackerbot/python` (uv's default `/root` is unreadable to the
   `stacker` service user); `setup.sh` installs uv if missing.

## Check that fails if the code is wrong
Pieces 1, 3 and 4 each have a known-answer test against the torch path (`npm test` and
`uv run pytest web/net`). Stage gate: Nate plays one full 4-player hand on stackerbot.org with
the net in a bot seat; the net's moves are its own (not fallbacks) and the placeholder label shows.

## Budget
Nothing trains or runs over a minute. The droplet probe (piece 2) is about 5 minutes.

## Later
After M4's confirm: replace the placeholder with the confirmed net and drop the label. M6
generalist through the same sidecar with its own encoder.

## Outcome
**Open** (checked 2026-12-22). Pieces 1–6 are done and the site is deployed (notebook 2026-12-01 and
2026-12-02). No record was found in the notebook or decision log of the stage gate: Nate playing one
full 4-player hand against the net.
