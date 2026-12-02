# Big Two web app

A playable Big Two table for the home rules: lobbies, human and bot seats, all six table sizes
(3 to 8 players), hand review, and set-up scenarios. **Software add-on, not research**: nothing
it produces is evidence, and the research process rules in the repo's `CLAUDE.md` do not apply
to this folder.

## Run it
```
npm install --prefix web  # once, from the repo root; the only dependency is ws
node web/server           # from the repo root; or `npm start` inside web/
```
Open http://localhost:8080 (set `PORT` to change it). Other people on the same network can join
with your machine's address and the lobby code.

## Test it
```
cd web && npm test
```
The rules exist twice: the Python engine (`src/stacker/`, the original) and the JS copy
(`web/engine/`). `test/parity.test.js` replays hands exported from Python and fails on the first
difference. After any Python rules change:
```
uv run python scripts/export_web_fixtures.py     # from the repo root; rewrites web/fixtures/
cd web && npm test                               # then fix web/engine/ until it passes
```

## Layout
| Path | What |
|---|---|
| `engine/` | Rules, bots and scenario checks. Pure modules used by both server and browser |
| `server/` | The game server: holds every game, deals, checks moves, runs bot seats |
| `client/` | The pages the browser loads. Drawing code holds no game or network state |
| `fixtures/` | Hands and rule cases exported from Python (generated, do not edit) |
| `models.json` | Model list. Empty until a net is chosen |
| `PROTOCOL.md` | Every message between server and browser |

## Plugging in a net later
A bot is an object with `act(observation, actions)` and optionally `rank(observation, actions)`
(see `engine/agents.js`). Both may be slow and may live outside the browser; the server awaits
them. Add the agent to the map passed to `startServer`, and describe the model in `models.json`
(fields in `PROTOCOL.md`). Nothing else in the app changes.

## Hand strength
A freshly dealt hand gets a blind 0-100 score (position editor in blind mode, and the start of a
game review): the net's best Q at your first turn, averaged over 32 random openings, ranked against
1000 random hands (`server/strength.js`). The ruler lives in `strength/<agent>-<n>p.json`;
**rebuild it whenever `models.json` names a new checkpoint**, or the scores compare against the old net:
```
node web/scripts/calibrate-strength.js      # from the repo root; ~3 min per agent and table size
```
No ruler for an agent or table size means no score is shown.

## Hosting
Droplet `stackerbot-web` (DigitalOcean, 1 GB, SFO3, 146.190.149.92), Caddy in front for TLS, systemd unit `stackerbot`.
- New box: `ssh root@HOST 'sh -s' < web/deploy/setup.sh`
- Ship: `sh web/deploy/deploy.sh` from the repo root (restart drops running lobbies)
- Logs: `ssh root@146.190.149.92 journalctl -u stackerbot -f`

## To improve later
- **Game review: send the hand history to Ask the bot.** Rank calls use `observe(state, [], turn)`, so the net thinks nothing has been played: same top pick as with full history 81% early in a hand, 54% after 32+ cards (60-hand self-play test). Review has `record.history`; send it with the rank request and validate it on the server. Practice positions can at best mark the Played pile as gone (it doesn't record which seat played each card).
