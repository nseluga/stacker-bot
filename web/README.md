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
| `client/` | The pages the browser loads. Drawing code holds no game or network state. Skins (alternate looks, header button) are `client/skins.css` |
| `fixtures/` | Hands and rule cases exported from Python (generated, do not edit) |
| `models.json` | Model list. Empty until a net is chosen |
| `PROTOCOL.md` | Every message between server and browser |
| `QUESTIONS.md` | Open questions about how the bots play, for analysis and visualization |
| `app/` | The iPhone app: a Capacitor shell around a copy of `client/` and `engine/` |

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

## iPhone app
`app/` wraps the same client in a native shell (Capacitor 8, Swift packages, no CocoaPods). The app carries a
**copy** of `client/` and `engine/` and dials `wss://stackerbot.org/ws`, so app and browser players share
tables. The copy (`app/www/`) is generated and gitignored: edit `client/` only.
```
npm install --prefix web/app                               # once
STACKER_SERVER=http://localhost:8080 sh web/app/sync.sh    # dev copy that dials a local `node web/server`
open web/app/ios/App/App.xcodeproj                         # run on a simulator or phone from Xcode
sh web/app/archive.sh                                      # release: fresh copy + signed archive + .ipa in app/build/export
```
`archive.sh` is the only way to make a release build: it re-copies the site first, so a stale or dev copy
cannot ship. Upload the result from Xcode (Window > Organizer) or Transporter.

### Releasing the app
Phones run the client that was in the app when Apple approved it; the site updates the moment you deploy.
- **Looks, wording, layout:** deploy the site as usual. Phones show the old look until the next app release.
- **A change an old client cannot handle** (a message in `PROTOCOL.md` changes, or the rules in `engine/`
  change; `test/app-client.test.js` fails on any engine edit to make you ask):
  1. Make the server accept both the old and the new client. Bump `CLIENT_VERSION` (`client/net.js`). Deploy.
  2. `sh web/app/archive.sh`, upload, wait for approval and release.
  3. Only then raise `MIN_CLIENT_VERSION` (`server/index.js`) and deploy. Older apps now see "update Stacker".
  Raising the minimum before step 2 is live locks every phone out for the length of the review.


### Push notifications (iOS app)

The app uses `@capacitor/push-notifications`; `ios/App/App/App.entitlements` carries `aps-environment`
(`development` in the repo; the App Store export re-signs it as `production`). The server sends pushes only when
`APNS_KEY_FILE`, `APNS_KEY_ID` and `APNS_TEAM_ID` are set (`server/push.js`). For an Xcode dev build on a phone, also
set `APNS_HOST=api.sandbox.push.apple.com`. To try one in the simulator: `xcrun simctl push <udid> org.stackerbot.app file.apns`.
