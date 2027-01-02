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
| `client/` | The pages the browser loads. Drawing code holds no game or network state. Skins (alternate looks, header button) are `client/skins.css`. The first-visit tutorial (`#tutorial`, also linked from How to play) is `client/tutorial.js`: its deals and hand-1 script, which the server also reads |
| `client/locker.js` | The Locker (`#locker`): avatar builder, premade skins, decks (each deck's four suits, pulled from crates or unlocked with fragments, played once all four are yours; the host's deck is the table's; each deck has its own card back; tap a card you hold to look at it up close: it tilts under your finger, and each 2 says what its landing shows), scenes, emotes, bomb animations (yours plays for the whole table when you bomb), crate opening (a reel) and the Stacker Pass. Catalog, odds and pass tracks in `client/cosmetics.js`, drawings in `client/avatars.js`, `client/crate-art.js`, `client/card-art.js` and `client/card-full.js` (full-art decks: the art covers the whole face, under the corner indexes), storage in `server/locker.js` (PROTOCOL.md, "Locker") |
| `client/trades.js` | Trades between friends: a popup from the Locker's Trades button (the Locker tab counts offers and unopened crates). Offers of items and fragments either way; accept, decline, counter or cancel. The server checks and moves everything (`offerTrade`, `answerTrade`, `cancelTrade`). |
| `client/crate3d.js`, `client/chest3d.js` | The crate on the opening and watching screens: the 3D chest from its first frame. `chest3d.js` and three.js load ahead, with the first `locker` message; still loading means an empty space, never the flat drawing first. No WebGL, or a failed or slow (4 s) load: the flat crate (`crate-art.js`). `client/vendor/three-0.188.0.min.js` is three.js cut down with esbuild to the names `chest3d.js` uses (a new one means rebuilding it); files in `vendor/` are cached for good, so a new version needs a new file name |
| `fixtures/` | Hands and rule cases exported from Python (generated, do not edit) |
| `models.json` | Model list. Empty until a net is chosen |
| `PROTOCOL.md` | Every message between server and browser |
| `QUESTIONS.md` | Open questions about how the bots play, for analysis and visualization |
| `app/` | The iPhone and Android apps: Capacitor shells around a copy of `client/` and `engine/` |

## Emotes

Every phrase emote (`PHRASES` in `client/emote.js`) also animates the sender's avatar while its bubble is up
(only when tapped in the picker; typed out by hand, it is just a bubble):
`ANIMS` maps it to a `camera.css` `.pod.emo-<key>` animation (2.5 s, the bubble's time) and an optional glyph over
the face. A new phrase emote ships with its animation, not later, and `test/emote-anims.test.js` fails without one.
Prototype the animation first: a throwaway page under `client/` that imports `avatars.js`, one card per candidate,
replay on click, served by `node web/server` and shown to Nate on localhost. Port the one he picks into `camera.css`,
then delete the page.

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

## Two bots at a time
`models.json` and `RANKED_BOTS` (`server/index.js`) list the newest net and the one before it, newest first. At a ranked
table the server deals each bot seat to the version with fewer ranked seats this season, so their ratings climb on equal
play; casual tables keep the version picked. `DEBUTS` holds a new net out of every seat until the season it starts in, so
it only grades and analyses before then. For a third net: add it first, drop the oldest, and keep the oldest's names reserved.
Give it a level in `BOT_LEVELS` (`server/leaderboard.js`) before it debuts: what it counts as when you face it. Measure it in
offline matches against a net that has one; its own rating should then settle near that level.

## Season recaps
Stacked (`server/recap.js`, PROTOCOL.md "Stacked") writes `recaps-<season>.json` next to `results.jsonl` when a season ends.
It holds player ids, so deleting an account by hand covers it too. To build one again, delete the file and restart the
server: only the last finished season is rebuilt, and with new codes, so links people shared stop working.

## Value score
A profile's value score counts only the newest net's grades (`server/leaderboard.js`). After a new net goes live,
regrade past hands with `web/scripts/backfill-value.js` (usage in its header) and append the output to the droplet's
`results.jsonl`; until then everyone's score starts from zero. Then measure
the scale's two marks again with the new net (`GREEDY_KEPT`, `BOT_KEPT`): what greedy and stackerbot v0.1 keep.

## Hand control
A known 4-player deal also gets a 0-100 **control** score per seat (game review, and the position editor in
"Deal them" mode once all four hands are placed): how much your play is expected to matter on this deal. A
linear model from research (`control/control-4p.json`, copied from the `hand_control` branch) predicts the
points gap between a strong net and a heuristic playing the seat, from the hand's strength `points`, seven
card facts, and the net's opening Q at each opponent's seat; its 1,001-point ruler gives the percentile
(`server/control.js`). 4 players, 1 deck only; `test/control.test.js` pins parity with the research numbers.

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
STACKER_SERVER=http://localhost:8080 sh web/app/sync.sh    # dev copy that dials (and updates from) a local `node web/server`
open web/app/ios/App/App.xcodeproj                         # run on a simulator or phone from Xcode
sh web/app/archive.sh                                      # release: fresh copy + signed archive + .ipa in app/build/export
```
`archive.sh` is the only way to make a release build: it re-copies the site first, so a stale or dev copy
cannot ship. Upload the result from Xcode (Window > Organizer) or Transporter.

### Android app
Same `app/`, same copy of the site: `sync.sh` fills both shells. Platform differences are branches in `client/`
on `PLATFORM` (`net.js`). Needs Java 21 and the Android SDK (`brew install --cask android-commandlinetools`, then
`sdkmanager "platform-tools" "platforms;android-36" "build-tools;36.0.0"`), with its path in `ANDROID_HOME` or
`app/android/local.properties` (`sdk.dir=...`).
```
STACKER_SERVER=http://localhost:8080 sh web/app/sync.sh    # dev copy; only debug builds allow plain http
(cd web/app/android && ./gradlew installDebug)             # onto a running emulator or a plugged-in phone
adb reverse tcp:8080 tcp:8080                              # lets it reach the Mac's localhost:8080
bash web/deploy/android-setup.sh                           # once: Firebase, the upload key, the Play Console app
sh web/app/sync.sh && (cd web/app/android && ./gradlew bundleRelease)   # release: app/build/outputs/bundle/release/app-release.aab
```
Always run a plain `sync.sh` right before `bundleRelease`, or a dev copy could ship. Raise `versionCode` in
`app/android/app/build.gradle` for every upload. Without the upload key the `.aab` builds unsigned and Play refuses it.
There is no "new version" popup on Android yet: the iPhone one asks the App Store, and Google Play has no such lookup.

### Releasing the app
From the build with `@capgo/capacitor-updater` (1.3 build 6) on, the app updates its own copy of the site
over the air: every deploy runs `app/bundle.sh`, which zips `client/` + `engine/` into `web/bundle/`
(gitignored); the app (both platforms get the same bundle) POSTs `/app/update` on launch, downloads a new bundle in the background, checks its
sha256, and switches to it the next time it goes to the background. A bundle that never calls
`notifyAppReady` (end of `client/app.js`) within 10 s is rolled back. Apple allows this for JavaScript that
keeps the app's purpose (Developer Program License Agreement 3.3.1(B)); keep it to the game, not a new app.
- **Web-only change** (looks, features, wording): deploy the site. Phones get it within a launch or two.
- **Native change** (a new Capacitor plugin, entitlements, icon, `capacitor.config.json`): needs a store
  release (`sh web/app/archive.sh`, upload, review). Do not deploy client code that calls the new plugin
  until that release is out: older shells would get it over the air without the plugin. The exception is a call
  that is optional-chained and tested with the plugin missing, like the Android back button (`App`).
- **A change an old client cannot handle** (a `PROTOCOL.md` message or `engine/` rule change): the server
  still has to accept both until phones have updated. Bump `CLIENT_VERSION` (`client/net.js`), deploy, and
  raise `MIN_CLIENT_VERSION` (`server/index.js`) only after the new bundle has had time to reach phones.
  Phones still on a pre-updater build see "update Stacker".

### Push notifications

The app uses `@capacitor/push-notifications`; `ios/App/App/App.entitlements` carries `aps-environment`
(`development` in the repo; the App Store export re-signs it as `production`). The server sends pushes only when
`APNS_KEY_FILE`, `APNS_KEY_ID` and `APNS_TEAM_ID` are set (`server/push.js`). For an Xcode dev build on a phone, also
set `APNS_HOST=api.sandbox.push.apple.com`. To try one in the simulator: `xcrun simctl push <udid> org.stackerbot.app file.apns`.

On Android the server sends through Firebase (FCM) when `FCM_KEY_FILE` names a service account's JSON key.
`web/deploy/android-setup.sh` creates and installs it. The app side needs `app/android/app/google-services.json`;
until it is there, `sync.sh` leaves the push plugin out of the Android app, because registering without it crashes.
