# Server ↔ client contract (pinned; change only through the orchestrator)

## Files and ownership
```
web/engine/        shared pure modules (browser + server). cards, patterns, moves, game, agents, scenario
web/models.json    model manifest. `[]` today
web/server/        index.js exports startServer(options); run as main it listens
web/client/        static files served at /
  index.html app.js net.js render.js style.css     play UI
  cards-svg.js                                     card drawing (shared, already written)
  review.js  scenario-editor.js  extras.css        review + scenario editor
web/test/          node --test files (*.test.js)
```
HTTP: `/` → `web/client/`, `/engine/*` → `web/engine/`, `/models.json`. WebSocket at `/ws`.
The browser imports the engine as `/engine/game.js` etc. No bundler, no framework, only dep `ws`.

`startServer({ port = 0, agents = AGENTS, random = Math.random, botDelayMs = 400 })`
→ `Promise<{ port, close() }>`. `agents` is a name → agent map (engine/agents.js contract);
tests inject slow or ranking agents through it. `node web/server` listens on `PORT` or 8080.

## Data shapes
- card: integer id (engine/cards.js). action: `[ids]` sorted ascending, or `"pass"`, on the wire.
  The server maps a wire action to the engine action by matching it against `legalActions`.
- scenario: see engine/scenario.js (`validateScenario`, `scenarioState`, `encodeScenario`, `decodeScenario`).
- record (one finished or running hand, enough to replay with the engine):
  `{ numPlayers, numDecks, hands:[[ids]], aside:[ids], start:{ turn, table:[ids]|null, tableSeat, passed, finishOrder, openingCard }, history:[{ seat, action }] }`
  Replay = `scenarioState`-style start state, then `applyAction` per history entry.
- model manifest entry (none yet): `{ name, file, configs:[numPlayers], encoding_version, history_window, score_meaning: "expected_points"|"pick_chance" }`

## Client → server (JSON, one object per message, all have `type`)
| type | fields | notes |
|---|---|---|
| `create` | `name, pid?, numPlayers (3-8), numDecks? (1 or 2; only 5-8 players may change it from the table size's default; hand size is floor(52·decks / players)), target (int ≥1, default 6), scenario?, tutorial?` | creator takes seat 0 and is host. With `scenario`, hand 1 starts from it. With `tutorial: true` (only `name` is read besides; send no `pid`): the tutorial table (`client/tutorial.js`), 4 players, first to 3, seats 1-3 the bots Ava, Ben and Cal (the ranked net when served, else `greedy`), bot waits 1 s on the script and 2-4 s off it, no clock, never rated, no banter; hands 1 and 2 are the fixed `DEALS`, dealt at once (`joined`, then `lobby` and `state`, no `start`). Each hand's moves follow `SCRIPTS[hand - 1]` (bots included) while the script lasts (all of hand 1, the opening of hand 2): any other legal move gets `error` "tutorial: play the highlighted cards" and changes nothing. A `pid` with no season name gets `error` "pick your season name first" (see Seasons) |
| `join` | `code, name, pid?` | takes the lowest open seat. A `pid` with no season name gets `error` "pick your season name first" (a `pid` that already holds a seat there gets it back, name or not) |
| `rejoin` | `code, token` | reclaims the seat; server resends `joined`, `lobby`, `state` |
| `setSeat` | `seat, agent` | host only, lobby phase. `agent` = agent name → bot seat; `null` → open seat |
| `setSize` | `numPlayers` | host only, lobby phase, not a set-up position. 3 to 8. People keep their seats in order (anyone whose seat number moves gets a fresh `joined`); open and bot seats are dropped from the end first, and it fails if more people are seated than `numPlayers`. A bot that doesn't play the new size becomes an open seat. `numDecks` resets to the new size's house rule |
| `setTable` | `target?, moveSecs?, botWait?, numDecks?` | host only (as for `setSize`: anyone seated while the host is away), lobby phase, not a set-up position, not the tutorial table. Any of the four; a field left out or `null` keeps its value. Each is checked as in `create` (`target` 1 to 1000; `moveSecs` one of 0, 10, 15, 20, 30, 45, 60; `botWait` one of "1", "3-5", "6-8"; `numDecks` 1 or 2 and only at 5 to 8 seats), and one bad field refuses the whole message with `error`. Every seat gets a fresh `lobby`; the next deal uses the new values. Whether the match is ranked is read from the settings at that point (`lobby.rated`), so a change away from 4 players, first to 6, 30 seconds makes the table casual. `setSize` resets `numDecks` to the new size's default |
| `start` | | host only; every seat must be a human or a bot |
| `emote` | `emoji` | any seat, any phase. One of four things (`client/emote.js`), else `error`: exactly one emoji, anything an emoji keyboard types (skin tones, ZWJ sequences, flags, keycaps; `isEmote`); a fixed phrase in `PHRASES` ("Keep it calm", "Go high", "beech", "nudie watch", "not calm enough", "chajo", "cyp", "water"); a picture token in `CUSTOM` (`drop-sack`); or a typed message (`isText`): trimmed, 1 to 60 characters, no control characters, newlines, line or paragraph separators (U+2028, U+2029) or text-direction controls (U+202A–202E, U+2066–2069). The server masks profanity and slurs in a typed message with `*` before it goes out (`server/names.js` `maskText`). One per second per seat: extras inside the second are dropped with no reply. Each "Keep it calm" that gets through adds 0.01% to the table's chance (up to 1%, for the life of the lobby) that a bot plays its lowest move instead of its own pick: no bomb if anything else is legal, then the lowest top card, then the fewest cards; a pass only when nothing can be played. After a move picked this way (not a pass) the bot sends `emote` "i got us" from its seat; after a 🥜 one, "cyp". 🥜 is the opposite (offered in every picker), with its own 0.01% steps up to 1%: the bot plays its strongest move: the biggest bomb (most cards, then highest), else the highest top card, then the most cards; a pass only when nothing can be played |
| `report` | `seat` | from your seat, about another person's seat (not yours, not a bot or open seat, else `error`). The server appends `{ t, code, by:{name, lb}, about:{name, lb}, messages }` (that seat's last 5 typed messages, as sent out) to `reports.jsonl` in `STATE_DIRECTORY` and logs it. Reply `reported`. One line per reporter per player (a repeat gets `reported` and writes nothing); one per 10 seconds per seat, else `error`; at most 60 lines a minute for the whole server (extras get `reported` and are dropped) |
| `move` | `action` | must be the sender's turn and a legal action, else `error` and nothing changes |
| `nextHand` | | "ready for the next hand", any seat, after `handOver`, when no one has reached target. The hand deals once `readyNeeded` (3/4 of connected people, rounded up; bots and absent seats don't count) are ready; someone leaving can tip it. With no human connected, the server deals on by itself |
| `rank` | `id, scenario, agent` | reply `ranked`. Not tied to a lobby |
| `strength` | `id, agent, numPlayers, hand:[ids]` | reply `strength`. A full hand for `numPlayers`, distinct ids, else `error`. Not tied to a lobby |
| `control` | `id, agent, hands:[[ids]×4], seat` | reply `control`. A full 4-player, 1-deck deal (4 hands of 13, all 52 cards) and a seat 0–3, else `error`. Not tied to a lobby |
| `leave` | | gives up this socket's claim. Before the deal a guest's seat opens; otherwise the seat stays theirs (rejoin with the token) and their turns auto-pass (or play their lowest when leading). A dropped connection (closed tab, app in the background) is the same, except the first such turn waits 10 s for them to come back. Away 1 minute or more in one go during a match (except at a solo table, below): they are disqualified. The match counts as a loss for them (`lost` on `handOver`, last place in ratings and profile) whatever the bot scored, even if they come back, and from then on stackerbot (the ranked net, when served at this table size; else auto-pass) plays their turns while they are away. Shorter absences don't add up |
| `peek` | `code` | reply `peek`. Not tied to a lobby |
| `spectate` | `code` | watch a table in any phase without a seat: reply `watching`, then `lobby`, and `state` mid-hand or the last `handOver` between hands. From then on the socket gets every `lobby`, `state` and `handOver`. Fails if the socket holds a seat. `leave` stops watching. Watchers never keep a table alive or count as connected |
| `friends` | `pid` | reply `friends`. Says who this socket is: from then on it gets `friends` whenever its list changes, and its friends see it online. Not tied to a lobby |
| `addFriend` | `pid, name` | add by leaderboard name (both sides need one). One way is a request; both ways is friends. Reply `friends` |
| `dropFriend` | `pid, name` | removes the link in both directions (Remove, Ignore and Cancel). Reply `friends` |
| `invite` | `pid, name` | from your seat at a table in its lobby, to a friend who is online (they get `invited`) or whose iOS app is closed but has a push token (they get a notification); you get `inviteSent` |
| `pushToken` | `pid, token` (hex APNs device token), `on?` (false removes it) | iOS app: register this device for notifications (invites; "X is on Stacker" after 10+ min away, once an hour per friend). A token belongs to one pid at a time. Reply `friends`. Notification payload carries `open`: `#lobby=CODE` or `#friends` |
| `leaderboard` | `pid?, all?` | reply `leaderboard`. `all: true` includes players under 5 rated matches |
| `profile` | `pid` | reply `profile` |
| `rename` | `pid, name` | picks this pid's leaderboard name for the season (see Seasons). Reply `profile`, or `error`: "that name is taken", "your name is locked until next season", or a name-rule error |
| `setBio` | `pid, bio` | sets this pid's profile bio: trimmed, at most 120 characters, one line (no control characters, line/paragraph separators, text-direction controls or direction marks LRM, RLM, ALM), profanity masked with `*` (`maskText`). `""` clears it. Reply `profile`, or `error` "a bio is one line of plain text" / "a bio is at most 120 characters" / "bad pid". Kept across seasons |
| `forfeit` | `code, token` | reply `forfeited {code}`. Gives the seat up for good: before the deal it opens; mid-match they are disqualified at once: stackerbot plays it (or it auto-passes), the match counts as a loss for them, and the token stops working. A socket still on that seat gets `rejoinFailed`. Not tied to a lobby |

## Connecting
The client dials `/ws?v=N`, N = `CLIENT_VERSION` in `client/net.js`. No `v` counts as 1. The iOS app (`web/app/`) ships its own copy of
`client/` and `engine/`, so phones lag the site: a change an older client cannot handle needs a `CLIENT_VERSION` bump and the release order in
`README.md` ("Releasing the app").

## Server → client
| type | fields |
|---|---|
| `hello` | `agents:[names], models:[manifest], build` — sent on connect. `build`: an id for this server run (new on every restart, so every deploy); a browser that already saw a different `build` reloads to pick up the new client. The iOS app ignores it |
| `outdated` | `min:int` — sent instead of `hello`, then the socket closes: the client's version is below the server's `MIN_CLIENT_VERSION`. The client stops redialling and shows a blocking screen. In the iOS app: "Update Stacker to keep playing" with a button to the App Store (`itms-apps://apps.apple.com/app/id6843182837`). In a browser: it reloads once (a `sessionStorage` guard stops a loop); if still outdated, the same screen with a Reload button |
| `joined` | `code, token, seat` |
| `lobby` | `code, phase:"lobby"|"hand"|"handOver"|"matchOver", numPlayers, numDecks, scenario:bool, tutorial:bool, target, host, seats:[{ kind:"open"|"human"|"bot", name, lb, connected }], scores:[int], handNumber, watchers:int, ready:[seat], readyNeeded:int` — sent to all on any change; `watchers` counts spectating sockets; `ready` lists connected seats ready for the next hand; `lb` is that human's leaderboard name or null (the client offers Add friend by `lb` via `addFriend`, since a table name can differ from the leaderboard one); `scenario` is true at a set-up position (its size is fixed); `tutorial` is true at a tutorial table (the browser shows the coach) |
| `state` | the seat's observation (engine `observe` for that seat: `seat, hand, numDecks, table:{cards,pattern}|null, tableSeat, passed, cardsLeft, finishOrder, openingCard, history:[{seat, action(wire)}]`) plus `turn` (seat or null) and `thinking` (seat of a bot whose move is being awaited, else null). Sent to every human seat after every action and when a bot starts thinking. A seat already in `finishOrder` also gets `hands:[[ids]]`, every seat's hand (spectate). A watcher gets `seat:null, hand:null, openingCard:null, hands` |
| `handOver` | `record, points:[int], scores:[int], matchWinner: seat|null, ratings?, lost?:[seat]` — first message that reveals other hands. `ratings`: on a match end, per seat `{ change, rating }` (rounded) if the match was rated, `null` if not; absent before the match ends. The browser shows your change as a tilted stamp on the results. `lost`: on a match end, the seats disqualified this match (away 1+ minute in one go, or forfeited; a loss for them, whatever they scored); absent when none |
| `ranked` | `id, moves: [{ action(wire), value }] | null` — null when the agent has no `rank` or the scenario's table size isn't one the agent seats at |
| `strength` | `id, points, score` — blind strength of a freshly dealt hand: `points` the agent's expected points for it, `score` 0–100, the share of random hands it beats (`web/strength/`). Both null when the agent has no `rank`, doesn't seat at that size, or has no ruler |
| `control` | `id, prediction, score` — hand control of `seat`'s hand on that deal: `prediction` the model's predicted per-game points gap (strong net minus heuristic playing that seat), `score` 0–100, its percentile against 100,000 research deals (`web/control/control-4p.json`, `server/control.js`). Both null when there is no control model, no strength score for that hand (see `strength`), or the queue is busy or timed out |
| `peek` | `code, lobby` — the `lobby` message for that code, or null if there is no such table |
| `forfeited` | `code` — reply to `forfeit` |
| `watching` | `code` — reply to `spectate` |
| `replaced` | `code`: another socket rejoined this seat; this one is no longer bound to it |
| `rejoinFailed` | — this socket's seat was given up (forfeited from another tab); its session is gone |
| `friends` | `name` (yours, or null: set one to use friends), `friends:[{ name, status:"offline"|"online"|"table", code?, phase?, open?, push? }]` (`push`: offline but invitable through their iOS app) (mutual only; `code/phase/open` when at a table, `open` = open seats in its lobby), `incoming:[name]`, `sent:[name]`. Never carries a pid. Pushed (debounced 1 s) when it changes |
| `invited` | `from, code` — a friend invites you to their table |
| `inviteSent` | `name` |
| `emote` | `seat, emoji` — a seated player's emote, to everyone at the table (watchers too). Bot seats send them too (banter, `server/troll.js`): lines and emoji on fixed moments (a bot beats a person's 2, wins a trick a person led, a person thinks over 20 s, a person takes the net's worst of 3+ moves ("nice one, idiot"), ...), each at a 40% chance and at most one per bot per hand plus one at hand or match end; `drop-sack` every time a bot beats the table by more than 5 ranks. Normal deals only, not scenarios or the tutorial. The browser floats it over that seat: an emoji or the `drop-sack` picture for 2.5 s, a phrase as a speech bubble for 2.5 s, a typed message as a wrapping speech bubble for 4 s. A typed message is escaped on render, and hidden if the viewer muted that seat (mute is client-side, kept by leaderboard name). Version 1 clients (the 1.1 app) show `drop-sack` and typed messages as plain text for 2.5 s |
| `reported` | `seat` — reply to `report` |
| `leaderboard` | `season:int, seasonEnds:ms|null, rows:[{ name, bot, matches, wins, rating, me }]` — this season's board, by rating. Never carries a pid |
| `profile` | `season, seasonEnds, name, named:bool, code, rating, best, rank, ranked, rated:{matches, wins}, played, won, matches, chance, recent, picks, value, finish, medals, streak, bio` — `value`: `{moves, lost, score, min}`, the value score: `moves` the person's own real choices (2+ legal moves) scored by the served net, `lost` the average Q points given up per choice against its top move (null with none), `score` 0–100 = 100 × (1 − Q given up ÷ (top Q − worst Q)), both summed over every choice: 100 always played the top move, 0 always the worst; null until `min` (20) choices. Hands played before the score took this form are graded once by `scripts/backfill-value.js` (timeouts and away passes in them count as choices). `medals`: `[{place, season}]`, each finished season they ended top 3 on the default board (5+ rated matches), oldest first, `[]` if none; shown as the profile's trophy case, in place of the best rating — `bio`: the player's bio, `""` if none (also in `player` replies, so anyone opening the profile sees it). `named`: this pid picked its name this season, so it is locked. `rating/best/rank` are this season's; `played/won/matches/recent` are all-time. `finish`: `{ place, of, season }`, the best final place on a finished season's board (5+ rated matches), or null. `streak`: the longest run of matches won in a row, all-time. Clients show server season n as Season n−1 (season 2 is "Season 1") |
| `error` | `message` |

## Rules for the server
- Authority: state lives on the server; clients never send state.
- Hidden cards: before `handOver`, a message to a seat contains no card from another seat's
  hand or the aside pile unless that card has been played. No per-seat data in `lobby`.
  The two exceptions are spectate: a seat that is already out this hand, and a watcher with no seat,
  see every hand (`hands`). The aside pile stays hidden from both. Known gap: anyone with the code can
  watch and relay hands to a player; block `spectate` on rated tables if that matters.
- Agents: every `act` / `rank` call is awaited and never blocks other lobbies or sockets.
  A throwing or illegal-move agent falls back to the first legal action.
- Match: scores add `points` per hand (engine `placePoints`: 1 deck 2-1, the hand ends at two out; 2 decks 3-2-1, it ends at three out. Python scores 2-1 for both); match ends when any score ≥ target (highest score wins;
  ties → play another hand).
- Client stores `{code, token}` in localStorage (one table at a time) and shows the lobby at `/#lobby=CODE`.
  Scenario URLs are `/#scenario=<encodeScenario>`; review is client-side from `record`.

## Seasons
- A season lasts 14 days (`SEASON_DAYS` in `server/leaderboard.js`). The server starts the next one by itself: it checks at startup, every hour, and before it records a match. `seasonEnds` is the start time plus 14 days.
- A new season sets every rating back to 1000, empties the board and frees every leaderboard name (bot names stay reserved). Profile history (`played`, `won`, `recent`, `picks`, `value`), table codes and friends stay.
- Rating is fixed points: change = 16 × (result − 0.5), the same whoever you played. 6-4-2-0 gives about +6, +2, −2, −6.
- Ranks are client-side (`client/ranks.js` `rankOf(rating, matches)`): Bronze < 950 ≤ Silver < 1050 ≤ Gold < 1150 ≤ Platinum < 1300 ≤ Diamond < 1500 ≤ Master, divisions III/II/I in equal thirds (Master has none), "Unranked" under 5 rated matches. No rank field on the wire.
- Season name: a `pid` picks one leaderboard name a season with `rename`, before its first table. `create` and `join` with a `pid` that has no name this season get `error` "pick your season name first"; the client then shows a blocking "Pick your name for Season N" screen, sends `rename`, and repeats the create or join. A second `rename` in the same season gets "your name is locked until next season". A finished match never claims a name. No `pid` (a guest, never rated) needs no name. Version 1 clients show the error text; their Profile rename sets the name.

## Clarifications (as built)
- `state.openingCard` is sent only to the seat whose turn it is; everyone else gets `null`.
- `create` with a scenario: `numPlayers` may be omitted; the scenario applies to hand 1 only.
- `matchWinner` is the single top scorer once someone reaches target; a tie at the top gives
  `null`, phase stays `handOver`, and `nextHand` plays on. `matchOver` only with a winner.
- Host is seat 0. `setSeat` cannot change a human seat. `rejoin` between hands resends the last `handOver`.
- With nobody connected, a match in progress freezes (no bot moves, clock or deals; a rejoin resumes it) and closes after 2 minutes, unrated. At a solo table (one person, every other seat a bot) it waits 5 minutes instead, and time away never disqualifies (`lost`); a forfeit still does. Other lobbies with nobody connected are dropped after 30 minutes. No rematch after `matchOver` (create a new lobby).
