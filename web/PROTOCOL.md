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
| `create` | `name, numPlayers (3-8), numDecks? (1 or 2; only 5-8 players may change it from the table size's default; hand size is floor(52·decks / players)), target (int ≥1, default 6), scenario?` | creator takes seat 0 and is host. With `scenario`, hand 1 starts from it |
| `join` | `code, name` | takes the lowest open seat |
| `rejoin` | `code, token` | reclaims the seat; server resends `joined`, `lobby`, `state` |
| `setSeat` | `seat, agent` | host only, lobby phase. `agent` = agent name → bot seat; `null` → open seat |
| `setSize` | `numPlayers` | host only, lobby phase, not a set-up position. 3 to 8. People keep their seats in order (anyone whose seat number moves gets a fresh `joined`); open and bot seats are dropped from the end first, and it fails if more people are seated than `numPlayers`. A bot that doesn't play the new size becomes an open seat. `numDecks` resets to the new size's house rule |
| `start` | | host only; every seat must be a human or a bot |
| `emote` | `emoji` | any seat, any phase. Exactly one emoji, anything an emoji keyboard types (skin tones, ZWJ sequences, flags, keycaps; `client/emote.js` `isEmote`), or exactly one of the fixed phrases in `PHRASES` ("Keep it calm"), else `error`. One per second per seat: extras inside the second are dropped with no reply |
| `move` | `action` | must be the sender's turn and a legal action, else `error` and nothing changes |
| `nextHand` | | "ready for the next hand", any seat, after `handOver`, when no one has reached target. The hand deals once `readyNeeded` (3/4 of connected people, rounded up; bots and absent seats don't count) are ready; someone leaving can tip it. With no human connected, the server deals on by itself |
| `rank` | `id, scenario, agent` | reply `ranked`. Not tied to a lobby |
| `strength` | `id, agent, numPlayers, hand:[ids]` | reply `strength`. A full hand for `numPlayers`, distinct ids, else `error`. Not tied to a lobby |
| `leave` | | gives up this socket's claim. Before the deal a guest's seat opens; otherwise the seat stays theirs (rejoin with the token) and their turns auto-pass |
| `peek` | `code` | reply `peek`. Not tied to a lobby |
| `spectate` | `code` | watch a table in any phase without a seat: reply `watching`, then `lobby`, and `state` mid-hand or the last `handOver` between hands. From then on the socket gets every `lobby`, `state` and `handOver`. Fails if the socket holds a seat. `leave` stops watching. Watchers never keep a table alive or count as connected |
| `friends` | `pid` | reply `friends`. Says who this socket is: from then on it gets `friends` whenever its list changes, and its friends see it online. Not tied to a lobby |
| `addFriend` | `pid, name` | add by leaderboard name (both sides need one). One way is a request; both ways is friends. Reply `friends` |
| `dropFriend` | `pid, name` | removes the link in both directions (Remove, Ignore and Cancel). Reply `friends` |
| `invite` | `pid, name` | from your seat at a table in its lobby, to a friend who is online (they get `invited`) or whose iOS app is closed but has a push token (they get a notification); you get `inviteSent` |
| `pushToken` | `pid, token` (hex APNs device token), `on?` (false removes it) | iOS app: register this device for notifications (invites; "X is on Stacker" after 10+ min away, once an hour per friend). A token belongs to one pid at a time. Reply `friends`. Notification payload carries `open`: `#lobby=CODE` or `#friends` |
| `forfeit` | `code, token` | reply `forfeited {code}`. Gives the seat up for good: before the deal it opens; mid-match it auto-passes and the token stops working. A socket still on that seat gets `rejoinFailed`. Not tied to a lobby |

## Connecting
The client dials `/ws?v=N`, N = `CLIENT_VERSION` in `client/net.js`. No `v` counts as 1. The iOS app (`web/app/`) ships its own copy of
`client/` and `engine/`, so phones lag the site: a change an older client cannot handle needs a `CLIENT_VERSION` bump and the release order in
`README.md` ("Releasing the app").

## Server → client
| type | fields |
|---|---|
| `hello` | `agents:[names], models:[manifest]` — sent on connect |
| `outdated` | `min:int` — sent instead of `hello`, then the socket closes: the client's version is below the server's `MIN_CLIENT_VERSION` |
| `joined` | `code, token, seat` |
| `lobby` | `code, phase:"lobby"|"hand"|"handOver"|"matchOver", numPlayers, numDecks, scenario:bool, target, host, seats:[{ kind:"open"|"human"|"bot", name, lb, connected }], scores:[int], handNumber, watchers:int, ready:[seat], readyNeeded:int` — sent to all on any change; `watchers` counts spectating sockets; `ready` lists connected seats ready for the next hand; `lb` is that human's leaderboard name or null (the client offers Add friend by `lb` via `addFriend`, since a table name can differ from the leaderboard one); `scenario` is true at a set-up position (its size is fixed) |
| `state` | the seat's observation (engine `observe` for that seat: `seat, hand, numDecks, table:{cards,pattern}|null, tableSeat, passed, cardsLeft, finishOrder, openingCard, history:[{seat, action(wire)}]`) plus `turn` (seat or null) and `thinking` (seat of a bot whose move is being awaited, else null). Sent to every human seat after every action and when a bot starts thinking. A seat already in `finishOrder` also gets `hands:[[ids]]`, every seat's hand (spectate). A watcher gets `seat:null, hand:null, openingCard:null, hands` |
| `handOver` | `record, points:[int], scores:[int], matchWinner: seat|null` — first message that reveals other hands |
| `ranked` | `id, moves: [{ action(wire), value }] | null` — null when the agent has no `rank` or the scenario's table size isn't one the agent seats at |
| `strength` | `id, points, score` — blind strength of a freshly dealt hand: `points` the agent's expected points for it, `score` 0–100, the share of random hands it beats (`web/strength/`). Both null when the agent has no `rank`, doesn't seat at that size, or has no ruler |
| `peek` | `code, lobby` — the `lobby` message for that code, or null if there is no such table |
| `forfeited` | `code` — reply to `forfeit` |
| `watching` | `code` — reply to `spectate` |
| `replaced` | `code`: another socket rejoined this seat; this one is no longer bound to it |
| `rejoinFailed` | — this socket's seat was given up (forfeited from another tab); its session is gone |
| `friends` | `name` (yours, or null: set one to use friends), `friends:[{ name, status:"offline"|"online"|"table", code?, phase?, open?, push? }]` (`push`: offline but invitable through their iOS app) (mutual only; `code/phase/open` when at a table, `open` = open seats in its lobby), `incoming:[name]`, `sent:[name]`. Never carries a pid. Pushed (debounced 1 s) when it changes |
| `invited` | `from, code` — a friend invites you to their table |
| `inviteSent` | `name` |
| `emote` | `seat, emoji` — a seated player's emote, to everyone at the table (watchers too); the browser floats it over that seat for 2.5 s (a phrase as a speech bubble). Older clients ignore it |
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
- Match: scores add `points` per hand; match ends when any score ≥ target (highest score wins;
  ties → play another hand).
- Client stores `{code, token}` in localStorage (one table at a time) and shows the lobby at `/#lobby=CODE`.
  Scenario URLs are `/#scenario=<encodeScenario>`; review is client-side from `record`.

## Clarifications (as built)
- `state.openingCard` is sent only to the seat whose turn it is; everyone else gets `null`.
- `create` with a scenario: `numPlayers` may be omitted; the scenario applies to hand 1 only.
- `matchWinner` is the single top scorer once someone reaches target; a tie at the top gives
  `null`, phase stays `handOver`, and `nextHand` plays on. `matchOver` only with a winner.
- Host is seat 0. `setSeat` cannot change a human seat. `rejoin` between hands resends the last `handOver`.
- With nobody connected, a match in progress freezes (no bot moves, clock or deals; a rejoin resumes it) and closes after 2 minutes, unrated. Other lobbies with nobody connected are dropped after 30 minutes. No rematch after `matchOver` (create a new lobby).
