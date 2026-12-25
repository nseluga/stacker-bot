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
| `create` | `name, pid?, numPlayers (3-8), numDecks? (1 or 2; only 5-8 players may change it from the table size's default; hand size is floor(52·decks / players)), target (int ≥1, default 6), moveSecs? (default 0), botWait? (default "1"), scenario?, tutorial?` | creator takes seat 0 and is host. With `scenario`, hand 1 starts from it. With `tutorial: true` (only `name` is read besides; send no `pid`): the tutorial table (`client/tutorial.js`), 4 players, first to 3, seats 1-3 the bots Ava, Ben and Cal (the ranked net when served, else `greedy`), bot waits 1 s per move, no clock, never rated, no banter; hands 1 and 2 are the fixed `DEALS`, dealt at once (`joined`, then `lobby` and `state`, no `start`). Each hand's moves follow `SCRIPTS[hand - 1]` (bots included) while the script lasts (all of hand 1, the opening of hand 2): any other legal move gets `error` "tutorial: play the highlighted cards" and changes nothing. A `pid` with no season name gets `error` "pick your season name first" (see Seasons) |
| `join` | `code, name, pid?` | takes the lowest open seat. A `pid` with no season name gets `error` "pick your season name first" (a `pid` that already holds a seat there gets it back, name or not) |
| `rejoin` | `code, token` | reclaims the seat; server resends `joined`, `lobby`, `state` |
| `setSeat` | `seat, agent` | host only, lobby phase. `agent` = agent name → bot seat; `null` → open seat. A net before its debut season (`DEBUTS`) is swapped for one that plays. At a ranked table with two or more ranked bots playing, `start` re-deals every bot seat, each to the version with the fewest ranked seats this season; until then `lobby` and `peek` name those seats `stackerbot #2`, without a version |
| `setSize` | `numPlayers` | host only, lobby phase, not a set-up position. 3 to 8. People keep their seats in order (anyone whose seat number moves gets a fresh `joined`); open and bot seats are dropped from the end first, and it fails if more people are seated than `numPlayers`. A bot that doesn't play the new size becomes an open seat. `numDecks` resets to the new size's house rule |
| `setTable` | `target?, moveSecs?, botWait?, numDecks?` | host only (as for `setSize`: anyone seated while the host is away), lobby phase, not a set-up position, not the tutorial table. Any of the four; a field left out or `null` keeps its value. Each is checked as in `create` (`target` 1 to 1000; `moveSecs` one of 0, 10, 15, 20, 30, 45, 60; `botWait` one of "1", "3-5", "6-8"; `numDecks` 1 or 2 and only at 5 to 8 seats), and one bad field refuses the whole message with `error`. Every seat gets a fresh `lobby`; the next deal uses the new values. Whether the match is ranked is read from the settings at that point (`lobby.rated`), so a change away from 4 players, first to 6, 30 seconds makes the table casual. `setSize` resets `numDecks` to the new size's default |
| `start` | | host only; every seat must be a human or a bot |
| `emote` | `emoji` | any seat or watcher (`spectate`), any phase. One of four things (`client/emote.js`), else `error`: exactly one emoji, anything an emoji keyboard types (skin tones, ZWJ sequences, flags, keycaps; `isEmote`); a fixed phrase in `PHRASES` that you own ("Keep it calm", "Lay it down" and "not calm enough" are free; the old "Go high" is taken as "Lay it down"); a picture token in `CUSTOM` that you own (see Locker; accounts named by the end of Season 1 keep the phrases and `drop-sack`, `cosmetics.js` `KEPT`); or a typed message (`isText`): trimmed, 1 to 60 characters, no control characters, newlines, line or paragraph separators (U+2028, U+2029) or text-direction controls (U+202A–202E, U+2066–2069). A watcher sends what its `spectate` pid owns; with no pid, only the free phrases and no pictures. The server masks profanity and slurs in a typed message with `*` before it goes out (`server/names.js` `maskText`). One per second per seat (per socket for a watcher): extras inside the second are dropped with no reply. A watcher's emote goes out with `seat: null` and its `name`, and never moves the calm/🥜 chances below. Each "Keep it calm" that gets through adds 0.01% to the table's chance (up to 1%, for the life of the lobby) that a bot plays its lowest move instead of its own pick: no bomb if anything else is legal, then the lowest top card, then the fewest cards; a pass only when nothing can be played. After a move picked this way (not a pass) the bot sends `emote` "i got us" from its seat; after a 🥜 one, "cyp". 🥜 is the opposite (offered in every picker), with its own 0.01% steps up to 1%: the bot plays its strongest move: the biggest bomb (most cards, then highest), else the highest top card, then the most cards; a pass only when nothing can be played |
| `typing` | `on: bool` | any seat, any phase (a watcher's is ignored, no reply): this seat has text in its message box (`true`) or not (`false`). Relayed as `typing` only when it changes; an `emote` from the seat also ends it. No reply |
| `report` | `seat` | from your seat, about another person's seat (not yours, not a bot or open seat, else `error`). The server appends `{ t, code, by:{name, lb}, about:{name, lb}, messages }` (that seat's last 5 typed messages, as sent out) to `reports.jsonl` in `STATE_DIRECTORY` and logs it. Reply `reported`. One line per reporter per player (a repeat gets `reported` and writes nothing); one per 10 seconds per seat, else `error`; at most 60 lines a minute for the whole server (extras get `reported` and are dropped) |
| `move` | `action` | must be the sender's turn and a legal action, else `error` and nothing changes |
| `nextHand` | | "ready for the next hand", any seat, after `handOver`, when no one has reached target. The hand deals once `readyNeeded` (3/4 of connected people, rounded up; bots and absent seats don't count) are ready; someone leaving can tip it. With no human connected, the server deals on by itself |
| `rank` | `id, scenario, agent` | reply `ranked`. Not tied to a lobby |
| `strength` | `id, agent, numPlayers, hand:[ids]` | reply `strength`. A full hand for `numPlayers`, distinct ids, else `error`. Not tied to a lobby |
| `control` | `id, agent, hands:[[ids]×4], seat` | reply `control`. A full 4-player, 1-deck deal (4 hands of 13, all 52 cards) and a seat 0–3, else `error`. Not tied to a lobby |
| `leave` | | gives up this socket's claim. Before the deal a guest's seat opens; otherwise the seat stays theirs (rejoin with the token) and their turns auto-pass (or play their lowest when leading). A dropped connection (closed tab, app in the background) is the same, except the first such turn waits 10 s for them to come back. Away 1 minute or more in one go during a match (except at a solo table, below): they are disqualified. The match counts as a loss for them (`lost` on `handOver`, last place in ratings and profile) whatever the bot scored, even if they come back, and from then on stackerbot (the ranked net, when served at this table size; else auto-pass) plays their turns while they are away. Shorter absences don't add up |
| `peek` | `code` | reply `peek`. Not tied to a lobby |
| `ping` | | reply `pong`. The client sends one every 15 s and when the page is back in view or online; no reply in 8 s means a dead socket: it redials and rejoins. Not tied to a lobby |
| `spectate` | `code, name?, pid?` | watch a table in any phase without a seat: reply `watching`, then `lobby`, and `state` mid-hand or the last `handOver` between hands. From then on the socket gets every `lobby`, `state` and `handOver`. Fails if the socket holds a seat. `leave` stops watching. Watchers never keep a table alive or count as connected. `name` (1 to 24 characters, the same name filter as seats) labels the watcher's emotes; missing or refused, it is "Watcher". `pid` lets the watcher send the phrases and pictures it owns (Locker); without it, only the free phrases |
| `friends` | `pid` | reply `friends`. Says who this socket is: from then on it gets `friends` whenever its list changes, and its friends see it online. Not tied to a lobby |
| `addFriend` | `pid, name` | add by leaderboard name (both sides need one). One way is a request; both ways is friends. Reply `friends` |
| `dropFriend` | `pid, name` | removes the link in both directions (Remove, Ignore and Cancel). Reply `friends` |
| `invite` | `pid, name` | from your seat at a table in its lobby, to a friend who is online (they get `invited`) or whose iOS app is closed but has a push token (they get a notification); you get `inviteSent` |
| `pushToken` | `pid, token` (hex APNs device token), `on?` (false removes it) | iOS app: register this device for notifications (invites; "X is on Stacker" after 10+ min away, once an hour per friend). A token belongs to one pid at a time. Reply `friends`. Notification payload carries `open`: `#lobby=CODE` or `#friends` |
| `leaderboard` | `pid?, all?` | reply `leaderboard`. `all: true` includes players under 5 rated matches |
| `profile` | `pid` | reply `profile` |
| `player` | `name` | reply `player`: someone else's stats by leaderboard name (a bot's board name works too). Sent by the Player page (`#player=NAME`) and by the seat card at a table (tap another seat's name: leaderboard name, rank and rating, Add friend, Profile link, Mute, Report) |
| `rename` | `pid, name` | picks this pid's leaderboard name for the season (see Seasons). Reply `profile`, or `error`: "that name is taken", "your name is locked until next season", or a name-rule error |
| `setBio` | `pid, bio` | sets this pid's profile bio: trimmed, at most 120 characters, one line (no control characters, line/paragraph separators, text-direction controls or direction marks LRM, RLM, ALM), profanity masked with `*` (`maskText`). `""` clears it. Reply `profile`, or `error` "a bio is one line of plain text" / "a bio is at most 120 characters" / "bad pid". Kept across seasons |
| `locker` | `pid` | reply `locker`. Your crates, unlocks, fragments, season pass, look, deck and background (see Locker). Not tied to a lobby. The first one each Pacific day also grants the daily crate, its quality rolled by `cosmetics.js` `DROP_ODDS`; that reply carries `daily: tier`. While the server runs a one-time gift (`GIFT` in `server/index.js`), the first one from each pid also grants its crates, once ever per pid; that reply carries `gift:{ title, message, crates:[tier] }` and the browser shows it as a popup. A keepsake (`KEEPSAKES` in `server/index.js`, e.g. Bug for `w`, Milk for `burgerboy`, the Mudd deck and Myco for Nate): the first pid whose season name is its `name` gets its items outright, once ever for anyone (one chest per reply); that reply carries `chest:{ title, message, tier, items:[item id] }` and the browser shows a chest that opens (the crate reel, no `openCrate`) onto the item. `PERSONAL` keepsake items (`cosmetics.js`) never come from crates and are listed only to their owner |
| `refer` | `pid, name` (the inviter's leaderboard name, any case; also someone's last-season name while they haven't picked one, as `addFriend` finds it) | sent once by a browser that opened an invite link (`#ref=NAME`, from Profile's "Invite a friend"), or from the first-visit "Were you invited by a friend?" screen shown before the tutorial (app and browser; skipped when the visit came from an invite link), and shown once more on a later visit to a pid whose `profile` says `played` 0 if this device never showed it (an App Store install's first launch runs the store build's copy, which may predate the screen). `name` may instead be the universal code `STACK` (`PROMO` in `server/index.js`, any case, reserved so no player can take it as a name; said at the end of the videos): the newcomer gets the same Legendary crate, nobody else does, and the gift message names the code. For a new player only: this pid never finished a match and was never referred (by a friend or the code). Both get a Legendary crate: the reply is `locker` with `referred: true` and `gift:{ title, message, crates:["legendary"] }` (the gift popup), and each of the inviter's online sockets (identified by `friends`) gets its own `locker` with a `gift`. The inviter's crate comes only for their first `REF_CAP` (10, `server/index.js`) invites, ever; the newcomer's always. `error` "no player goes by that name" (bots included) / "you can't invite yourself" / "invites are for new players" / "bad pid" |
| `source` | `pid, src` (`[a-z0-9-]{1,32}`) | sent once on `hello` by a brand-new player: the `?src=TAG` of the first visit (lowercased, cut to 32), else `ios-app` in the app, else `direct`. First touch only: ignored for a pid already logged or one that finished a match, and for a bad pid or src. Appends `{at, pid, src}` to `sources.jsonl` in the state directory (read over ssh, never served). A short video address `/N` (1-4 digits, typed from an end card) redirects to `/?src=vN`. No reply |
| `openCrate` | `pid, tier` ("common", "rare", "epic", "legendary") | opens one of your crates of that tier: the server rolls what it gives (`client/cosmetics.js` `rollCrate`: one item; anything in it can come again, owned or not) and writes it before replying `locker` with `opened:{ tier, items:[item id], frags }`. `frags` > 0 when the item was already yours (`FRAGMENTS` by its rarity). `error` "no crate to open" / "no such crate". `opened.seed`: the reel's seed (`cosmetics.js` `seeded`). An Epic or Legendary crate (`WATCHED`) is announced at once to everyone else online (`crateWatch`) and the reply waits `WATCH_MS` (3 s), then goes out with a `crateSpin` to them, so watchers see the same reel at the same time |
| `craft` | `pid, item` (any crate item id, `cosmetics.js` `craftable`: not free, a pass exclusive or a keepsake) | unlocks a missing item with fragments (`CRAFT_COST` by its rarity), like a wild card. Reply `locker` with `crafted: item`. `error` "can't be unlocked with fragments" / "already yours" / "not enough fragments" |
| `claimTier` | `pid, tier` (int ≥ 1) | takes that tier's reward on this month's pass once you have its XP: an item (`frags` > 0 if it was already yours) or a crate. Reply `locker` with `claimed:{ tier, item?, crate?, frags? }`. `error` "no such tier" / "not reached yet" / "already claimed" |
| `setLook` | `pid, look?, cards?, bg?, bomb?` | wear a look, a deck, a background and a bomb animation; any of them left out (or null) stays as it is. Anything you don't own, or that doesn't exist, falls back to the default for that part (no error). Reply `locker`; every table you sit at gets a fresh `lobby`. `error` "bad look" for a non-object look or cards, one over 2000 (cards 500) characters, or a non-string `bg` or `bomb` |
| `forfeit` | `code, token` | reply `forfeited {code}`. Gives the seat up for good: before the deal it opens; mid-match they are disqualified at once: stackerbot plays it (or it auto-passes), the match counts as a loss for them, and the token stops working. A socket still on that seat gets `rejoinFailed`. Not tied to a lobby |

## Connecting
The client dials `/ws?v=N`, N = `CLIENT_VERSION` in `client/net.js`. No `v` counts as 1. The iOS app (`web/app/`) ships its own copy of
`client/` and `engine/`, so phones lag the site: a change an older client cannot handle needs a `CLIENT_VERSION` bump and the release order in
`README.md` ("Releasing the app").

## Server → client
| type | fields |
|---|---|
| `hello` | `agents:[names], models:[manifest], build, locker` — sent on connect. `locker: true`: this server keeps lockers (the client asks for yours only then). `build`: an id for this server run (new on every restart, so every deploy); a browser that already saw a different `build` reloads to pick up the new client. The iOS app ignores it |
| `outdated` | `min:int` — sent instead of `hello`, then the socket closes: the client's version is below the server's `MIN_CLIENT_VERSION`. The client stops redialling and shows a blocking screen. In the iOS app: "Update Stacker to keep playing" with a button to the App Store (`itms-apps://apps.apple.com/app/id6843182837`). In a browser: it reloads once (a `sessionStorage` guard stops a loop); if still outdated, the same screen with a Reload button |
| `joined` | `code, token, seat` |
| `lobby` | `code, phase:"lobby"|"hand"|"handOver"|"matchOver", numPlayers, numDecks, scenario:bool, tutorial:bool, target, host, bots:[agents that can sit here now, newest first], deck, seats:[{ kind:"open"|"human"|"bot", name, lb, look, bomb, frame, connected }], scores:[int], handNumber, watchers:int, ready:[seat], readyNeeded:int` — sent to all on any change; `watchers` counts spectating sockets; `ready` lists connected seats ready for the next hand; `lb` is that human's leaderboard name or null (the client offers Add friend by `lb` via `addFriend`, since a table name can differ from the leaderboard one); `scenario` is true at a set-up position (its size is fixed); `tutorial` is true at a tutorial table (the browser shows the coach); `look` is that human's avatar look (see Locker), null for bots, open seats and people who never picked one; `bomb` is the bomb animation that seat's bombs play for everyone (`normal`, `crack`, `nuke` or `milk`; "normal" for bots and open seats); `frame` is "gold", "silver" or "bronze" for a human with a finished season's top-3 medal (their best), else null; `deck` is the deck the host plays with, `{ 0..3: theme }` (null: classic, or no human host): every card at the table is drawn in it; `hostBg` is the host's background key (null: the default, or no human host), shown only to someone who turns on "View as host" in the in-game settings |
| `state` | the seat's observation (engine `observe` for that seat: `seat, hand, numDecks, table:{cards,pattern}|null, tableSeat, passed, cardsLeft, finishOrder, openingCard, history:[{seat, action(wire)}]`) plus `turn` (seat or null) and `thinking` (seat of a bot whose move is being awaited, else null), `clockMs` (ms left on a person's move clock, else null) and `thinkMs` (`[ms left, ms in all]` of the thinking bot's wait, else null; for the turn bar). Sent to every human seat after every action and when a bot starts thinking. A seat already in `finishOrder` also gets `hands:[[ids]]`, every seat's hand (spectate). A watcher gets `seat:null, hand:null, openingCard:null, hands` |
| `handOver` | `record, points:[int], scores:[int], matchWinner: seat|null, ratings?, lost?:[seat]` — first message that reveals other hands. `ratings`: on a match end, per seat `{ change, rating }` (rounded) if the match was rated, `null` if not; absent before the match ends. The browser shows your change as a tilted stamp on the results. `crates?:[{ seat, tier }]`: on a match end, the crates just earned (see Locker); absent when none. `xp?:[{ seat, xp, firstWin? }]`: the season-pass XP each person with a pid just got for this hand (on a match end, with the placing and first-win bonus, plus `matchXp`: the whole match's XP, every hand and the bonuses, shown in the match-end popup); absent at a set-up position or the tutorial. `perfect?:[{ seat, moves }]`: every hand, the people (with a pid, at a normal deal, at a table size the served net grades) whose every real choice this hand (2+ legal moves, timeouts and away turns included) was the net's top move, with at least one such choice (forced moves never count); `moves` is how many. Absent when none. The server holds `handOver` up to 3 s for the hand's last grades. Everyone at the table, watchers too, sees a gold seal on the results and a Perfect tag on that row. `lost`: on a match end, the seats disqualified this match (away 1+ minute in one go, or forfeited; a loss for them, whatever they scored); absent when none |
| `ranked` | `id, moves: [{ action(wire), value }] | null` — null when the agent has no `rank` or the scenario's table size isn't one the agent seats at |
| `strength` | `id, points, score` — blind strength of a freshly dealt hand: `points` the agent's expected points for it, `score` 0–100, the share of random hands it beats (`web/strength/`). Both null when the agent has no `rank`, doesn't seat at that size, or has no ruler |
| `control` | `id, prediction, score` — hand control of `seat`'s hand on that deal: `prediction` the model's predicted per-game points gap (strong net minus heuristic playing that seat), `score` 0–100, its percentile against 100,000 research deals (`web/control/control-4p.json`, `server/control.js`). Both null when there is no control model, no strength score for that hand (see `strength`), or the queue is busy or timed out |
| `peek` | `code, lobby` — the `lobby` message for that code, or null if there is no such table |
| `forfeited` | `code` — reply to `forfeit` |
| `pong` | — reply to `ping`. Separately, the server sends a WebSocket protocol ping every 20 s and drops a socket that has not answered by the next one (the seat goes away, as on a closed tab) |
| `watching` | `code` — reply to `spectate` |
| `replaced` | `code`: another socket rejoined this seat; this one is no longer bound to it |
| `rejoinFailed` | — this socket's seat was given up (forfeited from another tab); its session is gone |
| `friends` | `name` (yours, or null: set one to use friends), `friends:[{ name, status:"offline"|"online"|"table", code?, phase?, open?, push? }]` (`push`: offline but invitable through their iOS app) (mutual only; `code/phase/open` when at a table, `open` = open seats in its lobby), `incoming:[name]`, `sent:[name]`. Never carries a pid. Pushed (debounced 1 s) when it changes |
| `invited` | `from, code` — a friend invites you to their table |
| `inviteSent` | `name` |
| `crateWatch` | `id, from, look, tier, in` (ms) — someone online is opening an Epic or Legendary crate; tap Watch within `in` to see it |
| `crateSpin` | `id, tier, item, frags, seed` — that crate's spin starts now: burst, then the reel from `seed` stopping on `item` |
| `emote` | `seat, emoji, name?` — a seated player's emote, to everyone at the table (watchers too); a watcher's has `seat: null` and `name`, and the browser shows it as a "name message" bubble under the ring's "👁 N watching" count (top-left; the count comes from `lobby.watchers`). Bot seats send them too (banter, `server/troll.js`): lines and emoji on fixed moments (a bot beats a person's 2, wins a trick a person led, a person thinks over 20 s, a person takes the net's worst of 3+ moves ("nice one, idiot"), ...), each at a 40% chance and at most one per bot per hand plus one at hand or match end; `drop-sack` every time a bot beats the table by more than 5 ranks. Normal deals only, not scenarios or the tutorial. The browser floats it over that seat: an emoji or the `drop-sack` picture for 2.5 s, a phrase as a speech bubble for 2.5 s, a typed message as a wrapping speech bubble for 4 s. A phrase also animates the sender's avatar for those 2.5 s (`ANIMS` in `client/emote.js`: "yes king" bounces, "beech" swells up red and angry, ...). A typed message is escaped on render, and hidden if the viewer muted that seat (mute is client-side, kept by leaderboard name). Version 1 clients (the 1.1 app) show `drop-sack` and typed messages as plain text for 2.5 s |
| `typing` | `seat, on` — that seat started (`true`) or stopped (`false`) typing a message. A bot sends `true` just before its banter `emote`. Browsers show a typing bubble over the seat until `false`, an `emote` from it, or 8 s. Older clients ignore it |
| `reported` | `seat` — reply to `report` |
| `leaderboard` | `season:int, seasonEnds:ms|null, rows:[{ name, bot, matches, wins, rating, me }]` — this season's board, by rating. Never carries a pid |
| `profile` | `season, seasonEnds, name, named:bool, code, rating, best, rank, ranked, rated:{matches, wins}, played, won, matches, chance, recent, picks, value, finish, medals, streak, bio` — `value`: `{moves, lost, score, min}`, the value score: `moves` the person's own real choices (2+ legal moves) scored by the served net, `lost` the average Q points given up per choice against its top move (null with none), `score` 0–100: kept = 1 − Q given up ÷ (top Q − worst Q), both summed over every choice, stretched so 0 is greedy (always the lowest legal play; kept 0.589) and 100 is stackerbot v0.1 (kept 0.95), and held to 0–100; null until `min` (100) choices. Only the newest served net's grades count: when a new net is served, past hands are regraded with it by `scripts/backfill-value.js` (timeouts and away passes in them count as choices). `medals`: `[{place, season}]`, each finished season they ended top 3 on the default board (5+ rated matches), oldest first, `[]` if none; shown as the profile's trophy case, in place of the best rating — `bio`: the player's bio, `""` if none (also in `player` replies, so anyone opening the profile sees it). `named`: this pid picked its name this season, so it is locked. `rating/best/rank` are this season's; `played/won/matches/recent` are all-time. `finish`: `{ place, of, season }`, the best final place on a finished season's board (5+ rated matches), or null. `streak`: the longest run of matches won in a row, all-time. Clients show server season n as Season n−1 (season 2 is "Season 1") |
| `player` | `ask` (the name asked for), then the `profile` fields for that player (never the pid), plus `locker`: `{ owned, look, cards, bomb, picked }` from their Locker (as in `locker`; never crates, fragments, pass or scene worn), null for a bot. The Player page shows their avatar and opens their Locker read-only (`#locker=NAME`). Or `ask, missing: true` when no board row and no season name is exactly that name (a named person with no rated match yet gets their profile, `rating: null`) |
| `locker` | `crates:{ common, rare, epic, legendary }` (unopened counts), `owned:[item ids]` (unlocks; free items are not listed), `frags` (fragments), `pass:{ season, xp, claimed:[tier] }` (this month's pass), `look`, `cards`, `bg`, `bomb`, `picked:bool` (has ever set a look), and in a reply only: `daily?`, `gift?`, `chest?` (`locker`), `opened?` (`openCrate`), `crafted?` (`craft`), `claimed?` (`claimTier`), `referred?` (`refer`). Never carries anyone else's data |
| `error` | `message` |

## Locker
Cosmetics are data in `client/cosmetics.js` (shared by server and browser), drawn by `client/avatars.js` and
`client/card-art.js`, kept per pid in `lockers.jsonl` next to `results.jsonl` (`server/locker.js`).
- Item ids: `<slot>:<key>` for an avatar part, `base:<key>` for a premade skin, `deck:<theme>:<suit>` for one suit of
  a deck (suit 0-3 is ♠ ♣ ♦ ♥, engine order), `bg:<key>` for a background, `emote:<token>` for a picture emote, `bomb:<key>` for a bomb animation. Each
  has a rarity: free (everyone has it), common, rare, epic, legendary. A deck suit's rarity is its suit's
  (`SUIT_RARITY`): ♠ common, ♣ rare, ♦ epic, ♥ legendary.
- Decks: `THEMES` in `client/cosmetics.js` (Sports, Animals, Places), each theming the J Q K A 2 of all four
  suits (`client/card-full.js` draws them). A deck comes in four pieces, its suits, pulled from crates like any other
  item. Seed 0 (the Mudd deck) is personal (`PERSONAL`): only its keepsake gives it, and the Locker lists it only to
  whoever holds a piece; others see it when its owner hosts.
- Fragments (wild cards): any crate item you already hold, suit or not, turns into fragments (`FRAGMENTS`) when it
  comes again, and `craft` unlocks any missing crate item for `CRAFT_COST` fragments (tap a locked tile in the
  Locker). Fragments also come from a pass item you already hold. Every themed card keeps the standard
  corner rank and suit and suit colours.
- Pieces of the decks before suit pieces (Garden, Pirates, Jungle, Spooky, Space, Neon court) no longer exist: on
  replay each one a pid held is worth its old rarity's `FRAGMENTS`, once (`oldPieceFrags`).
- Backgrounds: each browser shows its own player's, at a table too. The lobby carries only the host's (`hostBg`),
  which a guest or watcher sees only with "View as host" on (in-game settings; never saved as theirs; card backs take
  its colours too). Changed in the Locker or the in-game settings' Theme row. Patio is free.
- Bomb animations: `BOMBS` in `client/cosmetics.js`. Normal (free, everyone's default: the pile's own bomb drop and
  shake), Shatter `crack` (rare), Nuke `nuke` (epic), Milk `milk` (legendary), the last three from crates. A bomb plays
  the bomber's own (`lobby` seat `bomb`) on every screen at the table (`client/bombfx.js`; milk is drawn by the table).
- Card backs follow the deck: a deck's back is its faces' background in line work (rings, contours, spots), the
  classic deck's a diamond grid (`client/cards-svg.js` `cardBackSvg`); the colours are your background theme's.
- Picture emotes: `drop-sack` is free; the others (`CUSTOM` in `client/emote.js`) must be owned (`emote:<token>`), or
  `emote` answers `error` "unlock that emote in your Locker first". Emoji, phrases and typed messages stay free.
- A look is `{ base, skin, eyes, mouth, face, hair, hairColor, outfit, hat, glasses }`. `base` "custom" builds the bust
  from the parts; any other base is a premade skin, of whose parts only `hat` and `glasses` show (no hat on a skin
  that wears one). `cards` is `{ 0..3: theme | null }`: one deck on all four suits, or classic, and only a deck whose
  four suits are all yours; older shapes (the per-card map, a deck since taken out) read as classic. The host's deck
  is the table's (`lobby.deck`, a cards map or null): every card there, hands and pile, is drawn in it for everyone,
  except someone who turns on "My deck" in the in-game settings (their browser draws the table in their own deck).
  Other cards (reviews, guides) are drawn in the viewer's own.
- Crates: four qualities, `CRATES` (odds by rarity, shown on the Crates tab). At a finished match (not a set-up
  position or the tutorial), each person with a pid in first place gets a crate of a quality rolled by `DROP_ODDS`
  (80/15/4/1); ties share a place; disqualified seats get none. The day's first `locker` ask grants a daily crate,
  rolled the same way. More come from the pass. A crate holds one item: it picks a rarity by the odds,
  then any item of it, owned or not (a repeat gives fragments). Bots count as opponents on purpose: they are strong enough that beating them for crates is not
  a farm. Crates from before the four qualities, and card packs from a build that never shipped, count as Common.
- Season pass: one free track per calendar month (`PASSES`, else a plain crates-only track), a reward on every tier,
  `XP_PER_TIER` XP apart; past the last tier a Common crate every `2 × XP_PER_TIER`. XP (`XP`): every hand at a normal
  table, bots included; at match end a placing bonus and, once a day (Pacific), a first-win bonus. A pass item marked
  `EXCLUSIVE` drops only from that month's pass; other pass items are in crates too.
- Invites: Profile shows `<site>/#ref=<season name>`. Safari on an iPhone or iPad sends that link to the App Store
  (`APP_STORE_WEB`, `client/render.js`); the app asks on first launch instead. Any other browser keeps the name, clears the hash (a first visit still
  gets the tutorial) and sends `refer` on its next `hello`, once. Kept in `lockers.jsonl` as a `ref` line plus crate
  lines with `gift` "ref" (newcomer) and "ref:<newcomer pid>" (inviter, counted for the cap). After a season reset an
  old link still finds its inviter until someone else takes that name.
- Table links: a table's share link is `<site>/t/<CODE>`. An iPhone with app 1.7 or later opens the app at that table
  (universal link: `/.well-known/apple-app-site-association` on the server, `associated-domains` in the app's
  entitlements, `appUrlOpen` in `client/app.js`). Anywhere else the server redirects to `/#lobby=<CODE>`, where an iPhone
  or iPad browser also offers the App Store. Old `/#lobby=<CODE>` links still work, in the browser only.
- No real money: nothing is bought, and there are no accounts. The player code (pid) is the Locker; the browser offers
  a `#code=<pid>` link that opens Profile with the code filled in, and moves nothing until the player taps Use.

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
- A season runs to the end of the calendar month it started in (midnight Pacific, `seasonEndAfter` in `client/cosmetics.js`). The server starts the next one by itself: it checks at startup, every hour, and before it records a match. `seasonEnds` is when the current one ends.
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
