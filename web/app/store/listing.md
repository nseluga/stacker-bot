# Stacker: App Store listing (version 1.3)

Everything to paste into App Store Connect. Screenshots are in `screenshots/6.3/` (1206 x 2622, the 6.3 inch size, which is what was uploaded). On the listing, in order: `2-table`, `4-review`, `6-ranks` (demo leaderboard data from a local server). The rest are spares, kept in the Asset Library.

All of `6.3/` was retaken on 2026-12-23 for the new look (made-up players, local server). **Not uploaded yet:** upload `2-table`, `4-review` and `6-ranks` once the new look is live, so the photos match what people download. `8-pass` (Stacker Pass) is a new spare. The five files directly in `screenshots/` (1320 x 2868) still show the old look and are not on the listing.

## App information

| Field | Value |
|---|---|
| Name (30 max) | Stacker: Big Two Card Table |
| Subtitle (30 max) | Play friends, learn from a bot |
| Bundle ID | org.stackerbot.app |
| SKU | stacker-ios |
| Primary language | English (U.S.) |
| Primary category | Games, subcategory Card |
| Secondary category | Games, subcategory Strategy |
| Price | Free, no in-app purchases |
| Devices | iPhone only |
| Privacy Policy URL | https://stackerbot.org/privacy.html |
| Support URL | https://stackerbot.org/support.html |
| Marketing URL | https://stackerbot.org |
| Copyright | 2026 Patio |

If "Stacker: Big Two Card Table" is taken, fall back to "Stacker by Patio".

## Promotional text (170 max)

Start a table, text the code to your group, and play Big Two together from a phone or a browser. Then step through the hand and see what the bot would have played.

## Description

Stacker is a live card table for Big Two, the climbing game where the first player to empty their hand wins.

Start a table in two taps and send the code to your group. Everyone sits at the same table whether they are in the app or at stackerbot.org in a browser.

PLAY TOGETHER
• Tables for 3 to 8 players, with one or two decks
• Play to the score you choose, with a move clock that keeps the game moving
• Add friends by their leaderboard name, see who is online, and invite them to your table
• React at the table with emotes, quick phrases or a short message
• Optional notifications when a friend invites you to a table or comes online
• Watch a table as a spectator
• Drop out by accident? Open the app and take your seat back, even from another device

GET BETTER
• Step through any finished hand, move by move
• See the move the bot would have picked at each turn, and how often you matched it
• Set up any position in the scenario editor and try it out
• Rules and a guide to every combination are built in

KEEP SCORE
• Two-week seasons with a fresh leaderboard, ranks from Bronze to Master
• Your past games, wins, win rate, best season finish and best win streak on your profile

NO ACCOUNT NEEDED
There is no sign-up, no email and no password. Stacker gives your device a private player code that holds your name and rating. Save the code to move to a new phone.

No ads. No purchases. No tracking.

## Keywords (100 max, comma separated)

big two,big 2,deuces,pusoy dos,choi dai di,card game,multiplayer,friends,climbing,cards,bot,tien len

## What's New

• Seasons: ratings reset every two weeks, with ranks from Bronze to Master. Season 1 is underway.
• A cleaner, wider leaderboard with a Ranked / Everyone switch.
• Two new profile stats: best season finish and best win streak.
• Send a short message at the table. Mute anyone, or report them from their seat.

## App Review notes

Stacker is a live multiplayer card game, not a website wrapper. The game screens are bundled inside the app and it
keeps one live connection to our game server for real-time play.

No login is needed. There are no accounts: the app makes a random player code on first launch.

How to test:
1. Open the app. On the Play tab type any name, choose 3 under Players, and tap Start a table.
2. Every seat must be filled before the deal. To fill the other two seats, open https://stackerbot.org in two browser
   windows, tap Join, and enter the table code shown in the app. Browser players and app players share the same tables.
3. Tap Deal in the app and play a hand. After the hand, tap Review to step through it with the bot's suggested moves.
4. Friends: on Profile, open Full profile and save a leaderboard name. On the Friends tab, add another player by their
   leaderboard name. Friends can invite each other to a table.
5. Notifications: the app asks for permission the first time the player has a friend, never at launch. They are
   only sent for a table invite from a friend, or when a friend comes online after a while away, and the app works fully if the answer is Don't Allow.

User-generated content: the only content players create is a short display name. Names pass a filter for abusive words
on our server before they are accepted. Players can ignore a friend request or remove a friend, which cuts the link
in both directions. Players can report a name or a player from Profile, Full profile, "Support and reporting a
player" (https://stackerbot.org/support.html); we act on reports within 24 hours.

Table messages: seated players can send a short message (60 characters max, one line, one a second) that shows as a
speech bubble over their seat for 4 seconds. Our server masks profanity and slurs before anyone sees it. Nothing is
stored as a conversation and there is no private messaging. Tap a player's seat at the table to Mute them (their
messages are hidden for you from then on) or Report them (the report and their last 5 messages go to us). No images
or links can be sent.

Data deletion: there is no account to delete. A player can ask us to delete their name, rating and game history; the
steps are on the privacy page.

The app has no purchases, no ads, no gambling and no real-money play. The chips on the table are decoration.

Contact: fill in your name, phone and email in App Store Connect.

## App Privacy answers ("nutrition label")

Data collection: Yes.

| Data type | Collected | Linked to the user | Used for tracking | Purpose |
|---|---|---|---|---|
| Identifiers: User ID (the random player code) | Yes | Yes | No | App Functionality |
| User Content: Gameplay Content (games, results, rating) | Yes | Yes | No | App Functionality |
| User Content: Other User Content (display names, friends list) | Yes | Yes | No | App Functionality |
| Identifiers: Device ID (the push notification token, only if notifications are allowed) | Yes | Yes | No | App Functionality |

Everything else: not collected. "Linked" is the careful answer: the data is tied to the player code, not to a real
identity, but the code is a lasting ID.

## Age rating answers

- All content questions (violence, sexual content, profanity, drugs, horror, medical): None.
- Gambling: No. Simulated gambling: None (no betting, no chips to win or lose).
- Contests: Frequent (Apple counts competing for rankings; ranked tables and the leaderboard qualify). Unrestricted web access: No.
- User-generated content: Yes (display names only, filtered, with reporting and removal).
- Messaging or chat: Yes (short table messages, filtered, with mute and report; no private messaging).
- Advertising: No.

Result: 13+ (12+ in Vietnam and Korea). Answering Contests as None would give 4+.

## Export compliance

`ITSAppUsesNonExemptEncryption` is set to false in Info.plist: the app only uses the system's standard HTTPS and secure
WebSocket. No question should be asked at upload.

## Before pressing Submit

1. Merge PR #2 to main and deploy, so stackerbot.org serves `privacy.html`, `support.html` and the version check.
   For real notifications, create an APNs key (.p8) at developer.apple.com, Keys, and set `APNS_KEY_FILE`,
   `APNS_KEY_ID` and `APNS_TEAM_ID` on the droplet. Without them the app still works; pushes are just not sent.
2. Make sure the address `nseluga@g.hmc.edu` receives mail, or change it in `web/client/privacy.html` and
   `web/client/support.html` and deploy again.
3. Upload the build (`sh web/app/archive.sh`, then Xcode Organizer or Transporter), attach it to the version.
4. Paste the fields above, upload the screenshots, answer App Privacy and the age rating, then Submit.
