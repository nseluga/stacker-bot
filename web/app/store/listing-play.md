# Stacker: Google Play listing (first Android release)

Everything to paste into Play Console. The iPhone listing is `listing.md`; the description is the same text. Phone
screenshots are in `screenshots/android/` (1080 x 2424; Play allows 2 to 8, no side more than 2.3 times the other), taken on an emulator
against a local server.

## Main store listing

| Field | Value |
|---|---|
| App name (30 max) | Stacker: Big Two Card Table |
| Short description (80 max) | Play Big Two with friends, then see what the bot would have played. |
| App icon | 512 x 512 PNG: `icon-512.png` |
| Feature graphic | 1024 x 500, required: `feature-graphic.png` |
| App or game, category | Game, Card |
| Price | Free, no in-app purchases |
| Package name | org.stackerbot.app |
| Privacy policy | https://stackerbot.org/privacy.html |
| Website | https://stackerbot.org |

## Full description (4000 max)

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

## Release notes

First Android release. Same tables as the iPhone app and stackerbot.org.

## App content answers

- App access: everything works without a login.
- Ads: no.
- Target age: 13 and over (the privacy page says the game is not directed at children under 13).
- News, government, health, financial features: none.
- Advertising ID: not used.
- Content rating questionnaire: no violence, sexual content, drugs or bad language. No gambling, real or simulated:
  no betting, and the chips on the table are decoration. Players interact: yes (display names, bios and short table
  messages, all filtered, with mute and report). Location is not shared. Crates give cosmetics, are earned by playing
  and cannot be bought; if the questionnaire asks about random items, it asks about bought ones, so the answer is no.

## Data safety answers

Collects data: yes. Shares data with other companies: no. Encrypted in transit: yes. Users can ask for deletion: yes
(the steps are on the privacy page). None of it is optional except where noted; all of it is for app functionality.

| Data type | What it is |
|---|---|
| Personal info: User IDs | The random player code |
| Personal info: Name | The display name and leaderboard name the player types |
| Messages: Other in-app messages | Short table messages. Kept only when someone reports a player |
| App activity: Other user-generated content | Bio, friends list |
| App activity: Other actions | Games, results, rating |
| Device or other IDs | The notification token, only if notifications are allowed (optional) |

## Before the first upload

1. `bash web/deploy/android-setup.sh` (Firebase, the upload key, the app in Play Console).
   Play Console will not create an app until Google has verified the account: identity document (can take a few days),
   trader status, a real Android phone, then the phone number.
2. `sh web/app/sync.sh && (cd web/app/android && ./gradlew bundleRelease)`, then upload the `.aab` to Internal testing.
3. `privacy.html` names only the iPhone app and Apple under notifications. Add Android and Google before anyone
   outside the internal test gets the app.
4. A personal Play account made after November 13, 2023 needs a closed test with 12 testers opted in for 14 days in a
   row before it can publish to everyone. Internal testing (up to 100 people) has no such wait.
