"""
Copies the 4p1d hands out of the stackerbot.org game log, anonymized, in the format
stacker.decision_table.site_hand_rows reads (decision log 2026-12-05, "site play as a descriptive
comparison": anonymized on the droplet, diagnostic only, never evidence).

Runs on the droplet itself, so names and logins never leave it. Standard library only, because the
droplet has no repo or venv. Each line of the log is one finished hand; this keeps 4-player 1-deck
hands and writes, per hand:
  match: the match (game code) as a number, in order of first appearance;
  hand: the hand's number within its match;
  people: per seat, the player as a number (first appearance order), or None for a bot seat;
  record: hands, aside, start position and move history, in web card integers, unchanged;
  points: the hand's 2 / 1 / 0 points per seat.
Names, logins, game codes and timestamps are dropped.

Run from the laptop, output into gitignored data/site-play/:
    ssh root@146.190.149.92 python3 - < scripts/site_play/extract_site_log.py \
        > data/site-play/4p1d_site_<date>.jsonl
"""

import json
import sys

SITE_LOG = "/var/lib/stackerbot/games.jsonl"
KEPT_PLAYERS = 4
KEPT_DECKS = 1


def number_for(key, numbers):
    """The number key already has in numbers, or the next unused one (first appearance order)."""
    if key not in numbers:
        numbers[key] = len(numbers)
    return numbers[key]


def main():
    """Reads SITE_LOG and writes one anonymized line per kept hand to stdout."""
    match_numbers = {}
    person_numbers = {}
    with open(SITE_LOG) as log_file:
        for line in log_file:
            game = json.loads(line)
            record = game["record"]
            if game["numPlayers"] != KEPT_PLAYERS or record["numDecks"] != KEPT_DECKS:
                continue

            # A null player id is a bot seat; every other id becomes an anonymous number.
            people = []
            for player_id in game["pids"]:
                if player_id is None:
                    people.append(None)
                else:
                    people.append(number_for(player_id, person_numbers))

            hand = {
                "match": number_for(game["code"], match_numbers),
                "hand": game["hand"],
                "people": people,
                "record": record,
                "points": game["points"],
            }
            sys.stdout.write(json.dumps(hand) + "\n")


if __name__ == "__main__":
    main()
