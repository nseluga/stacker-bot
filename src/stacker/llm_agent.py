"""
An LLM as a Big Two agent (stage plan llm_play; decision log 2026-12-07, frozen prompt).

The model sees the home rules (a fixed system prompt) and a plain-text picture of the table:
only what a human player at the table could see, with no derived helpers. This module turns an
engine Observation into that text.

The engine keeps the hand's history as one flat list of (seat, action). A human at the table
also sees when a round ends (the table clears and the winner leads) and when a player goes out,
so the history text marks both. Neither is stored, so render_history replays the engine's round
rule (game.apply_action) on public facts only: card counts and passes.

make_llm_agent wraps any text backend (complete(system_prompt, user_prompt) -> reply) as an
ordinary agent. A model call cannot be replayed from a seed, so every new call is logged as one
JSON line, and a later agent on the same log replays those replies instead of calling again.
"""

import hashlib
import json
import time
from pathlib import Path

from stacker.agents import greedy_agent
from stacker.game import PASS, POINTS_BY_PLACE

# Names for finishing places, in finish order; the hand ends at the 2nd player out.
PLACE_NAMES = ("1st", "2nd")

# Line templates for the history text.
MOVE_LINE = "{name}: {cards}"
PASS_LINE = "{name}: pass"
OUT_LINE = "{name} is out: {place}, {points} points"
ROUND_WON_LINE = "-- {winner} won the round; {leader} leads --"
ROUND_WON_SAME_LEADER_LINE = "-- {winner} won the round and leads --"
# The same line when the winner is the reader ("You"), so the verb agrees.
ROUND_WON_SELF_LEADS_LINE = "-- {winner} won the round and lead --"

# Cards in a play are joined by this, e.g. "9♣ 9♦".
CARD_SEPARATOR = " "

# Seat names, relative to the seat to act: "You", then P1, P2, ... in turn order.
SELF_NAME = "You"
OTHER_SEAT_NAME = "P{offset}"

# Section lines of the table picture, in the order they appear.
SEATS_LINE = "Seats in turn order: {names}"
HAND_LINE = "Your hand ({count} cards): {cards}"
OPENING_LINE = "Opening card: {card} (the first play of the hand must include it)"
TABLE_LINE = "Table: {cards} played by {name}"
TABLE_EMPTY_LINE = "Table: empty, you lead"
CARDS_LEFT_LINE = "Cards left: {counts}"
PASSED_LINE = "Passed this round: {names}"
FINISHED_LINE = "Out: {names}"
HISTORY_HEADER = "History, oldest first:"
HISTORY_EMPTY_LINE = "History: no moves yet"
MOVES_HEADER = "Legal moves:"
MOVE_OPTION_LINE = "{index}: {move}"

# Shared pieces: list joins, the word for an empty list, indent for nested lines.
NAME_SEPARATOR = ", "
NONE_TEXT = "none"
INDENT = "  "

# The model's reply is a JSON object: its reasoning first, then the chosen move number
# (decision log 2026-12-07, reply format). The backend enforces this shape with a schema.
REPLY_REASONING_FIELD = "reasoning"
REPLY_MOVE_FIELD = "move"

# Joins system and user prompt into the one text that is hashed.
PROMPT_HASH_SEPARATOR = "\n"


def cards_text(cards):
    """Cards as display text joined by spaces, e.g. "9♣ 9♦"; a bad copy keeps its ' mark."""
    texts = []
    for card in cards:
        texts.append(str(card))
    return CARD_SEPARATOR.join(texts)


def next_active_seat(cards_left, passed, after_seat):
    """
    The next seat after after_seat, going around the table, that still holds cards and has not
    passed this round; after_seat itself is checked last. Returns None if there is none.
    Same walk as game.next_seat, on public counts instead of a HandState.
    """
    num_seats = len(cards_left)
    for step in range(1, num_seats + 1):
        seat = (after_seat + step) % num_seats
        if cards_left[seat] > 0 and not passed[seat]:
            return seat
    return None


def render_history(observation, seat_names):
    """
    The hand so far as text lines, oldest first, for the LLM prompt.
    observation: a game.Observation. seat_names: one display name per absolute seat.
    Returns a list of str: one line per move (passes included), plus a line when a seat goes
    out and a line when a round ends, naming its winner and who leads next.
    """
    num_seats = len(observation.cards_left)

    # Each seat's count at the deal: what it holds now plus every card it has played.
    cards_left = list(observation.cards_left)
    for seat, action in observation.history:
        if action != PASS:
            cards_left[seat] += len(action.cards)

    passed = []
    for _ in range(num_seats):
        passed.append(False)
    table_seat = None
    seats_out = 0
    lines = []

    for seat, action in observation.history:
        name = seat_names[seat]

        # The move itself. A pass locks the seat out until the round ends.
        if action == PASS:
            passed[seat] = True
            lines.append(PASS_LINE.format(name=name))
        else:
            lines.append(MOVE_LINE.format(name=name, cards=cards_text(action.cards)))
            cards_left[seat] -= len(action.cards)
            table_seat = seat

            # Playing the last card puts the seat out, in the next free scoring place.
            if cards_left[seat] == 0:
                lines.append(OUT_LINE.format(
                    name=name,
                    place=PLACE_NAMES[seats_out],
                    points=POINTS_BY_PLACE[seats_out],
                ))
                seats_out += 1

        # The engine's round rule: if no one but the table seat can still answer, the round
        # ends. The winner leads, or the next seat with cards if the winner just went out.
        following_seat = next_active_seat(cards_left, passed, seat)
        if following_seat is None or following_seat == table_seat:
            for other_seat in range(num_seats):
                passed[other_seat] = False
            winner = table_seat
            # A seat that went out never acts again, so only this branch can name "You".
            if cards_left[winner] > 0:
                if seat_names[winner] == SELF_NAME:
                    lines.append(ROUND_WON_SELF_LEADS_LINE.format(winner=seat_names[winner]))
                else:
                    lines.append(ROUND_WON_SAME_LEADER_LINE.format(winner=seat_names[winner]))
            else:
                leader = next_active_seat(cards_left, passed, winner)
                lines.append(ROUND_WON_LINE.format(
                    winner=seat_names[winner],
                    leader=seat_names[leader],
                ))
            table_seat = None

    return lines


def render_observation(observation, actions):
    """
    The user message for one LLM decision: the table as a human player at it would see it.
    observation: a game.Observation. actions: the legal actions, in the engine's order.
    Returns one str. Seats are named relative to the actor, so the same seat has the same name
    in every section. Moves are numbered from 0, and number i is actions[i]; the model replies
    with that number. Cards only: no pattern names or other derived help (decision log
    2026-12-07, frozen prompt).
    """
    num_seats = len(observation.cards_left)

    # Name every absolute seat by how many places after the actor it sits.
    seat_names = []
    for seat in range(num_seats):
        offset = (seat - observation.seat) % num_seats
        if offset == 0:
            seat_names.append(SELF_NAME)
        else:
            seat_names.append(OTHER_SEAT_NAME.format(offset=offset))

    # The same names, listed in turn order starting from the actor.
    turn_order_names = []
    for offset in range(num_seats):
        turn_order_names.append(seat_names[(observation.seat + offset) % num_seats])

    lines = []
    lines.append(SEATS_LINE.format(names=NAME_SEPARATOR.join(turn_order_names)))
    lines.append(HAND_LINE.format(
        count=len(observation.hand),
        cards=cards_text(sorted(observation.hand)),
    ))

    # Only the hand's first play carries an opening card.
    if observation.opening_card is not None:
        lines.append(OPENING_LINE.format(card=str(observation.opening_card)))

    if observation.table is None:
        lines.append(TABLE_EMPTY_LINE)
    else:
        lines.append(TABLE_LINE.format(
            cards=cards_text(observation.table.cards),
            name=seat_names[observation.table_seat],
        ))

    # Counts, passes and finishers, each in turn order from the actor.
    count_texts = []
    passed_names = []
    for offset in range(num_seats):
        seat = (observation.seat + offset) % num_seats
        count_texts.append(seat_names[seat] + " " + str(observation.cards_left[seat]))
        if observation.passed[seat]:
            passed_names.append(seat_names[seat])
    lines.append(CARDS_LEFT_LINE.format(counts=NAME_SEPARATOR.join(count_texts)))

    if len(passed_names) == 0:
        lines.append(PASSED_LINE.format(names=NONE_TEXT))
    else:
        lines.append(PASSED_LINE.format(names=NAME_SEPARATOR.join(passed_names)))

    # Finishers in finish order, first out first.
    finished_names = []
    for seat in observation.finish_order:
        finished_names.append(seat_names[seat])
    if len(finished_names) == 0:
        lines.append(FINISHED_LINE.format(names=NONE_TEXT))
    else:
        lines.append(FINISHED_LINE.format(names=NAME_SEPARATOR.join(finished_names)))

    history_lines = render_history(observation, seat_names)
    if len(history_lines) == 0:
        lines.append(HISTORY_EMPTY_LINE)
    else:
        lines.append(HISTORY_HEADER)
        for history_line in history_lines:
            lines.append(INDENT + history_line)

    # The numbered menu: number i is actions[i].
    lines.append(MOVES_HEADER)
    for index in range(len(actions)):
        action = actions[index]
        if action == PASS:
            move_text = PASS
        else:
            move_text = cards_text(action.cards)
        lines.append(INDENT + MOVE_OPTION_LINE.format(index=index, move=move_text))

    return "\n".join(lines)


def parse_reply(reply_text, num_moves):
    """
    The move number the model chose, or None if the reply cannot be used.
    reply_text: str, the model's JSON reply, e.g. '{"reasoning": "...", "move": 3}'.
    num_moves: int, how many legal moves the menu listed (numbered 0 to num_moves - 1).
    Strict on purpose: nothing is guessed from a malformed reply. None means the agent plays
    greedy's move instead and flags the turn, so a bad reply shows up in the fallback rate
    rather than as a move the model never clearly chose.
    """
    # Not JSON at all.
    try:
        reply = json.loads(reply_text)
    except ValueError:
        return None

    # JSON, but not an object holding a move.
    if not isinstance(reply, dict):
        return None
    if REPLY_MOVE_FIELD not in reply:
        return None

    # Exactly an int: True, 3.0 and "3" are all rejected (Python counts True as the int 1).
    move = reply[REPLY_MOVE_FIELD]
    if type(move) is not int:
        return None

    # A number the menu actually listed.
    if move < 0 or move >= num_moves:
        return None
    return move


def make_llm_agent(complete, system_prompt, log_path):
    """
    An agent, agent(observation, actions, rng) -> one of actions, that asks an LLM for each move.
    complete: function (system_prompt, user_prompt) -> reply str; the backend (Claude CLI, vLLM,
    or a fake in tests). system_prompt: str, the home rules. log_path: the run's JSONL reply log,
    one per run and backend, so one model's replies are never replayed for another.
    Forced turns (one legal move) skip the model and are not logged. A reply parse_reply cannot
    use plays greedy_agent's move, flagged as a fallback in the log.
    """
    log_path = Path(log_path)

    # Replies already in the log, by prompt hash. A prompt seen before replays its logged reply,
    # so a resumed or rerun hand makes the same moves without calling the model again.
    logged_replies = {}
    if log_path.exists():
        with open(log_path, encoding="utf-8") as log_file:
            for line in log_file:
                record = json.loads(line)
                logged_replies[record["prompt_hash"]] = record["reply"]

    def llm_agent(observation, actions, rng):
        # Only one legal move: nothing to decide, so no call.
        if len(actions) == 1:
            return actions[0]

        # The prompt's fingerprint: the same system prompt and table text give the same hash.
        user_prompt = render_observation(observation, actions)
        prompt_text = system_prompt + PROMPT_HASH_SEPARATOR + user_prompt
        prompt_hash = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()

        # Replay a logged reply, or call the model and time the call.
        if prompt_hash in logged_replies:
            reply = logged_replies[prompt_hash]
            is_new_call = False
        else:
            call_start = time.perf_counter()
            reply = complete(system_prompt, user_prompt)
            latency_seconds = time.perf_counter() - call_start
            logged_replies[prompt_hash] = reply
            is_new_call = True

        # The model's move, or greedy's when the reply cannot be used.
        move = parse_reply(reply, len(actions))
        if move is None:
            chosen_action = greedy_agent(observation, actions, rng)
        else:
            chosen_action = actions[move]

        # One line per new call, written in a single write so lines from parallel deals
        # do not interleave.
        if is_new_call:
            record = {
                "seat": observation.seat,
                "turn": len(observation.history),
                "prompt_hash": prompt_hash,
                "reply": reply,
                "move": move,
                "fallback": move is None,
                "latency_seconds": latency_seconds,
            }
            with open(log_path, "a", encoding="utf-8") as log_file:
                log_file.write(json.dumps(record, ensure_ascii=False) + "\n")

        return chosen_action

    return llm_agent
