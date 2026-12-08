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

claude_cli_complete is the Claude backend: one `claude -p` call per turn on the subscription,
run from an empty folder so only our two prompts reach the model. vllm_complete is the open-model
backend: one HTTP request per turn to a vLLM server running Qwen3-8B with thinking off.
"""

import hashlib
import json
import subprocess
import tempfile
import time
import urllib.request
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

# The system prompt: the home rules (plan §2) for all six configs, how to read the table text,
# and the reply format. Rules and format only, no strategy advice: the score measures the model,
# not our hints. Frozen with the user prompt for the M6 ablation (decision log 2026-12-07).
HOME_RULES_PROMPT = """\
You are playing one hand of Big Two, a card game where the goal is to get rid of your cards. \
The first player to play all their cards scores 2 points, the second scores 1, everyone else \
scores 0. The hand ends as soon as the second player is out. Play to score as many points as \
you can.

Cards
- Ranks, low to high: 3 4 5 6 7 8 9 10 J Q K A 2. Suits, low to high: ♠ ♣ ♦ ♥. Cards compare \
by rank first, then suit, so 3♠ is the lowest card and 2♥ the highest.
- A card is written rank then suit, e.g. 10♥ or J♠.
- 3 to 5 players use one deck; 6 to 8 players use two. With two decks, every card has a good \
copy and a bad copy, and the bad copy is marked with ', e.g. 3♠'. The good copy beats the bad \
copy of the same card.

Turns and rounds
- The player holding the lowest card dealt leads the first round, and the first play of the \
hand must include that card.
- The leader plays any legal pattern. Going around the table, each player then either beats \
the play on the table or passes.
- Anyone except the leader may pass, even with a legal play. A player who passes is out of the \
round until it ends and cannot play again in it, not even a bomb.
- When everyone else has passed, the player who made the last play wins the round, the table \
clears, and that player leads the next round. If that player has no cards left, the next \
player in turn order leads instead.

Patterns
- Single, pair, triple, quad: 1 to 4 cards of the same rank.
- Run: 3 or more cards of consecutive ranks, one card per rank, e.g. 4 5 6 or J Q K A 2. Runs \
do not wrap from 2 back to 3.
- Multi-run: 3 or more consecutive ranks with the same number of cards (2, 3 or 4) at each \
rank, e.g. 3 3 4 4 5 5.
- 6-7 exception: when leading, 6 7 may be played as if it were the run 5 6 7, and 6 6 7 7 as if \
it were 5 5 6 6 7 7 (likewise for larger groups). To beat it, a player needs a 3-rank run or \
multi-run of the same group size whose top card beats that 7. No other 2-rank run is legal.
- There are no full houses, flushes or straight flushes.

Beating a play
- Play the same pattern with the same number of cards and a higher top card. Runs and \
multi-runs compare by their highest card.
- Bombs with one deck: a quad beats any play, and only a higher quad beats a quad.
- Bombs with two decks: a quad is an ordinary pattern. 5 to 8 cards of one rank form a bomb \
that beats any play; a bigger bomb beats a smaller one, and bombs of the same size compare by \
rank.

Reading the table
- Seats are named from where you sit: You, then P1, P2, and so on in turn order, so P1 plays \
right after you.
- History lists every move of the hand, oldest first, passes included. A line starting with -- \
marks the end of a round and who leads the next one. "is out" marks a player who has played \
their last card.
- Legal moves lists every move you may make now, numbered from 0. Choose only from this list.

Your reply
Reply with a JSON object with two fields: "reasoning", a short explanation of why you chose \
this move, then "move", the number of the move you choose. Example: \
{"reasoning": "...", "move": 3}
"""

# Joins system and user prompt into the one text that is hashed.
PROMPT_HASH_SEPARATOR = "\n"

# The Claude backend: the `claude` CLI in print mode on Nate's subscription ($0 path), with
# Sonnet, no tools, and the reply shape enforced by a JSON schema.
CLAUDE_EXECUTABLE = "claude"
CLAUDE_MODEL = "sonnet"
CLAUDE_TIMEOUT_SECONDS = 120
REPLY_SCHEMA = json.dumps({
    "type": "object",
    "properties": {
        REPLY_REASONING_FIELD: {"type": "string"},
        REPLY_MOVE_FIELD: {"type": "integer"},
    },
    "required": [REPLY_REASONING_FIELD, REPLY_MOVE_FIELD],
})

# Words in the CLI's error text when Anthropic's safety filter blocks a reply.
SAFETY_BLOCK_MARKER = "safeguards"

# The open-model backend: Qwen3-8B behind a vLLM server on teapot, through its OpenAI-style chat
# endpoint (decision log 2026-12-07, stage 3). The run is launched on teapot, so the server is
# local to it.
VLLM_CHAT_URL = "http://localhost:8000/v1/chat/completions"
QWEN_MODEL = "Qwen/Qwen3-8B"
VLLM_TIMEOUT_SECONDS = 120
VLLM_SCHEMA_NAME = "reply"

# Qwen's recommended sampling with thinking off (its model card); greedy decoding, temperature 0,
# can make it repeat itself. A rerun still reproduces through the reply log, not the sampler.
QWEN_TEMPERATURE = 0.7
QWEN_TOP_P = 0.8
QWEN_TOP_K = 20

# The most tokens one reply may use, about 4x the longest reply seen (859 characters). Without a
# cap, a reply stuck repeating inside its reasoning text runs until the request times out and
# stops the run; with it, the reply is cut off, fails to parse, and counts as a fallback.
QWEN_MAX_TOKENS = 1024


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


def claude_cli_complete(system_prompt, user_prompt):
    """
    One Sonnet reply through the `claude` CLI, as the text the model wrote.
    A reply the safety filter blocked comes back as its error text, which parse_reply rejects, so
    that turn plays the greedy fallback. Every other failure (usage limit, login, timeout, crash)
    raises: a run that hits its usage limit must stop, not quietly turn into greedy.
    """
    command = [
        CLAUDE_EXECUTABLE, "-p",
        "--setting-sources", "",
        "--model", CLAUDE_MODEL,
        "--system-prompt", system_prompt,
        "--tools", "",
        "--json-schema", REPLY_SCHEMA,
        "--output-format", "json",
        "--no-session-persistence",
    ]

    # Run from a fresh empty folder with no settings, so no CLAUDE.md, hooks or memory reach the
    # model: it sees our two prompts only. A timeout raises subprocess.TimeoutExpired.
    with tempfile.TemporaryDirectory() as empty_folder:
        finished = subprocess.run(
            command,
            input=user_prompt,
            capture_output=True,
            text=True,
            cwd=empty_folder,
            timeout=CLAUDE_TIMEOUT_SECONDS,
        )

    # The CLI prints one JSON wrapper; the model's own reply is the text in its "result" field.
    try:
        wrapper = json.loads(finished.stdout)
    except ValueError:
        raise RuntimeError("claude CLI gave no JSON: " + finished.stdout + finished.stderr)

    if wrapper["is_error"]:
        # ponytail: matches the filter's wording; if the CLI rewords it, blocks raise instead,
        # which stops the run loudly rather than skewing it.
        if SAFETY_BLOCK_MARKER in wrapper["result"]:
            return wrapper["result"]
        else:
            raise RuntimeError("claude CLI error: " + wrapper["result"])
    if finished.returncode != 0:
        raise RuntimeError("claude CLI exited " + str(finished.returncode) + ": " + finished.stderr)

    return wrapper["result"]


def vllm_complete(system_prompt, user_prompt):
    """
    One Qwen3-8B reply from the vLLM server, as the text the model wrote.
    Thinking is off, so the reply's reasoning field is the model's only reasoning, and vLLM's
    guided decoding holds the reply to the same JSON schema Sonnet gets. A server error or an
    unreachable server raises (urllib's HTTPError / URLError): a broken server must stop the run,
    not quietly turn every move into greedy's.
    """
    request_body = {
        "model": QWEN_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": QWEN_TEMPERATURE,
        "top_p": QWEN_TOP_P,
        "top_k": QWEN_TOP_K,
        "max_tokens": QWEN_MAX_TOKENS,
        # Qwen3 thinks before answering unless its chat template is told not to.
        "chat_template_kwargs": {"enable_thinking": False},
        # vLLM constrains the output tokens so the reply always matches the schema.
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": VLLM_SCHEMA_NAME, "schema": json.loads(REPLY_SCHEMA)},
        },
    }
    request = urllib.request.Request(
        VLLM_CHAT_URL,
        data=json.dumps(request_body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=VLLM_TIMEOUT_SECONDS) as response:
        answer = json.loads(response.read())

    # The model's reply is the first (only) choice's message text.
    return answer["choices"][0]["message"]["content"]
