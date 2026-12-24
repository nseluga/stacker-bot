"""
Which of v0.1's flagged choices does a newer net still get wrong? (stage plan `specialist_arms`, step 1)

Check A (run_mistake_replay.py --rivals six --flagged-only) saved 612 choices where v0.1's move may have
been a mistake, with the scores of its top 3 moves on many re-dealt hands. Those scores do not depend on
who is choosing now. So another net can be asked what it would play at the same choices, and its answers
priced with the saved scores, without playing any new games.

Limit: v0.1 played the moves that led to these choices. Mistakes that only the newer net makes, at
positions v0.1 never reaches, are not seen here.
"""

from mistake_replay.redeal_position import rebuild_position

from stacker.decision_table import action_text, top_move_and_margin
from stacker.game import legal_actions, observe

FOUR_PLAYERS = 4


def pick_at_saved_choice(record, deck_order, home_agents, seed, q_scorer):
    """
    What a net would play at one saved choice.
    record: one line of the run's .jsonl (run_mistake_replay.replay_game).
    deck_order, home_agents, seed: the deck, the four agents by seat and the run seed that game was played
      with. v0.1 keeps its own seat here, because its moves are part of how the position came about.
    q_scorer: q_scorer(observation, actions) -> the asked net's Q per action (net_q_values, net bound).
    Returns a dict: pick, the move's text; saved_index, its place in record["moves"], or None when it is
      not one of the 3 moves that were played out and so has no price; q_gap, how far the net's best move
      beats its second best, which says how close a call the net thinks it is.
    Raises ValueError when a saved move is not legal in the replayed position: it is then another game.
    """
    # The home table's name takes the rotation's place in the game's rng name, as in replay_game.
    state, trace = rebuild_position(
        deck_order, record["deal"], FOUR_PLAYERS, home_agents, seed, record["home_table"], record["turn_index"])
    actions = legal_actions(state)
    move_texts = []
    for action in actions:
        move_texts.append(action_text(action))
    # Without this, a wrong replay would pass for a net that likes moves outside the saved 3.
    for saved_move in record["moves"]:
        if saved_move not in move_texts:
            raise ValueError(f"deal {record['deal']} turn {record['turn_index']}: {saved_move} is not legal here")

    # observe hides the rivals' cards, so the net sees only what the player at the table saw.
    q_values = q_scorer(observe(state, trace), actions)
    top_index, q_gap = top_move_and_margin(q_values)
    pick = move_texts[top_index]
    if pick in record["moves"]:
        saved_index = record["moves"].index(pick)
    else:
        saved_index = None
    return {"pick": pick, "saved_index": saved_index, "q_gap": q_gap}
