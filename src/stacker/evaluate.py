"""
Paired evaluation on duplicate deals (architecture plan §3 rule 4; stage plan harness).

One stored deal is played once per seat rotation, num_players rotations in all. In rotation r the
test agent holds its format's seats shifted by r, and the field agent holds the rest. Over all
rotations the test agent sits in every seat equally often, so it plays every hand of the deal.
Luck from the deal (who got the strong hand, who leads) then cancels out of the comparison instead
of adding noise to it.

Whole matches (stage plan `specialist_arms`, step 3) are tested the same way: every match is played
once per seating at a mixed table, and hand h of match m is the same deal whoever plays it.
"""

import random
import statistics

from stacker.cards import CONFIGS, deal_from_order
from stacker.game import POINTS_BY_PLACE, HandState, new_hand, play_out
from stacker.match_model import (
    NUM_SEATS,
    POINTS_TO_WIN,
    SCORE_CAP,
    START_SCORES,
    final_win_shares,
    scores_after_hand,
    site_elo_change,
)

# Every hand pays out the same total (2 for 1st out + 1 for 2nd), whoever wins.
POINTS_PER_HAND = sum(POINTS_BY_PLACE)

# Bootstrap resamples per CI (stage plan harness). More only tightens the CI's own Monte Carlo noise.
BOOTSTRAP_RESAMPLES = 10_000

# statistics.quantiles with n=40 cuts the sorted means every 2.5%: the first cut point is the
# 2.5th percentile and the last is the 97.5th, the two ends of a 95% CI.
QUANTILE_STEPS = 40


def rotated_seats(test_seats, rotation, num_players):
    """
    The seats the test agent holds in one rotation: each seat of test_seats moved rotation seats on,
    wrapping past the last seat back to 0.
    test_seats: the format at rotation 0. (0,) is 1v3, (0, 1) 2v2 adjacent, (0, 2) 2v2 opposite,
    (0, 1, 2) 3v1. Returns a tuple of seats.
    Raises ValueError on a format that would give wrong numbers silently: no test seat, a repeated
    seat, a seat outside 0..num_players-1, or the test agent in every seat (no field to compare to).
    """
    if len(test_seats) == 0:
        raise ValueError("test_seats is empty")
    if len(test_seats) >= num_players:
        raise ValueError(f"test agent holds all {num_players} seats, so there is no field agent")
    if len(set(test_seats)) != len(test_seats):
        raise ValueError(f"test_seats repeats a seat: {test_seats}")
    for seat in test_seats:
        if seat < 0 or seat >= num_players:
            raise ValueError(f"seat {seat} is outside 0..{num_players - 1}")

    seats = []
    for seat in test_seats:
        seats.append((seat + rotation) % num_players)
    return tuple(seats)


def bind_true_state(agents, state):
    """
    Hands the real hand to each agent that asks for it: an oracle-input agent
    (stacker.dmc.OracleCheckpointAgent, needs_true_state True) reads the true owners of unseen
    cards from it. Any other agent (a function, a partial) has no such attribute and is left alone,
    so it still sees only its Observation.
    agents: the agents of one game, any order, repeats allowed. state: that game's fresh HandState.
    """
    for agent in agents:
        if getattr(agent, "needs_true_state", False):
            agent.true_state = state


def rotation_scores(deck_order, num_players, test_agent, field_agent, test_seats, seed, deal_index):
    """
    Plays one stored deal once per rotation (0 to num_players - 1) and returns the test agent's
    points in each: a list of num_players numbers. Each is the sum of the points (2 / 1 / 0) of
    the seats the test agent held in that rotation.
    deck_order: list of Cards, the deal (a decoded sealed line, or a dev shuffle). Not changed.
    test_agent, field_agent: agent(observation, actions, rng) -> one of actions.
    test_seats: the format, as in rotated_seats. seed, deal_index: name the agent rng.
    Each rotation's agents share random.Random(f"{seed}:{deal_index}:{rotation}"). That rng is
    separate from the deal, so the same deal replays under any agents. A string seed is hashed
    inside random, so it does not depend on PYTHONHASHSEED.
    """
    num_decks = CONFIGS[num_players].num_decks
    scores = []
    for rotation in range(num_players):
        held = rotated_seats(test_seats, rotation, num_players)

        # The test agent sits in this rotation's seats; the field agent in every other seat.
        agents = []
        for seat in range(num_players):
            if seat in held:
                agents.append(test_agent)
            else:
                agents.append(field_agent)

        # A fresh state per rotation, because play_out changes the state in place.
        dealt = deal_from_order(deck_order, num_players)
        state = HandState(dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)
        bind_true_state(agents, state)
        agent_rng = random.Random(f"{seed}:{deal_index}:{rotation}")
        _trace, seat_points = play_out(state, agents, agent_rng)

        score = 0
        for seat in held:
            score += seat_points[seat]
        scores.append(score)
    return scores


def paired_differences(deck_orders, num_players, test_agent, field_agent, test_seats, seed):
    """
    The paired per-deal difference for each deal: points per hand the test agent scored, minus
    what the field agent would have scored in the same seats. Returns a list of floats in deal
    order. Positive means the test agent is stronger.
    deck_orders: list of deals, each a list of Cards. Its position in the list is its deal_index.
    Other arguments as in rotation_scores.

    The field's share needs no second table. Picture the field agent alone at the table: the hand
    pays out POINTS_PER_HAND in total. Over all rotations the test agent's seats cover every seat
    exactly len(test_seats) times, so whatever that table scored, its points in those seats
    average to len(test_seats) * POINTS_PER_HAND / num_players. Example, 4p 1v3: the field share
    is 0.75; a test agent averaging 1.25 points per hand gives +0.50.
    """
    # Both terms are a whole number divided by num_players, so equal agents give exactly 0.0.
    field_share = len(test_seats) * POINTS_PER_HAND / num_players

    differences = []
    for deal_index, deck_order in enumerate(deck_orders):
        scores = rotation_scores(
            deck_order, num_players, test_agent, field_agent, test_seats, seed, deal_index
        )
        test_mean = sum(scores) / num_players
        differences.append(test_mean - field_share)
    return differences


def mixed_table_agents(test_agent, field_agents, test_seat, shift, num_players=None):
    """
    The agent in each seat of one mixed-table game (stage plan specialist_explore, stage 5,
    "Mixed table"): the test agent in test_seat, one field agent of each style in the others.
    test_agent: agent(observation, actions, rng) -> one of actions.
    field_agents: list of agents, one per style (e.g. heuristic, greedy, a net).
    test_seat: 0..num_players - 1. shift: 0..len(field_agents) - 1.
    num_players: the table size; default one field seat per style.
    Returns a list of num_players agents, one per seat.

    Going round the table from the seat after test_seat, the field seats take field_agents in
    order, starting at field_agents[shift]. Over the shifts each style sits once in each field
    seat, so no style keeps the seat right after (or right before) the test agent. That holds at
    any table size: with more field seats than styles the order starts over (8 players, 3 styles:
    one style sits 3 times and two sit twice), and at 3 players each shift leaves one style out.
    """
    if num_players is None:
        num_players = len(field_agents) + 1
    agents = []
    for _ in range(num_players):
        agents.append(None)
    agents[test_seat] = test_agent
    for offset in range(1, num_players):
        seat = (test_seat + offset) % num_players
        agents[seat] = field_agents[(offset - 1 + shift) % len(field_agents)]
    return agents


def mixed_table_differences(deck_orders, num_players, test_agent, field_agents, seed):
    """
    Per deal: the test agent's mean points per hand at a mixed table, minus its fair share
    (POINTS_PER_HAND / num_players). Returns a list of floats in deal order.
    deck_orders: list of deals, each a list of Cards; its position is its deal_index.
    field_agents: one agent per style. They repeat around the table to fill its field seats
    (mixed_table_agents), so 3 styles fit any table size.
    seed: names the agent rng, as in rotation_scores.

    Each deal is played num_players * len(field_agents) times: the test agent in every seat,
    and for each of those every shift of mixed_table_agents. With 3 styles that is 12 games per
    deal at 4 players and 24 at 8.

    Unlike paired_differences, this is not a difference against the field: no single field
    agent exists whose share is known. It is only read as a difference of two test agents on the
    same deals and seatings (arm minus control), where the fair share cancels. Each game's rng
    is named by seed, deal, seat and shift, never by the test agent, so two test agents meet
    the same random draws from the field.
    """
    num_decks = CONFIGS[num_players].num_decks
    fair_share = POINTS_PER_HAND / num_players

    differences = []
    for deal_index, deck_order in enumerate(deck_orders):
        total_points = 0
        games = 0
        for test_seat in range(num_players):
            for shift in range(len(field_agents)):
                agents = mixed_table_agents(
                    test_agent, field_agents, test_seat, shift, num_players
                )
                # A fresh state per game, because play_out changes the state in place.
                dealt = deal_from_order(deck_order, num_players)
                state = HandState(
                    dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside
                )
                bind_true_state(agents, state)
                agent_rng = random.Random(f"{seed}:{deal_index}:{test_seat}:mixed{shift}")
                _trace, seat_points = play_out(state, agents, agent_rng)
                total_points += seat_points[test_seat]
                games += 1
        differences.append(total_points / games - fair_share)
    return differences


def play_match(agents, seed, match_index, agent_rng):
    """
    Plays one 4-player match from 0-0-0-0 until a seat wins it (the rules in stacker.match_model).
    agents: list of 4 agents, agents[seat] acts for that seat in every hand.
    seed, match_index: name the deals. agent_rng: a random.Random handed to every agent call.
    Returns (final_scores, win_shares, hands_played): the match points of each seat, each seat's
    share of the win (1.0 for the winner; seats tied at SCORE_CAP split it), and the hand count.
    """
    scores = START_SCORES
    win_shares = None
    hands_played = 0
    while win_shares is None:
        # Each deal has its own name, so hand h of match m has the same cards whoever plays and
        # whatever happened in the hands before it. No training stream has a name of this form.
        deal_rng = random.Random(f"match:{seed}:{match_index}:{hands_played}")
        state = new_hand(NUM_SEATS, deal_rng)
        # Agents read the scores from their Observation; a match net's picks depend on them.
        state.match_scores = list(scores)
        play_out(state, agents, agent_rng)
        hands_played += 1

        # The finished hand holds who went out 1st and 2nd. None means the match is still on.
        scores = scores_after_hand(scores, state.finish_order[0], state.finish_order[1])
        win_shares = final_win_shares(scores, POINTS_TO_WIN, SCORE_CAP)
    return scores, win_shares, hands_played


def match_table_results(match_indices, test_agent, field_agents, seed):
    """
    How the test agent does in whole matches against three rivals. Returns one dict per match, in
    the order of match_indices, each the test agent's average over the match's 12 seatings:
      wins: share of the match won (0.25 is an even result). elo: change in site rating.
      points: match points. hands: hands played, the same for every seat.
    match_indices: the matches to play, ints; a caller can split a long run into parts by them.
    test_agent: agent(observation, actions, rng) -> one of actions. field_agents: list of 3 agents.
    seed: names the deals and the agent rng.

    Each match is played with the test agent in every seat and, for each of those, every shift of
    mixed_table_agents. The 12 plays share their cards, so they are one result, not 12: a CI must
    resample matches. Two test agents given the same match_indices and seed meet the same cards, so
    their results are read as a difference per match. Their scores drift apart after the first
    hand, so less luck cancels than in mixed_table_differences.
    """
    num_shifts = len(field_agents)
    if num_shifts != NUM_SEATS - 1:
        raise ValueError(f"a match table needs {NUM_SEATS - 1} field agents, got {num_shifts}")

    results = []
    for match_index in match_indices:
        totals = {"wins": 0.0, "elo": 0.0, "points": 0, "hands": 0}
        for test_seat in range(NUM_SEATS):
            for shift in range(num_shifts):
                agents = mixed_table_agents(test_agent, field_agents, test_seat, shift)
                # Named without the test agent, so every test agent meets the same random draws.
                agent_rng = random.Random(f"match:{seed}:{match_index}:{test_seat}:mixed{shift}")
                scores, win_shares, hands_played = play_match(agents, seed, match_index, agent_rng)
                totals["wins"] += win_shares[test_seat]
                totals["elo"] += site_elo_change(scores, test_seat)
                totals["points"] += scores[test_seat]
                totals["hands"] += hands_played

        averages = {}
        for measure in totals:
            averages[measure] = totals[measure] / (NUM_SEATS * num_shifts)
        results.append(averages)
    return results


def bootstrap_ci(values, rng, quantile_steps=QUANTILE_STEPS):
    """
    Mean and percentile-bootstrap CI of values (the per-deal differences), 95% by default.
    values: list of floats, one per deal. rng: a random.Random, so a seed replays the CI.
    quantile_steps: the CI leaves 1 / quantile_steps out at each end: 40 is a 95% CI, 80 a 97.5% CI.
    Returns (mean, low, high). The ladder gate (plan §3 rule 3) passes when low > 0.

    How: draw len(values) values from values with replacement and take the mean; repeat
    BOOTSTRAP_RESAMPLES times. The spread of those means shows how much the mean would move on a
    different draw of deals. The 2.5th and 97.5th percentiles of them are the 95% CI.
    Percentile, not BCa: for a mean over 150+ deals the two give nearly the same coverage, and
    percentile is the most robust (Agarwal et al. 2021 Fig. 6; André et al. 2026 §4.1, §5).
    """
    if len(values) == 0:
        raise ValueError("no values to bootstrap")

    mean = sum(values) / len(values)
    # pure-Python resampling, ~27 s per CI at 10,000 deals; numpy when it arrives at M3.
    resample_means = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        resample = rng.choices(values, k=len(values))
        resample_means.append(sum(resample) / len(resample))

    cut_points = statistics.quantiles(resample_means, n=quantile_steps, method="inclusive")
    low = cut_points[0]
    high = cut_points[-1]
    return mean, low, high
