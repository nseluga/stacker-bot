"""
Re-deals the cards the tested net could not see (stage plan `mistake_replay`, "Re-deal").

One miss on one deal may only be bad luck. To tell, the same position is replayed over many deals
that could have led to it: the tested seat keeps its hand, every past move stays, and the unseen
cards are dealt again so that the rivals would still have made the moves they made.

rebuild_position replays a saved game up to the choice. redeal_position then draws the deals, with the
card-swap chains of oracle_arms/weighted_guess.py (mcmc_guessed_deals).
"""

import math
import random

from mistake_replay.read_mistake_replay import MIN_CHAIN_SHARE, MIN_DEALS_PER_CHAIN
from mistake_replay.warm_up import (
    AIMED,
    BEST_START,
    BEST_START_AIMED,
    PLAIN,
    TIGHTEN,
    aimed_warm_up,
    best_start_warm_up,
    deals_to_score,
    settling_swaps,
    tighten_warm_up,
)
from oracle_arms.weighted_guess import BotStyles, guess_log_likelihood, mcmc_guessed_deals

from stacker.cards import CONFIGS, deal_from_order
from stacker.game import HandState, apply_action, legal_actions, observe

# The slip the chains move with: the chance a rival makes a move other than its bot's choice (tuned on
# the styles table, lab notebook 2026-12-20 to 2026-12-21).
CHAIN_SLIP = 0.01
# To test a deal for a match it is scored again with a slip this small, so that one move no bot would have
# made takes off about 230. match_log_cut gives the lowest score of a deal without such a move.
MATCH_TEST_SLIP = 1e-100
# Room for rounding between that lowest score and the cut.
MATCH_LOG_MARGIN = 1.0


def rebuild_position(deck_order, deal_index, num_players, seat_agents, seed, rotation, turn_index):
    """
    Replays one game up to a saved choice.
    deck_order, deal_index, num_players, seat_agents, seed, rotation: exactly what
      decision_table.move_playout_values was given for that game.
    turn_index: the saved row's turn_index, the number of moves made before the choice.
    Returns (state, trace): the HandState at the choice, with the real hands, and the list of
      (seat, action) made before it.

    The rng has the same name as in move_playout_values and every agent is asked in the same order, so
    each agent gets the same random draws and the same game is played again.
    """
    dealt = deal_from_order(deck_order, num_players)
    num_decks = CONFIGS[num_players].num_decks
    state = HandState(dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)
    agent_rng = random.Random(f"{seed}:{deal_index}:{rotation}")

    trace = []
    while len(trace) < turn_index:
        seat = state.turn
        action = seat_agents[seat](observe(state, trace), legal_actions(state), agent_rng)
        trace.append((seat, action))
        apply_action(state, action)
    return state, trace


def match_log_cut(trace, deciding_seat, bots_per_rival):
    """
    The log score that tells matching deals from the rest, when scored with MATCH_TEST_SLIP.
    trace, deciding_seat: as in redeal_position. bots_per_rival: how many bots model each rival.
    Returns a float: a deal scoring above it has every rival move made by at least one of the bots.

    A move that only one of n bots would make has chance 1/n. So a matching deal can score as low as
    log(1/n) for each rival move: 0 with one bot, about -1.8 a move with six. A move that no bot would
    make takes off about 230, more than six bots can lose over 128 rival moves; the longest trace of
    the main run has 64 moves in all.
    """
    rival_moves = 0
    for seat, unused_action in trace:
        if seat != deciding_seat:
            rival_moves += 1
    return rival_moves * math.log(1.0 / bots_per_rival) - MATCH_LOG_MARGIN


def redeal_position(state, trace, deciding_seat, seat_agents, chains, deals_per_chain, warm_up_swaps,
                    spacing_swaps, rng, slip=CHAIN_SLIP, warm_up=PLAIN, stop_early=False, rival_bots=None):
    """
    Draws deals of the unseen cards that could have led to this position.
    state, trace: the position, from rebuild_position; not changed. Only what the deciding seat can see
      of it reaches the re-deals. deciding_seat: the tested net's seat.
    seat_agents: one agent per seat, the bots that played the game. Wrap them with
      weighted_guess.remember_answers for speed, afresh for each game.
    chains: C independent chains. deals_per_chain: D deals taken from each.
    warm_up_swaps: swaps before a chain's first deal. spacing_swaps: swaps between its later deals.
    rng: random.Random the caller owns. slip: see CHAIN_SLIP.
    warm_up: how a chain spends its warm-up swaps, one of warm_up.WARM_UPS. PLAIN makes them all at slip.
    rival_bots: None when the chains may know who sits where, as seat_agents says. Or a list of bots, any
      of which might be any rival; seat_agents is then not used. Wrap these too with remember_answers.
    stop_early: give up on the position, and return an empty list, once so many chains have failed that
      is_readable must call it unreadable. False runs every chain.
    Returns a list of (chain, deal) in draw order: chain is 0 to C - 1, deal a HandState at the choice.
      At most C * D entries, since deals that do not match are dropped. A deal drawn twice is listed
      twice: how often a deal comes up is its weight.

    Mechanism. A chain starts from a random deal and swaps two unseen cards at a time, leaning towards
    deals that explain the rivals' moves. The warm-up is the swaps made before its first saved deal; a
    warm-up other than PLAIN changes only the first part of them (warm_up.py).

    The slip lets a chain pass through deals that break a move, or it could get stuck. But the bots here
    never slip, so a deal in which some rival would have moved differently could not have led to this
    position. Those deals are used to move around and then dropped (Solinas et al. 2023, Def. 1: such
    histories are invalid, not just unlikely).

    With rival_bots the rivals are strangers. A deal matches if, for every rival move, at least one of the
    bots would have made it; different bots may explain different moves of one rival. A move that k of n
    bots would make has chance k/n, and the chances multiply over the moves, so a deal that more bots
    agree with is drawn more often.

    Stopping early changes no result. A chain fails when it gives fewer than MIN_DEALS_PER_CHAIN matching
    deals, and a position needs MIN_CHAIN_SHARE of its chains to be readable. With 16 chains it needs 12, so
    the 5th failure settles it. An unreadable position adds nothing to the gain, however many deals it has.
    Every chain that runs still runs to its end, and a readable position gets the same deals either way.

    Known limits. Forced turns are not scored, so a matching deal with one more scored choice is drawn
    about 1% less often at slip 0.01; a larger slip widens that. The heuristic estimates some odds with
    random draws and is asked here with a fixed seed, so a valid deal can sometimes be dropped.
    """
    # The bots that model each seat: its own, or all of rival_bots at every seat.
    seat_bots = []
    for agent in seat_agents:
        if rival_bots is None:
            seat_bots.append([agent])
        else:
            seat_bots.append(rival_bots)
    chain_model = BotStyles(seat_bots, slip)
    match_model = BotStyles(seat_bots, MATCH_TEST_SLIP)
    lowest_match_score = match_log_cut(trace, deciding_seat, len(seat_bots[deciding_seat]))

    matching_deals = []
    failed_chains = 0
    for chain in range(chains):
        deals_before_chain = len(matching_deals)
        # The first part of the warm-up, if it has one of its own. None: start from a random deal.
        if warm_up == PLAIN:
            chain_deal = None
            first_swaps = warm_up_swaps
        elif warm_up == TIGHTEN:
            chain_deal = tighten_warm_up(state, trace, deciding_seat, seat_bots, warm_up_swaps, rng)
            first_swaps = settling_swaps(warm_up_swaps)
        elif warm_up == BEST_START:
            chain_deal = best_start_warm_up(state, trace, deciding_seat, chain_model, warm_up_swaps, rng)
            first_swaps = warm_up_swaps - deals_to_score(warm_up_swaps)
        elif warm_up == AIMED:
            first_swaps = settling_swaps(warm_up_swaps)
            chain_deal = aimed_warm_up(
                state, trace, deciding_seat, chain_model, warm_up_swaps - first_swaps, rng)
        elif warm_up == BEST_START_AIMED:
            # Scoring deals and settling keep their usual parts, so the aimed stage gets what is left.
            first_swaps = settling_swaps(warm_up_swaps)
            aimed_stage_swaps = warm_up_swaps - deals_to_score(warm_up_swaps) - first_swaps
            best_deal = best_start_warm_up(state, trace, deciding_seat, chain_model, warm_up_swaps, rng)
            chain_deal = aimed_warm_up(
                state, trace, deciding_seat, chain_model, aimed_stage_swaps, rng, start_deal=best_deal)
        else:
            raise ValueError(f"unknown warm-up: {warm_up}")

        # Each stretch of swaps continues from the chain's last deal.
        for draw in range(deals_per_chain):
            if draw == 0:
                swaps = first_swaps
            else:
                swaps = spacing_swaps
            # No net or history window: bots answer for themselves.
            unused_feasible, endpoints = mcmc_guessed_deals(
                None, None, state, trace, deciding_seat, chain_model, 1, swaps, rng, start_deal=chain_deal)
            chain_deal = endpoints[0]

            match_score = guess_log_likelihood(None, None, chain_deal, trace, deciding_seat, match_model)
            if match_score > lowest_match_score:
                matching_deals.append((chain, chain_deal))

        # The same test as is_readable, asked as if every chain still to come will succeed.
        if len(matching_deals) - deals_before_chain < MIN_DEALS_PER_CHAIN:
            failed_chains += 1
        if stop_early and chains - failed_chains < MIN_CHAIN_SHARE * chains:
            return []
    return matching_deals
