"""
Re-deals the cards the tested net could not see (stage plan `mistake_replay`, "Re-deal").

One miss on one deal may only be bad luck. To tell, the same position is replayed over many deals
that could have led to it: the tested seat keeps its hand, every past move stays, and the unseen
cards are dealt again so that the rivals would still have made the moves they made.

rebuild_position replays a saved game up to the choice. redeal_position then draws the deals, with the
card-swap chains of oracle_arms/weighted_guess.py (mcmc_guessed_deals).
"""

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
# To test a deal for an exact match it is scored again with a slip this small. Every matched move then
# adds almost 0 to the log score and a single mismatch takes off more than 27, so any cut between the
# two tells them apart.
MATCH_TEST_SLIP = 1e-12
MATCH_LOG_CUT = -1.0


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


def redeal_position(state, trace, deciding_seat, seat_agents, chains, deals_per_chain, warm_up_swaps,
                    spacing_swaps, rng, slip=CHAIN_SLIP, warm_up=PLAIN, stop_early=False):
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

    Stopping early changes no result. A chain fails when it gives fewer than MIN_DEALS_PER_CHAIN matching
    deals, and a position needs MIN_CHAIN_SHARE of its chains to be readable. With 16 chains it needs 12, so
    the 5th failure settles it. An unreadable position adds nothing to the gain, however many deals it has.
    Every chain that runs still runs to its end, and a readable position gets the same deals either way.

    Known limits. Forced turns are not scored, so a matching deal with one more scored choice is drawn
    about 1% less often at slip 0.01; a larger slip widens that. The heuristic estimates some odds with
    random draws and is asked here with a fixed seed, so a valid deal can sometimes be dropped.
    """
    seat_bots = []
    for agent in seat_agents:
        seat_bots.append([agent])
    chain_model = BotStyles(seat_bots, slip)
    match_model = BotStyles(seat_bots, MATCH_TEST_SLIP)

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
            if match_score > MATCH_LOG_CUT:
                matching_deals.append((chain, chain_deal))

        # The same test as is_readable, asked as if every chain still to come will succeed.
        if len(matching_deals) - deals_before_chain < MIN_DEALS_PER_CHAIN:
            failed_chains += 1
        if stop_early and chains - failed_chains < MIN_CHAIN_SHARE * chains:
            return []
    return matching_deals
