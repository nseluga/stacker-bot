"""
Ways to warm up a re-deal chain (stage plan `mistake_replay`, "Warm-up arms").

A chain starts from a random deal and swaps cards until it reaches a deal that explains every rival
move. Many chains get stuck first: each swap that would help also breaks a move already explained, so
it is almost never kept. Each warm-up function here is one way round that. It does the first part of the
warm-up, and redeal_position then does the rest with plain swaps at its usual slip, so every saved deal
is still drawn the usual way.
"""

from oracle_arms.cheating_search import partial_redeal
from oracle_arms.weighted_guess import UNIFORM_GUESS, BotStyles, guess_log_likelihood, mcmc_guessed_deals

# The names redeal_position and the runner know the warm-ups by.
PLAIN = "plain"
TIGHTEN = "tighten"
BEST_START = "best-start"
WARM_UPS = (PLAIN, TIGHTEN, BEST_START)

# `tighten` leaves its last quarter for settling: plain swaps at the usual slip.
SETTLING_SHARE = 0.25
# `best-start` spends its first quarter on scoring random deals, one deal in place of one swap.
SCORING_SHARE = 0.25

# The slips of the loose stages, in order. At 0.3 a broken move costs a deal little, so the chain moves
# freely; by 0.03 it costs nearly as much as at the usual 0.01.
LOOSE_SLIPS = (0.3, 0.1, 0.03)


def settling_swaps(warm_up_swaps):
    """The plain swaps that end a `tighten` warm-up of warm_up_swaps in all."""
    return round(warm_up_swaps * SETTLING_SHARE)


def deals_to_score(warm_up_swaps):
    """The random deals `best-start` scores in a warm-up of warm_up_swaps in all; the rest are swaps."""
    return round(warm_up_swaps * SCORING_SHARE)


def tighten_warm_up(state, trace, deciding_seat, seat_bots, warm_up_swaps, rng):
    """
    Warm-up arm `tighten`: start loose, then tighten.
    state, trace, deciding_seat, rng: as in redeal_position. seat_bots: one list of bots per seat, as in
      BotStyles. warm_up_swaps: the whole warm-up, settling included.
    Returns the HandState the chain has reached when only the settling swaps are left.

    The swaps before settling are shared equally between the LOOSE_SLIPS, and each stage carries on from
    the deal the last one reached. While the slip is large the chain can break one move to fix another.
    Tightening it bit by bit then leans the chain towards deals that explain every move. This is
    annealing, a heuristic: it does not promise to reach each group of deals with the right odds (Neal
    1998, section 1), so the re-deals still need their own checks.
    """
    swaps_per_stage = (warm_up_swaps - settling_swaps(warm_up_swaps)) // len(LOOSE_SLIPS)
    # None makes the first stage start from a random deal, never the real one.
    chain_deal = None
    for slip in LOOSE_SLIPS:
        # No net or history window: bots answer for themselves.
        unused_feasible, endpoints = mcmc_guessed_deals(
            None, None, state, trace, deciding_seat, BotStyles(seat_bots, slip), 1, swaps_per_stage, rng,
            start_deal=chain_deal)
        chain_deal = endpoints[0]
    return chain_deal


def best_start_warm_up(state, trace, deciding_seat, play_model, warm_up_swaps, rng):
    """
    Warm-up arm `best-start`: deal the unseen cards many times and start from the best of those deals.
    state, trace, deciding_seat, rng: as in redeal_position. play_model: the BotStyles the chain moves
      with, so a deal is scored here exactly as the chain will score it.
    warm_up_swaps: the whole warm-up; deals_to_score gives the part of it used here.
    Returns the HandState with the highest score, the first one if several tie.

    The score is the log chance that the bots, holding these cards, make every past move. Each move a
    deal does not explain takes off about 5 or more, so the best deal is nearly always the one that
    leaves the fewest moves for the swaps to fix.

    A deal with an illegal or out-of-turn move scores IMPOSSIBLE. If they all do, the first is returned,
    and the chain wanders out of it by swaps, as a plain chain does.

    Call it once per chain. Chains given the same start could agree only because they began together,
    and the check that chains agree would then mean less.
    """
    # Every guess is a random deal of the cards the seat cannot see, never the real deal.
    best_deal = partial_redeal(state, deciding_seat, UNIFORM_GUESS, rng)
    best_score = guess_log_likelihood(None, None, best_deal, trace, deciding_seat, play_model)
    # The first deal is already scored, so one fewer is left.
    for unused_deal in range(deals_to_score(warm_up_swaps) - 1):
        deal = partial_redeal(state, deciding_seat, UNIFORM_GUESS, rng)
        score = guess_log_likelihood(None, None, deal, trace, deciding_seat, play_model)
        if score > best_score:
            best_deal = deal
            best_score = score
    return best_deal
