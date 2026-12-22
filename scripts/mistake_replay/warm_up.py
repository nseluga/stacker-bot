"""
Ways to warm up a re-deal chain (stage plan `mistake_replay`, "Warm-up arms").

A chain starts from a random deal and swaps cards until it reaches a deal that explains every rival
move. Many chains get stuck first: each swap that would help also breaks a move already explained, so
it is almost never kept. Each function here is one way round that. It does the first part of the
warm-up, and redeal_position then does the settling part with plain swaps at its usual slip, so every
saved deal is still drawn the usual way.
"""

from oracle_arms.weighted_guess import BotStyles, mcmc_guessed_deals

# The names redeal_position and the runner know the warm-ups by.
PLAIN = "plain"
TIGHTEN = "tighten"
WARM_UPS = (PLAIN, TIGHTEN)
# Every warm-up but plain leaves its last quarter for settling: plain swaps at the usual slip.
SETTLING_SHARE = 0.25

# The slips of the loose stages, in order. At 0.3 a broken move costs a deal little, so the chain moves
# freely; by 0.03 it costs nearly as much as at the usual 0.01.
LOOSE_SLIPS = (0.3, 0.1, 0.03)


def settling_swaps(warm_up_swaps):
    """The plain swaps that end a warm-up of warm_up_swaps in all."""
    return round(warm_up_swaps * SETTLING_SHARE)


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
