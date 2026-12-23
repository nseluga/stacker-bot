"""
Ways to warm up a re-deal chain (stage plan `mistake_replay`, "Warm-up arms").

A chain starts from a random deal and swaps cards until it reaches a deal that explains every rival
move. Many chains get stuck first: each swap that would help also breaks a move already explained, so
it is almost never kept. Each warm-up function here is one way round that. It does the first part of the
warm-up, and redeal_position then does the rest with plain swaps at its usual slip, so every saved deal
is still drawn the usual way.
"""

from oracle_arms.cheating_search import partial_redeal
from oracle_arms.weighted_guess import (
    IMPOSSIBLE,
    UNIFORM_GUESS,
    BotStyles,
    guess_log_likelihood,
    mcmc_guessed_deals,
    rival_log_likelihoods,
    swap_unseen_cards,
)

from stacker.game import PASS

# The names redeal_position and the runner know the warm-ups by.
PLAIN = "plain"
TIGHTEN = "tighten"
BEST_START = "best-start"
AIMED = "aimed"
# `best-start`, then `aimed` from the deal it found.
BEST_START_AIMED = "best-start-aimed"
WARM_UPS = (PLAIN, TIGHTEN, BEST_START, AIMED, BEST_START_AIMED)

# All but `plain` and `best-start` leave their last quarter for settling: plain swaps at the usual slip.
SETTLING_SHARE = 0.25
# `best-start`, alone or before aimed swaps, spends its first quarter on scoring random deals, one deal in
# place of one swap.
SCORING_SHARE = 0.25
# The chance that a swap of `aimed` is an aimed one. Half and half, as in Wei et al. 2004: aimed moves
# reach solutions, and plain ones keep the search from favouring a few of them.
AIMED_SHARE = 0.5

# The slips of the loose stages, in order. At 0.3 a broken move costs a deal little, so the chain moves
# freely; by 0.03 it costs nearly as much as at the usual 0.01.
LOOSE_SLIPS = (0.3, 0.1, 0.03)


def settling_swaps(warm_up_swaps):
    """The plain swaps that settle a chain at the end of a warm-up of warm_up_swaps in all."""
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


def cards_to_blame(deal, trace, deciding_seat, play_model):
    """
    For each past move a deal does not explain: who made it, and which cards to try moving away.
    deal: HandState, a guessed deal; not changed. trace, deciding_seat: as in redeal_position.
    play_model: BotStyles. A move is explained when any of its seat's bots would have made it.
    Returns a list of (seat, cards), one entry per unexplained move. Empty when every move is explained,
      or when a move is illegal or out of turn, since the replay then stops before it is done.

    A rival that really passed, but whose bot would have played 9s from the hand guessed here, probably
    does not hold those 9s. So the cards to blame are the ones in the bot's own choice that the rival
    still holds; with several bots, the ones in any of their choices. If there are none, because the bots
    would have passed or the rival has played those cards since, any card it holds may be the
    cause. A rival with no cards left has nothing to move and is left out.
    """
    # Each bot's choice at each rival turn, in turn order. The moves made before a turn number it.
    choices_at_turn = {}

    def noting(bot):
        """The same bot, writing down each question it gets and its answer."""

        def noting_bot(observation, actions, rng):
            choice = bot(observation, actions, rng)
            turn = len(observation.history)
            if turn not in choices_at_turn:
                choices_at_turn[turn] = []
            choices_at_turn[turn].append(choice)
            return choice

        return noting_bot

    # The normal scoring replays the deal and asks each rival's bots at every turn with a choice.
    noting_bots = []
    for bots in play_model.seat_bots:
        noting_seat_bots = []
        for bot in bots:
            noting_seat_bots.append(noting(bot))
        noting_bots.append(noting_seat_bots)
    totals = rival_log_likelihoods(
        None, None, deal, trace, deciding_seat, BotStyles(noting_bots, play_model.slip))
    if totals[0] == IMPOSSIBLE:
        return []

    blamed = []
    for turn in choices_at_turn:
        seat, real_move = trace[turn]
        hand = deal.hands[seat]
        if real_move in choices_at_turn[turn] or len(hand) == 0:
            continue
        cards = []
        for choice in choices_at_turn[turn]:
            if choice != PASS:
                for card in choice.cards:
                    if card in hand and card not in cards:
                        cards.append(card)
        if len(cards) == 0:
            cards = list(hand)
        blamed.append((seat, cards))
    return blamed


def aimed_swap(deal, trace, deciding_seat, play_model, rng):
    """
    One aimed swap: moves a card that keeps some past move from being explained.
    Arguments as in cards_to_blame; rng: random.Random the caller owns.
    Returns a new HandState, or a plain swap's result when there is nothing to aim at.

    One unexplained move is drawn at random, then one of its cards to blame, which changes places with
    a random unseen card held elsewhere.
    """
    blamed = cards_to_blame(deal, trace, deciding_seat, play_model)
    if len(blamed) == 0:
        return swap_unseen_cards(deal, deciding_seat, rng)
    seat, cards = blamed[rng.randrange(len(blamed))]

    # With every unseen card in this one hand there is nowhere to move a card to.
    cards_elsewhere = len(deal.aside)
    for other_seat in range(len(deal.hands)):
        if other_seat != seat and other_seat != deciding_seat:
            cards_elsewhere = cards_elsewhere + len(deal.hands[other_seat])
    if cards_elsewhere == 0:
        return deal

    # Draw plain swaps until one moves a blamed card. Every pair of cards is equally likely in a plain
    # swap, so each blamed card, and each card it can change places with, stays equally likely here.
    while True:
        new_deal = swap_unseen_cards(deal, deciding_seat, rng)
        for card in cards:
            if card not in new_deal.hands[seat]:
                return new_deal


def aimed_warm_up(state, trace, deciding_seat, play_model, swaps, rng, start_deal=None):
    """
    Warm-up arm `aimed`: half the swaps go for a card that keeps a move from being explained.
    state, trace, deciding_seat, rng: as in redeal_position. play_model: the BotStyles the chain moves
      with. swaps: how many swaps to make here, without the settling swaps that follow.
    start_deal: the HandState to start from, as best_start_warm_up gives it; None starts from a random deal.
    Returns the HandState the chain has reached when only the settling swaps are left.

    A plain swap touches one given card only about 7% of the time with 27 unseen, so most swaps do nothing for
    the move that is stuck. Every swap, aimed or not, is kept or refused by the chain's usual rule.

    The idea is from Wei et al. 2004, who pick a broken rule and change something in it; keeping the
    usual rule for aimed swaps is this project's own version. Aimed swaps are not as likely to be drawn
    backwards as forwards, so they can favour some deals. They are used only here, before the settling
    swaps, and the re-deals still need their own checks.
    """

    def propose_swap(deal, seat, proposal_rng):
        """An aimed swap or a plain one, by a coin flip."""
        if proposal_rng.random() < AIMED_SHARE:
            return aimed_swap(deal, trace, seat, play_model, proposal_rng)
        else:
            return swap_unseen_cards(deal, seat, proposal_rng)

    # No net or history window: bots answer for themselves.
    unused_feasible, endpoints = mcmc_guessed_deals(
        None, None, state, trace, deciding_seat, play_model, 1, swaps, rng, start_deal=start_deal,
        propose_swap=propose_swap)
    return endpoints[0]
