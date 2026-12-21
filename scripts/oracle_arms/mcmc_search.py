"""
The honest late-game MCMC search (cutoff dial, Dial 2b; decision log 2026-12-12 "Decision: the
cutoff dial", 2026-12-14 "the ≤ 15 search uses S 200").

The honest search (HonestSearchAgent) scores each of the specialist's top moves by its mean playout
over guessed deals. Its guesses so far leaked part of the truth on purpose (keep_true), to measure
how good a guess must be. MCMCSearchAgent makes the guesses honestly: MCMC chains over deals that
fit the seat's view, kept in proportion to how well each deal explains the rivals' past moves under
the field's own policy (mcmc_guessed_deals; Rebstock et al. 2019 §III). It searches only late, at
or below search_cutoff unseen cards, where tuning showed the guesses are good enough (p_eq 0.576
[0.528, 0.625] at ≤ 15 unseen, 16 chains × 200 steps, dev seed 40); before that it plays the
specialist's own move.

The chains assume the rivals choose moves by play_model: TopThree(epsilon), exactly
noisy_specialist (the ⚑ §2 note of the cutoff-dial entry), or Softmax(temperature) (decision log
2026-12-20, softmax plan S1), under which no rival move rules a deal out.
"""

from oracle_arms.cheating_search import DEFAULT_TOP_MOVES, HonestSearchAgent
from oracle_arms.weighted_guess import DEFAULT_PLAY_MODEL, mcmc_guessed_deals

# The tuned sampler for the ≤ 15 search: 16 chains (the k the honest curve used) × 200 steps
# (Nate's pick, half S 400's cost; decision log 2026-12-14).
DEFAULT_CHAINS = 16
DEFAULT_STEPS = 200
# The only cutoff whose guesses passed tuning (decision log 2026-12-14, Finding).
DEFAULT_CUTOFF = 15


class MCMCSearchAgent(HonestSearchAgent):
    """
    The honest search with MCMC guesses. Arguments as HonestSearchAgent (no samples or keep_true),
    plus:
    chains, steps: the MCMC chains per searched turn and the swaps per chain.
    play_model: TopThree or Softmax, the model of the rivals the chains' likelihood assumes; an
      observation does not carry it, so it is set here.
    feasible_counts: per searched turn, how many chain endpoints explain every rival move (the
      ESS); 0 marks a turn that fell back to uniform guesses. The run script reads it per deal.
    The chains draw from the agent's own redeal_rng, never the game rng, so the field's draws stay
    in step with the specialist's game. Only the seat's view of true_state reaches the guesses: each
    chain starts from a uniform re-deal of every card the seat cannot see.
    """

    def __init__(self, net, history_window, top_moves=DEFAULT_TOP_MOVES, seed=0, search_cutoff=DEFAULT_CUTOFF,
                 chains=DEFAULT_CHAINS, steps=DEFAULT_STEPS, play_model=DEFAULT_PLAY_MODEL):
        super().__init__(net, history_window, top_moves, chains, seed, 0.0, search_cutoff)
        self.chains = chains
        self.steps = steps
        self.play_model = play_model
        self.feasible_counts = []

    def sample_states(self, observation):
        """
        The turn's guessed deals: the chain endpoints that explain every rival move so far, or, if
        none does, every endpoint. A chain that never reaches an explaining deal keeps every swap
        it proposes, and random swaps from a uniform deal leave a uniform deal, so in that case the
        endpoints are uniform guesses (keep_true 0). Ruled-out endpoints are never mixed with
        explaining ones: a deal that cannot have produced the moves would only add noise.
        observation: the acting seat's Observation; its history is the move list the chains explain.
        Returns a list of HandStates, shared by every candidate move of the turn.
        """
        feasible_deals, endpoint_deals = mcmc_guessed_deals(
            self.net, self.history_window, self.true_state, observation.history, observation.seat,
            self.play_model, self.chains, self.steps, self.redeal_rng)
        self.feasible_counts.append(len(feasible_deals))
        if len(feasible_deals) > 0:
            return feasible_deals
        else:
            return endpoint_deals
