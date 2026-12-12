"""
Eval-path check for the oracle-input arms (stage plan `specialist_levers`, stage 2c, piece 7;
decision log 2026-12-11).

oracle-all failed its known-answer gate: it did not beat the base net on any field. Two causes
fit that result. (1) The block never reaches the net at eval, so the oracle net plays blind.
(2) The block reaches the net and sharpens its Q, but play does not get better. Training already
showed the block helps the net predict points (loss 0.29 vs 0.31). This check asks the same
question at eval: on dev games, how close is each predictor's Q for the played move to the
seat's real final points?

Three predictors score every decision of the same games:
- base: the base net, which also plays every seat, so all three see the same positions;
- oracle true: the oracle net with the block built from the live hand, as the eval agent does;
- oracle fake: the oracle net with a block built from a re-deal of the hidden cards, each rival
  keeping its card count, so the block looks real but carries no information.
If oracle true beats both, the block works at eval and cause (2) holds. If oracle true equals
oracle fake, the block is not used at eval and cause (1) holds.

Dev deals only; nothing here trains or changes a net.
"""

import random

import torch

from match_aware.rollouts import redeal_rivals

from stacker.cards import CONFIGS, deal_from_order
from stacker.dmc import OracleCheckpointAgent, checkpoint_agent
from stacker.encode import encode_decision
from stacker.game import HandState, play_out
from stacker.net import collate_decisions
from stacker.oracle import oracle_owner_block

# The agent rng label of rotation 0 in evaluate.rotation_scores, so these are the games eval plays.
ROTATION_LABEL = 0
# Labels the fake-block rng apart from the agent rng, so re-dealing never changes a move.
FAKE_BLOCK_LABEL = "fake-block"


def q_error_rows(deck_order, deal_index, num_players, base, oracle, oracle_ranks, seed, oracle_plays=False):
    """
    Plays one deal with one net in every seat and scores each decision's played move three
    ways: base Q, oracle Q with the true block, oracle Q with a fake block.
    deck_order: list of Cards, one dev deal (evaluate_agents.select_deals).
    deal_index: its index in the deal list; names both rngs.
    num_players: seats at the table.
    base, oracle: (net, history_window) pairs, as dmc.load_checkpoint_net returns them; the
      oracle net is oracle width.
    oracle_ranks: the oracle run's rank group (oracle_ranks_of its config).
    seed: the run seed; with deal_index it names both rngs.
    oracle_plays: False, the base net plays every seat; True, the oracle net with the true block
      does, as OracleCheckpointAgent plays at eval. A Q predicts points for the play it was
      trained on, so each net is fairly judged only on games its own kind plays.
    Returns a list of dicts, one per decision in play order (forced turns included, legal_moves
      tells them apart): deal, seat, turn_index, legal_moves, q_base, q_oracle_true,
      q_oracle_fake, final_points (the seat's points for the hand).
    """
    base_net, base_window = base
    oracle_net, oracle_window = oracle

    # The deal and agent rng exactly as decision_table.play_deal_recording_decisions builds them.
    num_decks = CONFIGS[num_players].num_decks
    dealt = deal_from_order(deck_order, num_players)
    state = HandState(dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)
    agent_rng = random.Random(f"{seed}:{deal_index}:{ROTATION_LABEL}")
    fake_rng = random.Random(f"{seed}:{deal_index}:{FAKE_BLOCK_LABEL}")

    # The eval oracle agent, bound to the live hand; used only when it is the one playing.
    oracle_agent = OracleCheckpointAgent(oracle_net, oracle_window, oracle_ranks)
    oracle_agent.true_state = state

    rows = []

    # Stands in for every seat: the playing net picks the move, then the three Q values of that
    # move are read. play_out changes `state` in place, so here it is the live position.
    def scoring_agent(observation, actions, rng):
        if oracle_plays:
            action = oracle_agent(observation, actions, rng)
        else:
            action = checkpoint_agent(base_net, base_window, observation, actions, rng)
        chosen_index = actions.index(action)
        seat = observation.seat

        true_block = oracle_owner_block(state, seat, oracle_ranks)
        fake_state = redeal_rivals(state, seat, fake_rng)
        fake_block = oracle_owner_block(fake_state, seat, oracle_ranks)

        # One decision per predictor, each encoded the way its eval agent encodes it.
        base_decision = encode_decision(observation, actions, base_window)
        true_decision = encode_decision(observation, actions, oracle_window, true_block)
        fake_decision = encode_decision(observation, actions, oracle_window, fake_block)

        # A batch of one decision has no padded action rows, so every output is a real Q.
        # no_grad: scoring never trains.
        with torch.no_grad():
            base_q = base_net(*collate_decisions([base_decision]))  # [1, K]
            true_q = oracle_net(*collate_decisions([true_decision]))  # [1, K]
            fake_q = oracle_net(*collate_decisions([fake_decision]))  # [1, K]

        rows.append({
            "deal": deal_index,
            "seat": seat,
            "turn_index": len(observation.history),
            "legal_moves": len(actions),
            "q_base": float(base_q[0, chosen_index]),
            "q_oracle_true": float(true_q[0, chosen_index]),
            "q_oracle_fake": float(fake_q[0, chosen_index]),
        })
        return action

    seats = []
    for _seat in range(num_players):
        seats.append(scoring_agent)
    _trace, seat_points = play_out(state, seats, agent_rng)

    # Points are known only when the hand ends; each row gets its own seat's.
    for row in rows:
        row["final_points"] = seat_points[row["seat"]]
    return rows
