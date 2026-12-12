"""Tests for scripts/oracle_arms/eval_path.py (stage plan `specialist_levers`, stage 2c, piece 7)."""

import random

import pytest
import torch

import stacker.dmc
from evaluate_agents import select_deals
from oracle_arms.eval_path import ROTATION_LABEL, q_error_rows
from oracle_arms.run_eval_path import error_summary

from stacker.cards import CONFIGS, deal_from_order
from stacker.dmc import HISTORY_WINDOW, OracleCheckpointAgent, checkpoint_agent
from stacker.game import HandState, play_out
from stacker.net import QNet, collate_decisions
from stacker.oracle import ALL_RANKS, ORACLE_DIM

NUM_PLAYERS = 4
DEV_SEED = 22
NET_SEED = 0
TEST_DEALS = 2
# Float noise between two identical forward passes.
Q_TOLERANCE = 1e-5
# A fake block re-deals 39+ hidden cards early on; it should change the oracle Q almost always.
MIN_FAKE_DIFFERENT_SHARE = 0.5


def untrained_nets():
    """A base-width and an oracle-width net, untrained, weights fixed by NET_SEED."""
    torch.manual_seed(NET_SEED)
    base_net = QNet()
    oracle_net = QNet(oracle_dim=ORACLE_DIM)
    base_net.eval()
    oracle_net.eval()
    return (base_net, HISTORY_WINDOW), (oracle_net, HISTORY_WINDOW)


def eval_agent_oracle_q(deck_order, deal_index, base, oracle, oracle_plays):
    """
    Replays the deal as q_error_rows does, and at each decision reads the Q the eval-time
    OracleCheckpointAgent would compute for the played move, by catching the decision the agent
    hands to choose_action. oracle_plays: the oracle agent plays every seat, else the base net.
    Returns one float per decision, in play order.
    """
    base_net, base_window = base
    oracle_net, oracle_window = oracle
    agent = OracleCheckpointAgent(oracle_net, oracle_window, ALL_RANKS)
    caught = []
    original_choose = stacker.dmc.choose_action

    def catching_choose(q_net, decision, epsilon, rng):
        caught.append(decision)
        return original_choose(q_net, decision, epsilon, rng)

    num_decks = CONFIGS[NUM_PLAYERS].num_decks
    dealt = deal_from_order(deck_order, NUM_PLAYERS)
    state = HandState(dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)
    agent.true_state = state
    q_values = []

    def seat_agent(observation, actions, rng):
        # When the base net plays, the agent's encoding is caught with a throwaway rng, so the
        # game rng is untouched.
        stacker.dmc.choose_action = catching_choose
        if oracle_plays:
            action = agent(observation, actions, rng)
        else:
            agent(observation, actions, random.Random(0))
        stacker.dmc.choose_action = original_choose
        if not oracle_plays:
            action = checkpoint_agent(base_net, base_window, observation, actions, rng)
        with torch.no_grad():
            agent_q = oracle_net(*collate_decisions([caught[-1]]))  # [1, K]
        q_values.append(float(agent_q[0, actions.index(action)]))
        return action

    seats = []
    for _seat in range(NUM_PLAYERS):
        seats.append(seat_agent)
    play_out(state, seats, random.Random(f"{DEV_SEED}:{deal_index}:{ROTATION_LABEL}"))
    return q_values


# catches: the check building the true block differently from the eval agent (wrong seat, wrong
# state, wrong ranks, wrong window), replaying a different game than eval plays, and the oracle
# player not playing the eval oracle agent's moves.
@pytest.mark.parametrize("oracle_plays", [False, True])
def test_true_block_q_equals_the_eval_agents_q(oracle_plays):
    base, oracle = untrained_nets()
    deals = select_deals(NUM_PLAYERS, TEST_DEALS, DEV_SEED, confirm=False)
    for deal_index in range(TEST_DEALS):
        rows = q_error_rows(
            deals[deal_index], deal_index, NUM_PLAYERS, base, oracle, ALL_RANKS, DEV_SEED, oracle_plays
        )
        expected = eval_agent_oracle_q(deals[deal_index], deal_index, base, oracle, oracle_plays)
        assert len(rows) == len(expected)
        for row, expected_q in zip(rows, expected):
            assert row["q_oracle_true"] == pytest.approx(expected_q, abs=Q_TOLERANCE)


# catches: a fake block built from the live hand (equal to the true block, so the check could
# never tell the two apart).
def test_fake_block_changes_the_oracle_q():
    base, oracle = untrained_nets()
    deals = select_deals(NUM_PLAYERS, TEST_DEALS, DEV_SEED, confirm=False)
    different = 0
    total = 0
    for deal_index in range(TEST_DEALS):
        rows = q_error_rows(deals[deal_index], deal_index, NUM_PLAYERS, base, oracle, ALL_RANKS, DEV_SEED)
        for row in rows:
            total += 1
            if abs(row["q_oracle_true"] - row["q_oracle_fake"]) > Q_TOLERANCE:
                different += 1
    assert different / total > MIN_FAKE_DIFFERENT_SHARE


def known_row(deal, q_base, q_true, q_fake, final_points):
    """One q_error_rows-shaped row with only the fields error_summary reads."""
    return {"deal": deal, "q_base": q_base, "q_oracle_true": q_true, "q_oracle_fake": q_fake,
            "final_points": final_points}


# catches: averaging per-deal means instead of pooling decisions (deal 1 has 3 decisions, so the
# two disagree: pooled base 0.25, per-deal mean 0.5), a gap with its sign flipped, and gaps
# taken on different resamples (a constant gap must have a zero-width CI).
def test_error_summary_known_answer():
    rows = [
        # Deal 0: base error 1, oracle true error 0, fake error 1.
        known_row(0, 1.0, 0.0, 1.0, 0.0),
        # Deal 1: three decisions, base error 0, true 0, fake 1 each.
        known_row(1, 2.0, 2.0, 1.0, 2.0),
        known_row(1, 2.0, 2.0, 1.0, 2.0),
        known_row(1, 2.0, 2.0, 1.0, 2.0),
    ]
    summary = error_summary(rows)
    # Pooled: base 1 / 4 decisions, true 0 / 4, fake 4 / 4.
    assert summary["base"]["mse"] == pytest.approx(0.25)
    assert summary["oracle_true"]["mse"] == pytest.approx(0.0)
    assert summary["oracle_fake"]["mse"] == pytest.approx(1.0)
    assert summary["true_minus_fake"]["gap"] == pytest.approx(-1.0)
    # The true-minus-fake gap is -1 on every decision, so on every resample.
    assert summary["true_minus_fake"]["gap_low"] == pytest.approx(-1.0)
    assert summary["true_minus_fake"]["gap_high"] == pytest.approx(-1.0)
