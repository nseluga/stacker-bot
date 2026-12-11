"""
Evaluation of oracle-input checkpoints (decision log 2026-12-10; stage plan specialist_improve,
step pa-s2c-eval).

The oracle agent must see the true owners of the live hand from its own seat, in both play loops
(rotation_scores, mixed_table_differences); every game without one must play exactly as before;
and evaluate_checkpoint must build the oracle agent for an oracle run.
"""

import sys
from pathlib import Path

import numpy as np
import torch

import stacker.dmc
from stacker.agents import greedy_agent, random_agent
from stacker.encode import card_grid
from stacker.evaluate import mixed_table_differences, paired_differences
from stacker.heuristic import heuristic_agent
from stacker.net import QNet
from stacker.oracle import ALL_RANKS, ORACLE_DIM

# scripts/ is not a package; evaluate_checkpoints imports its neighbours by name.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_checkpoints  # noqa: E402
from evaluate_agents import select_deals  # noqa: E402

NUM_PLAYERS = 4
DEV_SEED = 22
NET_SEED = 0
# Two deals give hundreds of oracle decisions across both loops; the golden check uses three.
ORACLE_DEALS = 2
GOLDEN_DEALS = 3
TEST_SEATS = (0,)

# Taken from evaluate.py before bind_true_state existed (heuristic vs greedy 1v3, and heuristic
# at a greedy / random / heuristic mixed table, dev seed 22, first 3 dev deals).
GOLDEN_PAIRED = [1.0, 0.5, 0.25]
GOLDEN_MIXED = [0.5833333333333333, 0.75, 0.08333333333333337]


def recorded_oracle_blocks(monkeypatch):
    """
    Wraps the encoder dmc calls so every oracle decision is kept as (observation, block).
    Returns the list it fills; the encoder's output is unchanged.
    """
    records = []
    original_encode = stacker.dmc.encode_decision

    def recording_encode(observation, actions, history_window, oracle_block=None):
        if oracle_block is not None:
            records.append((observation, oracle_block))
        return original_encode(observation, actions, history_window, oracle_block)

    monkeypatch.setattr(stacker.dmc, "encode_decision", recording_encode)
    return records


def check_block_against_public_view(observation, block):
    """
    Asserts the block fits what the deciding seat sees: none of its own cards in it, and each
    rival column holding exactly as many cards as that rival has left (a public count).
    observation: the seat's Observation. block: float32 [104, 8], from the agent.
    """
    num_players = len(observation.cards_left)
    own_cells = card_grid(observation.hand).reshape(-1) > 0
    assert not block[own_cells].any()
    for owner in range(num_players - 1):
        rival = (observation.seat + owner + 1) % num_players
        assert block[:, owner].sum() == observation.cards_left[rival]


def oracle_agent():
    """An untrained oracle-width agent seeing all ranks, its weights fixed by NET_SEED."""
    torch.manual_seed(NET_SEED)
    net = QNet(oracle_dim=ORACLE_DIM)
    net.eval()
    return stacker.dmc.OracleCheckpointAgent(net, stacker.dmc.HISTORY_WINDOW, ALL_RANKS)


# catches: the block built for the wrong seat, from a stale or copied state, or a hand never bound
# in one of the two play loops.
def test_oracle_block_matches_the_live_hand_in_both_loops(monkeypatch):
    records = recorded_oracle_blocks(monkeypatch)
    deals = select_deals(NUM_PLAYERS, ORACLE_DEALS, DEV_SEED, False)
    agent = oracle_agent()

    paired_differences(deals, NUM_PLAYERS, agent, random_agent, TEST_SEATS, DEV_SEED)
    rotation_count = len(records)
    assert rotation_count > 0
    field_agents = [greedy_agent, random_agent, heuristic_agent]
    mixed_table_differences(deals, NUM_PLAYERS, agent, field_agents, DEV_SEED)
    assert len(records) > rotation_count

    for observation, block in records:
        check_block_against_public_view(observation, block)


# catches: binding the hand changing a game with no oracle agent (its state, seats or rng draws).
def test_games_without_an_oracle_agent_are_unchanged():
    deals = select_deals(NUM_PLAYERS, GOLDEN_DEALS, DEV_SEED, False)
    paired = paired_differences(
        deals, NUM_PLAYERS, heuristic_agent, greedy_agent, TEST_SEATS, DEV_SEED
    )
    field_agents = [greedy_agent, random_agent, heuristic_agent]
    mixed = mixed_table_differences(deals, NUM_PLAYERS, heuristic_agent, field_agents, DEV_SEED)
    assert paired == GOLDEN_PAIRED
    assert mixed == GOLDEN_MIXED


# catches: evaluate_checkpoint building the plain agent for an oracle run.
def test_evaluate_checkpoint_scores_an_oracle_run(tmp_path):
    torch.manual_seed(NET_SEED)
    path = tmp_path / "checkpoint_000000.pt"
    torch.save(QNet(oracle_dim=ORACLE_DIM).state_dict(), path)
    config = {"oracle_ranks": list(ALL_RANKS)}
    task = (str(path), "random", NUM_PLAYERS, ORACLE_DEALS, DEV_SEED, config, None, False)
    result = evaluate_checkpoints.evaluate_checkpoint(task)
    assert len(result["differences"]) == ORACLE_DEALS
