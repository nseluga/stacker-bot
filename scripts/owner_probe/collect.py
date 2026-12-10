"""
Collects the owner probe's rows (stage plan `specialist_levers`, stage 2b).

The probe asks whether the specialist's hidden layers carry who holds each unseen card. To ask
it, every net decision in the stage 1 self-field dev games is replayed and the net's internal
values are recorded: z (the LSTM's summary of the recent moves) and the output of each hidden
layer of the MLP, for the move the net played. The MLP scores one candidate move at a time from
[z; state; move], so its hidden layers differ per candidate; the played move's row is the net's
own view of the position. The net is frozen: nothing here trains or changes it.

Dev deals only: select_deals refuses the test seeds, and sealed deals are never loaded.
Run: PYTHONPATH=src .venv/bin/python scripts/owner_probe/collect.py --deals N --workers W
Output: runs/specialist_analysis/owner_probe_rows_dev_n<N>_seed<S>.npz (one row per decision,
fields stacked on axis 0) and a .json beside it (net, counts, timing, git state).
"""

import argparse
import functools
import json
import multiprocessing
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

# The script lives in scripts/owner_probe/; its siblings in scripts/ are imported by name.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build_playout_values import DEV_DEAL_SEED, OUTPUT_DIR, REPO_ROOT
from build_seed_agreement import DEV_NET_RUN, load_net
from evaluate_agents import git_state, select_deals
from owner_probe.labels import NOT_UNSEEN, owner_labels

from stacker.cards import CONFIGS, deal_from_order
from stacker.decision_table import net_q_values
from stacker.dmc import checkpoint_agent
from stacker.encode import STATE_UNSEEN, encode_decision
from stacker.game import HandState, apply_action, legal_actions, observe
from stacker.net import collate_decisions

FOUR_PLAYERS = 4
# The agent rng label stage 1 used for the self-field games (scripts/match_aware/run_check.py),
# so the same seed and deal replay the very same games.
SELF_FIELD_LABEL = 0
# A decision with one legal move is forced: the net does not choose, so it gives no row.
MIN_CHOICES = 2
# Activations and raw inputs are stored at half precision: half the disk, and far finer than a
# linear probe can use.
STORED_FLOAT = np.float16
# How close two Q values must be to count as equal in the top-move self-check (float noise).
Q_TOLERANCE = 1e-5
# Agreed default (2026-12-09): ~26 rows per deal, so ~52k rows, enough for a probe with ~300k
# weights per hidden layer. About 2.5 minutes on 4 laptop workers.
DEFAULT_DEALS = 2000
# One torch thread per worker process, so W workers use W cores without fighting over them.
THREADS_PER_WORKER = 1
# The row fields stacked into the .npz, in collect_deal_rows' order.
ROW_FIELDS = (
    "history_summary", "hidden_layers", "state", "history", "labels", "cards_left",
    "deal", "decision_number", "seat",
)

# Set once per worker process by load_worker_net, so each worker loads the net only once.
worker_net = None


def layer_activations(net, history_window, observation, actions, chosen_index):
    """
    What each layer of the net computes for one decision, on the move at chosen_index.
    net, history_window: as dmc.load_checkpoint_net returns them (the net is not changed).
    observation, actions: one decision, as play_out passes them to an agent (K legal actions).
    chosen_index: int, the move whose MLP row is read (the move the net plays).
    Returns (history_summary, hidden_layers):
      history_summary: float32 numpy [history_hidden], z, which is the same for every move.
      hidden_layers: list of float32 numpy [width], one per hidden layer, first to last, each the
        layer's output after its ReLU (negative values set to 0), which is what the next layer reads.
    """
    # Encoded exactly as net_q_values encodes a decision, so the values match the net's real play.
    decision = encode_decision(observation, actions, history_window)
    state, history, history_mask, action_rows, action_mask = collate_decisions([decision])

    hidden_layers = []
    # no_grad: reading the net never trains it, so torch keeps no record for gradients.
    with torch.no_grad():
        history_summary = net.summarize_history(history, history_mask)  # [1, history_hidden]

        # The MLP's input for the chosen move, joined in the order head_outputs joins it:
        # history summary, then state, then the move.
        chosen_action = action_rows[:, chosen_index, :]  # [1, ACTION_DIM]
        values = torch.cat([history_summary, state, chosen_action], dim=-1)  # [1, MLP input]

        # Walk the MLP one layer at a time. Each hidden layer is a (Linear, ReLU) pair, so the
        # values just after a ReLU are one hidden layer's output. The last Linear (the head) has
        # no ReLU after it and is not recorded.
        for layer in net.mlp:
            values = layer(values)
            if isinstance(layer, nn.ReLU):
                hidden_layers.append(values[0].numpy().copy())

    return history_summary[0].numpy().copy(), hidden_layers


def collect_deal_rows(net, history_window, deck_order, deal_index, seed):
    """
    Plays one self-field dev game (the net in all four seats) and returns one probe row per
    net decision with at least MIN_CHOICES legal moves.
    net, history_window: as dmc.load_checkpoint_net returns them.
    deck_order, deal_index, seed: the dev deal, as select_deals gives it.
    Returns a list of dicts, one per decision, with:
      history_summary float16 [history_hidden]; hidden_layers float16 [L, width], the played
        move's hidden layers; state float16 [STATE_DIM]; history float16 [window * MOVE_DIM],
        the encoded history flattened oldest move first; labels int64 [CARD_GRID_SIZE] from
        owner_labels; cards_left int64 [num_players], cards held per owner label (rivals in
        label order, then the aside); deal, decision_number, seat: ints.
    Raises AssertionError if the played move is not the net's top-Q move, or if the labelled
    cells are not exactly the state's unseen cells (state and labels from different moments).
    """
    net_agent = functools.partial(checkpoint_agent, net, history_window)

    num_decks = CONFIGS[FOUR_PLAYERS].num_decks
    dealt = deal_from_order(deck_order, FOUR_PLAYERS)
    state = HandState(dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)
    agent_rng = random.Random(f"{seed}:{deal_index}:{SELF_FIELD_LABEL}")

    rows = []
    trace = []
    decision_number = 0
    while state.turn is not None:
        acting_seat = state.turn
        actions = legal_actions(state)
        observation = observe(state, trace)
        action = net_agent(observation, actions, agent_rng)

        if len(actions) >= MIN_CHOICES:
            chosen_index = actions.index(action)

            # Self-check 1: the move played is the net's top-Q move, so the activations read
            # below are those of the move the net actually chose.
            q_values = net_q_values(net, history_window, observation, actions)
            assert abs(q_values[chosen_index] - max(q_values)) < Q_TOLERANCE

            history_summary, hidden_layers = layer_activations(
                net, history_window, observation, actions, chosen_index)
            encoded_state, encoded_history, history_mask, action_rows = encode_decision(
                observation, actions, history_window)
            labels = owner_labels(state, acting_seat)

            # Self-check 2: the labelled cells are exactly the cells this state marks unseen.
            unseen_cells = encoded_state[STATE_UNSEEN] == 1.0
            assert np.array_equal(labels != NOT_UNSEEN, unseen_cells)

            # Cards held by each owner label: rival label j is the seat j + 1 places after the
            # acting seat; the aside's label comes last.
            cards_left = []
            for rival_label in range(FOUR_PLAYERS - 1):
                rival_seat = (acting_seat + rival_label + 1) % FOUR_PLAYERS
                cards_left.append(len(state.hands[rival_seat]))
            cards_left.append(len(state.aside))

            rows.append({
                "history_summary": history_summary.astype(STORED_FLOAT),
                "hidden_layers": np.stack(hidden_layers).astype(STORED_FLOAT),
                "state": encoded_state.astype(STORED_FLOAT),
                "history": encoded_history.reshape(-1).astype(STORED_FLOAT),
                "labels": labels,
                "cards_left": np.array(cards_left, dtype=np.int64),
                "deal": deal_index,
                "decision_number": decision_number,
                "seat": acting_seat,
            })
            decision_number = decision_number + 1

        # The real game goes on with the move the net chose.
        trace.append((acting_seat, action))
        apply_action(state, action)
    return rows


def load_worker_net():
    """Loads the dev net into this process (a multiprocessing initializer)."""
    global worker_net
    torch.set_num_threads(THREADS_PER_WORKER)
    worker_net = load_net(DEV_NET_RUN)


def collect_deal_job(job):
    """collect_deal_rows for one (deck_order, deal_index, seed) tuple, on this worker's net."""
    net, history_window = worker_net
    deck_order, deal_index, seed = job
    return collect_deal_rows(net, history_window, deck_order, deal_index, seed)


def main(argv=None):
    """
    Parses the command line, collects the probe rows over the dev deals in parallel workers,
    stacks them into one .npz, writes the summary .json, and prints the counts.
    Returns the .npz path.
    """
    parser = argparse.ArgumentParser(description="Owner probe rows, self-field dev games.")
    parser.add_argument("--deals", type=int, default=DEFAULT_DEALS, help="number of dev deals N")
    parser.add_argument("--workers", type=int, default=1, help="processes; deals are split among them")
    parser.add_argument("--seed", type=int, default=DEV_DEAL_SEED, help="dev deal seed, ≥ 10")
    args = parser.parse_args(argv)

    # confirm=False: dev shuffles from the seed; select_deals refuses a test seed (0–2).
    deck_orders = select_deals(FOUR_PLAYERS, args.deals, args.seed, confirm=False)
    jobs = []
    for deal_index in range(len(deck_orders)):
        jobs.append((deck_orders[deal_index], deal_index, args.seed))

    # Each field becomes one list of per-row values, in deal order (imap keeps job order).
    start = time.perf_counter()
    columns = {}
    for field in ROW_FIELDS:
        columns[field] = []
    with multiprocessing.Pool(args.workers, initializer=load_worker_net) as pool:
        for deal_rows in pool.imap(collect_deal_job, jobs):
            for row in deal_rows:
                for field in ROW_FIELDS:
                    columns[field].append(row[field])
    seconds = time.perf_counter() - start

    # Stack each field on a new axis 0, so row i of every array is decision i.
    arrays = {}
    for field in ROW_FIELDS:
        arrays[field] = np.stack(columns[field])

    run_name = f"owner_probe_rows_dev_n{args.deals}_seed{args.seed}"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows_path = OUTPUT_DIR / (run_name + ".npz")
    summary_path = OUTPUT_DIR / (run_name + ".json")
    np.savez(rows_path, **arrays)

    num_rows = len(arrays["deal"])
    commit, uncommitted_code = git_state(REPO_ROOT)
    summary = {
        "net": DEV_NET_RUN,
        "deals": args.deals,
        "seed": args.seed,
        "workers": args.workers,
        "rows": num_rows,
        "seconds": seconds,
        "megabytes": rows_path.stat().st_size / 1e6,
        "git_commit": commit,
        "uncommitted_code": uncommitted_code,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"rows: {num_rows}")
    print(f"rows per deal: {num_rows / args.deals:.1f}")
    print(f"seconds: {seconds:.1f}")
    print(f"megabytes: {summary['megabytes']:.0f}")
    print(f"wrote: {rows_path}")
    return rows_path


if __name__ == "__main__":
    main()
