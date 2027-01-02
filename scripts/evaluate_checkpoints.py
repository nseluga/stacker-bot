"""
Learning curve of one training run: each saved checkpoint played against fixed field agents on
dev deals (stage plan specialist_explore, stage 4 piece 8; spec part 14, equation 15).

Dev deals by default (rule 2): dev seeds ≥ 10. --confirm is the one path to the sealed deals:
the pre-registered M4 confirm (decision log 2026-12-03), on a test seed (0, 1 or 2), slug
specialist, the first 1,000 sealed deals, the run's final checkpoint only, from committed code.
check_confirm_arguments refuses anything else before a deal is played.

Run from the repo root, e.g. every checkpoint of a run against random and greedy:
    PYTHONPATH=src .venv/bin/python scripts/evaluate_checkpoints.py --run <run-name>
Reads runs/<slug>/<run-name>/ (config.json and checkpoint_*.pt); --slug names the milestone,
default specialist_explore (M3), e.g. --slug specialist for M4. Writes, under
results/<slug>/runs/<run-name>/, three files named
<run-name>_eval_<source>_n<deals>_seed<seed>, source dev or sealed:
    .csv         the curve, one row per (checkpoint, field): checkpoint (updates done), samples
                 (training samples seen), field, mean, ci_low, ci_high, standard_deviation,
                 seconds
    _deals.csv   one row per (checkpoint, field, deal): the paired difference of that deal.
                 Every checkpoint plays the same deals, so two can be compared deal by deal.
    .json        the arguments, git state now, and the training run's own commit
A rerun with the same run, deals and seed replaces the three files. With --checkpoints the
name ends _ckpt<numbers> (or first, last, count and a hash for a long list), so scoring a few
checkpoints never replaces the full curve.

--players scores the net on another config than the one it trained on, e.g. --players 8 for
8p2d (stage plan generalist_explore, piece 1). It works because the encoding has the same shape
on every config. The name then gains _on-<config>: a run's name starts with the config it
trained on, so without it an 8p2d score would look like, and could replace, the 4p1d one.

--device cuda plays the same games many at a time, so that one GPU call scores the waiting
decisions of all of them. It is much faster for a transformer. A GPU rounds a little differently
from a CPU, so a near-tie between two moves can go the other way: score nets that are compared
with each other on the same device.
"""

import argparse
import csv
import functools
import hashlib
import json
import os
import random
import statistics
import time
from pathlib import Path
from typing import NamedTuple

import torch
from evaluate_agents import (AGENTS, DEV_SEED_MIN, RESULTS_ROOT, TEST_SEEDS, git_state,
                             run_results_dir, select_deals)
from train_dmc import CONFIRM_SLUG, DEFAULT_SLUG, RUN_SLUGS, RUNS_DIR, slug_runs_dir

from stacker.cards import CONFIGS, deal_from_order
from stacker.dmc import (
    EVAL_EPSILON,
    OracleCheckpointAgent,
    checkpoint_agent,
    choose_actions_batched,
    load_checkpoint_net,
)
from stacker.encode import encode_decision
from stacker.evaluate import (
    POINTS_PER_HAND,
    bootstrap_ci,
    mixed_table_agents,
    mixed_table_differences,
    paired_differences,
    rotated_seats,
)
from stacker.game import HandState, apply_action, legal_actions, observe, points
from stacker.net import HEAD_MATCH
from stacker.oracle import oracle_ranks_of
from stacker.sealed import config_name

# The format: the checkpoint holds seat 0 at rotation 0 and the field agent the other seats
# (1v3 at four players). paired_differences plays every rotation of it.
TEST_SEATS = (0,)

# Games --device keeps in play at once: enough to fill a GPU call, few enough to fit in memory.
GAMES_AT_ONCE = 128
# The most GPU memory, in GiB, that PyTorch may hold in one worker. PyTorch keeps freed memory for
# later use, and over 1,000 deals that grew to about 2 GB per worker, which left no room for the
# training beside it. At the cap it gives unused memory back first. This is plenty for the
# transformers tried so far. The MLP of width 1024 needs more than 1 GiB at 3 players, where a few
# hands have very many possible moves.
DEFAULT_WORKER_GPU_GIB = 0.6
BYTES_PER_GIB = 2**30

# The mixed tables (stage 5, "Mixed table"; decision log 2026-11-26, generalization tables):
# three field agents, never the test net's own copy. At four players each holds one seat; at other
# sizes they repeat around the table (mixed_table_agents). A seat is one of:
#   an AGENTS name (a scripted bot);
#   MIXED_TABLE_NET, the seat that --field-run's net takes;
#   a (run name, checkpoint updates) pair, a net the table itself names (listed_net_checkpoints).
# A table's result is labelled MIXED_PREFIX + its name.
MIXED_TABLE_NET = "net"
MIXED_TABLES = {
    # Two scripted styles and a learned net from outside the comparison (the 60M seed-20 net).
    "styles": ("heuristic", "greedy", MIXED_TABLE_NET),
    # No learned net: whether the test net beats weak and scripted play when no net is there.
    "weak": ("random", "greedy", "heuristic"),
    # Three learned nets, slight variations of one another, all RMSprop, so none is in the Adam
    # comparison (decision log 2026-11-28, chair and the learned-net table): W1024 lr 3e-4,
    # W512 lr 3e-4 and the 300M control, each at its final checkpoint. The nets are named here,
    # not on the command line, so "mixed-nets" always means these same three opponents.
    "nets": (
        ("4p1d_dmc_teapot_a24_u37500_seed20_width1024-lr3e-4", 37500),
        ("4p1d_dmc_teapot_a24_u37500_seed20_lr3e-4", 37500),
        ("4p1d_dmc_teapot_a24_u93750_seed20", 93750),
    ),
    # Three learned nets that trained on all six configs (decision log 2026-12-31): the 60M pilot,
    # and the two long runs, from scratch and from the 300M net, each at 148M samples. The
    # specialist nets above only know 4p1d, so they are weak opponents on the other configs.
    "generalist-nets": (
        ("mixed_dmc_teapot_a24_u18750_seed37_from-300m", 18750),
        ("mixed_dmc_teapot_a24_u187500_seed38_fast_long-from-scratch", 46250),
        ("mixed_dmc_teapot_a24_u187500_seed38_fast_long-from-300m", 46250),
    ),
    # One opponent of each kind: a scripted bot, an MLP and a transformer. For comparing an MLP with
    # a transformer, where the table above may favour the MLP (stage plan generalist_explore,
    # section 4, "Two fairer tables").
    "blend": (
        "heuristic",
        ("mixed_dmc_teapot_a24_u18750_seed37_from-300m", 18750),
        ("round2-width256-lr1e-4", 25000),
    ),
    # Three transformers at 100M samples, arms that no longer train. It favours a transformer on
    # purpose, as generalist-nets may favour an MLP.
    "transformer-nets": (
        ("round2-width256-lr1e-4", 25000),
        ("round2-layers8-lr1e-4", 25000),
        ("round2-whole-hand-lr3e-4", 25000),
    ),
}
# The manifest slug a table's listed nets are under. A table not named here lists M3 runs.
MIXED_TABLE_SLUGS = {
    "generalist-nets": "generalist_explore",
    "blend": "generalist_explore",
    "transformer-nets": "generalist_explore",
}
# Tables that may score a later checkpoint of a run they seat. At generalist-nets both long runs
# meet their own earlier self, so their gap stays fair. No table ever seats the scored checkpoint.
TABLES_WITH_EARLIER_SELF = ("generalist-nets",)
MIXED_PREFIX = "mixed-"

# A partial curve's file name lists its checkpoints only up to this many. Past it the list is
# replaced by first, last, count and a hash: 39 listed numbers overflow Linux's 255-byte name
# limit (M4 long run, 2026-12-02). Short lists stay listed, so plot_arms still finds those files.
MAX_LISTED_CHECKPOINTS = 8
CHECKPOINT_HASH_CHARS = 8

# The pre-registered confirm plays the first 1,000 sealed deals for every comparison (decision
# log 2026-12-03, "Deals and metric").
CONFIRM_DEALS = 1000

# Results sit under the same slug as the runs they score. RESULTS_DIR is M3's, read by plot_arms.
RESULTS_DIR = RESULTS_ROOT / DEFAULT_SLUG


def listed_net_checkpoints(table_name):
    """
    The nets a mixed table names itself (its (run name, checkpoint) seats), in seat order.
    table_name: a key of MIXED_TABLES.
    Returns a list of (checkpoint path, run config) pairs, the form load_checkpoint_net takes;
    empty for a table that names no net. Each net keeps its own run's config, since the listed
    nets differ in width. Raises SystemExit when a listed checkpoint or config is missing.
    """
    listed = []
    for seat in MIXED_TABLES[table_name]:
        # A bot name or MIXED_TABLE_NET is a string; only a listed net is a pair.
        if isinstance(seat, str):
            continue
        run_name, updates = seat
        # The table decides where its nets are, whatever --slug says.
        if table_name in MIXED_TABLE_SLUGS:
            run_dir = slug_runs_dir(MIXED_TABLE_SLUGS[table_name]) / run_name
        else:
            run_dir = RUNS_DIR / run_name
        checkpoint_path = run_dir / f"checkpoint_{updates:06d}.pt"
        config_path = run_dir / "config.json"
        if not checkpoint_path.exists() or not config_path.exists():
            raise SystemExit(f"mixed table {table_name!r} needs {checkpoint_path} and its config")
        with open(config_path) as file:
            listed.append((str(checkpoint_path), json.load(file)))
    return listed


def mixed_table_field(table_name, field_net_agent, listed_net_agents):
    """
    The field agents of one mixed table, in seat order: the input mixed_table_differences takes.
    table_name: a key of MIXED_TABLES. field_net_agent: the --field-run net as an agent, or None
      for a table with no MIXED_TABLE_NET seat. listed_net_agents: one agent per listed-net seat
      (listed_net_checkpoints, loaded), in seat order; empty for a table that lists none.
    Returns a list of 3 agents. Raises ValueError when the agents given do not fit the seats:
    a net table with no net, a net given to a table that would never seat it, or a number of
    listed agents other than the table's listed-net seats.
    """
    seats = MIXED_TABLES[table_name]
    if (MIXED_TABLE_NET in seats) != (field_net_agent is not None):
        raise ValueError(f"mixed table {table_name!r} and the field net do not match")
    listed_seat_count = 0
    for seat in seats:
        if not isinstance(seat, str):
            listed_seat_count += 1
    if listed_seat_count != len(listed_net_agents):
        raise ValueError(
            f"mixed table {table_name!r} lists {listed_seat_count} nets, "
            f"got {len(listed_net_agents)} agents"
        )

    # Listed nets fill their seats in the order the table names them.
    field_agents = []
    next_listed = 0
    for seat in seats:
        if seat == MIXED_TABLE_NET:
            field_agents.append(field_net_agent)
        elif isinstance(seat, str):
            field_agents.append(AGENTS[seat])
        else:
            field_agents.append(listed_net_agents[next_listed])
            next_listed += 1
    return field_agents


def field_net_agent(path, config, side_by_side=False):
    """
    Loads a net that plays field seats.
    path, config: as load_checkpoint_net takes them.
    side_by_side: False returns it as an agent(observation, actions, rng), for one game at a time;
      True returns it as a NetPlayer, for play_side_by_side.
    Raises ValueError for an oracle-input checkpoint: it would see the true deal from a field
    seat, and only the test seat may hold the oracle (decision log 2026-12-10). Side by side it
    also refuses a match net, which needs the match scores that play_side_by_side does not pass.
    """
    if len(oracle_ranks_of(config)) > 0:
        raise ValueError(f"{path} is an oracle-input checkpoint; only the test seat may hold one")
    net, history_window = load_checkpoint_net(path, config)
    if side_by_side:
        if net.head == HEAD_MATCH:
            raise ValueError(f"{path} is a match net; it cannot play side by side")
        return NetPlayer(net, history_window)
    return functools.partial(checkpoint_agent, net, history_window)


class NetPlayer(NamedTuple):
    """A net that holds a seat in play_side_by_side, which answers its turns in batches."""

    net: torch.nn.Module
    history_window: int


class ScoredGame:
    """One game in play in play_side_by_side: one deal, with a player in every seat."""

    def __init__(self, deck_order, deal_index, players, test_seats, rng_name):
        """
        Deals the game as evaluate.py does.
        deck_order: the deal, a list of Cards. deal_index: its place among the deals.
        players: one per seat, a NetPlayer or a scripted agent(observation, actions, rng).
        test_seats: the seats whose points count. rng_name: names the game's random stream.
        """
        self.deal_index = deal_index
        self.players = players
        self.test_seats = test_seats
        num_players = len(players)
        dealt = deal_from_order(deck_order, num_players)
        num_decks = CONFIGS[num_players].num_decks
        self.state = HandState(
            dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside
        )
        self.trace = []
        self.rng = random.Random(rng_name)

    def play_action(self, action):
        """Plays one action for the seat to act, in play_out's order: the trace, then the state."""
        self.trace.append((self.state.turn, action))
        apply_action(self.state, action)

    def play_to_a_nets_turn(self):
        """
        Plays the scripted agents' turns until a net has to act or the hand is over.
        Returns (that seat's NetPlayer, observation, actions), or None when the hand is over.
        """
        while self.state.turn is not None:
            actions = legal_actions(self.state)
            observation = observe(self.state, self.trace)
            player = self.players[self.state.turn]
            if isinstance(player, NetPlayer):
                return player, observation, actions
            self.play_action(player(observation, actions, self.rng))
        return None


def play_side_by_side(waiting_games, num_deals, device):
    """
    Plays many games at once: each pass plays every game on to the next turn of a net, then each
    net answers all the turns that wait for it in one call. The games share nothing but those
    calls, so each is played as it would be alone.
    waiting_games: list of ScoredGame argument tuples; emptied here. A game is dealt only when it
      starts, so thousands of waiting games take no room. Every net is already on device.
    num_deals: how many deals the games come from. device: a torch.device.
    Returns a list of num_deals numbers: the test seats' points, summed over each deal's games.
    """
    points_by_deal = [0] * num_deals
    games = []
    while len(waiting_games) > 0 or len(games) > 0:
        while len(waiting_games) > 0 and len(games) < GAMES_AT_ONCE:
            games.append(ScoredGame(*waiting_games.pop()))

        # Turns that wait for a net are sorted by net; finished games are counted and let go.
        games_still_on = []
        turns_by_net = {}
        for game in games:
            net_turn = game.play_to_a_nets_turn()
            if net_turn is None:
                seat_points = points(game.state)
                for seat in game.test_seats:
                    points_by_deal[game.deal_index] += seat_points[seat]
                continue
            player, observation, actions = net_turn
            games_still_on.append(game)
            decision = encode_decision(observation, actions, player.history_window)
            turns_by_net.setdefault(player, []).append((game, actions, decision))

        for player, turns in turns_by_net.items():
            decisions = []
            rngs = []
            for game, _actions, decision in turns:
                decisions.append(decision)
                rngs.append(game.rng)
            choices = choose_actions_batched(player.net, decisions, EVAL_EPSILON, rngs, device)
            for (game, actions, _decision), choice in zip(turns, choices):
                game.play_action(actions[choice])
        games = games_still_on
    return points_by_deal


def batched_paired_differences(
    deck_orders, num_players, net, history_window, field_agent, seed, device
):
    """
    evaluate.paired_differences for a net in TEST_SEATS, with many games played side by side.
    deck_orders, num_players, field_agent, seed: as in paired_differences.
    net, history_window: as load_checkpoint_net returns them; the net is moved to device.
    device: a torch.device.
    Returns a list of floats, one per deal in deal order: the net's points per hand over the
      rotations of the deal, minus an equal share.
    """
    net_player = NetPlayer(net.to(device), history_window)
    waiting_games = []
    for deal_index, deck_order in enumerate(deck_orders):
        for rotation in range(num_players):
            net_seats = rotated_seats(TEST_SEATS, rotation, num_players)
            players = []
            for seat in range(num_players):
                if seat in net_seats:
                    players.append(net_player)
                else:
                    players.append(field_agent)
            # The same name as evaluate.rotation_scores gives the game.
            rng_name = f"{seed}:{deal_index}:{rotation}"
            waiting_games.append((deck_order, deal_index, players, net_seats, rng_name))
    points_by_deal = play_side_by_side(waiting_games, len(deck_orders), device)

    # As in paired_differences: over all rotations the test seats cover every seat equally often.
    field_share = len(TEST_SEATS) * POINTS_PER_HAND / num_players
    differences = []
    for deal_points in points_by_deal:
        differences.append(deal_points / num_players - field_share)
    return differences


def batched_mixed_table_differences(
    deck_orders, num_players, test_player, field_players, seed, device
):
    """
    evaluate.mixed_table_differences with many games played side by side: each deal is played with
    the test net in every seat, and for each of those with every seating of the opponents.
    deck_orders, num_players, seed: as in mixed_table_differences.
    test_player: the scored net, a NetPlayer.
    field_players: the table's opponents in seat order, each a NetPlayer or a scripted agent. They
      repeat around the table to fill it (evaluate.mixed_table_agents).
    device: a torch.device; every net is moved there.
    Returns a list of floats, one per deal in deal order: the test net's points per hand over the
      deal's games, minus an equal share.
    """
    for player in (test_player, *field_players):
        if isinstance(player, NetPlayer):
            # .to() moves a module in place, so the player keeps the same net.
            player.net.to(device)

    waiting_games = []
    for deal_index, deck_order in enumerate(deck_orders):
        for test_seat in range(num_players):
            for shift in range(len(field_players)):
                players = mixed_table_agents(
                    test_player, field_players, test_seat, shift, num_players
                )
                # The same name as evaluate.mixed_table_differences gives the game.
                rng_name = f"{seed}:{deal_index}:{test_seat}:mixed{shift}"
                waiting_games.append((deck_order, deal_index, players, (test_seat,), rng_name))
    points_by_deal = play_side_by_side(waiting_games, len(deck_orders), device)

    games_per_deal = num_players * len(field_players)
    fair_share = POINTS_PER_HAND / num_players
    differences = []
    for deal_points in points_by_deal:
        differences.append(deal_points / games_per_deal - fair_share)
    return differences


def evaluate_checkpoint(task, device=None, worker_gpu_gib=DEFAULT_WORKER_GPU_GIB):
    """
    Scores one checkpoint against one field agent on dev deals. Runs in a worker process.
    task: (checkpoint_path, field_name, num_players, num_deals, seed, run_config,
    field_checkpoint, confirm), one tuple because a process pool hands a worker one argument.
    run_config is the run's config.json, which names the net's sizes and window.
    confirm: False for dev deals (seed ≥ 10); True for the first num_deals sealed deals, the
    pre-registered M4 confirm (seed 0, 1 or 2). select_deals refuses a seed that does not match.
    field_checkpoint: None, and field_name is a key of AGENTS; or (path, config) of a second
    checkpoint that plays every field seat (net against net), and field_name is its label.
    field_name MIXED_PREFIX + a MIXED_TABLES key: that mixed table instead
    (mixed_table_field, mixed_table_differences); field_checkpoint is its net seat or None, and
    the nets the table lists itself are loaded here (listed_net_checkpoints).
    device: None plays one game at a time on the CPU; a torch device name plays many side by side
    there, against a scripted field (batched_paired_differences) or at a mixed table
    (batched_mixed_table_differences).
    worker_gpu_gib: the most GPU memory PyTorch may hold here, in GiB; read only on a GPU.
    Each net is built from its own run's config, so the nets may differ in size and window.
    Returns a dict: checkpoint (file name), field, mean, ci_low, ci_high (95% bootstrap CI of
    the mean), standard_deviation, seconds (play time), differences (list of num_deals floats,
    the per-deal paired differences in deal order). Positive means the checkpoint is stronger.

    Every checkpoint sees the same games: the deals come from seed alone, and each rotation's
    rng is named by seed, deal and rotation, never by the checkpoint. So two checkpoints'
    differences can be compared deal by deal.
    """
    (checkpoint_path, field_name, num_players, num_deals, seed, run_config, field_checkpoint,
     confirm) = task

    # Many workers run at once, one per core. Torch's default would give each of them a thread
    # per core, all waiting on each other.
    torch.set_num_threads(1)

    # An oracle-input run (its config names oracle_ranks) plays with the true owners of those
    # ranks' unseen cards; the evaluator binds each dealt hand to it (bind_true_state).
    net, history_window = load_checkpoint_net(checkpoint_path, run_config)
    oracle_ranks = oracle_ranks_of(run_config)
    if len(oracle_ranks) > 0:
        test_agent = OracleCheckpointAgent(net, history_window, oracle_ranks)
    else:
        test_agent = functools.partial(checkpoint_agent, net, history_window)
    side_by_side = device is not None
    field_agent = None
    if field_checkpoint is not None:
        field_path, field_config = field_checkpoint
        field_agent = field_net_agent(field_path, field_config, side_by_side)

    # A mixed table seats a list of field agents; any other field is one agent in every seat.
    field_agents = None
    if field_name.startswith(MIXED_PREFIX):
        table_name = field_name[len(MIXED_PREFIX):]
        listed_agents = []
        for listed_path, listed_config in listed_net_checkpoints(table_name):
            listed_agents.append(field_net_agent(listed_path, listed_config, side_by_side))
        field_agents = mixed_table_field(table_name, field_agent, listed_agents)
    elif field_agent is None:
        field_agent = AGENTS[field_name]

    # Dev deals come from the seed; the sealed set is a fixed file, checked against its hash. The
    # seed still names each rotation's rng, so a seed's games replay exactly. select_deals ties
    # the two: dev needs a seed ≥ 10, sealed a test seed.
    deck_orders = select_deals(num_players, num_deals, seed, confirm)

    start = time.perf_counter()
    if side_by_side:
        if torch.device(device).type == "cuda":
            # A plain "cuda" has no number: it means the current GPU.
            gpu_number = torch.device(device).index
            if gpu_number is None:
                gpu_number = torch.cuda.current_device()
            gpu_bytes = torch.cuda.get_device_properties(gpu_number).total_memory
            gpu_share = worker_gpu_gib * BYTES_PER_GIB / gpu_bytes
            torch.cuda.set_per_process_memory_fraction(gpu_share, gpu_number)
        if field_agents is None:
            differences = batched_paired_differences(
                deck_orders, num_players, net, history_window, field_agent, seed,
                torch.device(device),
            )
        else:
            differences = batched_mixed_table_differences(
                deck_orders, num_players, NetPlayer(net, history_window), field_agents, seed,
                torch.device(device),
            )
    elif field_agents is None:
        differences = paired_differences(
            deck_orders, num_players, test_agent, field_agent, TEST_SEATS, seed
        )
    else:
        differences = mixed_table_differences(
            deck_orders, num_players, test_agent, field_agents, seed
        )
    seconds = time.perf_counter() - start

    # Same rng name as evaluate_agents.py, so the CI replays from the seed.
    mean, low, high = bootstrap_ci(differences, random.Random(f"{seed}:bootstrap"))

    # A standard deviation needs two values.
    standard_deviation = None
    if len(differences) > 1:
        standard_deviation = statistics.stdev(differences)

    return {
        "checkpoint": Path(checkpoint_path).name,
        "field": field_name,
        "mean": mean,
        "ci_low": low,
        "ci_high": high,
        "standard_deviation": standard_deviation,
        "seconds": round(seconds, 2),
        "differences": differences,
    }


def check_confirm_arguments(args):
    """
    Refuses a --confirm command that is not the pre-registered one (decision log 2026-12-03).
    args: the parsed command line. Checks, before any deal is played: a test seed (rule 2), the
    confirm slug, CONFIRM_DEALS deals, no --checkpoints (the final checkpoint is scored, no
    selection), and no uncommitted changes (the result JSON must record a clean commit).
    Returns nothing; raises SystemExit naming the first broken rule.
    """
    if args.seed not in TEST_SEEDS:
        raise SystemExit(f"a confirm scores on a test seed {TEST_SEEDS}, got {args.seed}")
    if args.slug != CONFIRM_SLUG:
        raise SystemExit(f"a confirm scores runs of --slug {CONFIRM_SLUG}, got {args.slug}")
    if args.deals != CONFIRM_DEALS:
        raise SystemExit(f"a confirm plays the first {CONFIRM_DEALS} sealed deals, got {args.deals}")
    if args.checkpoints is not None:
        raise SystemExit("a confirm scores the final checkpoint only; drop --checkpoints")
    commit, uncommitted_changes = git_state()
    if uncommitted_changes:
        raise SystemExit(f"a confirm needs committed code; {commit[:8]} has changes")


def final_checkpoint_only(updates_by_path, run_config, run_dir):
    """
    Keeps only the run's final checkpoint: the one at the updates its config asked for.
    updates_by_path: {checkpoint path: updates done}, every checkpoint of the run.
    run_config: the run's config.json; its "updates" is the run length.
    Returns {path: updates} with one entry. Raises SystemExit when the run never reached it,
    so an unfinished run is never scored as if it were final.
    """
    final_updates = run_config["updates"]
    for path, updates in updates_by_path.items():
        if updates == final_updates:
            return {path: updates}
    raise SystemExit(f"{run_dir} has no final checkpoint at {final_updates} updates")


def checkpoint_name_suffix(checkpoint_numbers):
    """
    The file-name ending for a curve scored on only some checkpoints.
    checkpoint_numbers: list of int, the update counts scored, in scoring order.
    Returns "_ckpt<a>-<b>-..." for a short list. For a long one, returns
    "_ckpt<first>-<last>_n<count>_<hash>": the hash is the start of a SHA-1 of the full list,
    so two different lists never share a file. The full list is kept in the .json summary.
    """
    listed = []
    for number in checkpoint_numbers:
        listed.append(str(number))
    joined = "-".join(listed)
    if len(listed) <= MAX_LISTED_CHECKPOINTS:
        return "_ckpt" + joined
    digest = hashlib.sha1(joined.encode()).hexdigest()[:CHECKPOINT_HASH_CHARS]
    return f"_ckpt{listed[0]}-{listed[-1]}_n{len(listed)}_{digest}"


def main():
    """Parses the command line, scores the run's checkpoints, and writes the three files."""
    parser = argparse.ArgumentParser(
        description="Score a run's checkpoints on dev deals, or its final one on sealed deals."
    )
    parser.add_argument("--run", required=True, help="run name under runs/<slug>/")
    # The slug places the run (runs/<slug>/) and its results; also --field-run, unless
    # --field-slug names another.
    parser.add_argument(
        "--slug",
        choices=RUN_SLUGS,
        default=DEFAULT_SLUG,
        help=f"manifest slug of the run, runs/<slug>/ (default {DEFAULT_SLUG})",
    )
    parser.add_argument("--fields", help="field agents, comma-separated; default random,greedy")
    # Net against net: a second run's checkpoint plays every field seat. Both flags or neither.
    parser.add_argument("--field-run", help="run whose checkpoint is the field")
    parser.add_argument("--field-checkpoint", type=int, help="that checkpoint's updates done")
    # A generalist is scored against a specialist net, which sits under another slug.
    parser.add_argument(
        "--field-slug", choices=RUN_SLUGS, help="the slug --field-run is under; default --slug's"
    )
    # A mixed table (MIXED_TABLES): one agent per field seat; "styles" needs --field-run's net.
    parser.add_argument("--mixed-table", choices=sorted(MIXED_TABLES), help="mixed table (stage 5)")
    parser.add_argument(
        "--players", type=int, choices=sorted(CONFIGS),
        help="players at the table; default the run's own config",
    )
    parser.add_argument("--deals", type=int, default=1000, help="deals per (checkpoint, field)")
    parser.add_argument("--seed", type=int, default=22, help=f"dev seed, ≥ {DEV_SEED_MIN}")
    parser.add_argument("--checkpoints", help="updates-done numbers, e.g. 0,3125; default all")
    parser.add_argument("--device", help="torch device, e.g. cuda: play many games side by side")
    parser.add_argument("--workers", type=int, help="processes; default the usable cores")
    parser.add_argument(
        "--worker-gpu-gib", type=float, default=DEFAULT_WORKER_GPU_GIB,
        help=f"most GPU memory per process, in GiB (default {DEFAULT_WORKER_GPU_GIB})",
    )
    parser.add_argument(
        "--confirm", action="store_true",
        help="the pre-registered M4 confirm: sealed deals, test seed, final checkpoint only",
    )
    args = parser.parse_args()

    # The pre-registered confirm is 4p1d, so --players there could only open sealed deals that are
    # still unused.
    if args.players is not None and args.confirm:
        raise SystemExit("--players does not go with --confirm: the confirm plays the run's "
                         "own config")

    # select_deals refuses a wrong seed too, but inside a worker, after the pool has started.
    if args.confirm:
        check_confirm_arguments(args)
    elif args.seed < DEV_SEED_MIN:
        raise SystemExit(f"dev seeds are ≥ {DEV_SEED_MIN}; 0–2 are test seeds, got {args.seed}")

    # A net field is its own evaluation: mixing it with field agents would put two kinds of
    # result in one file.
    if (args.field_run is None) != (args.field_checkpoint is None):
        raise SystemExit("--field-run and --field-checkpoint go together")
    if args.field_slug is not None and args.field_run is None:
        raise SystemExit("--field-slug needs --field-run")
    # Checked here as well as in the worker, so a wrong command stops before the pool starts.
    if args.mixed_table is not None:
        table_has_net = MIXED_TABLE_NET in MIXED_TABLES[args.mixed_table]
        if table_has_net != (args.field_run is not None):
            raise SystemExit(f"--mixed-table {args.mixed_table} needs --field-run if and only if "
                             "it has a net seat")
        if args.fields is not None:
            raise SystemExit("--fields and --mixed-table are separate evaluations; give one")
        # A run seated at its own table would play copies of itself, which the other runs scored
        # on that table do not: its score would not compare (review 2026-11-30). A table in
        # TABLES_WITH_EARLIER_SELF allows it when --checkpoints leaves out the seated checkpoint.
        for seat in MIXED_TABLES[args.mixed_table]:
            if isinstance(seat, str) or seat[0] != args.run:
                continue
            earlier_self_only = False
            if args.mixed_table in TABLES_WITH_EARLIER_SELF and args.checkpoints is not None:
                earlier_self_only = str(seat[1]) not in args.checkpoints.split(",")
            if not earlier_self_only:
                raise SystemExit(f"--mixed-table {args.mixed_table} seats {args.run} itself; "
                                 "score a run that is not one of the table's nets")
        # A missing listed net stops the run here, before the workers start.
        listed_net_checkpoints(args.mixed_table)
    field_checkpoint = None
    if args.field_run is not None:
        if args.fields is not None:
            raise SystemExit("--fields and --field-run are separate evaluations; give one")
        field_slug = args.slug
        if args.field_slug is not None:
            field_slug = args.field_slug
        field_dir = slug_runs_dir(field_slug) / args.field_run
        field_path = field_dir / f"checkpoint_{args.field_checkpoint:06d}.pt"
        if not field_path.exists():
            raise SystemExit(f"{field_path} not found")
        with open(field_dir / "config.json") as file:
            field_config = json.load(file)
        field_checkpoint = (str(field_path), field_config)
        if args.mixed_table is not None:
            field_names = [MIXED_PREFIX + args.mixed_table]
        else:
            field_names = ["net"]
    elif args.mixed_table is not None:
        field_names = [MIXED_PREFIX + args.mixed_table]
    elif args.fields is None:
        field_names = ["random", "greedy"]
    else:
        field_names = args.fields.split(",")
        for field_name in field_names:
            if field_name not in AGENTS:
                raise SystemExit(f"unknown field {field_name!r}; choose from {sorted(AGENTS)}")

    run_dir = slug_runs_dir(args.slug) / args.run
    config_path = run_dir / "config.json"
    if not config_path.exists():
        raise SystemExit(f"{config_path} not found: not a training run's directory")
    with open(config_path) as file:
        run_config = json.load(file)

    # Side by side, every net is given only what it can see at the table. One net in every field
    # seat (--field-run without --mixed-table) was not built.
    if args.device is not None:
        one_net_field = args.field_run is not None and args.mixed_table is None
        if args.confirm or one_net_field:
            raise SystemExit("--device scores on dev deals, against bots or at a mixed table")
        if len(oracle_ranks_of(run_config)) > 0 or run_config.get("head") == HEAD_MATCH:
            raise SystemExit("--device does not score oracle-input or match nets")

    # The table size to score on: the run's own config unless --players names another.
    if args.players is None:
        num_players = run_config["players"]
    else:
        num_players = args.players

    # checkpoint_<updates done>.pt, zero-padded, so sorting the names sorts by updates done.
    updates_by_path = {}
    for path in sorted(run_dir.glob("checkpoint_*.pt")):
        updates_by_path[path] = int(path.stem.split("_")[1])

    if args.checkpoints is not None:
        wanted = set()
        for part in args.checkpoints.split(","):
            wanted.add(int(part))
        missing = wanted - set(updates_by_path.values())
        if missing:
            raise SystemExit(f"{run_dir} has no checkpoint at updates {sorted(missing)}")
        chosen = {}
        for path, updates in updates_by_path.items():
            if updates in wanted:
                chosen[path] = updates
        updates_by_path = chosen
    if len(updates_by_path) == 0:
        raise SystemExit(f"{run_dir} holds no checkpoint_*.pt")
    if args.confirm:
        updates_by_path = final_checkpoint_only(updates_by_path, run_config, run_dir)

    # One task per (checkpoint, field), checkpoints in training order.
    tasks = []
    for path in updates_by_path:
        for field_name in field_names:
            tasks.append(
                (
                    str(path),
                    field_name,
                    num_players,
                    args.deals,
                    args.seed,
                    run_config,
                    field_checkpoint,
                    args.confirm,
                )
            )

    # sched_getaffinity (Linux only) counts the cores this process may use, which on a shared
    # machine can be fewer than the machine has.
    workers = args.workers
    if workers is None:
        if hasattr(os, "sched_getaffinity"):
            workers = len(os.sched_getaffinity(0))
        else:
            workers = os.cpu_count()
    workers = min(workers, len(tasks))

    # "spawn", as in train: each worker is a fresh Python process, so none inherits torch's
    # threads. map returns the results in task order, whichever task finishes first.
    start = time.perf_counter()
    context = torch.multiprocessing.get_context("spawn")
    score_one = functools.partial(
        evaluate_checkpoint, device=args.device, worker_gpu_gib=args.worker_gpu_gib
    )
    with context.Pool(workers) as pool:
        results = pool.map(score_one, tasks)
    total_seconds = time.perf_counter() - start

    # The deal source is in every file name, so a sealed result never replaces a dev one.
    if args.confirm:
        source = "sealed"
    else:
        source = "dev"
    name = f"{args.run}_eval_{source}_n{args.deals}_seed{args.seed}"
    # The config scored on is in the name whenever --players is given. Without the flag the name
    # is unchanged, so earlier result files are still found.
    if args.players is not None:
        name += f"_on-{config_name(num_players)}"
    # A net-against-net result gets its own name, so it cannot replace the curve against agents.
    # A mixed table's result names its table, so two tables never share a file.
    if args.mixed_table is not None:
        name += "_" + MIXED_PREFIX + args.mixed_table
    if field_checkpoint is not None:
        name += f"_vs_{args.field_run}_ckpt{args.field_checkpoint}"
    # A partial curve gets its own name, so it cannot replace the full one.
    if args.checkpoints is not None:
        name += checkpoint_name_suffix(list(updates_by_path.values()))
    out_dir = run_results_dir(RESULTS_ROOT / args.slug, args.run)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / (name + ".csv"), "w", newline="") as curve_file:
        with open(out_dir / (name + "_deals.csv"), "w", newline="") as deals_file:
            curve = csv.writer(curve_file)
            deals = csv.writer(deals_file)
            curve.writerow(
                ["checkpoint", "samples", "field", "mean", "ci_low", "ci_high",
                 "standard_deviation", "seconds"]
            )
            deals.writerow(["checkpoint", "field", "deal_index", "difference"])
            for task, result in zip(tasks, results):
                updates = updates_by_path[Path(task[0])]
                # Training samples the checkpoint has seen: the curve's x-axis.
                samples = updates * run_config["samples_per_update"]
                curve.writerow(
                    [updates, samples, result["field"], result["mean"], result["ci_low"],
                     result["ci_high"], result["standard_deviation"], result["seconds"]]
                )
                for deal_index, difference in enumerate(result["differences"]):
                    deals.writerow([updates, result["field"], deal_index, difference])
                print(
                    f"{samples:>12,} samples vs {result['field']}: mean {result['mean']:+.4f}, "
                    f"95% CI [{result['ci_low']:+.4f}, {result['ci_high']:+.4f}]"
                )

    commit, uncommitted_changes = git_state()
    summary = {
        "run": args.run,
        "fields": field_names,
        "players": num_players,
        "deals": args.deals,
        "seed": args.seed,
        "source": source,
        "confirm": args.confirm,
        "test_seats": list(TEST_SEATS),
        "checkpoints": list(updates_by_path.values()),
        "workers": workers,
        "device": args.device,
        "total_seconds": round(total_seconds, 2),
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
        # The commit the training run recorded: the code that made the checkpoints.
        "run_git_commit": run_config["git_commit"],
        "run_uncommitted_changes": run_config["uncommitted_changes"],
    }
    if field_checkpoint is not None:
        summary["field_run"] = args.field_run
        summary["field_slug"] = field_slug
        summary["field_checkpoint"] = args.field_checkpoint
        summary["field_run_git_commit"] = field_checkpoint[1]["git_commit"]
    with open(out_dir / (name + ".json"), "w") as file:
        json.dump(summary, file, indent=2)
    print(f"{name}: {len(tasks)} evaluations in {total_seconds:.1f} s on {workers} workers")


if __name__ == "__main__":
    main()
