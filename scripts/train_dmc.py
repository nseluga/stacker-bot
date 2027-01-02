"""
Trains the M3 control Q-net by Deep Monte-Carlo self-play on 4p1d (architecture plan §6; stage
plan specialist_explore, stage 3 piece 10).

Starts stacker.dmc.train with --actors actor processes for --updates updates. Exploration runs use
dev seeds ≥ 10 (rule 2). The pre-registered M4 confirm (decision log 2026-12-03) is the one run on
test seeds 0-2: --confirm, slug specialist, from a commit with no uncommitted code changes:
    ... --seed 0 --confirm --slug specialist --width 1024 --lr 3e-4 --optimizer adam ...

Run from the repo root, e.g. 8 actors, 1,000 updates:
    PYTHONPATH=src .venv/bin/python scripts/train_dmc.py --seed 10 --actors 8 --updates 1000
On a machine with a GPU, the learner on it and 4 CPU threads left to the learner:
    ... --device cuda --learner-threads 4
The label-shuffle control (stage 4, spec part 13), the same run with the returns shuffled:
    ... --shuffle-returns
An exploration arm (stage 5, spec parts 16-17): any of --width, --layers, --history-hidden,
--history-window, --lr, --epsilon, --optimizer, each defaulting to the control, plus --arm, a tag for the run:
    ... --width 256 --lr 3e-4 --arm width256-lr3e-4 --base-run <the base run's name>
A generalist run (stage plan generalist_explore): each hand's config is drawn from all six:
    ... --players mixed --slug generalist_explore
The transformer (stage plan generalist_explore, section 3): --net transformer trains it in place of
the MLP and turns on the settings its arms start from (TRANSFORMER_START_SETTINGS), each replaced by
its own flag. --layers and --history-hidden are the MLP's, so they are refused:
    ... --net transformer --players mixed --slug generalist_explore
    ... --net transformer --num-layers 8 --lr 3e-4 --arm l8-lr3e-4 --base-run <the base run's name>
A transformer arm that trains on: the net and the training settings are the earlier run's, and only
the warmup is not repeated, so --ramp-updates 0 says so to the base check:
    ... --start-from <the arm's ckpt> --continue-optimizer --ramp-updates 0 --arm <tag>
        --base-run <the arm's run>
The classifier head (set 9, spec part 18): the net predicts the chance of each placement and
learns from smoothed placement labels instead of the score itself:
    ... --head classifier --arm head-classifier --base-run <the base run's name>
Sample reuse (set 12): after each fresh batch, one extra update on a batch drawn from the last
1M samples trained on (--reuse-pool-samples changes the pool's size):
    ... --reuse-updates 1 --arm reuse1 --base-run <the base run's name>
The fast actor (design C, decision log 2026-11-25): each actor plays many hands at once on its
own net on a GPU, refreshed from the learner every update:
    ... --fast-actor --actors 16 --actor-hands 64 --actor-devices cuda:0,cuda:1 --device cuda:0
The heuristic chair (set 8): one random seat of every hand is played by the heuristic, and that
seat's decisions are not trained on; today's actor only, so it is refused with --fast-actor:
    ... --heuristic-chair --arm heuristic-chair --base-run <the base run's name>
An oracle-input arm (stage plan specialist_levers, stage 2c): every seat also sees the true
owners of one rank group's unseen cards (2s, ak, low or all); plain self-play only:
    ... --oracle-group all --arm oracle-all --base-run <the base run's name>
--base-slug names the base run's folder when it is not --slug's own, e.g. a generalist arm whose
base is a specialist run.
An arm needs --base-run: before anything is made, its config is compared with the base run's
config.json, and the run is refused if a setting differs that no flag on the command line
named (check_against_base).
A best response (stage plan specialist, stage 2): a net trained in one seat of every hand
against three seats of a frozen policy, starting from a checkpoint's weights. --best-response-of
names the frozen policy (heuristic, random, greedy, or a checkpoint path); --start-from names the
checkpoint the net starts from. The net's sizes, window and head come from that checkpoint's
config.json, so the net flags are refused with it; today's actor only, so --fast-actor is too:
    ... --best-response-of <ckpt> --start-from <ckpt> --optimizer adam --lr 3e-4 --epsilon 0.01
A best response that carries on from an earlier one's checkpoint also takes --continue-optimizer,
which loads the optimizer's memory saved beside that checkpoint. It needs a new --seed, because the
earlier run's seed would replay its deals:
    ... --best-response-of <ckpt> --start-from <the earlier run's ckpt> --continue-optimizer
Self-play that carries on from a saved net (stage plan specialist_arms, step 2): --start-from
without --best-response-of. It needs --arm, so a best response with its --best-response-of
forgotten is refused. --ramp-updates grows the learning rate from 10% to full over that many
updates, because the optimizer starts with no memory of the earlier run:
    ... --start-from <ckpt> --ramp-updates 750 --arm exit-control --base-run <the start net's run>
The ExIt arm is the same run plus --exit-arm, which also trains on the other top moves of some
close late choices. Its base run is its control, and it is refused unless every setting but
ExIt's own and those in PAIR_FREE_KEYS matches, named by a flag or not:
    ... --start-from <ckpt> --ramp-updates 750 --exit-arm --arm exit --base-run <the control>
A match arm (stage plan specialist_arms, step 3): --match-blend gives the weights of points, Elo
and win in the value that moves are picked by. The net sees the match scores, and the actors play
whole matches. --win-loss-weight sets how much the win error counts in the loss (1 if not given).
It is checked against its control the way the ExIt arm is:
    ... --start-from <plain ckpt> --ramp-updates 750 --match-blend 1/2 0 1/2 --arm match-b
        --base-run <the control>
A run for another milestone names its slug (default specialist_explore, M3); an M4 run:
    ... --slug specialist
Output, under runs/<slug>/<run-name>/ (gitignored):
    config.json   arguments, loop settings, machine, git commit; written before training starts
    log.jsonl     one line per update: samples so far, loss, the variance of the batch's
                  returns, gradient norm, wait and learner seconds, samples/s
    checkpoint_<updates done>.pt   the learner's weights (the net's state_dict, held on the CPU);
                  checkpoint_000000.pt is the net before any update: random weights,
                  or the --start-from weights
The default run name is <config>_dmc_<machine>_a<actors>_u<updates>_seed<seed>, with _shuffled
at the end for the label-shuffle control, _transformer for a transformer, _fast for a fast-actor
run, _br for a best response and _<arm> at the end of an arm. A name given with
--run-name is used as it is.
"""

import argparse
import json
import os
import platform
import re
import socket
import sys
from fractions import Fraction
from pathlib import Path

import torch
from evaluate_agents import DEV_SEED_MIN, REPO_ROOT, TEST_SEEDS, git_state

from stacker.dmc import (
    ADAM_BETAS,
    ADAM_EPS,
    CHECKPOINT_EVERY_UPDATES,
    CONTROL_OPTIMIZER,
    CONTROL_REUSE_UPDATES,
    EPSILON,
    EXIT_CLOSE_GAP,
    EXIT_MAX_UNSEEN,
    EXIT_PLAY_OUT_CHANCE,
    EXIT_TOP_MOVES,
    FAST_ACTOR_HANDS,
    FIXED_POLICY_HEURISTIC,
    FIXED_POLICY_GREEDY,
    FIXED_POLICY_RANDOM,
    LEARNING_RATE,
    MAX_GRAD_NORM,
    NET_MLP,
    NET_TRANSFORMER,
    NO_WEIGHT_DECAY,
    NUM_PLAYERS,
    QUEUE_MAX_HANDS,
    RAMP_START_SHARE,
    RMSPROP_ALPHA,
    RMSPROP_EPS,
    RMSPROP_MOMENTUM,
    REUSE_POOL_SAMPLES,
    SAMPLES_PER_UPDATE,
    TRANSFORMER_SHAPE_KEYS,
    net_config_of,
    optimizer_file_of,
    train,
)
from stacker.encode import HISTORY_WINDOW
from stacker.net import (
    DEFAULT_HIDDEN_LAYERS,
    DEFAULT_HISTORY_HIDDEN,
    DEFAULT_MLP_WIDTH,
    DEFAULT_WIN_LOSS_WEIGHT,
    HEAD_CLASSIFIER,
    HEAD_MATCH,
    HEAD_MSE,
    MATCH_OUTPUTS,
)
from stacker.oracle import ORACLE_GROUPS, oracle_ranks_of
from stacker.sealed import config_name
from stacker.transformer_net import (
    DEFAULT_FEED_FORWARD_WIDTH,
    DEFAULT_NUM_HEADS,
    DEFAULT_NUM_LAYERS,
    DEFAULT_Q_HEAD_WIDTH,
    DEFAULT_WIDTH,
)

# Every training run lives under its milestone's slug (manifest: runs/<slug>/<run-name>/).
RUNS_ROOT = REPO_ROOT / "runs"
# The manifest slugs that hold DMC training runs: M3 exploration, the M4 specialist and the M6
# generalist arms. --slug refuses any other name, so a typo stops the run instead of starting a
# stray folder.
RUN_SLUGS = ("specialist_explore", "specialist", "generalist_explore")
DEFAULT_SLUG = "specialist_explore"
# The one slug a confirm run may use: M4, the pre-registered specialist.
CONFIRM_SLUG = "specialist"
# M3's runs: plot_arms and the mixed tables' listed nets are M3 runs and are read from here.
RUNS_DIR = RUNS_ROOT / DEFAULT_SLUG
# An arm tag goes into a directory name: lowercase letters, digits and dashes only.
ARM_TAG_PATTERN = r"[a-z0-9-]+"
# The optimizers build_optimizer knows; argparse refuses any other name before anything starts.
OPTIMIZER_CHOICES = ("rmsprop", "adam", "adamw")
# What --net transformer turns on, by flag name: the settings the transformer's arms start from
# (decision log 2026-12-07, M6 transformer, and 2026-12-30, starting sizes and weight decay and
# gradient accumulation, and 2026-12-31, 16-bit blocks).
TRANSFORMER_START_SETTINGS = {
    "width": DEFAULT_WIDTH,
    "num_layers": DEFAULT_NUM_LAYERS,
    "num_heads": DEFAULT_NUM_HEADS,
    "feed_forward_width": DEFAULT_FEED_FORWARD_WIDTH,
    "q_head_width": DEFAULT_Q_HEAD_WIDTH,
    "lr": 1e-4,
    "optimizer": "adamw",
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "ramp_updates": 1000,
    "samples_per_backward": 400,
    "half_precision_blocks": True,
    "move_attention": False,
}
# The config.json keys in which every transformer run differs from an MLP run. When the base run is
# an MLP, --net names them all; when it is a transformer too, only typed flags may differ.
TRANSFORMER_KEYS = (
    "net",
    "hidden_layers",
    "history_hidden",
    "learning_rate",
    "optimizer",
    "weight_decay",
    "max_grad_norm",
    "ramp_updates",
    "ramp_start_share",
    "samples_per_backward",
    "half_precision_blocks",
    "move_attention",
) + TRANSFORMER_SHAPE_KEYS
# config.json keys that describe the machine and the code version, not the experiment. They may
# differ from the base run's without being named (decision: Nate, 2026-11-22, piece 3b).
BOOKKEEPING_KEYS = (
    "machine",
    "cpu_count",
    "usable_cpus",
    "gpu_name",
    "learner_threads",
    "python",
    "torch",
    "git_commit",
    "uncommitted_changes",
)
# What --players takes: every hand 4p1d, or each hand's config drawn from all six (a generalist
# run).
PLAYERS_SPECIALIST = config_name(NUM_PLAYERS)
PLAYERS_MIXED = "mixed"
# Where fast actors play when --actor-devices is not given.
DEFAULT_ACTOR_DEVICES = "cpu"
# The config.json keys a fast-actor run adds. Writing --fast-actor names all three for the base
# run check, so the defaults of the other two are not refused as unnamed differences.
FAST_ACTOR_KEYS = ("fast_actor", "actor_hands", "actor_devices")
# The config.json keys that may differ between an ExIt or match arm and its control, besides the
# arm's own. updates: one of the two may train longer, and they are compared at equal rows or equal
# hours. device: which GPU the learner is on, so the two can run side by side. base_slug only says
# which folder the base run is in.
PAIR_FREE_KEYS = ("arm", "base_run", "base_slug", "updates", "device")
# The flags that set the net's shape. A run with --start-from takes its shape from that net's
# run, so naming one of these with it is refused: the run would mix two shapes.
NET_SHAPE_FLAGS = (
    "--net",
    "--width",
    "--layers",
    "--history-hidden",
    "--history-window",
    "--head",
    "--num-layers",
    "--num-heads",
    "--feed-forward-width",
    "--q-head-width",
    "--move-attention",
)
# The shape flags that only the MLP has: its hidden layers and its LSTM.
MLP_ONLY_FLAGS = ("--layers", "--history-hidden")
# The frozen policies --best-response-of takes by name; any other value is a checkpoint path.
NAMED_FIXED_POLICIES = (FIXED_POLICY_HEURISTIC, FIXED_POLICY_RANDOM, FIXED_POLICY_GREEDY)

# The flags whose config.json key is not the flag's own name; every other flag's key is its
# argparse name (--samples-per-update -> samples_per_update).
CONFIG_KEY_OF_FLAG = {
    "layers": "hidden_layers",
    "lr": "learning_rate",
    "oracle_group": "oracle_ranks",
}


def slug_runs_dir(slug):
    """The folder holding every training run of one manifest slug: runs/<slug>/."""
    return RUNS_ROOT / slug


def check_against_base(config, base_config, named_keys):
    """
    Refuses an arm whose settings differ from its base run's in a key it did not name (stage
    plan, stage 5 check "config").
    config: the new run's config dict, as it will be written to config.json.
    base_config: the base run's config.json, loaded.
    named_keys: set of config keys whose flags are on the command line.
    Returns None when every differing key, bookkeeping aside, is named.
    Raises SystemExit naming each key that differs and was not named, with both values.
    A key that only one of the two configs has counts as differing (its value there is None).
    """
    all_keys = set(config) | set(base_config)
    unnamed = []
    for key in sorted(all_keys):
        if key in BOOKKEEPING_KEYS or key in named_keys:
            continue
        if config.get(key) != base_config.get(key):
            unnamed.append(f"{key}: base {base_config.get(key)!r}, this run {config.get(key)!r}")
    if unnamed:
        raise SystemExit(
            "differs from the base run without a flag naming it: " + "; ".join(unnamed)
        )


def refuse_flags(flags, reason):
    """
    Stops the run if one of the flags is on the command line, even at its default value.
    flags: flag names, e.g. ("--width",). reason: str, the end of the message.
    """
    for word in sys.argv[1:]:
        for flag in flags:
            if word == flag or word.startswith(flag + "="):
                raise SystemExit(f"{flag}: {reason}")


def read_start_config(start_from):
    """The config.json, loaded, of the run that saved the --start-from checkpoint."""
    start_config_path = Path(start_from).parent / "config.json"
    if not start_config_path.exists():
        raise SystemExit(f"--start-from {start_from}: no {start_config_path}")
    with open(start_config_path) as file:
        return json.load(file)


def transformer_flag_defaults(net_kind, start_config):
    """
    The flag defaults that a transformer run has in place of the MLP's.
    net_kind: the value of --net. start_config: the --start-from run's config, or None.
    Returns a dict from flag name to value, {} for an MLP run. A new transformer gets
      TRANSFORMER_START_SETTINGS. One that trains on gets the earlier run's own settings, so an arm
      found at another learning rate goes on at that rate. Its warmup is left out: the steps
      were already grown to full size.
    """
    if start_config is None:
        if net_kind == NET_TRANSFORMER:
            return TRANSFORMER_START_SETTINGS
        else:
            return {}
    if start_config.get("net", NET_MLP) != NET_TRANSFORMER:
        return {}
    defaults = {"net": NET_TRANSFORMER, "history_window": start_config["history_window"]}
    for flag_name in TRANSFORMER_START_SETTINGS:
        if flag_name != "ramp_updates":
            config_key = CONFIG_KEY_OF_FLAG.get(flag_name, flag_name)
            # An arm without weight decay or without parts has no such key.
            defaults[flag_name] = start_config.get(config_key)
    return defaults


def net_settings(args):
    """
    The part of a run's config that says which net it trains, checked before anything starts.
    args: the parsed command line, with a transformer's own defaults if it trains one.
    Returns the config entries. An MLP's have no "net" key, so its config is the same as before
      transformers existed.
    Raises SystemExit for a flag of the other net, and for a transformer on an arm that was built
      on the MLP.
    """
    if args.net == NET_MLP:
        refuse_flags(
            (
                "--num-layers",
                "--num-heads",
                "--feed-forward-width",
                "--q-head-width",
                "--move-attention",
                "--half-precision-blocks",
                "--no-half-precision-blocks",
            ),
            f"needs --net {NET_TRANSFORMER}",
        )
        return {
            "width": args.width,
            "hidden_layers": args.layers,
            "history_hidden": args.history_hidden,
            "history_window": args.history_window,
        }

    refuse_flags(MLP_ONLY_FLAGS, "only the MLP has it; a transformer has --num-layers")
    if args.head != HEAD_MSE or args.match_blend is not None or args.oracle_group is not None:
        raise SystemExit("a transformer has the mse head and no oracle input")
    if args.heuristic_chair or args.best_response_of is not None or args.exit_arm:
        raise SystemExit("a transformer trains on plain self-play only")
    # Each head reads an equal share of a token's numbers.
    if args.width % args.num_heads != 0:
        raise SystemExit(f"--width {args.width} does not split into {args.num_heads} heads")
    settings = {
        "net": NET_TRANSFORMER,
        "width": args.width,
        "num_layers": args.num_layers,
        "num_heads": args.num_heads,
        "feed_forward_width": args.feed_forward_width,
        "q_head_width": args.q_head_width,
        "history_window": args.history_window,
    }
    # Only a net with the part has the key, so other configs still match the runs made before it.
    if args.move_attention:
        settings["move_attention"] = True
    return settings


def fast_actor_settings(args):
    """
    The fast-actor part of a run's config, and the config keys it names for check_against_base.
    args: the parsed command line, with fast_actor (bool), actor_hands (int or None) and
      actor_devices (a comma-separated str, or None) from --fast-actor, --actor-hands and
      --actor-devices.
    Returns (config_entries, named_keys). A run without --fast-actor gets ({}, set()): its
      config has none of the keys, so it matches a base run made before the fast actor existed.
      A fast run gets all three keys, actor_devices as a list, and all three named.
    Raises SystemExit when --actor-hands or --actor-devices is given without --fast-actor:
      train would ignore them, and the run would not be the one asked for.
    """
    if not args.fast_actor:
        if args.actor_hands is not None or args.actor_devices is not None:
            raise SystemExit("--actor-hands and --actor-devices need --fast-actor")
        return {}, set()

    actor_hands = args.actor_hands
    if actor_hands is None:
        actor_hands = FAST_ACTOR_HANDS
    actor_devices = args.actor_devices
    if actor_devices is None:
        actor_devices = DEFAULT_ACTOR_DEVICES
    config_entries = {
        "fast_actor": True,
        "actor_hands": actor_hands,
        "actor_devices": actor_devices.split(","),
    }
    return config_entries, set(FAST_ACTOR_KEYS)


def fast_actor_settings_use_cuda(fast_entries):
    """True when a fast run's actor devices include a GPU."""
    for device_name in fast_entries.get("actor_devices", []):
        if device_name.startswith("cuda"):
            return True
    return False


def match_settings(args):
    """
    The match part of a run's config, checked before anything starts.
    args: the parsed command line. match_blend is a list of three Fractions (points, Elo, win) or
      None, and win_loss_weight a float or None, from --match-blend and --win-loss-weight. head is
      the head of the net the run starts from, or --head.
    Returns the config entries: {} for a run without --match-blend, so its config is the same as
      before match arms existed; else the match head, the blend and the win weight.
    Raises SystemExit for settings that would give another run than the one asked for.
    """
    if args.match_blend is None:
        # Without a match net there is no win error to weigh, so train would ignore the weight.
        if args.win_loss_weight is not None:
            raise SystemExit("--win-loss-weight needs --match-blend")
        return {}

    # An arm tag needs --base-run, and naming the control is what sets off the check against it.
    if args.arm is None:
        raise SystemExit("--match-blend needs --arm")
    if args.fast_actor or args.heuristic_chair or args.best_response_of is not None:
        raise SystemExit("--match-blend runs on plain self-play only")
    if args.exit_arm or args.oracle_group is not None:
        raise SystemExit("--match-blend, --exit-arm and --oracle-group are separate arms")
    if args.head != HEAD_MSE:
        raise SystemExit(f"--match-blend starts from a plain net, not one with head {args.head!r}")

    # Fractions add up exactly: 1/3 three times is 1, with no rounding to allow for.
    for blend_weight in args.match_blend:
        if blend_weight < 0:
            raise SystemExit(f"--match-blend: {blend_weight} is negative")
    if sum(args.match_blend) != 1:
        raise SystemExit(f"--match-blend must add up to 1, got {sum(args.match_blend)}")

    win_loss_weight = args.win_loss_weight
    if win_loss_weight is None:
        win_loss_weight = DEFAULT_WIN_LOSS_WEIGHT
    # At 0 or below the win output would not learn, or would learn to be wrong.
    if win_loss_weight <= 0:
        raise SystemExit(f"--win-loss-weight must be above 0, got {win_loss_weight}")

    # JSON has no fractions, so the blend is stored as floats.
    blend_numbers = []
    for blend_weight in args.match_blend:
        blend_numbers.append(float(blend_weight))
    return {
        "head": HEAD_MATCH,
        "match_blend": blend_numbers,
        "win_loss_weight": win_loss_weight,
    }


def main():
    """Parses the command line, writes the run's config.json, trains, prints a summary line."""
    # allow_abbrev=False: argparse would otherwise take "--wid" as --width, and a shortened
    # flag would get past the checks below that look for flags by their full name.
    parser = argparse.ArgumentParser(
        description="Deep Monte-Carlo self-play training on 4p1d or on all six configs.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--seed", type=int, required=True, help=f"dev: ≥ {DEV_SEED_MIN}; confirm: {TEST_SEEDS}"
    )
    parser.add_argument(
        "--confirm", action="store_true", help="the pre-registered confirm run on a test seed"
    )
    parser.add_argument("--actors", type=int, required=True, help="actor processes")
    parser.add_argument(
        "--players",
        choices=(PLAYERS_SPECIALIST, PLAYERS_MIXED),
        default=PLAYERS_SPECIALIST,
        help=f"{PLAYERS_MIXED}: each hand's config is drawn from all six (default"
        f" {PLAYERS_SPECIALIST})",
    )
    parser.add_argument("--updates", type=int, required=True, help="learner updates")
    parser.add_argument("--samples-per-update", type=int, default=SAMPLES_PER_UPDATE)
    parser.add_argument("--checkpoint-every", type=int, default=CHECKPOINT_EVERY_UPDATES)
    parser.add_argument("--run-name", help="directory name under runs/<slug>/")
    parser.add_argument("--device", default="cpu", help="where the learner runs: cpu, cuda, cuda:1")
    parser.add_argument("--learner-threads", type=int, help="CPU threads of the learner process")
    parser.add_argument(
        "--shuffle-returns",
        action="store_true",
        help="label-shuffle control: shuffle the returns inside every batch",
    )
    # The arm settings (stage 5). Each default is the control's value.
    parser.add_argument(
        "--net",
        choices=(NET_MLP, NET_TRANSFORMER),
        default=NET_MLP,
        help=f"{NET_TRANSFORMER} also turns on its own training settings",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=DEFAULT_MLP_WIDTH,
        help=f"MLP width, or numbers per transformer token (default {DEFAULT_WIDTH})",
    )
    parser.add_argument(
        "--layers", type=int, default=DEFAULT_HIDDEN_LAYERS, help="hidden MLP layers"
    )
    # The transformer's own sizes: set by TRANSFORMER_START_SETTINGS when it is the net.
    parser.add_argument("--num-layers", type=int, help="transformer blocks")
    parser.add_argument("--num-heads", type=int, help="attention heads per block")
    parser.add_argument("--feed-forward-width", type=int, help="width of a block's feed-forward")
    parser.add_argument("--q-head-width", type=int, help="width of the transformer's Q head")
    parser.add_argument(
        "--move-attention", action="store_true",
        help="each legal move also reads all the transformer's tokens by itself",
    )
    parser.add_argument(
        "--history-hidden", type=int, default=DEFAULT_HISTORY_HIDDEN, help="LSTM summary size"
    )
    parser.add_argument(
        "--history-window",
        type=int,
        default=HISTORY_WINDOW,
        help="moves of history the net reads; 0 = none",
    )
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="learning rate")
    parser.add_argument(
        "--epsilon", type=float, default=EPSILON, help="actors' random-action probability"
    )
    parser.add_argument("--optimizer", choices=OPTIMIZER_CHOICES, default=CONTROL_OPTIMIZER)
    parser.add_argument("--weight-decay", type=float, help="adamw only, and required with it")
    parser.add_argument(
        "--max-grad-norm", type=float, default=MAX_GRAD_NORM, help="cap on the gradient's length"
    )
    parser.add_argument(
        "--samples-per-backward",
        type=int,
        help="samples through the net at once, to save memory (default: the whole batch)",
    )
    parser.add_argument(
        "--half-precision-blocks",
        action=argparse.BooleanOptionalAction,
        help="the learner runs a transformer's blocks in 16-bit numbers, which is faster",
    )
    parser.add_argument(
        "--head", choices=(HEAD_MSE, HEAD_CLASSIFIER), default=HEAD_MSE, help="net output head"
    )
    # The fast actor. The two settings default to None so a value given without --fast-actor
    # can be told apart from no value (fast_actor_settings).
    parser.add_argument(
        "--fast-actor", action="store_true", help="design C actors: own net, many hands"
    )
    parser.add_argument(
        "--actor-hands", type=int, help=f"hands per fast actor (default {FAST_ACTOR_HANDS})"
    )
    parser.add_argument(
        "--actor-devices",
        help=f"fast actors' devices, comma-separated (default {DEFAULT_ACTOR_DEVICES})",
    )
    parser.add_argument(
        "--heuristic-chair",
        action="store_true",
        help="one random seat per hand played by the heuristic (set 8)",
    )
    # The pool size defaults to None so a size given without --reuse-updates can be told apart
    # from no size, and refused.
    parser.add_argument(
        "--reuse-updates",
        type=int,
        default=CONTROL_REUSE_UPDATES,
        help="extra updates per fresh batch on samples drawn from the reuse pool (set 12)",
    )
    parser.add_argument(
        "--reuse-pool-samples",
        type=int,
        help=f"samples the reuse pool holds (default {REUSE_POOL_SAMPLES})",
    )
    parser.add_argument(
        "--best-response-of",
        help="frozen policy of the other three seats: heuristic, random, greedy or a checkpoint"
        " path",
    )
    parser.add_argument(
        "--start-from",
        help="checkpoint the net starts from, for a best response or for more self-play (needs"
        " --arm); sets the net's shape",
    )
    parser.add_argument(
        "--continue-optimizer",
        action="store_true",
        help="also load the optimizer's memory saved beside --start-from (use a new --seed)",
    )
    parser.add_argument(
        "--ramp-updates",
        type=int,
        default=0,
        help="updates over which the learning rate climbs to its full value (0 = no ramp)",
    )
    parser.add_argument(
        "--exit-arm",
        action="store_true",
        help="ExIt arm: also train on the other top moves of some close late choices",
    )
    # Fraction reads "1/2", "0.5" and "0" alike. The weight defaults to None so that one given
    # without --match-blend can be told apart from no weight, and refused (match_settings).
    parser.add_argument(
        "--match-blend",
        type=Fraction,
        nargs=MATCH_OUTPUTS,
        metavar=("POINTS", "ELO", "WIN"),
        help="match arm: the three weights moves are picked by, adding up to 1, e.g. 1/2 0 1/2",
    )
    parser.add_argument(
        "--win-loss-weight",
        type=float,
        help=f"match arm: how much the win error counts (default {DEFAULT_WIN_LOSS_WEIGHT:g})",
    )
    parser.add_argument(
        "--oracle-group",
        choices=list(ORACLE_GROUPS),
        help="oracle-input arm: every seat also sees the true owners of this rank group's"
        " unseen cards (decision log 2026-12-10)",
    )
    parser.add_argument("--arm", help="arm tag, added to the run name: a-z, 0-9 and -")
    parser.add_argument(
        "--base-run", help="the run this arm is compared with, a name under runs/<slug>/"
    )
    # A generalist arm starts from a specialist net, so its base run sits under another slug.
    parser.add_argument(
        "--base-slug", choices=RUN_SLUGS, help="the slug --base-run is under; default --slug's"
    )
    parser.add_argument(
        "--slug",
        choices=RUN_SLUGS,
        default=DEFAULT_SLUG,
        help=f"manifest slug the run belongs to, runs/<slug>/ (default {DEFAULT_SLUG})",
    )
    args = parser.parse_args()

    # Which net a run trains is known only once its flags, or its start net's config, are read. A
    # transformer has other defaults, so its command line is then read again on top of them.
    start_config = None
    if args.start_from is not None:
        start_config = read_start_config(args.start_from)
    transformer_defaults = transformer_flag_defaults(args.net, start_config)
    if len(transformer_defaults) > 0:
        parser.set_defaults(**transformer_defaults)
        args = parser.parse_args()

    # Rule 2: seeds 0-2 are test seeds, used only in the pre-registered confirm. A confirm run
    # must name one, sit under the M4 slug, and start from committed code, so the commit recorded
    # in config.json is exactly the code that trained it. Every other run is exploration.
    if args.confirm:
        if args.seed not in TEST_SEEDS:
            raise SystemExit(f"a confirm run uses a test seed {TEST_SEEDS}, got {args.seed}")
        if args.slug != CONFIRM_SLUG:
            raise SystemExit(f"a confirm run belongs to --slug {CONFIRM_SLUG}, got {args.slug}")
        commit, uncommitted_changes = git_state()
        if uncommitted_changes:
            raise SystemExit(f"a confirm run needs committed code; {commit[:8]} has changes")
    else:
        if args.seed < DEV_SEED_MIN:
            raise SystemExit(
                f"dev runs use seeds ≥ {DEV_SEED_MIN}; 0–2 are test seeds, got {args.seed}"
            )

    # The tag becomes part of a directory name, so anything but plain characters is refused.
    if args.arm is not None and re.fullmatch(ARM_TAG_PATTERN, args.arm) is None:
        raise SystemExit(f"--arm takes a-z, 0-9 and - only, got {args.arm!r}")
    if args.arm is not None and args.base_run is None:
        raise SystemExit("--arm needs --base-run: the run its config is checked against")
    if args.base_slug is not None and args.base_run is None:
        raise SystemExit("--base-slug needs --base-run")

    # Checked here, before the run's directory is made, so a wrong device leaves nothing behind.
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(f"--device {args.device}: torch finds no CUDA GPU on this machine")
    fast_entries, fast_named_keys = fast_actor_settings(args)
    # train refuses this pair too, but only after the run's directory and config exist.
    # train would ignore a pool size with no extra updates, and the run would not be the one asked.
    if args.reuse_pool_samples is not None and args.reuse_updates == 0:
        raise SystemExit("--reuse-pool-samples needs --reuse-updates")
    if args.heuristic_chair and args.fast_actor:
        raise SystemExit("--heuristic-chair runs on today's actor only; drop --fast-actor")
    # A best response attacks a policy it starts from, so it needs a start net.
    if args.best_response_of is not None and args.start_from is None:
        raise SystemExit("--best-response-of needs --start-from")
    # Checked here too, so a checkpoint saved without its optimizer leaves no run folder behind.
    if args.continue_optimizer:
        if args.start_from is None:
            raise SystemExit("--continue-optimizer needs --start-from")
        if not optimizer_file_of(args.start_from).exists():
            raise SystemExit(f"--continue-optimizer: no {optimizer_file_of(args.start_from)}")
    # A start net alone is self-play that carries on from it. A forgotten --best-response-of
    # looks the same, so self-play must say what it is with an arm tag.
    if args.start_from is not None and args.best_response_of is None and args.arm is None:
        raise SystemExit("--start-from without --best-response-of is self-play: name it with --arm")
    # A best response needs seats that play the frozen policy, and the fast actor has none
    # (dmc.train refuses the pair too, but only after the run's directory and config exist).
    if args.best_response_of is not None and args.fast_actor:
        raise SystemExit("--best-response-of runs on today's actor only; drop --fast-actor")
    # A run from a saved net: never with the chair, and the net's shape is read from the start
    # checkpoint's run.
    if args.start_from is not None:
        if args.heuristic_chair:
            raise SystemExit("--start-from and --heuristic-chair are separate arms")
        refuse_flags(NET_SHAPE_FLAGS, "the net's shape comes from --start-from")
        # A transformer's shape is already in args (transformer_flag_defaults).
        if args.net == NET_MLP:
            start_net_config = net_config_of(start_config)
            args.width = start_net_config["width"]
            args.layers = start_net_config["hidden_layers"]
            args.history_hidden = start_net_config["history_hidden"]
            args.history_window = start_net_config["history_window"]
        # The optimizer's saved memory brings its weight decay with it, so a run that carries on
        # cannot change the decay (dmc.train refuses it too).
        if args.continue_optimizer and args.weight_decay != start_config.get("weight_decay"):
            raise SystemExit("--continue-optimizer keeps the earlier run's --weight-decay")
        # Without the saved memory AdamW starts cold, and its first steps at the full learning rate
        # can undo what the net has learned. The warmup is off by default here, so say which it is.
        if args.net == NET_TRANSFORMER and not args.continue_optimizer:
            if args.ramp_updates is None:
                raise SystemExit(
                    "a transformer's --start-from needs --continue-optimizer or --ramp-updates"
                )
        # A config without the key is an mse run.
        args.head = start_config.get("head", HEAD_MSE)
    # Called after the --start-from block, which sets args.head and an MLP's sizes.
    net_entries = net_settings(args)
    if args.optimizer == "adamw" and args.weight_decay is None:
        raise SystemExit("--optimizer adamw needs --weight-decay")
    if args.optimizer != "adamw" and args.weight_decay is not None:
        raise SystemExit("--weight-decay needs --optimizer adamw")
    # A cap of 0 would shrink every gradient to nothing, and the net would never learn.
    if args.max_grad_norm <= 0:
        raise SystemExit(f"--max-grad-norm must be above 0, got {args.max_grad_norm}")
    if args.samples_per_backward is not None and args.samples_per_backward < 1:
        raise SystemExit(f"--samples-per-backward: at least 1, got {args.samples_per_backward}")
    # The oracle block is built on plain self-play only (dmc.train refuses the rest too, but only
    # after the run's directory and config exist).
    if args.oracle_group is not None:
        if args.fast_actor or args.heuristic_chair or args.start_from is not None:
            raise SystemExit("--oracle-group runs on plain self-play only")
    # ExIt's extra rows are made on plain self-play only (dmc.train refuses the rest too).
    if args.exit_arm:
        # An arm tag needs --base-run, and naming the control is what sets off the check against it.
        if args.arm is None:
            raise SystemExit("--exit-arm needs --arm")
        if args.fast_actor or args.heuristic_chair or args.best_response_of is not None:
            raise SystemExit("--exit-arm runs on plain self-play only")
        if args.oracle_group is not None:
            raise SystemExit("--exit-arm and --oracle-group are separate arms")
    # Called after the --start-from block, which sets args.head to the start net's head.
    match_entries = match_settings(args)
    # A start net that saw rivals' cards reads more inputs than a match net can take over.
    if args.match_blend is not None and args.start_from is not None:
        if len(oracle_ranks_of(start_config)) > 0:
            raise SystemExit("--match-blend starts from a plain net, not an oracle-input one")
    # A generalist run is plain self-play (dmc.train refuses the arms too, but only after the run's
    # directory and config exist). The confirm run is the 4p1d specialist's.
    if args.players == PLAYERS_MIXED:
        if args.heuristic_chair or args.best_response_of is not None:
            raise SystemExit(f"--players {PLAYERS_MIXED} runs on plain self-play only")
        if args.oracle_group is not None or args.exit_arm or args.match_blend is not None:
            raise SystemExit(f"--players {PLAYERS_MIXED} runs on plain self-play only")
        if args.confirm:
            raise SystemExit(f"--players {PLAYERS_MIXED}: the confirm run is 4p1d only")
    if fast_actor_settings_use_cuda(fast_entries) and not torch.cuda.is_available():
        raise SystemExit(
            "--actor-devices names a GPU: torch finds no CUDA GPU on this machine"
        )

    # With the learner on a GPU its CPU threads have little to do, but each one still takes a
    # core from the actors. The setting is this process's only: an actor is its own process.
    if args.learner_threads is not None:
        torch.set_num_threads(args.learner_threads)

    # The short hostname names the machine, so laptop and teapot runs never collide.
    machine = socket.gethostname().split(".")[0]
    run_name = args.run_name
    if run_name is None:
        run_name = (
            f"{args.players}_dmc_{machine}_a{args.actors}_u{args.updates}"
            f"_seed{args.seed}"
        )
        # The control has the same actors, updates and seed as the run it is compared with, so
        # without a mark of its own the two would ask for one directory.
        if args.shuffle_returns:
            run_name += "_shuffled"
        if args.net == NET_TRANSFORMER:
            run_name += "_transformer"
        if args.fast_actor:
            run_name += "_fast"
        if args.best_response_of is not None:
            run_name += "_br"
        if args.arm is not None:
            run_name += f"_{args.arm}"

    commit, uncommitted_changes = git_state()

    # CPUs this process may run on: can be below cpu_count (teapot: 39 of 48, a quota shared by
    # all users, so other jobs take from it).
    # sched_getaffinity is Linux only, so macOS records None.
    if hasattr(os, "sched_getaffinity"):
        usable_cpus = len(os.sched_getaffinity(0))
    else:
        usable_cpus = None

    # The GPU's model name, e.g. "NVIDIA GeForce RTX 4090"; None when the learner is on the CPU.
    gpu_name = None
    if args.device.startswith("cuda"):
        gpu_name = torch.cuda.get_device_name(args.device)

    # A 4p1d run records the number 4, as every run before --players existed did, so new runs still
    # match those as base runs.
    recorded_players = NUM_PLAYERS
    if args.players == PLAYERS_MIXED:
        recorded_players = PLAYERS_MIXED

    # Written before training, so a run that dies still says what it was.
    config = {
        "seed": args.seed,
        "actors": args.actors,
        "updates": args.updates,
        "samples_per_update": args.samples_per_update,
        "checkpoint_every": args.checkpoint_every,
        "device": args.device,
        "gpu_name": gpu_name,
        # What torch reports, so a run without --learner-threads still records a number.
        "learner_threads": torch.get_num_threads(),
        "shuffle_returns": args.shuffle_returns,
        "source": "dev",
        "players": recorded_players,
        "arm": args.arm,
        "base_run": args.base_run,
        "epsilon": args.epsilon,
        "learning_rate": args.lr,
        "optimizer": args.optimizer,
        # Both optimizers' fixed settings are recorded in every run, so the two kinds of
        # config have the same keys and differ only in "optimizer". AdamW uses Adam's.
        "rmsprop_alpha": RMSPROP_ALPHA,
        "rmsprop_eps": RMSPROP_EPS,
        "rmsprop_momentum": RMSPROP_MOMENTUM,
        # A list: JSON has no tuples.
        "adam_betas": list(ADAM_BETAS),
        "adam_eps": ADAM_EPS,
        "max_grad_norm": args.max_grad_norm,
        "queue_max_hands": QUEUE_MAX_HANDS,
        "machine": machine,
        "cpu_count": os.cpu_count(),
        "usable_cpus": usable_cpus,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
    }
    # The net's kind and sizes (net_settings).
    config.update(net_entries)
    # Only an adamw run has a weight decay, and only a run that splits its batches has this size,
    # so other configs still match the base runs made before the two existed.
    if args.weight_decay is not None:
        config["weight_decay"] = args.weight_decay
    if args.samples_per_backward is not None:
        config["samples_per_backward"] = args.samples_per_backward
    # Only a transformer run has this key: its flag default is a bool, an MLP's is None.
    if args.half_precision_blocks is not None:
        config["half_precision_blocks"] = args.half_precision_blocks
    # Only a fast run has these keys (fast_actor_settings).
    config.update(fast_entries)
    # Only a chair run has this key, so every other arm's config keeps the base run's keys.
    # Writing --heuristic-chair names it for check_against_base below.
    if args.heuristic_chair:
        config["heuristic_chair"] = True
    # Only the pre-registered confirm on a test seed has this key, so dev configs still match
    # the base runs made before it existed.
    if args.confirm:
        config["confirm"] = True
    # Only a run from a saved net has start_from, and only a best response best_response_of.
    # Paths are recorded whole, so the record names the files used wherever the run was started.
    if args.start_from is not None:
        config["start_from"] = str(Path(args.start_from).resolve())
    # Only a run that carries on with the earlier run's optimizer has this key.
    if args.continue_optimizer:
        config["continue_optimizer"] = True
    if args.best_response_of is not None:
        if args.best_response_of in NAMED_FIXED_POLICIES:
            config["best_response_of"] = args.best_response_of
        else:
            config["best_response_of"] = str(Path(args.best_response_of).resolve())
    # Only a classifier run has this key, so a control config stays as it was before the head
    # existed and still matches the base runs made then.
    if args.head == HEAD_CLASSIFIER:
        config["head"] = HEAD_CLASSIFIER
    # Only an oracle arm has this key, so every earlier config still loads as a run without it.
    # A list: JSON has no tuples.
    if args.oracle_group is not None:
        config["oracle_ranks"] = list(ORACLE_GROUPS[args.oracle_group])
    # Only a reuse run has these keys, so a control config still matches the base runs. The pool
    # size is part of the arm --reuse-updates names, so it is named with it.
    reuse_named_keys = set()
    if args.reuse_updates > 0:
        config["reuse_updates"] = args.reuse_updates
        config["reuse_pool_samples"] = REUSE_POOL_SAMPLES
        if args.reuse_pool_samples is not None:
            config["reuse_pool_samples"] = args.reuse_pool_samples
        reuse_named_keys = {"reuse_updates", "reuse_pool_samples"}
    # Only a run with a ramp has these keys.
    if args.ramp_updates > 0:
        config["ramp_updates"] = args.ramp_updates
        config["ramp_start_share"] = RAMP_START_SHARE
    # Only an ExIt run has these keys: the switch, and the rule it trains with, so the record
    # still says which choices were played out if dmc.py's constants change later.
    exit_entries = {}
    if args.exit_arm:
        exit_entries = {
            "exit_arm": True,
            "exit_max_unseen": EXIT_MAX_UNSEEN,
            "exit_close_gap": EXIT_CLOSE_GAP,
            "exit_top_moves": EXIT_TOP_MOVES,
            "exit_play_out_chance": EXIT_PLAY_OUT_CHANCE,
        }
    config.update(exit_entries)
    # Only a match run has these keys (match_settings).
    config.update(match_entries)
    if args.base_run is not None:
        base_slug = args.slug
        if args.base_slug is not None:
            base_slug = args.base_slug
            # Only a run whose base is under another slug has this key, so other configs still
            # match the base runs made before it existed.
            config["base_slug"] = args.base_slug
        base_config_path = slug_runs_dir(base_slug) / args.base_run / "config.json"
        if not base_config_path.exists():
            raise SystemExit(f"--base-run {args.base_run}: no {base_config_path}")
        with open(base_config_path) as file:
            base_config = json.load(file)
        # A flag is named when it is written on the command line, even at its default value:
        # "--lr 3e-4" and "--lr=3e-4" both name learning_rate.
        named_keys = set()
        for action in parser._actions:
            for option in action.option_strings:
                for word in sys.argv[1:]:
                    if word == option or word.startswith(option + "="):
                        named_keys.add(CONFIG_KEY_OF_FLAG.get(action.dest, action.dest))
        named_keys |= fast_named_keys
        named_keys |= reuse_named_keys
        # Where the ramp starts is part of what --ramp-updates names, also when it turns it off.
        if "ramp_updates" in named_keys:
            named_keys.add("ramp_start_share")
        if args.net == NET_TRANSFORMER and base_config.get("net", NET_MLP) == NET_MLP:
            named_keys |= set(TRANSFORMER_KEYS)
        # An ExIt or match arm must type most of its settings (seed, start net, rate), and a typed
        # flag is allowed to differ. That would let a mistyped one through, so for these arms only
        # the arm's own keys and the few free ones may differ from the control.
        if args.exit_arm or args.match_blend is not None:
            named_keys = set(PAIR_FREE_KEYS) | set(exit_entries) | set(match_entries)
        check_against_base(config, base_config, named_keys)

    # Made only now, so a refused run leaves no directory behind.
    # exist_ok=False: a directory that is already there is an earlier run, and it is kept.
    run_dir = slug_runs_dir(args.slug) / run_name
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise SystemExit(f"{run_dir} exists; pick another --run-name or remove the old run")
    with open(run_dir / "config.json", "w") as file:
        json.dump(config, file, indent=2)

    # Every setting is read back from the config just written, so the record and the run cannot
    # disagree. An MLP run has no transformer sizes, and train then builds the MLP.
    transformer_shape = None
    if config.get("net", NET_MLP) == NET_TRANSFORMER:
        transformer_shape = {}
        for key in TRANSFORMER_SHAPE_KEYS:
            transformer_shape[key] = config[key]
        if config.get("move_attention", False):
            transformer_shape["move_attention"] = True
    train(
        config["seed"],
        config["actors"],
        run_dir,
        config["updates"],
        samples_per_update=config["samples_per_update"],
        checkpoint_every=config["checkpoint_every"],
        device=config["device"],
        shuffle_control=config["shuffle_returns"],
        learning_rate=config["learning_rate"],
        epsilon=config["epsilon"],
        optimizer=config["optimizer"],
        width=config["width"],
        # Only an MLP's config has these two keys, and train reads them only for an MLP.
        hidden_layers=config.get("hidden_layers", DEFAULT_HIDDEN_LAYERS),
        history_hidden=config.get("history_hidden", DEFAULT_HISTORY_HIDDEN),
        history_window=config["history_window"],
        # A plain run's config has none of the fast keys, so train's defaults apply.
        fast_actor=config.get("fast_actor", False),
        actor_hands=config.get("actor_hands", FAST_ACTOR_HANDS),
        actor_devices=tuple(config.get("actor_devices", [DEFAULT_ACTOR_DEVICES])),
        # Only a chair run's config has the key.
        heuristic_chair=config.get("heuristic_chair", False),
        # A config without the key is an mse run.
        head=config.get("head", HEAD_MSE),
        # Only a reuse run's config has the keys; without them train makes no extra updates.
        reuse_updates=config.get("reuse_updates", CONTROL_REUSE_UPDATES),
        reuse_pool_samples=config.get("reuse_pool_samples", REUSE_POOL_SAMPLES),
        # Only a best response's config has the keys; without them the run is self-play.
        fixed_policy=config.get("best_response_of"),
        start_checkpoint=config.get("start_from"),
        continue_optimizer=config.get("continue_optimizer", False),
        # Only a run with a ramp, and only an ExIt run, have these keys.
        ramp_updates=config.get("ramp_updates", 0),
        exit_arm=config.get("exit_arm", False),
        # Only a match run's config has the keys.
        match_blend=config.get("match_blend"),
        win_loss_weight=config.get("win_loss_weight", DEFAULT_WIN_LOSS_WEIGHT),
        mixed_configs=config["players"] == PLAYERS_MIXED,
        # Only an oracle arm's config has the key; without it no block is built.
        oracle_ranks=oracle_ranks_of(config),
        transformer_shape=transformer_shape,
        max_grad_norm=config["max_grad_norm"],
        # Only an adamw run's config has the first key, and only a run in parts the second.
        weight_decay=config.get("weight_decay", NO_WEIGHT_DECAY),
        samples_per_backward=config.get("samples_per_backward"),
        half_precision_blocks=config.get("half_precision_blocks", False),
    )

    # Summary from the log train wrote. The first update's time includes starting the actor
    # processes, so the mean rate leaves it out.
    last_loss = None
    last_return_variance = None
    later_rates = []
    with open(run_dir / "log.jsonl") as log_file:
        for line in log_file:
            log_line = json.loads(line)
            last_loss = log_line["loss"]
            last_return_variance = log_line["return_variance"]
            if log_line["update"] > 1:
                later_rates.append(log_line["samples_per_second"])
    # The return variance is the loss of a net that has learned nothing, so the two are read
    # side by side.
    summary = (
        f"{run_name}: {args.updates} updates, last loss {last_loss:.4f}"
        f" (return variance {last_return_variance:.4f})"
    )
    if later_rates:
        mean_rate = sum(later_rates) / len(later_rates)
        summary += f", {mean_rate:,.0f} samples/s after the first update"
    print(summary)


# The guard is required, not style: each actor process starts by importing this file again, and
# without it every actor would start a training run of its own.
if __name__ == "__main__":
    main()
