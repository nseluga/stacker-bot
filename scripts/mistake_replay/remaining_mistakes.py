"""
Which of v0.1's flagged choices does a newer net still get wrong? (stage plan `specialist_arms`, step 1)

Check A (run_mistake_replay.py --rivals six --flagged-only) saved 612 choices where v0.1's move may have
been a mistake, with the scores of its top 3 moves on many re-dealt hands. Those scores do not depend on
who is choosing now. So another net can be asked what it would play at the same choices, and its answers
priced with the saved scores, without playing any new games.

Limit: v0.1 played the moves that led to these choices. Mistakes that only the newer net makes, at
positions v0.1 never reaches, are not seen here.

  pick_at_saved_choice  what a net would play at one saved choice.
  priced_choice         what switching away from that move would still gain.
  close_cutoff          how close the net's top two moves are at the mistakes that remain.
  load_net_scorer       a saved net, ready to be asked for its move.
  check_same_as_step_1  the known answer when more nets are added later.
  main                  the rule set before the run (stage plan, step 1).

The choices were kept because v0.1 did badly there, so any other net looks better on them, even one that
is no stronger. The two 120M siblings of v0.1 are read too, to show how much of a drop that alone gives.
They are context; the rule reads the 300M net only.

Run: PYTHONPATH=src:scripts .venv/bin/python scripts/mistake_replay/remaining_mistakes.py --run <Check A run name>
Input: runs/mistake_replay/<run name>.{jsonl,json} and results/mistake_replay/<run name>_vs_known.json.
Output: results/mistake_replay/<run name>_remaining.json, and every net's pick at every choice in
  runs/mistake_replay/<run name>_picks.jsonl

More nets, for the ExIt reading (stage plan, step 2): add --net NAME=CHECKPOINT once per net, and
--label L. The outputs then end in _remaining_L.json and _picks_L.jsonl, so step 1's own files stay
as they are. No rule is applied, and the nets of step 1 must get their saved numbers again.
"""

import argparse
import functools
import json
import random
import sys
from pathlib import Path

# The script lives in scripts/mistake_replay/; its siblings in scripts/ are imported by name.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_agents import git_state, select_deals
from mistake_replay import run_mistake_replay
from mistake_replay.compare_rivals import interval_text
from mistake_replay.read_mistake_replay import (
    BOOTSTRAP_SEED,
    HOME_TABLES,
    RAW_DIR,
    REPO_ROOT,
    RESULTS_DIR,
    load_runs,
    points_per_hand,
    position_summary,
)
from mistake_replay.redeal_position import rebuild_position
from oracle_arms.run_eval_path import load_run
from oracle_arms.run_weighted_guess import mixed_field_seats

from stacker.decision_table import action_text, net_q_values, top_move_and_margin
from stacker.dmc import load_checkpoint_net
from stacker.game import legal_actions, observe

FOUR_PLAYERS = 4
# The nets asked, by the name used in the output. v0.1 is the known answer.
OLD_NET = "v0.1"
NEW_NET = "300M"
NEW_NET_CHECKPOINT = REPO_ROOT / "runs/specialist/4p1d_dmc_teapot_a24_u93750_seed20_width1024-adam-lr3e-4/checkpoint_093750.pt"
# The rule: with at least this many points per hand left (a third of Check A's +0.074), ExIt is built first.
REMAINING_BAR = 0.025
EXIT_FIRST = "build the ExIt arm first"
MATCH_FIRST = "build the match-aware arm first"
# ExIt plays out choices with at most this many unseen cards. Its "close" cutoff must cover this share of
# the gain that remains there.
EXIT_MAX_UNSEEN = 25
CUTOFF_SHARE = 2 / 3
# How far v0.1's number may sit from Check A's saved one: rounding only.
SAME_NUMBER = 1e-9


def pick_at_saved_choice(record, deck_order, home_agents, seed, q_scorer):
    """
    What a net would play at one saved choice.
    record: one line of the run's .jsonl (run_mistake_replay.replay_game).
    deck_order, home_agents, seed: the deck, the four agents by seat and the run seed that game was played
      with. v0.1 keeps its own seat here, because its moves are part of how the position came about.
    q_scorer: q_scorer(observation, actions) -> the asked net's Q per action (net_q_values, net bound).
    Returns a dict: pick, the move's text; saved_index, its place in record["moves"], or None when it is
      not one of the 3 moves that were played out and so has no price; q_gap, how far the net's best move
      beats its second best, which says how close a call the net thinks it is.
    Raises ValueError when a saved move is not legal in the replayed position: it is then another game.
    """
    # The home table's name takes the rotation's place in the game's rng name, as in replay_game.
    state, trace = rebuild_position(
        deck_order, record["deal"], FOUR_PLAYERS, home_agents, seed, record["home_table"], record["turn_index"])
    actions = legal_actions(state)
    move_texts = []
    for action in actions:
        move_texts.append(action_text(action))
    # Without this, a wrong replay would pass for a net that likes moves outside the saved 3.
    for saved_move in record["moves"]:
        if saved_move not in move_texts:
            raise ValueError(f"deal {record['deal']} turn {record['turn_index']}: {saved_move} is not legal here")

    # observe hides the rivals' cards, so the net sees only what the player at the table saw.
    q_values = q_scorer(observe(state, trace), actions)
    top_index, q_gap = top_move_and_margin(q_values)
    pick = move_texts[top_index]
    if pick in record["moves"]:
        saved_index = record["moves"].index(pick)
    else:
        saved_index = None
    return {"pick": pick, "saved_index": saved_index, "q_gap": q_gap}


def priced_choice(record, answer, num_chains):
    """
    The gain still open at one saved choice, if the asked net had been the one to move there.
    record: one line of the run's .jsonl. answer: pick_at_saved_choice's dict for the same choice.
    num_chains: chains the run used. Returns position_summary's dict with two more entries: q_gap, and
      priced, False when the net picked a move that was never played out.

    position_summary measures how much the best saved move beats the move at top_index. Putting the asked
    net's pick there asks the same question about that net: 0 if it already plays the best one. An
    unpriced choice keeps v0.1's gain, which main uses only to show what these choices could add.
    """
    asked_record = dict(record)
    if answer["saved_index"] is not None:
        asked_record["top_index"] = answer["saved_index"]
    choice = position_summary(asked_record, num_chains)
    choice["priced"] = answer["saved_index"] is not None
    choice["q_gap"] = answer["q_gap"]
    return choice


def close_cutoff(choices):
    """
    The smallest gap between a net's top two moves that covers CUTOFF_SHARE of the gain left late in the hand.
    choices: list from priced_choice. Returns the gap in points, or None when no gain is left there.

    The choices are taken from the closest call to the clearest one, adding up their gains. ExIt then only
    plays out choices the net itself finds this close, and skips the many where it is sure and right.
    """
    late_choices = []
    total_gain = 0.0
    for choice in choices:
        if choice["priced"] and choice["readable"] and choice["unseen_cards"] <= EXIT_MAX_UNSEEN:
            late_choices.append(choice)
            total_gain += choice["weight"] * choice["gain"]
    if total_gain <= 0.0:
        return None

    late_choices.sort(key=lambda choice: choice["q_gap"])
    covered_gain = 0.0
    for choice in late_choices:
        covered_gain += choice["weight"] * choice["gain"]
        if covered_gain >= CUTOFF_SHARE * total_gain:
            return choice["q_gap"]
    return late_choices[-1]["q_gap"]


def net_summary(choices, num_deals):
    """
    One net's numbers. choices: list from priced_choice, one per saved choice. num_deals: deals played.
    Returns a dict: remaining (points_per_hand over priced choices), remaining_late (the same at
      EXIT_MAX_UNSEEN or fewer unseen cards), remaining_if_unpriced_unfixed (every unpriced choice counted
      with v0.1's full gain), counts of choices, and close_cutoff.
    """
    priced = []
    late = []
    readable = 0
    for choice in choices:
        if choice["priced"]:
            priced.append(choice)
            if choice["readable"]:
                readable += 1
            if choice["unseen_cards"] <= EXIT_MAX_UNSEEN:
                late.append(choice)
    # A fresh rng each time, so every CI comes from the same resampled deals.
    return {
        "remaining": points_per_hand(priced, "gain", HOME_TABLES, num_deals, random.Random(BOOTSTRAP_SEED)),
        "remaining_late": points_per_hand(late, "gain", HOME_TABLES, num_deals, random.Random(BOOTSTRAP_SEED)),
        "remaining_if_unpriced_unfixed": points_per_hand(
            choices, "gain", HOME_TABLES, num_deals, random.Random(BOOTSTRAP_SEED)),
        "choices": len(choices),
        "priced": len(priced),
        "priced_and_readable": readable,
        "close_cutoff": close_cutoff(choices),
    }


def load_net_scorer(checkpoint_path):
    """
    A saved net, ready to be asked for its move.
    checkpoint_path: a checkpoint_*.pt file. Its run's config.json sits beside it and says the
      net's size.
    Returns q_scorer(observation, actions) -> the net's Q per action.
    """
    config = json.loads((checkpoint_path.parent / "config.json").read_text())
    net, history_window = load_checkpoint_net(checkpoint_path, config)
    return functools.partial(net_q_values, net, history_window)


def check_same_as_step_1(nets, saved_nets):
    """
    Raises ValueError unless every net of step 1 gets its saved numbers again.
    nets: net name -> net_summary's dict, from this run.
    saved_nets: the same, from step 1's output file.
    A wrong net file or a changed calculation would move these numbers, and then the added nets'
    numbers could not be trusted either.
    """
    for net_name in saved_nets:
        new_mean = nets[net_name]["remaining"]["mean"]
        saved_mean = saved_nets[net_name]["remaining"]["mean"]
        if abs(new_mean - saved_mean) > SAME_NUMBER:
            raise ValueError(f"{net_name} gets {new_mean}, step 1 saved {saved_mean}")


def main(argv=None):
    """Asks each net at every saved choice, prices the picks, applies the rule. Returns the summary's path."""
    parser = argparse.ArgumentParser(description="Which of Check A's mistakes does a newer net still make?")
    parser.add_argument("--run", required=True, help="Check A's run name")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--net", action="append", default=[], metavar="NAME=CHECKPOINT",
                        help="one more net to ask, by a name of its own; repeat for more")
    parser.add_argument("--label", help="ends the output names; needed with --net, to keep step 1's files")
    args = parser.parse_args(argv)
    if bool(args.net) != bool(args.label):
        parser.error("--net and --label go together")
    if args.label:
        output_ending = "_" + args.label
    else:
        output_ending = ""

    records, run_configs = load_runs([args.run], RAW_DIR)
    run_config = run_configs[0]
    num_deals = run_config["deals"]
    seed = run_config["seed"]
    # confirm=False: dev shuffles, the same decks the run played.
    deck_orders = select_deals(FOUR_PLAYERS, num_deals, seed, confirm=False)

    # v0.1 and the home rivals, loaded exactly as the run loaded them.
    run_mistake_replay.load_worker()
    tested_agent = run_mistake_replay.worker_agents["tested"]
    rivals = run_mistake_replay.worker_agents["rivals"]
    scorers = {OLD_NET: run_mistake_replay.worker_agents["q_scorer"]}
    for run_name in run_mistake_replay.SIBLING_RUNS:
        (sibling_net, sibling_window), unused_config = load_run(run_name)
        scorers[run_name] = functools.partial(net_q_values, sibling_net, sibling_window)
    scorers[NEW_NET] = load_net_scorer(NEW_NET_CHECKPOINT)
    added_checkpoints = {}
    for net_argument in args.net:
        net_name, unused_separator, checkpoint_text = net_argument.partition("=")
        # A repeated name would silently replace the earlier net.
        if net_name in scorers:
            raise ValueError(f"the net name {net_name} is already taken")
        scorers[net_name] = load_net_scorer(REPO_ROOT / checkpoint_text)
        added_checkpoints[net_name] = checkpoint_text

    choices_by_net = {}
    for net_name in scorers:
        choices_by_net[net_name] = []
    with open(RAW_DIR / (args.run + "_picks" + output_ending + ".jsonl"), "w") as picks_file:
        for record in records:
            home_agents, unused_seat = mixed_field_seats(
                record["deal"], tested_agent, rivals[record["home_table"]])
            for net_name in scorers:
                answer = pick_at_saved_choice(
                    record, deck_orders[record["deal"]], home_agents, seed, scorers[net_name])
                choices_by_net[net_name].append(priced_choice(record, answer, run_config["chains"]))
                pick_row = {"net": net_name, "home_table": record["home_table"], "deal": record["deal"],
                            "turn_index": record["turn_index"]}
                pick_row.update(answer)
                picks_file.write(json.dumps(pick_row) + "\n")

    nets = {}
    for net_name in scorers:
        nets[net_name] = net_summary(choices_by_net[net_name], num_deals)

    # The known answer: v0.1 must get Check A's own number, or no other net's number can be trusted.
    check_a = json.loads((RESULTS_DIR / (args.run + "_vs_known.json")).read_text())
    check_a_gain = check_a["recoverable_points_per_hand"]["mean"]
    if abs(nets[OLD_NET]["remaining"]["mean"] - check_a_gain) > SAME_NUMBER:
        raise ValueError(f"v0.1 gets {nets[OLD_NET]['remaining']['mean']}, Check A saved {check_a_gain}")

    # The rule chose which arm to build first. That is settled, so a later run only reports numbers.
    if args.net:
        saved_step_1 = json.loads((RESULTS_DIR / (args.run + "_remaining.json")).read_text())
        check_same_as_step_1(nets, saved_step_1["nets"])
        reading = None
    elif nets[NEW_NET]["remaining"]["mean"] >= REMAINING_BAR:
        reading = EXIT_FIRST
    else:
        reading = MATCH_FIRST

    commit, uncommitted_code = git_state(REPO_ROOT)
    summary = {
        "run": args.run,
        "reading": reading,
        "remaining_bar": REMAINING_BAR,
        "nets": nets,
        "new_net_checkpoint": str(NEW_NET_CHECKPOINT.relative_to(REPO_ROOT)),
        "added_checkpoints": added_checkpoints,
        "deals": num_deals,
        "git_commit": commit,
        "uncommitted_code": uncommitted_code,
    }
    output_path = args.output_dir / (args.run + "_remaining" + output_ending + ".json")
    output_path.write_text(json.dumps(summary, indent=2) + "\n")

    for net_name in nets:
        net = nets[net_name]
        print(f"{net_name}: remaining {interval_text(net['remaining'])}, late {interval_text(net['remaining_late'])}")
        print(f"  priced {net['priced']} of {net['choices']}, readable {net['priced_and_readable']}, "
              f"with unpriced unfixed {interval_text(net['remaining_if_unpriced_unfixed'])}, "
              f"close cutoff {net['close_cutoff']}")
    if reading is not None:
        print(f"reading: {reading}")
    print(f"output: {output_path}")
    return output_path


if __name__ == "__main__":
    main()
