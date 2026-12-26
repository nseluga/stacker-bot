"""
Why did ExIt not fix the flagged mistakes? Two exploratory checks (stage plan `specialist_arms`, step 2)

ExIt gave the net extra examples of its other top moves at close late choices. Both checks use Check A's
612 saved choices, where the top 3 moves were scored on many re-dealt hands, so no new game is played.
Neither check decides anything: the arm's own rule is read in scripts/exit_reading.py.

  wobble    the points ExIt's picks are worth, minus the control's picks. Read at three checkpoints, to
            see whether a gap holds or comes and goes from one checkpoint to the next.
  learning  how far a net's predicted gaps between the 3 moves are from the re-dealt gaps. Less error for
            ExIt than for the control would mean the extra examples taught it something.

The re-deals carry luck of their own. It adds about the same error to every net, so the difference between
two nets is fair and one net's error alone is not. Both nets are averaged over 3 checkpoints: a net read
at one checkpoint only (the 300M net) would look worse for that reason, so its error is not compared.

  value_of_pick      what one net's pick is worth at one choice.
  gap_error          how wrong its predicted gaps are at one choice.
  net_difference     one group of checkpoints minus another, in points per hand.

Run: PYTHONPATH=src:scripts .venv/bin/python scripts/mistake_replay/exit_followup.py
Input: Check A's run in runs/mistake_replay/ and the two runs' checkpoints in runs/specialist/.
Output: results/mistake_replay/exit_followup.json
"""

import json
import random
import statistics
import sys
from pathlib import Path

# The script lives in scripts/mistake_replay/; its siblings in scripts/ are imported by name.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_agents import select_deals
from mistake_replay import run_mistake_replay
from mistake_replay.read_mistake_replay import (
    BOOTSTRAP_SEED,
    HOME_TABLES,
    RAW_DIR,
    REPO_ROOT,
    RESULTS_DIR,
    load_runs,
    points_per_hand,
)
from mistake_replay.redeal_position import rebuild_position
from mistake_replay.remaining_mistakes import EXIT_MAX_UNSEEN, load_net_scorer
from oracle_arms.run_weighted_guess import mixed_field_seats

from stacker.decision_table import action_text
from stacker.game import legal_actions, observe

FOUR_PLAYERS = 4
CHECK_A_RUN = "replay_dev_n228_seed44_c16x8_s200-50_keep0.1_best-start-aimed_stop_six-rivals_flagged"
EXIT_RUN = "4p1d_dmc_teapot_a24_u37500_seed24_exit"
CONTROL_RUN = "4p1d_dmc_teapot_a24_u56250_seed24_exit-control"
OUTPUT_PATH = RESULTS_DIR / "exit_followup.json"

EXIT = "exit"
CONTROL_EQUAL_ROWS = "control equal rows"
CONTROL_EQUAL_HOURS = "control equal hours"
CONTROLS = (CONTROL_EQUAL_ROWS, CONTROL_EQUAL_HOURS)
# Each group is one run at the 3 checkpoints that scripts/exit_reading.py averages.
GROUPS = {
    EXIT: (EXIT_RUN, (35000, 36250, 37500)),
    CONTROL_EQUAL_ROWS: (CONTROL_RUN, (35000, 36250, 37500)),
    CONTROL_EQUAL_HOURS: (CONTROL_RUN, (53750, 55000, 56250)),
}
ALL_CHOICES = "all"
LATE_CHOICES = "late"
EARLY_CHOICES = "early"


def value_of_pick(q_values, saved_indices, mean_values):
    """
    What one net's pick is worth at one saved choice, in points on the re-dealt hands.
    q_values: the net's Q per legal move. saved_indices: where the 3 saved moves sit among the legal moves.
    mean_values: each saved move's average score over the re-deals, same order.
    Returns the picked move's score, or None when that move was never played out.
    """
    picked_index = q_values.index(max(q_values))
    if picked_index in saved_indices:
        return mean_values[saved_indices.index(picked_index)]
    else:
        return None


def gap_error(q_values, saved_indices, mean_values):
    """
    How wrong one net's predicted gaps are at one saved choice. Arguments as in value_of_pick.
    Returns the mean of (predicted gap - re-dealt gap) squared, over the second and third saved move, each
    measured from the first. Gaps, not scores: only the gaps decide which move is picked.
    """
    squared_errors = []
    for place in range(1, len(saved_indices)):
        predicted_gap = q_values[saved_indices[place]] - q_values[saved_indices[0]]
        redealt_gap = mean_values[place] - mean_values[0]
        squared_errors.append((predicted_gap - redealt_gap) ** 2)
    return statistics.mean(squared_errors)


def redealt_means(record, num_chains):
    """
    Each saved move's average score over the re-deals that count, at the choice's own table.
    record: one line of Check A's .jsonl. num_chains: only chains 0 to num_chains - 1 are read, as in
      position_summary.
    Returns a list with one float per saved move, or None when no re-deal counts.
    """
    counted_rows = []
    for chain, move_values in zip(record["chains"], record["values"][record["home_table"]]):
        if chain < num_chains:
            counted_rows.append(move_values)
    if not counted_rows:
        return None

    means = []
    for place in range(len(record["moves"])):
        total = 0.0
        for move_values in counted_rows:
            total += move_values[place]
        means.append(total / len(counted_rows))
    return means


def ask_nets(records, run_config, scorers):
    """
    Asks every net at every saved choice and prices the answers.
    records, run_config: Check A's choices and settings. scorers: {(group, checkpoint): q_scorer}.
    Returns one dict per choice that has re-deals: home_table, deal, weight, unseen_cards, and
      picks_value and error, each {(group, checkpoint): float or None}.
    """
    # confirm=False: dev shuffles, the same decks the run played.
    deck_orders = select_deals(FOUR_PLAYERS, run_config["deals"], run_config["seed"], confirm=False)
    run_mistake_replay.load_worker()
    tested_agent = run_mistake_replay.worker_agents["tested"]
    rivals = run_mistake_replay.worker_agents["rivals"]

    choices = []
    for record in records:
        mean_values = redealt_means(record, run_config["chains"])
        if mean_values is None:
            continue

        # The game is replayed with the bots that played it, up to the saved choice.
        home_agents, unused_seat = mixed_field_seats(
            record["deal"], tested_agent, rivals[record["home_table"]])
        state, trace = rebuild_position(
            deck_orders[record["deal"]], record["deal"], FOUR_PLAYERS, home_agents, run_config["seed"],
            record["home_table"], record["turn_index"])
        actions = legal_actions(state)
        move_texts = []
        for action in actions:
            move_texts.append(action_text(action))
        saved_indices = []
        for saved_move in record["moves"]:
            saved_indices.append(move_texts.index(saved_move))

        # observe hides the rivals' cards, so each net sees only what the player at the table saw.
        observation = observe(state, trace)
        choice = {
            "home_table": record["home_table"],
            "deal": record["deal"],
            "weight": record["weight"],
            "unseen_cards": record["unseen_cards"],
            "picks_value": {},
            "error": {},
        }
        for net_key, q_scorer in scorers.items():
            q_values = list(q_scorer(observation, actions))
            choice["picks_value"][net_key] = value_of_pick(q_values, saved_indices, mean_values)
            choice["error"][net_key] = gap_error(q_values, saved_indices, mean_values)
        choices.append(choice)
    return choices


def net_difference(choices, measure, first_keys, second_keys, num_deals, home_tables=HOME_TABLES):
    """
    One group of nets minus another at the same choices, added up to a per-hand number.
    choices: list from ask_nets. measure: "picks_value" or "error". first_keys, second_keys: the nets to
      average on each side. num_deals: deals Check A played. home_tables: the tables to average over.
    Returns points_per_hand's mean, low and high, and the number of choices read. A choice is left out
      when any of the nets has no value there, so both sides are read at the same choices.
    """
    kept_choices = []
    for choice in choices:
        if choice["home_table"] not in home_tables:
            continue
        first_values = []
        for net_key in first_keys:
            first_values.append(choice[measure][net_key])
        second_values = []
        for net_key in second_keys:
            second_values.append(choice[measure][net_key])
        if None in first_values or None in second_values:
            continue
        kept_choice = dict(choice)
        kept_choice["readable"] = True
        kept_choice["difference"] = statistics.mean(first_values) - statistics.mean(second_values)
        kept_choices.append(kept_choice)

    # A fresh rng each time, so every CI comes from the same resampled deals.
    result = points_per_hand(
        kept_choices, "difference", home_tables, num_deals, random.Random(BOOTSTRAP_SEED))
    return {
        "mean": result["mean"], "low": result["low"], "high": result["high"], "choices": len(kept_choices)}


def group_keys(group):
    """The (group, checkpoint) keys of one group's 3 checkpoints."""
    keys = []
    for checkpoint in GROUPS[group][1]:
        keys.append((group, checkpoint))
    return keys


def wobble_check(choices, num_deals):
    """
    ExIt's picks against the control's. choices: list from ask_nets.
    Returns {comparison: net_difference dict}: each checkpoint against the control at equal rows, then the
    3-checkpoint average against both controls.
    """
    results = {}
    for checkpoint in GROUPS[EXIT][1]:
        results[f"checkpoint {checkpoint}, minus {CONTROL_EQUAL_ROWS}"] = net_difference(
            choices, "picks_value", [(EXIT, checkpoint)], [(CONTROL_EQUAL_ROWS, checkpoint)], num_deals)
    for control in CONTROLS:
        results[f"3-checkpoint average, minus {control}"] = net_difference(
            choices, "picks_value", group_keys(EXIT), group_keys(control), num_deals)
    return results


def learning_check(choices, num_deals):
    """
    ExIt's error against the control's; below 0 means ExIt predicts the gaps better.
    choices: list from ask_nets. Returns {control: {part: net_difference dict}}, with the parts all, late
    (the choices ExIt trains on, by unseen cards), early, and each home table.
    """
    choices_by_part = {ALL_CHOICES: choices, LATE_CHOICES: [], EARLY_CHOICES: []}
    for choice in choices:
        if choice["unseen_cards"] <= EXIT_MAX_UNSEEN:
            choices_by_part[LATE_CHOICES].append(choice)
        else:
            choices_by_part[EARLY_CHOICES].append(choice)

    results = {}
    for control in CONTROLS:
        results[control] = {}
        for part, part_choices in choices_by_part.items():
            results[control][part] = net_difference(
                part_choices, "error", group_keys(EXIT), group_keys(control), num_deals)
        # ExIt's rivals in the play-outs were copies of itself, so each table is also read alone.
        for home_table in HOME_TABLES:
            results[control][home_table] = net_difference(
                choices, "error", group_keys(EXIT), group_keys(control), num_deals, (home_table,))
    return results


def print_difference(label, result):
    """Prints one net_difference dict on one line."""
    print(f"  {label}: {result['mean']:+.4f} [{result['low']:+.4f}, {result['high']:+.4f}]"
          f" over {result['choices']} choices")


def main():
    """Asks the nets, runs both checks, prints them and writes the JSON."""
    records, run_configs = load_runs([CHECK_A_RUN], RAW_DIR)
    run_config = run_configs[0]
    scorers = {}
    for group, (run_name, checkpoints) in GROUPS.items():
        for checkpoint in checkpoints:
            checkpoint_path = REPO_ROOT / "runs/specialist" / run_name / f"checkpoint_{checkpoint:06d}.pt"
            scorers[(group, checkpoint)] = load_net_scorer(checkpoint_path)
    choices = ask_nets(records, run_config, scorers)

    wobble = wobble_check(choices, run_config["deals"])
    print("value of ExIt's picks minus the control's, points per hand")
    for label, result in wobble.items():
        print_difference(label, result)

    learning = learning_check(choices, run_config["deals"])
    print("ExIt's error in the predicted gaps minus the control's (below 0 = ExIt better)")
    for control, parts in learning.items():
        for part, result in parts.items():
            print_difference(f"{control}, {part}", result)

    record = {"run": CHECK_A_RUN, "groups": GROUPS, "wobble": wobble, "learning": learning}
    OUTPUT_PATH.write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
