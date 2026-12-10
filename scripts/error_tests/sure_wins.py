"""
Missed sure wins on dev deals (stage plan `specialist_analysis`, stage 4, the missed-sure-win test).

Nate's suspicion is that the net does not see how its plays connect. This test looks for the
clearest case: the net leads with few cards left, and its hand splits into plays where every play
before the last cannot be beaten. Leading those plays in order wins the hand for certain, whatever
the rivals hold. A decision where such a line existed and the net did not go out first is an error
with a known right answer, no playout or hindsight needed.

"Cannot be beaten" pools every card the net cannot see into one imaginary rival hand and asks the
engine whether that hand has any legal answer. Every real rival holds only some of those cards, so
a play the pooled hand cannot beat is safe against any rival. The check is conservative: it can
miss a real sure win, never invent one.

A spot is a net lead with at most MAX_SURE_WIN_CARDS cards, a sure line, and at least one lead that
would lose it. Per field (self, heuristic, styles): the miss rate with a 95% deal-bootstrap CI and
points lost. A miss-rate CI above 0 in all three fields is the confirmed error. Dev deals only.

Run from the repo root, one field at a time, then the table:
    PYTHONPATH=src:scripts .venv/bin/python scripts/error_tests/sure_wins.py --field self
    PYTHONPATH=src:scripts .venv/bin/python scripts/error_tests/sure_wins.py --table
Output: runs/specialist_analysis/sure_wins_<field>_dev_n<N>_seed22.{jsonl,json} (every spot, with
the replay check: each lead equals the playout run's move at the same turn) and
results/specialist_analysis/error_tests/sure_wins/sure_wins.{csv,png,json}.
"""

import argparse
import csv
import functools
import json
import random
import time

import matplotlib

# Draw to files only; no window opens.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from build_headroom import BOOTSTRAP_SEED, PLAYOUTS_DIR, REPO_ROOT, RESULTS_DIR as ANALYSIS_RESULTS_DIR
from build_playout_values import DEV_DEAL_SEED, FOUR_PLAYERS, HEURISTIC, SELF, STYLES, deal_games, styles_field_agents
from build_seed_agreement import DEV_NET_RUN, load_net
from error_tests.rare_cells import RARE_FIELDS, field_colors, field_tick_labels
from evaluate_agents import git_state, select_deals
from plot_value_profiles import read_all_rows

from stacker.cards import CONFIGS, deal_from_order
from stacker.decision_table import action_text
from stacker.game import POINTS_BY_PLACE, HandState, apply_action, legal_actions, observe, points
from stacker.moves import cards_by_rank, legal_plays, one_rank_plays, picks_across_ranks
from stacker.dmc import checkpoint_agent
from stacker.patterns import RUN, beats, classify
from stacker.style_profiles import share_with_bootstrap_ci

# This test's results folder, one of the error tests' folders.
RESULTS_DIR = ANALYSIS_RESULTS_DIR / "error_tests" / "sure_wins"

# The sure-line search runs only on leads with at most this many cards (decision log 2026-12-08):
# late in the hand, where planning across plays decides who goes out, and the search stays small.
MAX_SURE_WIN_CARDS = 6
# Points lost are reported per this many net seat-games, so fields of different sizes compare.
GAMES_PER_REPORT = 1000
# The playout run each field's replay is checked against (same deals, same agent rng names).
PLAYOUT_DEALS = {SELF: 1000, HEURISTIC: 500, STYLES: 1000}
TABLE_COLUMNS = ["field", "spots", "misses", "miss_rate", "low", "high", "points_lost_per_miss",
                 "net_games", "points_lost_per_1000_games"]
FIGURE_SIZE = (6, 4.5)
ERROR_BAR_CAP = 4
ZERO_COLOR = "#3a3630"
LABEL_OFFSET_POINTS = 4
X_MARGIN = 0.5


def cannot_be_beaten(play, unseen_cards, num_decks):
    """
    True when no rival can beat this play.
    play: a moves.Play (cards, pattern) the net leads.
    unseen_cards: list of Cards the net cannot see (all rival hands and any cards set aside).
    num_decks: 1 or 2.
    How: the unseen cards are treated as one rival hand. Only two kinds of play can beat a lead
    (patterns.beats): a bomb, or a play of the same shape (kind, group size, ranks spanned) with a
    higher top card. So only those are built, with the engine's own helpers, and each is checked
    with classify and beats; the search stops at the first beater.
    Not legal_plays on the whole pool: with 39 unseen cards it lists about 3.5 million plays, nearly
    all long runs (4 suit picks per rank), and one call takes about 24 s.
    """
    # Every one-rank pick: the sets that can beat a set, and every bomb.
    candidates = one_rank_plays(unseen_cards)

    # A run is also beaten by a run over the same number of ranks, same count per rank.
    if play.pattern.kind == RUN:
        groups = cards_by_rank(unseen_cards)
        group_size = play.pattern.group_size
        for start in sorted(groups):
            # The window of num_ranks consecutive ranks from start, each holding enough copies.
            window = []
            for rank in range(start, start + play.pattern.num_ranks):
                if rank in groups and len(groups[rank]) >= group_size:
                    window.append(rank)
            if len(window) == play.pattern.num_ranks:
                for cards in picks_across_ranks(groups, window, group_size):
                    candidates.append(cards)

    # leading=False: a reply never gets the 6-7 run, which only a lead may play.
    for cards in candidates:
        pattern = classify(cards, num_decks, False)
        if pattern is not None and beats(pattern, play.pattern):
            return False
    return True


def cannot_be_beaten_by_enumeration(play, unseen_cards, num_decks):
    """The slow reference check: every legal reply from the pooled unseen cards. For the tests only."""
    # opening_card is None: the 3♠ rule only binds the hand's first play, never a reply.
    answers = legal_plays(unseen_cards, num_decks, play.pattern, None)
    return len(answers) == 0


def sure_win_line(hand, unseen_cards, num_decks):
    """
    A line of leads that wins the hand for certain, or None when there is none.
    hand: list of Cards the net holds, on its lead.
    unseen_cards: list of Cards the net cannot see; fixed for the whole line, since the net's own
      plays never come from them.
    num_decks: 1 or 2.
    Returns a list of moves.Plays in the order to lead them, the last one emptying the hand.

    How: depth-first over every legal lead. A lead that empties the hand ends the line; it need not
    be safe, because the hand is over once it lands. Any other lead must pass cannot_be_beaten:
    then every rival passes, the net leads again, and the search repeats on the cards left. A lead
    that reaches a dead end is dropped and the next one is tried.
    """
    for play in legal_plays(hand, num_decks, None, None):
        # The cards left after this lead.
        remaining = list(hand)
        for card in play.cards:
            remaining.remove(card)

        # Going out ends the hand: a win whatever the rivals hold.
        if len(remaining) == 0:
            return [play]

        # A lead a rival could beat loses the lead, so it cannot start a sure line.
        if not cannot_be_beaten(play, unseen_cards, num_decks):
            continue

        # The net keeps the lead: look for a sure line from the cards left.
        rest_of_line = sure_win_line(remaining, unseen_cards, num_decks)
        if rest_of_line is not None:
            return [play] + rest_of_line
    return None


def lead_verdict(hand, unseen_cards, num_decks, chosen_play):
    """
    Whether the net kept a sure win with the lead it chose.
    hand: list of Cards the net holds, on its lead. unseen_cards: list of Cards it cannot see.
    num_decks: 1 or 2. chosen_play: the moves.Play the net led.
    Returns None when no sure line exists (not a sure-win spot), False for a hit, True for a miss.

    A hit is any lead that keeps a sure win, not only the first play sure_win_line happens to
    return: one that goes out, or one that cannot be beaten and leaves a sure line from the rest.
    """
    # Not a sure-win spot: nothing to keep.
    if sure_win_line(hand, unseen_cards, num_decks) is None:
        return None

    # The cards left after the chosen lead.
    remaining = list(hand)
    for card in chosen_play.cards:
        remaining.remove(card)

    # Going out keeps the win.
    if len(remaining) == 0:
        return False

    # A safe lead keeps the win only if the cards left still hold a sure line.
    if cannot_be_beaten(chosen_play, unseen_cards, num_decks):
        if sure_win_line(remaining, unseen_cards, num_decks) is not None:
            return False
    return True


def can_miss(hand, unseen_cards, num_decks, leads):
    """
    True when at least one legal lead would lose a sure win (lead_verdict says miss).
    hand, unseen_cards, num_decks: as lead_verdict takes them. leads: the legal leads (moves.Plays).
    A spot where every lead keeps the win (one card left, say) cannot test the net, so it is not
    counted: it would only add certain hits and pull the miss rate down.
    """
    for lead in leads:
        if lead_verdict(hand, unseen_cards, num_decks, lead):
            return True
    return False


def unseen_cards_of(state, acting_seat):
    """
    The cards acting_seat cannot see: every other seat's hand plus the cards dealt to no one.
    state: a game.HandState. Returns a list of Cards.
    """
    unseen_cards = list(state.aside)
    for seat in range(len(state.hands)):
        if seat != acting_seat:
            for card in state.hands[seat]:
                unseen_cards.append(card)
    return unseen_cards


def deal_lead_verdicts(deck_order, deal_index, num_players, seat_agents, net_seats, seed, rng_label):
    """
    Replays one dev game and judges every sure-win spot of the net seats.
    deck_order, deal_index, num_players, seed: as decision_table.move_playout_values takes them.
    seat_agents: list, seat_agents[seat] acts for that seat. net_seats: the seats that are judged.
    rng_label: names the agent rng f"{seed}:{deal_index}:{rng_label}", as move_playout_values does,
      so this is the same game the playout run played (build_playout_values.deal_games).
    Returns one dict per sure-win spot (a net-seat lead with at most MAX_SURE_WIN_CARDS cards where a
    sure line exists and some legal lead would lose it, can_miss), in play order: deal, seat, rng_label, turn_index, cards_left (one count per
    seat), hand and unseen (card texts), action (the chosen lead's text), missed (lead_verdict),
    sure_points (what going out next scores), final_points, points_lost (sure_points - final_points
    on a miss, else 0).

    How: the game is played once, with no branching. At a spot, the unseen cards are every other
    seat's hand plus the cards dealt to no one: exactly what the net cannot see.
    """
    num_decks = CONFIGS[num_players].num_decks
    dealt = deal_from_order(deck_order, num_players)
    state = HandState(dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)
    agent_rng = random.Random(f"{seed}:{deal_index}:{rng_label}")

    rows = []
    trace = []
    while state.turn is not None:
        acting_seat = state.turn
        actions = legal_actions(state)
        observation = observe(state, trace)
        action = seat_agents[acting_seat](observation, actions, agent_rng)

        # Judge only a net seat's lead late in the hand (a lead has no play on the table).
        hand = state.hands[acting_seat]
        is_late_lead = state.table is None and len(hand) <= MAX_SURE_WIN_CARDS
        if acting_seat in net_seats and is_late_lead:
            unseen_cards = unseen_cards_of(state, acting_seat)

            missed = lead_verdict(hand, unseen_cards, num_decks, action)
            if missed is not None and can_miss(hand, unseen_cards, num_decks, actions):
                cards_left = []
                for seat_hand in state.hands:
                    cards_left.append(len(seat_hand))
                hand_texts = []
                for card in hand:
                    hand_texts.append(str(card))
                unseen_texts = []
                for card in unseen_cards:
                    unseen_texts.append(str(card))
                # A sure line puts the net out next: first if no one is out yet, else second.
                sure_points = POINTS_BY_PLACE[len(state.finish_order)]
                rows.append({"deal": deal_index, "seat": acting_seat, "rng_label": rng_label,
                             "turn_index": len(trace), "cards_left": cards_left, "hand": hand_texts,
                             "unseen": unseen_texts, "action": action_text(action), "missed": missed,
                             "sure_points": sure_points})

        trace.append((acting_seat, action))
        apply_action(state, action)

    # The game's points, and what each miss cost against the sure line.
    seat_points = points(state)
    for row in rows:
        row["final_points"] = seat_points[row["seat"]]
        if row["missed"]:
            row["points_lost"] = row["sure_points"] - row["final_points"]
        else:
            row["points_lost"] = 0
    return rows


def sure_win_table(rows, net_games_by_field, rng):
    """
    The missed-sure-win numbers per field.
    rows: deal_lead_verdicts rows, each with a field key added. net_games_by_field: {field: number
      of net seat-games played}, for the per-game rate. rng: a numpy Generator, so a seed replays the CI.
    Returns one dict per field (TABLE_COLUMNS): spots, misses, miss rate with a 95% CI, mean points
      lost per miss, and points lost per GAMES_PER_REPORT net seat-games.

    How: the miss rate pools spots (misses over all spots), so a deal with many spots weighs more,
    as its spots do. The CI resamples whole deals (share_with_bootstrap_ci): spots of one deal share
    its cards and are not independent.
    """
    def field_of(row):
        return row["field"]

    def is_miss(row):
        return row["missed"]

    rates = share_with_bootstrap_ci(rows, field_of, is_miss, rng)

    # Points lost add up over misses only; a hit loses nothing.
    misses = {}
    points_lost = {}
    for row in rows:
        if row["field"] not in misses:
            misses[row["field"]] = 0
            points_lost[row["field"]] = 0
        if row["missed"]:
            misses[row["field"]] += 1
            points_lost[row["field"]] += row["points_lost"]

    table = []
    for field in rates:
        spots, miss_rate, low, high = rates[field]
        if misses[field] > 0:
            lost_per_miss = points_lost[field] / misses[field]
        else:
            lost_per_miss = 0.0
        lost_per_report = points_lost[field] / net_games_by_field[field] * GAMES_PER_REPORT
        table.append({"field": field, "spots": spots, "misses": misses[field], "miss_rate": float(miss_rate),
                      "low": float(low), "high": float(high), "points_lost_per_miss": lost_per_miss,
                      "net_games": net_games_by_field[field], "points_lost_per_1000_games": lost_per_report})
    return table


def sure_win_verdict(table):
    """
    The pass rule: True (a confirmed error) when the miss rate's CI sits above 0 in all of
    RARE_FIELDS. A field with no row does not clear, so a missing field can never pass.
    table: sure_win_table rows.
    """
    clears = 0
    for row in table:
        if row["field"] in RARE_FIELDS and row["low"] > 0:
            clears += 1
    return clears == len(RARE_FIELDS)


def replay_matches(rows, playout_rows):
    """
    Checks that the replay is the playout run's game: each spot's lead equals the playout row's
    move at the same deal, seat, turn and rng label. Spots with one legal lead have no playout row
    and are skipped. rows: deal_lead_verdicts rows; playout_rows: build_playout_values rows.
    Returns (matching, checked).
    """
    chosen_by_turn = {}
    for row in playout_rows:
        key = (row["deal"], row["seat"], row["turn_index"], str(row["rotation"]))
        chosen_by_turn[key] = row["action"]

    matching = 0
    checked = 0
    for row in rows:
        key = (row["deal"], row["seat"], row["turn_index"], str(row["rng_label"]))
        if key not in chosen_by_turn:
            continue
        checked += 1
        if chosen_by_turn[key] == row["action"]:
            matching += 1
    return matching, checked


def write_sure_wins(table, results_dir=RESULTS_DIR):
    """
    Writes sure_wins.csv and sure_wins.png: per field, the miss rate with its 95% CI, the spot count
    above it, and a line at 0 (a CI above it in every field is the confirmed error).
    table: sure_win_table rows.
    """
    with open(results_dir / "sure_wins.csv", "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=TABLE_COLUMNS)
        writer.writeheader()
        writer.writerows(table)

    colors = field_colors()
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    for field_index in range(len(RARE_FIELDS)):
        field = RARE_FIELDS[field_index]
        for row in table:
            if row["field"] != field:
                continue
            axis.errorbar(field_index, row["miss_rate"],
                          yerr=[[row["miss_rate"] - row["low"]], [row["high"] - row["miss_rate"]]],
                          fmt="o", color=colors[field], capsize=ERROR_BAR_CAP)
            axis.annotate(f"{row['misses']} of {row['spots']} spots", (field_index, row["high"]),
                          xytext=(0, LABEL_OFFSET_POINTS), textcoords="offset points", ha="center", fontsize=8)
    axis.axhline(0, color=ZERO_COLOR, linewidth=1, linestyle="--")
    # Half a slot of room either side, so the end labels clear the y axis.
    axis.set_xlim(-X_MARGIN, len(RARE_FIELDS) - 1 + X_MARGIN)
    axis.set_xticks(range(len(RARE_FIELDS)))
    axis.set_xticklabels(field_tick_labels())
    axis.set_ylabel("share of sure-win spots missed (95% CI)")
    axis.set_title(f"Missed sure wins (leads with ≤ {MAX_SURE_WIN_CARDS} cards), dev deals (seed 22)", fontsize=10)
    figure.tight_layout()
    figure.savefig(results_dir / "sure_wins.png", dpi=150)
    plt.close(figure)


def main(argv=None):
    """
    --field F: replays F's games (the playout run's deals), writes its spots and misses to runs/.
    --table: reads every field's spots and writes the results table, figure and verdict.
    argv: the arguments as a list; None reads the real command line.
    """
    parser = argparse.ArgumentParser(description="Missed sure wins on dev deals.")
    parser.add_argument("--field", choices=[SELF, HEURISTIC, STYLES], help="replay this field's games")
    parser.add_argument("--deals", type=int, help="number of dev deals (default: the playout run's)")
    parser.add_argument("--table", action="store_true", help="build the table from every field's spots")
    args = parser.parse_args(argv)

    if args.table:
        write_table_and_verdict()
        return

    deals = PLAYOUT_DEALS[args.field]
    if args.deals is not None:
        deals = args.deals
    net, history_window = load_net(DEV_NET_RUN)
    net_agent = functools.partial(checkpoint_agent, net, history_window)
    field_agents = []
    if args.field == STYLES:
        field_agents = styles_field_agents()
    # confirm=False: dev shuffles from the seed; select_deals refuses a test seed (0–2).
    deck_orders = select_deals(FOUR_PLAYERS, deals, DEV_DEAL_SEED, confirm=False)

    start = time.perf_counter()
    rows = []
    net_games = 0
    for deal_index in range(len(deck_orders)):
        for rng_label, seat_agents, net_seats in deal_games(args.field, deal_index, net_agent, field_agents):
            net_games += len(net_seats)
            for row in deal_lead_verdicts(deck_orders[deal_index], deal_index, FOUR_PLAYERS, seat_agents,
                                          net_seats, DEV_DEAL_SEED, rng_label):
                row["field"] = args.field
                rows.append(row)
    play_seconds = time.perf_counter() - start

    # The replay check against the playout run of the same deals.
    playout_path = PLAYOUTS_DIR / f"playouts_{args.field}_dev_n{PLAYOUT_DEALS[args.field]}_seed{DEV_DEAL_SEED}.jsonl"
    matches = replay_matches(rows, read_all_rows(playout_path))

    run_name = f"sure_wins_{args.field}_dev_n{deals}_seed{DEV_DEAL_SEED}"
    with open(PLAYOUTS_DIR / (run_name + ".jsonl"), "w") as spot_file:
        for row in rows:
            spot_file.write(json.dumps(row) + "\n")
    commit, uncommitted_code = git_state(REPO_ROOT)
    summary = {"field": args.field, "deals": deals, "seed": DEV_DEAL_SEED, "net": DEV_NET_RUN,
               "net_games": net_games, "spots": len(rows), "replay_matches": matches,
               "play_seconds": play_seconds, "git_commit": commit, "uncommitted_code": uncommitted_code}
    (PLAYOUTS_DIR / (run_name + ".json")).write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{run_name}: {len(rows)} spots in {net_games} net seat-games, {play_seconds:.1f} s")
    print(f"replayed lead = playout run's move: {matches[0]} of {matches[1]}")


def write_table_and_verdict():
    """Reads every field's spot file, writes sure_wins.{csv,png,json}, prints the table and verdict."""
    rows = []
    net_games_by_field = {}
    run_names = []
    for field in RARE_FIELDS:
        run_name = f"sure_wins_{field}_dev_n{PLAYOUT_DEALS[field]}_seed{DEV_DEAL_SEED}"
        run_names.append(run_name)
        for row in read_all_rows(PLAYOUTS_DIR / (run_name + ".jsonl")):
            rows.append(row)
        summary = json.loads((PLAYOUTS_DIR / (run_name + ".json")).read_text())
        net_games_by_field[field] = summary["net_games"]

    table = sure_win_table(rows, net_games_by_field, np.random.default_rng(BOOTSTRAP_SEED))
    error = sure_win_verdict(table)
    write_sure_wins(table)
    commit, uncommitted_code = git_state(REPO_ROOT)
    summary = {"runs": run_names, "max_sure_win_cards": MAX_SURE_WIN_CARDS, "table": table,
               "confirmed_error": error, "git_commit": commit, "uncommitted_code": uncommitted_code}
    (RESULTS_DIR / "sure_wins.json").write_text(json.dumps(summary, indent=2) + "\n")
    for row in table:
        print(f"{row['field']:9} spots {row['spots']:5} misses {row['misses']:4}  miss rate "
              f"{row['miss_rate']:.3f} [{row['low']:.3f}, {row['high']:.3f}]  lost per miss "
              f"{row['points_lost_per_miss']:.2f}  per 1000 games {row['points_lost_per_1000_games']:.1f}")
    print(f"confirmed error: {error}")


if __name__ == "__main__":
    main()
