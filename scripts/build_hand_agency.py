"""
Agency by hand strength on dev deals (stage plan `specialist_analysis`, headroom H2).

H2 asks for which hands playing better changes the score. Each agent (net, heuristic, random) sits
in one seat against 3 heuristics, once per rotation, so every (deal, seat) hand is played by every
agent with the same cards. Its points in that hand, minus the heuristic's points in the same hand,
is how much its play moved the result. Grouped by the hand's strength (the dev net's opening Q, from
the stage 1 self-play table), the gaps show where skill matters and where the cards decide.
Dev deals only: there is no confirm path, so sealed deals are never loaded.
Run from the repo root, e.g. the 20-deal timing probe:
    PYTHONPATH=src:scripts .venv/bin/python scripts/build_hand_agency.py --deals 20
Output: results/specialist_analysis/hand_agency.{csv,png} and hand_agency.json (arguments, git
commit, seconds), plus hand_agency_points.png (the same table as raw points on the 0–2 scale).
Redraw both figures from the CSV, no games:
    PYTHONPATH=src:scripts .venv/bin/python scripts/build_hand_agency.py --deals 1000 --plot
"""

import argparse
import csv
import functools
import json
import time
from pathlib import Path

import matplotlib

# Draw to files only; no window opens.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from build_seed_agreement import DEV_NET_RUN, DEV_NET_TABLE, load_net
from evaluate_agents import git_state, select_deals
from plot_value_profiles import decile_edges, opening_decisions, q_decile, read_all_rows

from stacker.agents import random_agent
from stacker.dmc import checkpoint_agent
from stacker.evaluate import rotated_seats, rotation_scores
from stacker.heuristic import heuristic_agent
from stacker.style_profiles import share_with_bootstrap_ci

# Every net here is a 4p1d specialist.
FOUR_PLAYERS = 4
# The agent holds one seat (1 vs 3), seat 0 at rotation 0.
ONE_SEAT = (0,)
# The stage's dev deal seed (stage plan specialist_analysis).
DEV_DEAL_SEED = 22
# Seeds the bootstrap's resampling, so a rerun gives the same CI.
BOOTSTRAP_SEED = 0
# Every gap is an agent's points minus this agent's points on the same hand.
REFERENCE_AGENT = "heuristic"
POINTS = "points"
GAP = "gap vs heuristic"
REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results" / "specialist_analysis"
TABLE_COLUMNS = ["agent", "bin", "measure", "n", "value", "low", "high"]
FIGURE_SIZE = (8, 5)
# Soft charcoal for the net; a lighter warm gray for random. CI bands are the same color, faint.
AGENT_COLORS = {"net": "#3a3630", "random": "#9a948a", "heuristic": "#2f6f99"}
# The most one hand can pay: 2 points for going out first.
MAX_POINTS = 2
# Draw order (bottom to top) and the horizontal nudge that keeps each agent's CI bar visible.
POINTS_AGENTS = ["random", "heuristic", "net"]
AGENT_NUDGE = {"random": -0.15, "heuristic": 0.0, "net": 0.15}
BAND_ALPHA = 0.2


def seat_points_by_hand(agents, deck_orders, field_agent, seed):
    """
    Each agent's points in every hand of every deal, playing alone against the field.
    agents: {name: agent}, each played in one seat. deck_orders: list of deals; position = deal_index.
    field_agent: the 3 other seats. seed: names the agent rng per deal and rotation, as
    evaluate.rotation_scores does, so the heuristic's own rows replay the same games for every agent.
    Returns one dict per (agent, deal, seat): agent, deal, seat, points (2 / 1 / 0).
    """
    rows = []
    for name, agent in agents.items():
        for deal_index in range(len(deck_orders)):
            # One score per rotation: the points of the one seat the agent held in it.
            scores = rotation_scores(deck_orders[deal_index], FOUR_PLAYERS, agent, field_agent, ONE_SEAT,
                                     seed, deal_index)
            for rotation in range(FOUR_PLAYERS):
                # The seat the agent held in this rotation names the hand it played.
                seat = rotated_seats(ONE_SEAT, rotation, FOUR_PLAYERS)[0]
                rows.append({"agent": name, "deal": deal_index, "seat": seat, "points": scores[rotation]})
    return rows


def agency_table(points_rows, decision_rows, rng):
    """
    Each agent's points, and its gap to the heuristic, per opening-strength decile.
    points_rows: seat_points_by_hand rows (agent, deal, seat, points); must include REFERENCE_AGENT.
    decision_rows: the stage 1 dev-net self-play table on the same dev deals (deal numbers match:
      both are positions in select_deals). rng: a numpy Generator, so a seed replays the CIs.
    Returns a list of dicts (agent, bin, measure, n, value, low, high): per agent and decile ("01" =
      weakest hand), measure POINTS = mean points, and for every agent but the heuristic, measure GAP
      = mean of (its points − the heuristic's points) on the same (deal, seat).

    How: a hand's strength is the dev net's Q at that seat's first decision in self-play, cut into
    the same equal-count deciles as the opening-strength figure. The gap is taken per hand before
    averaging, so the cards cancel out of it and only the play differs. CIs resample whole deals
    (share_with_bootstrap_ci), since a deal's 4 hands share one shuffle.
    """
    # The decile of every hand dealt, from its opening Q.
    opening_rows = opening_decisions(decision_rows)
    bin_of_opening = functools.partial(q_decile, decile_edges(opening_rows))
    decile_of_hand = {}
    for row in opening_rows:
        decile_of_hand[(row["deal"], row["seat"])] = bin_of_opening(row)

    def decile_of(row):
        return decile_of_hand[(row["deal"], row["seat"])]

    def points_of(row):
        return row["points"]

    # The heuristic's points on each hand, the baseline every gap is taken against.
    reference_points = {}
    for row in points_rows:
        if row["agent"] == REFERENCE_AGENT:
            reference_points[(row["deal"], row["seat"])] = row["points"]

    # Split rows by agent; for the others, one gap row per hand against the heuristic's same hand.
    rows_by_agent = {}
    gap_rows_by_agent = {}
    for row in points_rows:
        agent = row["agent"]
        if agent not in rows_by_agent:
            rows_by_agent[agent] = []
            gap_rows_by_agent[agent] = []
        rows_by_agent[agent].append(row)
        if agent != REFERENCE_AGENT:
            gap = row["points"] - reference_points[(row["deal"], row["seat"])]
            gap_rows_by_agent[agent].append({"deal": row["deal"], "seat": row["seat"], "points": gap})

    # Mean and deal-bootstrap CI per decile, for points and (non-heuristic agents) the gap.
    table = []
    for agent in rows_by_agent:
        measures = [(POINTS, rows_by_agent[agent])]
        if agent != REFERENCE_AGENT:
            measures.append((GAP, gap_rows_by_agent[agent]))
        for measure, rows in measures:
            by_bin = share_with_bootstrap_ci(rows, decile_of, points_of, rng)
            for bin_name in sorted(by_bin):
                n, value, low, high = by_bin[bin_name]
                table.append({"agent": agent, "bin": bin_name, "measure": measure, "n": n,
                              "value": float(value), "low": low, "high": high})
    return table


def write_hand_agency(table, deals, results_dir=RESULTS_DIR):
    """
    Writes the agency table to hand_agency.csv and draws hand_agency.png: x = opening-strength decile
    (01 weakest to 10 strongest), y = mean gap to the heuristic on the same hand, one line per
    non-heuristic agent with its 95% CI as a band, and a 0 line (playing like the heuristic).
    table: agency_table rows. deals: the number of dev deals, for the title.
    """
    with open(results_dir / "hand_agency.csv", "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=TABLE_COLUMNS)
        writer.writeheader()
        writer.writerows(table)

    # The gap rows of each agent, in decile order (agency_table lists bins sorted).
    gap_rows_by_agent = {}
    for row in table:
        if row["measure"] == GAP:
            if row["agent"] not in gap_rows_by_agent:
                gap_rows_by_agent[row["agent"]] = []
            gap_rows_by_agent[row["agent"]].append(row)

    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    for agent, rows in gap_rows_by_agent.items():
        positions = []
        values = []
        lows = []
        highs = []
        for row in rows:
            positions.append(int(row["bin"]))
            values.append(row["value"])
            lows.append(row["low"])
            highs.append(row["high"])
        color = AGENT_COLORS[agent]
        axis.plot(positions, values, color=color, linewidth=2, marker="o", markersize=5, label=agent)
        axis.fill_between(positions, lows, highs, color=color, alpha=BAND_ALPHA, linewidth=0)

    axis.axhline(0, color=AGENT_COLORS["net"], linewidth=1, linestyle="--")
    axis.set_xticks(range(1, 11))
    axis.set_xlabel("hand strength: decile of the dev net's opening Q (1 = weakest)")
    axis.set_ylabel("points per hand minus the heuristic's, same hand (95% CI)")
    axis.set_title(f"Agency by hand strength: one seat vs 3 heuristics, dev deals (n={deals}, seed 22)")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(results_dir / "hand_agency.png", dpi=150)
    plt.close(figure)


def write_hand_points(table, deals, results_dir=RESULTS_DIR):
    """
    The same table as raw points: x = opening-strength decile, y = mean points per hand (0 to 2), one
    dot per agent with its 95% CI, a vertical bar from the heuristic's dot to the net's (the net's
    gain) and to random's (random's loss), and a dashed line at MAX_POINTS. Shows why the gaps change:
    weak hands sit near 0 for everyone, strong hands near the ceiling.
    table: agency_table rows. deals: the number of dev deals, for the title. Writes hand_agency_points.png.
    """
    # {agent: {decile: row}} of the POINTS rows.
    points = {}
    for row in table:
        if row["measure"] == POINTS:
            if row["agent"] not in points:
                points[row["agent"]] = {}
            points[row["agent"]][int(row["bin"])] = row

    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    # Gap bars first, so the dots sit on top: heuristic to net, heuristic to random.
    for decile, heuristic_row in points[REFERENCE_AGENT].items():
        for agent in ["net", "random"]:
            axis.plot([decile, decile], [heuristic_row["value"], points[agent][decile]["value"]],
                      color=AGENT_COLORS[agent], linewidth=4, alpha=0.35, solid_capstyle="butt")

    for agent in POINTS_AGENTS:
        positions = []
        values = []
        errors = [[], []]
        for decile in sorted(points[agent]):
            row = points[agent][decile]
            positions.append(decile + AGENT_NUDGE[agent])
            values.append(row["value"])
            errors[0].append(row["value"] - row["low"])
            errors[1].append(row["high"] - row["value"])
        axis.errorbar(positions, values, yerr=errors, fmt="o", color=AGENT_COLORS[agent], markersize=6,
                      capsize=2, label=agent)

    axis.axhline(MAX_POINTS, color=AGENT_COLORS["net"], linewidth=1, linestyle="--")
    axis.text(5.5, MAX_POINTS + 0.03, "most a hand can score", ha="center", va="bottom", fontsize=8)
    # Headroom above the ceiling holds its label and the legend, clear of the data.
    axis.set_ylim(0, MAX_POINTS + 0.35)
    axis.set_xticks(range(1, 11))
    axis.set_xlabel("hand strength: decile of the dev net's opening Q (1 = weakest)")
    axis.set_ylabel("mean points per hand (95% CI)")
    axis.set_title(f"Points by hand strength: one seat vs 3 heuristics, dev deals (n={deals}, seed 22)\n"
                   "bars: net's gain and random's loss against the heuristic on the same hands")
    axis.legend(frameon=False, loc="upper left", ncol=len(POINTS_AGENTS))
    figure.tight_layout()
    figure.savefig(results_dir / "hand_agency_points.png", dpi=150)
    plt.close(figure)


def read_agency_table(csv_path):
    """The agency table back from its CSV, numbers as numbers."""
    table = []
    with open(csv_path) as csv_file:
        for row in csv.DictReader(csv_file):
            table.append({"agent": row["agent"], "bin": row["bin"], "measure": row["measure"], "n": int(row["n"]),
                          "value": float(row["value"]), "low": float(row["low"]), "high": float(row["high"])})
    return table


def main(argv=None):
    """
    Parses the command line, plays net, heuristic and random in one seat against 3 heuristics on N
    dev deals, builds the agency table against the stage 1 dev-net table's opening Q, writes the
    CSV, figure and a summary, and prints each agent's mean gap. argv: arguments as a list; None reads
    the real command line. Returns the figure's path.
    """
    parser = argparse.ArgumentParser(description="Agency by hand strength vs 3 heuristics, dev deals.")
    parser.add_argument("--deals", type=int, required=True, help="number of dev deals N (the table has 1000)")
    parser.add_argument("--seed", type=int, default=DEV_DEAL_SEED, help="dev deal seed; the table is seed 22")
    parser.add_argument("--plot", action="store_true", help="redraw both figures from the CSV, no games")
    args = parser.parse_args(argv)

    if args.plot:
        table = read_agency_table(RESULTS_DIR / "hand_agency.csv")
        write_hand_agency(table, args.deals)
        write_hand_points(table, args.deals)
        return RESULTS_DIR / "hand_agency_points.png"

    # The dev net in the test seat; the heuristic is both the reference and the field.
    net, history_window = load_net(DEV_NET_RUN)
    agents = {"net": functools.partial(checkpoint_agent, net, history_window),
              REFERENCE_AGENT: heuristic_agent, "random": random_agent}

    # confirm=False: dev shuffles from the seed; select_deals refuses a test seed (0–2).
    deck_orders = select_deals(FOUR_PLAYERS, args.deals, args.seed, confirm=False)

    start = time.perf_counter()
    points_rows = seat_points_by_hand(agents, deck_orders, heuristic_agent, args.seed)
    play_seconds = time.perf_counter() - start

    # Deciles come from all 1,000 hands' opening Q, so a probe uses the same edges as the full run.
    table = agency_table(points_rows, read_all_rows(DEV_NET_TABLE), np.random.default_rng(BOOTSTRAP_SEED))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    write_hand_agency(table, args.deals)
    write_hand_points(table, args.deals)

    commit, uncommitted_code = git_state(REPO_ROOT)
    summary = {
        "net": DEV_NET_RUN,
        "field": REFERENCE_AGENT,
        "deals": args.deals,
        "seed": args.seed,
        "play_seconds": play_seconds,
        "git_commit": commit,
        "uncommitted_code": uncommitted_code,
    }
    (RESULTS_DIR / "hand_agency.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"hand_agency dev n{args.deals} seed{args.seed}: {play_seconds:.1f} s")
    for row in table:
        if row["measure"] == GAP:
            print(f"{row['agent']} decile {row['bin']}: {row['value']:+.3f} [{row['low']:+.3f}, {row['high']:+.3f}]")
    return RESULTS_DIR / "hand_agency.png"


if __name__ == "__main__":
    main()
