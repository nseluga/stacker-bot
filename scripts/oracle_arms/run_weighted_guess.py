"""
Reads the weighted-guess ceiling on the keep_true ruler (stage plan `specialist_levers`, stage 2c
piece 12d; decision log 2026-12-12, "Pre-registered: reading rule for the weighted-guess ceiling").

The honest search curve says how good a guess about the rival hands must be before search beats
the specialist (keep_true ≳ 0.75). The weighted guess (weighted_guess.py) is the best guess
possible when the rivals' policy is known exactly. This script plays dev games with the epsilon
0.25 field in every seat, runs the weighted guess at the field's decisions, and scores its owner
odds the same way the owner probe was scored, so keep_true_scale.keep_true_with_ci converts them
to an equivalent keep_true p_eq unchanged.

The field net is the curve's specialist (run_cheating_search BASE_RUN, checkpoint 37500), so the
weighted guess's likelihood is exactly the field the curve was run against.

Run: PYTHONPATH=src:scripts .venv/bin/python scripts/oracle_arms/run_weighted_guess.py \
       --deals N --stride S --workers W --sampler weighted --samples K
     or --sampler mcmc --chains C --steps S (decision log 2026-12-12: uniform guessing fails the
     ESS bar, so the ceiling is read with MCMC)
     --max-unseen U keeps only decisions with at most U unseen cards (the late-game tuning runs,
     decision log 2026-12-14 "sampler tuning before building the search")
Softmax plan S3 (decision log 2026-12-20): --field mixed plays a mixed table instead of the ε field:
one searcher seat (the W512 specialist, where the search sits) and three rivals, the ε 0.25
specialist, the heuristic and the site's v0.1 net (W1024 seed 23), placed by mixed_field_seats so
each type sits in each place relative to the searcher equally often. Only the searcher's turns are
guessed, so every guess is of that mix of rivals. Run names get _field-mixed.

Blended-style guesser (decision log 2026-12-21, plan): --field styles seats the searcher with the
heuristic, greedy and the 60M net, rotated the same way. On that table --guesser blend judges every
rival by all three bots averaged, and --guesser told judges each rival by the bot really in its seat
(the yardstick, never shipped); both need --slip. --guesser q, the default, is the net's Q values
(hard top 3, or soft with --temperature). Run names get _field-styles and, e.g., _blend-slip0.05.

Output: results/specialist_analysis/weighted_guess/<run name>.{npz,json,csv}
"""

import argparse
import csv
import functools
import json
import multiprocessing
import random
import sys
import time
from pathlib import Path

import numpy as np

# The script lives in scripts/oracle_arms/; its siblings in scripts/ are imported by name.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_agents import git_state, select_deals
from oracle_arms.cheating_search import Softmax, noisy_specialist
from oracle_arms.run_cheating_search import (
    BOOTSTRAP_SEED,
    DEV_DEAL_SEED,
    NOISY_FIELD,
    STYLES_FIELD,
    field_agents_for,
    load_worker_net,
    worker_net,
)
from oracle_arms.run_eval_path import BASE_RUN, CHECKPOINT, load_run
from oracle_arms.weighted_guess import (
    DEFAULT_PLAY_MODEL,
    FIELD_EPSILON,
    FOUR_PLAYERS,
    BotStyles,
    field_game_decisions,
    mcmc_owner_odds,
    remember_answers,
    weighted_owner_odds,
)
from owner_probe.fit import floor_card_scores
from owner_probe.keep_true_scale import calibration_table, keep_true_with_ci

from stacker.cards import CONFIGS, deal_from_order
from stacker.dmc import checkpoint_agent
from stacker.encode import CARD_GRID_SIZE
from stacker.evaluate import mixed_table_agents
from stacker.game import HandState, apply_action
from stacker.heuristic import heuristic_agent
from stacker.oracle import NOT_UNSEEN, owner_labels
from stacker.style_profiles import draw_deals

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "results" / "specialist_analysis" / "weighted_guess"

# The loss of a card whose true owner got odds 0: -log 0. keep_true_scale reads exp(-loss) = 0.
RULED_OUT_LOSS = np.inf
# Label of each decision's guess rng, so guesses never share draws with the game's own rng.
GUESS_LABEL = "weighted-guess-guesses"
# Every array ceiling_deal_rows returns; main stacks each one over all deals.
ROW_FIELDS = ["card_losses", "floor_losses", "labels", "cards_left", "odds", "ess", "deal", "decision"]
# The pre-registered readability bar (decision log 2026-12-12): median ESS at least this.
MIN_MEDIAN_ESS = 20.0
# --max-unseen's default: keep decisions however many cards are unseen.
EVERY_DECISION = None
# --field values: the ε 0.25 field in every seat (every run before S3), or the S3 mixed table.
NOISY_GUESS_FIELD = "noisy"
MIXED_FIELD = "mixed"
# The mixed table's v0.1 rival: the net the site serves as specialist-v0.1.
V01_RUN = "4p1d_dmc_teapot_a24_u37500_seed23_width1024-adam-lr3e-4"
# --guesser values: the net's Q values, every rival judged by all three styles bots, or each rival
# judged by the bot really in its seat.
Q_GUESSER = "q"
BLEND_GUESSER = "blend"
TOLD_GUESSER = "told"
SEATS_PER_TABLE = 4
RIVALS_PER_TABLE = 3


def ceiling_deal_rows(net, history_window, deck_order, deal_index, seed, sampler, stride, max_unseen=EVERY_DECISION,
                      play_model=DEFAULT_PLAY_MODEL, seat_agents=None, snapshot_seats=None):
    """
    The weighted guess at every `stride`-th field decision of one dev game, scored like the probe.
    net, history_window: the field net. deck_order, deal_index, seed: the dev deal.
    sampler: owner odds at one decision, called as
      sampler(net, history_window, state, trace, deciding_seat, play_model, rng=rng) -> (odds, ess);
      weighted_owner_odds or mcmc_owner_odds with its sizes fixed (functools.partial). stride: keep decisions 0, stride, 2 * stride, ...
    max_unseen: EVERY_DECISION, or an int; of the stride's decisions, keep only those where the
      deciding seat has at most this many unseen cards (rivals' hands plus the aside).
    play_model: the guesser's model of the rivals (TopThree, Softmax or BotStyles); the field that plays the
      game stays noisy_specialist at FIELD_EPSILON unless seat_agents is given.
    seat_agents, snapshot_seats: as field_game_decisions takes them (the mixed table).
    Raises AssertionError if a rebuilt state does not match its snapshot.
    Returns a dict of arrays, one row per kept decision (D rows):
      card_losses float64 [D, CARD_GRID_SIZE]: -log of the weighted guess's odds on the true owner,
        0 on cells the seat can see, RULED_OUT_LOSS where the true owner got odds 0;
      floor_losses float64 [D, CARD_GRID_SIZE]: the same for the card-count floor;
      labels int64 [D, CARD_GRID_SIZE] and cards_left int64 [D, num_players], as the probe rows;
      odds float64 [D, CARD_GRID_SIZE, num_players]: the weighted guess's owner odds;
      ess float64 [D]; deal int64 [D]; decision int64 [D], the snapshot's index in the game.
    """
    snapshots = field_game_decisions(
        net, history_window, deck_order, deal_index, seed, FIELD_EPSILON, seat_agents, snapshot_seats)
    num_decks = CONFIGS[FOUR_PLAYERS].num_decks

    card_losses = []
    labels = []
    cards_left = []
    odds = []
    ess = []
    decisions = []
    for decision in range(0, len(snapshots), stride):
        snapshot = snapshots[decision]

        # Late-game runs skip decisions with more unseen cards than the limit.
        if max_unseen is not EVERY_DECISION:
            unseen_count = int(np.sum(snapshot["labels"] != NOT_UNSEEN))
            if unseen_count > max_unseen:
                continue

        # The real state at the decision: the fresh deal with the move list replayed.
        dealt = deal_from_order(deck_order, FOUR_PLAYERS)
        state = HandState(dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)
        for unused_seat, action in snapshot["trace"]:
            apply_action(state, action)
        # Self-check: the rebuilt state is the snapshot's, so the guesses re-deal the right cards.
        assert owner_labels(state, snapshot["seat"]).tolist() == snapshot["labels"].tolist()

        guess_rng = random.Random(f"{seed}:{deal_index}:{decision}:{GUESS_LABEL}")
        decision_odds, decision_ess = sampler(
            net, history_window, state, snapshot["trace"], snapshot["seat"], play_model, rng=guess_rng)

        # Score each unseen card by the odds given to its true owner, as the probe's card losses.
        decision_labels = snapshot["labels"]
        decision_losses = np.zeros(CARD_GRID_SIZE, dtype=np.float64)
        for cell in range(CARD_GRID_SIZE):
            owner = decision_labels[cell]
            if owner != NOT_UNSEEN:
                true_owner_odds = decision_odds[cell, owner]
                if true_owner_odds > 0.0:
                    decision_losses[cell] = -np.log(true_owner_odds)
                else:
                    decision_losses[cell] = RULED_OUT_LOSS

        card_losses.append(decision_losses)
        labels.append(decision_labels)
        cards_left.append(snapshot["cards_left"])
        odds.append(decision_odds)
        ess.append(decision_ess)
        decisions.append(decision)

    # A deal with no kept decision (e.g. the mixed table's searcher never reaches the late game)
    # still returns arrays of the right shapes, with 0 rows, so the deals stack.
    num_owners = FOUR_PLAYERS
    if len(decisions) == 0:
        empty_rows = {
            "card_losses": np.zeros((0, CARD_GRID_SIZE), dtype=np.float64),
            "floor_losses": np.zeros((0, CARD_GRID_SIZE), dtype=np.float64),
            "labels": np.zeros((0, CARD_GRID_SIZE), dtype=np.int64),
            "cards_left": np.zeros((0, num_owners), dtype=np.int64),
            "odds": np.zeros((0, CARD_GRID_SIZE, num_owners), dtype=np.float64),
            "ess": np.zeros(0, dtype=np.float64),
            "deal": np.zeros(0, dtype=np.int64),
            "decision": np.zeros(0, dtype=np.int64),
        }
        return empty_rows
    labels = np.array(labels, dtype=np.int64)
    cards_left = np.array(cards_left, dtype=np.int64)
    floor_losses, unused_floor_correct = floor_card_scores(cards_left, labels)

    deal = []
    for unused_decision in decisions:
        deal.append(deal_index)
    return {
        "card_losses": np.array(card_losses, dtype=np.float64),
        "floor_losses": floor_losses,
        "labels": labels,
        "cards_left": cards_left,
        "odds": np.array(odds, dtype=np.float64),
        "ess": np.array(ess, dtype=np.float64),
        "deal": np.array(deal, dtype=np.int64),
        "decision": np.array(decisions, dtype=np.int64),
    }


def mixed_field_seats(deal_index, searcher_agent, rival_agents):
    """
    The mixed table for one deal: (agents, searcher_seat).
    searcher_agent: the seat whose turns are guessed. rival_agents: the RIVALS_PER_TABLE rival types,
      in a fixed order. Returns a list of SEATS_PER_TABLE agents and the searcher's seat.
    The searcher sits in seat deal_index mod 4, and the rivals' order round the table shifts by one
    every 4 deals (stacker.evaluate.mixed_table_agents), so over 12 deals every rival type sits in
    every place relative to the searcher (just after, across, just before) equally often.
    """
    searcher_seat = deal_index % SEATS_PER_TABLE
    shift = (deal_index // SEATS_PER_TABLE) % RIVALS_PER_TABLE
    return mixed_table_agents(searcher_agent, rival_agents, searcher_seat, shift), searcher_seat


def styles_play_model(guesser, slip, deal_index, searcher_agent, rival_agents):
    """
    The BotStyles play model for one deal of the styles table.
    guesser: BLEND_GUESSER or TOLD_GUESSER. slip: float in (0, 1), as BotStyles takes it.
    deal_index, searcher_agent, rival_agents: as mixed_field_seats takes them, so the told guesser
      follows the same seat rotation as the game.
    The bots remember their answers for this deal only.
    """
    remembering_rivals = []
    for rival in rival_agents:
        remembering_rivals.append(remember_answers(rival))

    seat_bots = []
    if guesser == BLEND_GUESSER:
        for unused_seat in range(SEATS_PER_TABLE):
            seat_bots.append(remembering_rivals)
    else:
        # One bot per seat. The searcher's own entry is there to keep the seats lined up.
        seated_bots, unused_searcher_seat = mixed_field_seats(deal_index, searcher_agent, remembering_rivals)
        for bot in seated_bots:
            seat_bots.append([bot])
    return BotStyles(seat_bots, slip)


def load_guess_worker(field):
    """Pool initializer: BASE_RUN as the field net, plus the table's own net: v0.1 for the mixed
    table, the 60M net for the styles table."""
    if field == STYLES_FIELD:
        load_worker_net(BASE_RUN, STYLES_FIELD)
    else:
        load_worker_net(BASE_RUN, NOISY_FIELD)
    if field == MIXED_FIELD:
        worker_net["v0.1"], unused_config = load_run(V01_RUN)


def ceiling_deal_job(job):
    """
    Pool job: ceiling_deal_rows for one deal on the worker's field net. job is
    (deck_order, deal_index, seed, sampler, stride, max_unseen, play_model, field, guesser, slip).
    play_model is used as given for Q_GUESSER. The bot guessers' model is built here instead,
    because it depends on the deal's seating and its bots cannot be sent between processes.
    """
    deck_order, deal_index, seed, sampler, stride, max_unseen, play_model, field, guesser, slip = job
    net, history_window = worker_net["net"]
    seat_agents = None
    snapshot_seats = None

    def searcher(observation, actions, rng):
        return checkpoint_agent(net, history_window, observation, actions, rng)

    if field == STYLES_FIELD:
        rivals = field_agents_for(STYLES_FIELD, net, history_window, FIELD_EPSILON, worker_net["styles_net"])
        seat_agents, searcher_seat = mixed_field_seats(deal_index, searcher, rivals)
        snapshot_seats = [searcher_seat]
        if guesser != Q_GUESSER:
            play_model = styles_play_model(guesser, slip, deal_index, searcher, rivals)
    elif field == MIXED_FIELD:
        v01_net, v01_window = worker_net["v0.1"]

        def v01_rival(observation, actions, rng):
            return checkpoint_agent(v01_net, v01_window, observation, actions, rng)

        rivals = [noisy_specialist(net, history_window, FIELD_EPSILON), heuristic_agent, v01_rival]
        seat_agents, searcher_seat = mixed_field_seats(deal_index, searcher, rivals)
        snapshot_seats = [searcher_seat]
    return ceiling_deal_rows(net, history_window, deck_order, deal_index, seed, sampler, stride, max_unseen,
                             play_model, seat_agents, snapshot_seats)


def main(argv=None):
    """
    Runs the weighted guess over N dev deals in parallel workers, stacks the rows into one .npz,
    and writes the reading: p_eq with a 95% deal-bootstrap CI, the ESS checks of the
    pre-registered rule (.json), and the calibration table (.csv). Returns the .json path.
    """
    parser = argparse.ArgumentParser(description="Weighted-guess ceiling on the keep_true ruler, dev deals.")
    parser.add_argument("--deals", type=int, required=True, help="number of dev deals N")
    parser.add_argument("--sampler", choices=["weighted", "mcmc"], required=True, help="how guesses are drawn")
    parser.add_argument("--samples", type=int, help="weighted: guesses K per decision")
    parser.add_argument("--chains", type=int, help="mcmc: chains C per decision")
    parser.add_argument("--steps", type=int, help="mcmc: proposed swaps S per chain")
    parser.add_argument("--stride", type=int, required=True, help="keep every stride-th decision")
    parser.add_argument("--workers", type=int, default=1, help="processes; deals are split among them")
    parser.add_argument("--seed", type=int, default=DEV_DEAL_SEED, help="dev deal seed, >= 10")
    parser.add_argument("--max-unseen", type=int, default=EVERY_DECISION,
                        help="keep only decisions with at most this many unseen cards")
    parser.add_argument("--field", choices=(NOISY_GUESS_FIELD, MIXED_FIELD, STYLES_FIELD), default=NOISY_GUESS_FIELD,
                        help="the games guessed in: the ε 0.25 field everywhere, the S3 mixed table, or the styles table")
    parser.add_argument("--temperature", type=float,
                        help="guess with Softmax(T) rivals instead of the hard top-3 model (softmax plan S1)")
    parser.add_argument("--guesser", choices=(Q_GUESSER, BLEND_GUESSER, TOLD_GUESSER), default=Q_GUESSER,
                        help="who judges the rivals' moves: the net's Q, all styles bots, or each seat's own bot")
    parser.add_argument("--slip", type=float, help="blend and told: chance a bot makes a move other than its own")
    args = parser.parse_args(argv)
    if args.guesser == Q_GUESSER:
        if args.slip is not None:
            parser.error("--slip needs --guesser blend or told")
    else:
        if args.field != STYLES_FIELD:
            parser.error("--guesser blend and told need --field styles")
        if args.temperature is not None:
            parser.error("--temperature belongs to --guesser q")
        if args.slip is None or not 0.0 < args.slip < 1.0:
            parser.error("--guesser blend and told need --slip between 0 and 1")
    # The bot guessers replace this model with their own in ceiling_deal_job.
    if args.temperature is None:
        play_model = DEFAULT_PLAY_MODEL
    elif args.temperature > 0.0:
        play_model = Softmax(args.temperature)
    else:
        parser.error("--temperature must be > 0")

    # The sampler with its sizes fixed, and a run name that says which one and how big.
    if args.sampler == "weighted":
        if args.samples is None:
            parser.error("--sampler weighted needs --samples")
        sampler = functools.partial(weighted_owner_odds, samples=args.samples)
        sampler_name = f"k{args.samples}"
    else:
        if args.chains is None or args.steps is None:
            parser.error("--sampler mcmc needs --chains and --steps")
        sampler = functools.partial(mcmc_owner_odds, chains=args.chains, steps=args.steps)
        sampler_name = f"mcmc_c{args.chains}_s{args.steps}"

    # confirm=False: dev shuffles from the seed; select_deals refuses a test seed (0-2).
    deck_orders = select_deals(FOUR_PLAYERS, args.deals, args.seed, confirm=False)
    jobs = []
    for deal_index in range(len(deck_orders)):
        jobs.append((deck_orders[deal_index], deal_index, args.seed, sampler, args.stride, args.max_unseen, play_model,
                     args.field, args.guesser, args.slip))

    # Each field becomes one list of per-deal arrays, in deal order (imap keeps job order).
    start = time.perf_counter()
    columns = {}
    for field in ROW_FIELDS:
        columns[field] = []
    # The worker loads the field net, BASE_RUN (the net the guesser scores with), and the table's own net if it has one.
    with multiprocessing.Pool(args.workers, initializer=load_guess_worker, initargs=(args.field,)) as pool:
        for deal_rows in pool.imap(ceiling_deal_job, jobs):
            for field in ROW_FIELDS:
                columns[field].append(deal_rows[field])
            print(f"deal done: {len(columns['deal'])} of {args.deals}", flush=True)
    seconds = time.perf_counter() - start

    # Concatenate along axis 0, so row i of every array is decision i of the run.
    arrays = {}
    for field in ROW_FIELDS:
        arrays[field] = np.concatenate(columns[field])

    # p_eq with a CI from resampling whole deals, read exactly as the owner probe was.
    unseen = (arrays["labels"] != NOT_UNSEEN).astype(np.float64)
    times_picked = draw_deals(args.deals, np.random.default_rng(BOOTSTRAP_SEED))
    reading = keep_true_with_ci(arrays["card_losses"], arrays["floor_losses"], unseen, arrays["deal"], times_picked)
    calibration = calibration_table(arrays["odds"], arrays["labels"], arrays["cards_left"])

    # ESS checks: an ESS of 0 marks a decision where every guess was ruled out.
    num_rows = len(arrays["deal"])
    median_ess = float(np.median(arrays["ess"]))
    share_no_guesses = float(np.mean(arrays["ess"] == 0.0))

    run_name = f"ceiling_dev_n{args.deals}_seed{args.seed}_{sampler_name}_stride{args.stride}"
    if args.max_unseen is not EVERY_DECISION:
        run_name = run_name + f"_u{args.max_unseen}"
    if args.field == MIXED_FIELD:
        run_name = run_name + "_field-mixed"
    elif args.field == STYLES_FIELD:
        run_name = run_name + "_field-styles"
    if args.temperature is not None:
        run_name = run_name + f"_soft-T{args.temperature:g}"
    if args.guesser != Q_GUESSER:
        run_name = run_name + f"_{args.guesser}-slip{args.slip:g}"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(OUTPUT_DIR / (run_name + ".npz"), **arrays)

    calibration_path = OUTPUT_DIR / (run_name + ".csv")
    with open(calibration_path, "w", newline="") as calibration_file:
        writer = csv.DictWriter(calibration_file, fieldnames=list(calibration[0].keys()))
        writer.writeheader()
        for row in calibration:
            writer.writerow(row)

    commit, uncommitted_code = git_state(REPO_ROOT)
    summary = {
        "field_net": BASE_RUN,
        "checkpoint": CHECKPOINT,
        "deals": args.deals,
        "seed": args.seed,
        "sampler": args.sampler,
        "samples": args.samples,
        "chains": args.chains,
        "steps": args.steps,
        "stride": args.stride,
        "max_unseen": args.max_unseen,
        "temperature": args.temperature,
        "field": args.field,
        "guesser": args.guesser,
        "slip": args.slip,
        "workers": args.workers,
        "decisions": num_rows,
        "seconds": seconds,
        "seconds_per_decision_per_worker": seconds * args.workers / num_rows,
        "mean_true_probability": float(reading["mean_true_probability"]),
        "chance_hit_rate": float(reading["chance_hit_rate"]),
        "p_equivalent": float(reading["p_equivalent"]),
        "p_equivalent_low": float(reading["p_equivalent_low"]),
        "p_equivalent_high": float(reading["p_equivalent_high"]),
        "median_ess": median_ess,
        "share_ess_zero": share_no_guesses,
        "median_ess_clears_bar": median_ess >= MIN_MEDIAN_ESS,
        "git_commit": commit,
        "uncommitted_code": uncommitted_code,
    }
    summary_path = OUTPUT_DIR / (run_name + ".json")
    summary_path.write_text(json.dumps(summary, indent=2))

    print(f"decisions: {num_rows}")
    print(f"seconds: {seconds:.1f} ({summary['seconds_per_decision_per_worker']:.2f} per decision per worker)")
    print(f"p_eq: {summary['p_equivalent']:.3f} [{summary['p_equivalent_low']:.3f}, {summary['p_equivalent_high']:.3f}]")
    print(f"median ESS: {median_ess:.1f}; share with ESS 0: {share_no_guesses:.3f}")
    print(f"output: {summary_path}")
    return summary_path


if __name__ == "__main__":
    main()
