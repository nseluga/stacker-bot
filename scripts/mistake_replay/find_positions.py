"""
Picks which of the net's choices to re-deal and replay (stage plan `mistake_replay`, "Find positions").

Re-dealing is the expensive step, so not every choice can be tested. A choice where the 2nd or 3rd
move beat the net's own move on the real deal is always kept. The other choices are sampled, because
a real mistake often ties on one deal; each one kept is weighted by how many choices it stands for.
"""

# Starting share of unflagged choices kept, for the pilot. In older saved hands the 2nd move beat the
# top one about 10% of the time, so this keeps roughly as many unflagged choices as flagged ones.
PILOT_KEEP_RATE = 0.10


def find_positions(rows, rng, keep_rate=PILOT_KEEP_RATE):
    """
    Keeps every flagged choice and a weighted random sample of the unflagged ones.
    rows: the net's choices in one game, from decision_table.move_playout_values with top_moves.
    rng: random.Random used only for this sampling. It draws once per unflagged choice, so the same
      seed keeps the same choices.
    keep_rate: chance of keeping an unflagged choice, above 0 and at most 1.
    Returns a list of new rows in play order, each with two fields added:
      flagged (True if another played-out move scored more than the net's move) and
      weight (how many choices this one stands for).

    Mechanism. A flagged choice is always kept, so it stands for itself: weight 1. An unflagged one is
    kept with chance keep_rate, so it stands for 1 / keep_rate choices. On average over the coin
    flips, a weighted total over the kept rows equals the plain total over every choice.
    """
    if not 0 < keep_rate <= 1:
        raise ValueError(f"keep_rate must be above 0 and at most 1, got {keep_rate}")

    kept_rows = []
    for row in rows:
        # A tie is not a miss: another move must score strictly more than the one the net played.
        chosen_value = row["playout_values"][row["chosen_index"]]
        flagged = False
        for value in row["playout_values"]:
            # None marks a move outside the net's top few, which was never played out.
            if value is not None and value > chosen_value:
                flagged = True

        if flagged:
            weight = 1.0
        elif rng.random() < keep_rate:
            weight = 1.0 / keep_rate
        else:
            continue

        # Copy, so the caller's rows are not changed.
        kept_row = dict(row)
        kept_row["flagged"] = flagged
        kept_row["weight"] = weight
        kept_rows.append(kept_row)
    return kept_rows
