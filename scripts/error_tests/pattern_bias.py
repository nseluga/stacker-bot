"""
T5 pattern_bias (stage plan `specialist_analysis`, stage 4).

Does the net's Q favor some move types more against weak fields than against itself? Per decision,
each move type's error (playout - Q) is taken relative to a reference move at the same decision, so
the decision's own luck cancels. The shift is a field's mean minus self's, paired over shared deals.
"""

from error_tests.common import BIAS, FIELDS, HEURISTIC, SELF, SHIFT, STYLES, top_move_index

from stacker.style_profiles import PASS_LABEL, SINGLE, share_difference_with_bootstrap_ci, share_with_bootstrap_ci


def pattern_errors(rows):
    """
    T5's per-decision records. For each move type P a decision offers (other than its reference),
    the error of P's top-Q move (playout - Q) minus the reference's error at the same decision.
    The reference is the pass on a follow and the top-Q single on a lead.
    Returns dicts: deal, group ((lead or follow, P)), value.
    """
    records = []
    for row in rows:
        if row["leading"]:
            situation = "lead"
            reference = SINGLE
        else:
            situation = "follow"
            reference = PASS_LABEL

        def has_reference(index):
            return row["move_patterns"][index] == reference
        reference_index = top_move_index(row, has_reference)
        if reference_index is None:
            continue
        reference_error = row["playout_values"][reference_index] - row["q_values"][reference_index]

        patterns = []
        for label in row["move_patterns"]:
            if label != reference and label not in patterns:
                patterns.append(label)
        for label in patterns:
            def has_label(index, label=label):
                return row["move_patterns"][index] == label
            index = top_move_index(row, has_label)
            error = row["playout_values"][index] - row["q_values"][index]
            records.append({"deal": row["deal"], "group": (situation, label), "value": error - reference_error})
    return records


def pattern_bias_rows(joined_by_field, rng):
    """
    T5 pattern_bias. Per field and (lead or follow, move type): the mean relative error; and for
    the heuristic and styles fields, the shift = field minus self, paired over the deals both
    played. A shift that clears 0 the same way in both is a ranking that moves against weak fields.
    """
    table_rows = []
    records_by_field = {}
    for field in FIELDS:
        records_by_field[field] = pattern_errors(joined_by_field[field])

    def group_of(record):
        return record["group"]

    def value_of(record):
        return record["value"]

    for field in FIELDS:
        means = share_with_bootstrap_ci(records_by_field[field], group_of, value_of, rng)
        for group, (n, mean, low, high) in means.items():
            table_rows.append({"test": "pattern_bias", "subset": f"{group[0]} {group[1]}", "field": field, "type": BIAS,
                               "x": None, "y": n, "mean": float(mean), "low": low, "high": high})

    for field in (HEURISTIC, STYLES):
        field_deals = set()
        for record in records_by_field[field]:
            field_deals.add(record["deal"])
        self_records = []
        for record in records_by_field[SELF]:
            if record["deal"] in field_deals:
                self_records.append(record)
        shifts = share_difference_with_bootstrap_ci(records_by_field[field], self_records, group_of, value_of, rng)
        for group, (n_field, n_self, shift, low, high) in shifts.items():
            table_rows.append({"test": "pattern_bias", "subset": f"{group[0]} {group[1]}", "field": field, "type": SHIFT,
                               "x": n_field, "y": n_self, "mean": float(shift), "low": low, "high": high})
    return table_rows
