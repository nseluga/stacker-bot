"""
Readings of the owner probe (stage plan `specialist_levers`, stage 2b).

Every reading guesses, for each unseen card, which owner holds it, as a probability per owner,
and is scored per decision row so the report can resample whole deals for its CI. Each reading
returns the same three per-row numbers: the summed log-loss over the row's unseen cards, how
many of those cards its top guess gets right, and how many unseen cards the row has. The mean
log-loss is then sum(loss) / sum(cards), and accuracy sum(correct) / sum(cards).

The floor is the reading with no knowledge of the cards themselves: a rival holding 6 of the 12
unseen cards holds any one of them with probability 6 / 12. Anything a probe learns beyond it is
information about which cards, not just how many.

The probe (fit_owner_probe) is linear and starts from the floor: its logits are log(floor prior)
plus a linear map of the input, and the map starts at zero. So it only has to learn what the
input adds beyond the card counts, and with nothing to learn it stays at the floor. Fitting
follows the standard probe recipe (Alain & Bengio 2016; Hewitt & Liang 2019): linear, scored
on held-out data, checked with a control task (labels shuffled across deals, in the tests).

The linear map is low-rank, A = L R (Hewitt & Liang 2019 §3): R squeezes the input into r
learned directions and L reads card x owner logits off them, with no ReLU between, so the probe
is still a linear map. A full-width map (1,024 x 416 weights from ~1,440 training deals) learned
each game's activations instead of owners and never beat the floor on held-out deals; sharing r
directions across every card and owner leaves it no room to memorize single games (decision
log 2026-12-09, capacity diagnostics).

The MLP probe (fit_owner_probe with nonlinear=True) is the ceiling reading: one hidden ReLU
layer of W units between the input and the logits, so it can read clues that are combinations
of inputs ("passed on a pair while a 2 was still out"), which no linear map can. It keeps the
floor start (output layer at zero) and the same split, decay grid and early stopping; W is
picked on validation from a narrow grid, since wider probes memorize (Hewitt & Liang 2019 run
MLP probes and find them more accurate but less selective).
"""

import numpy as np
import torch
from torch import nn

from owner_probe.labels import NOT_UNSEEN
from stacker.encode import CARD_GRID_SIZE

# Deal split: TEST_SHARE of deals are held out for scoring; VALIDATION_SHARE of the rest pick
# the weight decay and the stopping epoch. Split by deal, so no game's rows sit on both sides.
TEST_SHARE = 0.20
VALIDATION_SHARE = 0.10
SPLIT_SEED = 22
# Training: Adam on minibatches, stop once validation loss has not improved for PATIENCE epochs.
LEARNING_RATE = 1e-3
BATCH_SIZE = 1024
MAX_EPOCHS = 200
PATIENCE = 5
# L2 strengths and probe sizes tried; the pair with the lowest validation loss is kept. A size
# is the rank of the linear probe, or the hidden width of the MLP probe.
WEIGHT_DECAYS = (1e-4, 1e-3, 1e-2)
RANKS = (4, 16, 64)
MLP_WIDTHS = (16, 64, 256)
# Fit on every training deal unless a learning curve asks for fewer.
FULL_TRAIN_SHARE = 1.0
# The probe kinds, as recorded in the fit result.
LINEAR_PROBE = "linear"
MLP_PROBE = "mlp"


def floor_log_loss(cards_left, labels):
    """
    Scores the card-count prior: P(owner j holds an unseen card) = cards_left[j] / unseen total,
    the same for every unseen card in the row. Closed form, no fitting.
    cards_left: int [N, O], cards held per owner label (O = rivals + aside).
    labels: int [N, CARD_GRID_SIZE], owner label per card, NOT_UNSEEN where not unseen.
    Returns (loss_sums, correct_counts, card_counts), each float64 [N]: per row, the summed
    negative log probability of the true owner, the unseen cards whose true owner is the
    prior's top guess (the owner with the most cards, first one on a tie), and the unseen cards.
    """
    card_losses, card_correct = floor_card_scores(cards_left, labels)
    card_counts = (labels != NOT_UNSEEN).sum(axis=1).astype(np.float64)
    return card_losses.sum(axis=1), card_correct.sum(axis=1), card_counts


def floor_card_scores(cards_left, labels):
    """
    The card-count prior's score on every card, before summing over the row (slices of the
    grid are then summed by the caller).
    cards_left: int [N, O]. labels: int [N, CARD_GRID_SIZE], NOT_UNSEEN where not unseen.
    Returns (card_losses, card_correct), each float64 [N, CARD_GRID_SIZE]: the negative log
    probability of the true owner, and 1 where the prior's top guess is the true owner; both 0
    on cells that are not unseen.
    """
    num_rows = len(labels)
    card_losses = np.zeros(labels.shape)
    card_correct = np.zeros(labels.shape)

    for row in range(num_rows):
        # The prior: each owner's share of the unseen cards.
        owner_probabilities = cards_left[row] / cards_left[row].sum()
        top_guess = np.argmax(owner_probabilities)

        unseen = labels[row] != NOT_UNSEEN
        true_owners = labels[row][unseen]
        card_losses[row, unseen] = -np.log(owner_probabilities[true_owners])
        card_correct[row, unseen] = true_owners == top_guess

    return card_losses, card_correct


def keep_train_share(train_rows, deals, share):
    """
    The training rows of the first `share` of the training deals, for a learning curve.
    train_rows: int [R], row indices from split_deals. deals: int [N]. share: float in (0, 1].
    Returns int [R'], sorted. The training deals are shuffled once with SPLIT_SEED and a prefix is
    kept, so a smaller share is always inside a larger one: the curve then shows the effect of
    more data, not of different deals.
    """
    train_deals = np.unique(deals[train_rows])
    np.random.default_rng(SPLIT_SEED).shuffle(train_deals)
    num_kept = int(round(share * len(train_deals)))
    kept_deals = train_deals[:num_kept]
    return train_rows[np.isin(deals[train_rows], kept_deals)]


def split_deals(deals):
    """
    Splits rows into train, validation and test by deal, from a seeded shuffle of the deal ids.
    deals: int [N], the deal of each row.
    Returns (train_rows, validation_rows, test_rows), int arrays of row indices.
    """
    deal_ids = np.unique(deals)
    np.random.default_rng(SPLIT_SEED).shuffle(deal_ids)
    num_test = int(round(TEST_SHARE * len(deal_ids)))
    test_deals = deal_ids[:num_test]
    rest = deal_ids[num_test:]
    num_validation = int(round(VALIDATION_SHARE * len(rest)))
    validation_deals = rest[:num_validation]
    train_deals = rest[num_validation:]

    train_rows = np.flatnonzero(np.isin(deals, train_deals))
    validation_rows = np.flatnonzero(np.isin(deals, validation_deals))
    test_rows = np.flatnonzero(np.isin(deals, test_deals))
    # Every row is in exactly one part, so no deal can be on two sides.
    assert len(train_rows) + len(validation_rows) + len(test_rows) == len(deals)
    return train_rows, validation_rows, test_rows


def log_floor_prior(cards_left):
    """
    log P(owner j) = log(cards_left j / unseen total) per row, -inf for an owner with no cards.
    cards_left: int [N, O]. Returns float32 torch [N, O].
    """
    counts = torch.as_tensor(cards_left, dtype=torch.float32)
    totals = counts.sum(dim=1, keepdim=True)
    # Every decision row has some unseen cards (a rival still holds cards while the hand goes on).
    assert bool((totals > 0).all())
    return torch.log(counts / totals)


def build_probe(num_features, num_outputs, rank):
    """
    The low-rank linear probe: features [B, num_features] -> R -> [B, rank] -> L -> [B, num_outputs].
    L (the output layer) starts at zero, so an untrained probe adds nothing to the floor. R starts
    at PyTorch's random default: were it zero too, L's gradient (R x) would be zero and neither
    layer would ever move.
    """
    squeeze = nn.Linear(num_features, rank, bias=False)
    read_out = nn.Linear(rank, num_outputs)
    nn.init.zeros_(read_out.weight)
    nn.init.zeros_(read_out.bias)
    return nn.Sequential(squeeze, read_out)


def build_mlp_probe(num_features, num_outputs, width):
    """
    The MLP probe: features [B, num_features] -> Linear -> [B, width] -> ReLU -> Linear -> [B, num_outputs].
    The output layer starts at zero, so an untrained probe adds nothing to the floor. The hidden
    layer starts at PyTorch's random default: were it zero, every ReLU would output 0, the output
    layer's gradient would be 0, and nothing would ever train.
    """
    hidden = nn.Linear(num_features, width)
    read_out = nn.Linear(width, num_outputs)
    nn.init.zeros_(read_out.weight)
    nn.init.zeros_(read_out.bias)
    return nn.Sequential(hidden, nn.ReLU(), read_out)


def probe_log_probabilities(probe, features, log_prior):
    """
    The probe's log P(owner) for every card of every row.
    probe: maps [B, F] to [B, CARD_GRID_SIZE * O] (build_probe or build_mlp_probe). features: float32 [B, F]. log_prior: [B, O].
    Returns float32 [B, CARD_GRID_SIZE, O]; an owner with no cards gets -inf.
    """
    num_owners = log_prior.shape[1]
    # One logit per (card, owner): the floor's log prior, the same for every card, plus the
    # probe's correction. -inf plus a number stays -inf, so an empty owner stays impossible.
    corrections = probe(features).view(-1, CARD_GRID_SIZE, num_owners)
    logits = corrections + log_prior.unsqueeze(1)
    # Softmax over the owner axis: each card's owners share probability 1.
    return torch.log_softmax(logits, dim=-1)


def true_owner_log_probabilities(log_probabilities, labels):
    """
    log P(true owner) per card, and which cards are unseen.
    log_probabilities: float32 [B, CARD_GRID_SIZE, O]. labels: int64 torch [B, CARD_GRID_SIZE].
    Returns (values float32 [B, CARD_GRID_SIZE], unseen bool [B, CARD_GRID_SIZE]); a value where
    unseen is False is meaningless and must be masked by the caller.
    """
    unseen = labels != NOT_UNSEEN
    # A seen cell's label is -1, not an owner; read owner 0 there instead, and callers drop it
    # with the mask. They use torch.where or indexing, not a product: owner 0 may be -inf there,
    # and -inf times 0 is nan.
    safe_labels = torch.where(unseen, labels, torch.zeros_like(labels))
    values = log_probabilities.gather(2, safe_labels.unsqueeze(2)).squeeze(2)
    return values, unseen


def copy_weights(probe):
    """A detached copy of the probe's weights, to restore the best epoch later."""
    weights = {}
    for name, value in probe.state_dict().items():
        weights[name] = value.clone()
    return weights


def card_scores(log_probabilities, labels):
    """
    The probe's score on every card, before summing over the row.
    log_probabilities: float32 [B, CARD_GRID_SIZE, O]. labels: int64 torch [B, CARD_GRID_SIZE].
    Returns (card_losses, card_correct, unseen), float64 numpy [B, CARD_GRID_SIZE]: the negative
    log probability of the true owner, 1 where the top guess is the true owner, and 1 on unseen
    cards; card_losses and card_correct are 0 on cells that are not unseen.
    """
    true_log_probabilities, unseen = true_owner_log_probabilities(log_probabilities, labels)
    card_losses = torch.where(unseen, -true_log_probabilities, torch.zeros_like(true_log_probabilities))

    top_guesses = log_probabilities.argmax(dim=2)
    correct = unseen & (top_guesses == labels)
    return card_losses.double().numpy(), correct.double().numpy(), unseen.double().numpy()


def row_scores(log_probabilities, labels):
    """
    Per-row (loss_sums, correct_counts, card_counts), float64 numpy [B], over unseen cards only.
    log_probabilities: float32 [B, CARD_GRID_SIZE, O]. labels: int64 torch [B, CARD_GRID_SIZE].
    """
    card_losses, card_correct, unseen = card_scores(log_probabilities, labels)
    return card_losses.sum(axis=1), card_correct.sum(axis=1), unseen.sum(axis=1)


def fit_owner_probe(features, labels, cards_left, deals,
                    learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE, nonlinear=False, sizes=None,
                    train_share=FULL_TRAIN_SHARE):
    """
    Fits the owner probe on one input and scores it on held-out deals.
    features: float [N, F], one input per decision row (raw inputs, z, or one hidden layer).
    labels: int [N, CARD_GRID_SIZE] from owner_labels. cards_left: int [N, O]. deals: int [N].
    learning_rate, batch_size: Adam's, defaults LEARNING_RATE and BATCH_SIZE (tests use smaller).
    nonlinear: False for the low-rank linear probe, True for the MLP probe.
    sizes: ranks (linear) or hidden widths (MLP) tried; default RANKS or MLP_WIDTHS.
    train_share: share of the training deals fit on (keep_train_share); validation and test
      deals are the same at every share, so every share is scored on the same cards.
    Returns a dict:
      loss_sums, correct_counts, card_counts: float64 [T], per test row, as floor_log_loss.
      card_losses, card_correct: float64 [T, CARD_GRID_SIZE], the same scores per card (0 on cells
        that are not unseen), so the report can score any slice of the cards.
      test_probabilities: float64 [T, CARD_GRID_SIZE, O], the probe's P(owner j) for every cell
        and owner, so a calibration check can score every guess, not only the true owner's.
      test_rows: int [T], the row indices scored. train_rows: int [R], the rows fit on.
      probe_kind: LINEAR_PROBE or MLP_PROBE. size, weight_decay, epochs: the chosen fit.
      validation_loss: mean log-loss per unseen card on the validation deals at the chosen fit.
      settings: one dict per (size, weight decay) tried, with its size, weight_decay, epochs and
        validation_loss, so the report can show where the choice sits in the grid.
    """
    if nonlinear:
        probe_kind = MLP_PROBE
        build = build_mlp_probe
        default_sizes = MLP_WIDTHS
    else:
        probe_kind = LINEAR_PROBE
        build = build_probe
        default_sizes = RANKS
    if sizes is None:
        sizes = default_sizes

    train_rows, validation_rows, test_rows = split_deals(deals)
    if train_share < FULL_TRAIN_SHARE:
        train_rows = keep_train_share(train_rows, deals, train_share)

    # Standardize with train rows only, so held-out rows add nothing to the fit. A feature that
    # never varies in train is divided by 1 and so stays 0 after centering.
    features = np.asarray(features, dtype=np.float32)
    means = features[train_rows].mean(axis=0)
    stds = features[train_rows].std(axis=0)
    stds[stds == 0] = 1.0
    inputs = torch.from_numpy((features - means) / stds)

    label_tensor = torch.as_tensor(labels, dtype=torch.int64)
    log_prior = log_floor_prior(cards_left)
    num_owners = log_prior.shape[1]

    def mean_loss(probe, rows):
        """Mean log-loss per unseen card over the given rows."""
        with torch.no_grad():
            log_probabilities = probe_log_probabilities(probe, inputs[rows], log_prior[rows])
            loss_sums, correct_counts, card_counts = row_scores(log_probabilities, label_tensor[rows])
        return loss_sums.sum() / card_counts.sum()

    # Every (size, weight decay) pair is fit; the one with the lowest validation loss is kept.
    grid = []
    for size in sizes:
        for weight_decay in WEIGHT_DECAYS:
            grid.append((size, weight_decay))

    best = None
    settings = []
    for size, weight_decay in grid:
        # Zero start: the probe begins exactly at the floor and moves only if the input helps.
        torch.manual_seed(SPLIT_SEED)
        probe = build(inputs.shape[1], CARD_GRID_SIZE * num_owners, size)
        optimizer = torch.optim.Adam(probe.parameters(), lr=learning_rate, weight_decay=weight_decay)

        best_validation = mean_loss(probe, validation_rows)
        best_state = copy_weights(probe)
        best_epoch = 0
        epochs_without_gain = 0
        for epoch in range(1, MAX_EPOCHS + 1):
            order = train_rows[torch.randperm(len(train_rows)).numpy()]
            for start in range(0, len(order), batch_size):
                batch = order[start:start + batch_size]
                log_probabilities = probe_log_probabilities(probe, inputs[batch], log_prior[batch])
                true_log_probabilities, unseen = true_owner_log_probabilities(
                    log_probabilities, label_tensor[batch])
                # Mean over the batch's unseen cards; seen cells are left out by the mask.
                loss = -true_log_probabilities[unseen].mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            validation_loss = mean_loss(probe, validation_rows)
            if validation_loss < best_validation:
                best_validation = validation_loss
                best_state = copy_weights(probe)
                best_epoch = epoch
                epochs_without_gain = 0
            else:
                epochs_without_gain = epochs_without_gain + 1
                if epochs_without_gain >= PATIENCE:
                    break

        settings.append({
            "size": size,
            "weight_decay": weight_decay,
            "epochs": best_epoch,
            "validation_loss": best_validation,
        })
        if best is None or best_validation < best["validation_loss"]:
            probe.load_state_dict(best_state)
            best = {
                "probe": probe,
                "validation_loss": best_validation,
                "size": size,
                "weight_decay": weight_decay,
                "epochs": best_epoch,
            }

    with torch.no_grad():
        log_probabilities = probe_log_probabilities(best["probe"], inputs[test_rows], log_prior[test_rows])
        card_losses, card_correct, unseen = card_scores(log_probabilities, label_tensor[test_rows])
        test_probabilities = log_probabilities.exp().double().numpy()
    return {
        "loss_sums": card_losses.sum(axis=1),
        "correct_counts": card_correct.sum(axis=1),
        "card_counts": unseen.sum(axis=1),
        "card_losses": card_losses,
        "card_correct": card_correct,
        "test_probabilities": test_probabilities,
        "test_rows": test_rows,
        "train_rows": train_rows,
        "probe_kind": probe_kind,
        "size": best["size"],
        "weight_decay": best["weight_decay"],
        "epochs": best["epochs"],
        "validation_loss": best["validation_loss"],
        "settings": settings,
    }
