"""Score matched runs from portable CSVs. Use --export to refresh them from local NPZ files."""
import argparse
import csv
import itertools

import numpy as np

if __package__:
    from . import run
else:
    import run


def scores_path(variant):
    if variant == "full":
        return run.RESULTS / "full_scores.csv"
    return run.RESULTS / variant / "scores.csv"


def extract(alpha, variant):
    """Read the five main budgets in order, excluding the exploratory 20k endpoint."""
    with np.load(run.source(alpha, variant)) as data:
        np.testing.assert_array_equal(data["members"], list(run.NUMBERS))
        n = len(run.BUDGETS)
        np.testing.assert_array_equal(data["budgets"][:n], run.BUDGETS)
        if variant == "restricted" and "weights" in data:
            raw_q = data["weights"][..., 2:-1:3]
            if not np.all(np.isfinite(raw_q) & (raw_q <= np.float32(run.RAW_LIMIT))):
                raise ValueError("A checkpoint violates the Q limit")
        rates = data["rates"][data["chosen"][:, :n]]
        test, validation = data["test"][:, :n, :], data["validation"][:, :n, :]
        shape = (len(run.NUMBERS), n, run.STARTS)
        if test.shape != shape or validation.shape != shape:
            raise ValueError("Unexpected number of functions, budgets or starts")
        for i, member in enumerate(run.NUMBERS):
            for b, budget in enumerate(run.BUDGETS):
                for s in range(run.STARTS):
                    yield (alpha, member, budget, s, rates[i, b], float(validation[i, b, s]), float(test[i, b, s]))


def export():
    # Read all three conditions before changing any CSVs.
    rows = {}
    for variant in run.FILTERS:
        rows[variant] = []
        for alpha in run.FAMILIES:
            rows[variant] += extract(alpha, variant)
    for variant, scores in rows.items():
        with scores_path(variant).open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["alpha", "member", "iterations", "start", "learning_rate", "validation_mse", "test_mse"])
            writer.writerows(scores)


def load(variant):
    """Validate identities as well as counts, so comparisons always pair the same functions."""
    data = np.loadtxt(scores_path(variant), delimiter=",", skiprows=1)
    expected = list(itertools.product(run.FAMILIES, run.NUMBERS, run.BUDGETS, range(run.STARTS)))
    np.testing.assert_array_equal(data[:, :4], expected)
    if not np.isfinite(data).all() or (data[:, 4:] <= 0).any():
        raise ValueError(f"Invalid rate or error in {variant}")
    data = data.reshape(len(run.FAMILIES), len(run.NUMBERS), len(run.BUDGETS), run.STARTS, -1)
    rate, validation, test = data[..., 4], data[..., 5], data[..., 6]
    if (np.ptp(rate, axis=-1) != 0).any():
        raise ValueError("Expect one tuned rate per function and budget")
    pick = validation.argmin(axis=-1)
    chosen = np.take_along_axis(test, pick[..., None], axis=-1)[..., 0]
    return rate[..., 0], pick, chosen, np.median(test, axis=-1)


def analyse():
    rows = []
    for variant in run.FILTERS:
        rates, picks, chosen, medians = load(variant)
        # Each target has population RMS 1. Compute the error for each function first.
        for score, errors in (("validation_pick", chosen), ("median", medians)):
            percent = 100 * np.sqrt(errors)
            for i, alpha in enumerate(run.FAMILIES):
                for j, member in enumerate(run.NUMBERS):
                    for k, budget in enumerate(run.BUDGETS):
                        start = picks[i, j, k] if score == "validation_pick" else ""
                        rows.append((alpha, member, budget, variant, score, percent[i, j, k], rates[i, j, k], start))
    with (run.RESULTS / "comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["alpha", "member", "iterations", "filter", "score", "nrmse_percent",
                         "learning_rate", "picked_start_index_0_based"])
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="re-extract all scores, including full Q from Fourier")
    if parser.parse_args().export:
        export()
    analyse()
