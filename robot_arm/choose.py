"""Stage one: how many hidden layers each kind of network gets, from validation errors only.

The error of an architecture on a data set is the median validation error of its networks at the learning rate chosen
for that data set. The architecture with the lowest geometric mean over the data sets is the winner of its kind. Every
other one of the same kind that is not significantly different from it is tied (paired sign-flip test, Holm correction
over the architectures of that kind, p >= 0.05). Both go to stage two. The list is fixed here, before any test pose is
used.

    python robot_arm/choose.py

It writes two tables to figures/figure_robot_arm/extracted_data/: candidates.tsv (all) and winners.tsv (the kept ones).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))     # the repository

import numpy as np                                                  # noqa: E402

from common.stats import holm, paired_comparison                    # noqa: E402
from robot_arm.networks import WORDS                                # noqa: E402
from robot_arm.run import TABLES, items_of, path_of                 # noqa: E402

SIGNIFICANT = 0.05
COLUMNS = ["family", "version", "hidden_layers", "architecture", "parameters", "validation_error",
           "p_holm_against_best", "role"]


def write_table(name, columns, rows):
    """One line per row, the values separated by tabs."""
    lines = ["\t".join(columns)]
    for row in rows:
        lines.append("\t".join(str(value) for value in row))
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n")


def choose_kind(errors):
    """The rows of candidates.tsv for one kind. errors: {model: logarithm of its error on each data set}."""
    order = sorted(errors, key=lambda model: errors[model].mean())
    best = order[0]
    p_values = holm([paired_comparison(errors[model], errors[best])["p"] for model in order[1:]])
    rows = []
    for model, p in zip(order, [1.0, *p_values]):
        if model is best:
            role = "winner"
        elif p >= SIGNIFICANT:
            role = "tied"
        else:
            role = ""
        rows.append([model.family, model.version, len(model.hidden), model.name, model.parameters,
                     f"{np.exp(errors[model].mean()):.5g}", f"{p:.4f}", role])
    return rows


def main():
    candidates = []
    for family, version in WORDS:
        errors = {}
        for size, model in items_of("choose"):
            if (model.family, model.version) == (family, version):
                with np.load(path_of("choose", size, model)) as stored:
                    errors[model] = np.log(stored["validation"])
        candidates += choose_kind(errors)
    winners = [row for row in candidates if row[-1]]
    write_table("candidates.tsv", COLUMNS, candidates)
    write_table("winners.tsv", COLUMNS, winners)
    for row in winners:
        print("\t".join(str(value) for value in row))


if __name__ == "__main__":
    main()
