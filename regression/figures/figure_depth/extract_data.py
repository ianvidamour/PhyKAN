#!/usr/bin/env python3
"""Writes the test error of every final network of the regression study (one row per network) to extracted_data/.
A setting whose networks are not finished is left out, and named."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

FIGURE_DIR = Path(__file__).resolve().parent
REPO = FIGURE_DIR.parents[2]                  # the project
sys.path.insert(0, str(REPO))

from regression.run_regression import FILTERS, FUNCTIONS, LAYERS, RESULTS, VERSIONS  # noqa: E402

COLUMNS = ("filters", "function", "layers", "version", "rate", "network", "error", "constant_error")
HEAD = ("# one row per final network; error = mean squared error on the test examples after training; constant_error = "
        "the same for always answering the mean of the training examples; source regression/results/networks")


def main():
    if not RESULTS.is_dir():
        sys.exit(f"No results in {RESULTS}: run regression/run_regression.py first.")
    rows = []
    for filters in FILTERS:
        for function in FUNCTIONS:
            for layers in LAYERS:
                for version in VERSIONS:
                    folder = RESULTS / f"filters_{filters}" / function / f"layers_{layers}" / version
                    if not (folder / "choice.json").exists():
                        print(f"not finished, left out: {filters} filters, {function}, {layers} layers, {version}")
                        continue
                    rate = json.loads((folder / "choice.json").read_text())["chosen"]
                    with np.load(folder / f"test_rate{rate:g}.npz") as stored:
                        errors = stored["errors"][:, -1]
                        constant = stored["constant_error"]
                    for k in range(len(errors)):
                        rows.append((filters, function, layers, version, f"{rate:g}", k + 1, repr(float(errors[k])),
                                     repr(float(constant[k]))))
    lines = [HEAD, "\t".join(COLUMNS)]
    for row in rows:
        lines.append("\t".join(str(value) for value in row))
    (FIGURE_DIR / "extracted_data" / "final_networks.tsv").write_text("\n".join(lines) + "\n")
    print(f"final_networks.tsv: {len(rows)} rows")


if __name__ == "__main__":
    main()
