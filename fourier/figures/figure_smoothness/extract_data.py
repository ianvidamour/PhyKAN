"""Rebuilds every table of the figure in extracted_data/ from the training runs in fourier/results/. Trains nothing.
Press Run, or: python fourier/figures/figure_smoothness/extract_data.py

candidates.tsv, winners.tsv   stage one: all 51 architectures, and the networks kept (choose.py)
errors.tsv, tests.tsv         stage two: the test errors and the tests (compare.py)
functions.tsv                 panels b to d: function 1 of each family, what each of its five inputs adds
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
sys.path[:0] = [str(STUDY), str(STUDY.parent)]          # the study, and the repository for common/

import choose                                           # noqa: E402
import compare                                          # noqa: E402
from smoothness.functions import HARMONICS, Function    # noqa: E402
from smoothness.models import INPUTS                    # noqa: E402
from smoothness.run import FAMILIES                     # noqa: E402


def functions():
    lines = ["# Function 1 of each kind: what each of its five inputs adds to the output.", "alpha\tinput\tx\ty"]
    x = np.linspace(0, 1, 2 * HARMONICS + 1)
    for alpha in FAMILIES:
        for i in range(INPUTS):
            points = np.zeros((len(x), INPUTS))
            points[:, i] = x
            y = Function(INPUTS, alpha, 1)(points)
            y = y - y[:-1].mean()                       # each part is a sum of whole waves, so its own average is zero
            for a, b in zip(x, y):
                lines.append(f"{alpha}\t{i + 1}\t{a:.3f}\t{b:.5f}")
    (HERE / "extracted_data" / "functions.tsv").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    choose.main()
    compare.main()
    functions()
