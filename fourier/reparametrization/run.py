"""Reproduce missing original and restricted runs on Metal. Only --train starts work."""
import argparse
from contextlib import contextmanager
import math
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT.parent), str(ROOT.parents[1])]

from smoothness.models import models
from smoothness.networks import LOG_Q0, LOG_QSPAN, WIDTH
from smoothness.protocol import BUDGETS, STARTS, run_model, save
from smoothness.run import FAMILIES, MEMBERS, path_of
from smoothness.training import laptop
from smoothness.training.gpu.program import write_program

RESULTS = ROOT / "results"
BLOCK = MEMBERS["measure"][1]
NUMBERS = range(BLOCK[0], BLOCK[1] + 1)
FILTERS = ("original", "restricted", "full")
original, = (n for n in models() if n.family == "phykan" and not n.hidden and not n.filter)
full, = (n for n in models() if n.family == "phykan" and not n.hidden and n.filter == "q")
assert original.parameters == full.parameters == 61 and BLOCK == (221, 240)

# Invert the existing raw-to-Q transform at the original cascade's maximum.
Q_LIMIT = 0.5
fraction = (math.log10(Q_LIMIT) - LOG_Q0) / LOG_QSPAN
RAW_LIMIT = WIDTH * math.log(fraction / (1 - fraction))


def source(alpha, variant):
    if variant == "full":
        return path_of("measure", alpha, BLOCK, full)
    return RESULTS / variant / f"alpha_{alpha}.npz"


def restricted_program(network, *args):
    """Add only the projection to the shared Adam update, including during tuning."""
    assert network == full and network.output_bias and network.shapes[0][-1] == 3
    code = write_program(network, *args)
    marker = "w[i] -= a * m / (sqrt(s) * c + "
    if code.count(marker) != 1:
        raise RuntimeError("Check the projection point in the shared Metal trainer.")
    pos = code.index(";", code.index(marker)) + 1
    # Every third parameter is raw Q. The final bias has index 60.
    projection = f"\n            if (i % 3 == 2 && w[i] > {RAW_LIMIT:.12f}f) w[i] = {RAW_LIMIT:.12f}f;"
    return code[:pos] + projection + code[pos:]


@contextmanager
def restrict_q():
    """Keep the constrained kernel local to this run, including the shader cache."""
    laptop.program.cache_clear()
    try:
        with patch.object(laptop, "write_program", restricted_program):
            yield
    finally:
        laptop.program.cache_clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="train the missing files of the comparison only")
    args = parser.parse_args()
    for alpha in FAMILIES:
        for variant in FILTERS:
            path = source(alpha, variant)
            if path.exists():
                print("Available", path)
            elif variant == "full":
                print("External Fourier result absent. Use the committed scores for analysis.", path)
            elif not args.train:
                print("Missing locally", path)
            else:
                print("Training", path, flush=True)
                if variant == "restricted":
                    with restrict_q():
                        data = run_model(full, alpha, NUMBERS, "laptop", budgets=BUDGETS)
                else:
                    data = run_model(original, alpha, NUMBERS, "laptop", budgets=BUDGETS)
                save(path, data)


if __name__ == "__main__":
    main()
