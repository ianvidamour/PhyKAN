"""Arithmetic checks for MATHS.md, ERROR_LIMIT.md and READINGS.md. No training or chip simulation.

From the repository root, in the project Python environment, run
    python -B development/recalibration/check_maths.py
"""
import csv
from fractions import Fraction
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from robot_arm.models import widths  # noqa: E402
from robot_arm.networks import CURVES, INPUTS, OUTPUTS, parameters_of  # noqa: E402


def check_counts():
    """Use the actual width selector. Count sums and connections separately."""
    for family, expected in (("phykan", (1965, 35)), ("standard", (2000, 89))):
        hidden = widths(family, layers=3, size=2000)
        sizes = (INPUTS, *hidden, OUTPUTS)
        sums = sum(sizes[1:])
        edges = sum(m * n for m, n in zip(sizes, sizes[1:]))
        parameters = 3 * CURVES * edges + OUTPUTS if family == "phykan" else edges + sums
        assert parameters == parameters_of(family, hidden)
        assert (parameters, sums) == expected
        print(f"{family} {sizes}  {parameters} parameters, {sums} sums, {2 * sums} correction values")


def check_worst_error():
    """Exact fractions in the two-input example. A collision provides the lower bound."""
    gx, gy = Fraction(11, 10), Fraction(9, 10)
    x0 = Fraction(9, 11)
    assert gx * x0 == gy  # Same reading at (x0, 0) and (0, 1)
    lower = (1 - x0) / 2
    gain, offset = Fraction(10, 11), Fraction(1, 11)
    # The signed error is linear, so its extremes occur at corners.
    upper = max(abs(gain * (gx * x + gy * y) + offset - x - y) for x in (0, 1) for y in (0, 1))
    assert lower == upper == Fraction(1, 11)
    print(f"Two-input example  lower bound = achieved worst error = {lower}")

    # Two nonmonotone lists. Compare separate sweeps with all nine pairs, using a nonzero reference.
    first, second = [3, -1, 5], [4, 1, 3]
    grid = np.add.outer(first, second)
    reference = grid[1, 1]
    changes = (grid[:, 1] - reference, grid[1, :] - reference)
    for extreme in (min, max):
        assert extreme(grid.flat) == reference + sum(extreme(row) for row in changes)
    assert 1 + 16 * (9 - 1) == 129


def check_fits():
    """Four equally weighted input pairs. The first fit follows transfer.py, the second predicts z directly."""
    x = np.array([-1., -1., 1., 1.])
    y = np.array([-1., 1., -1., 1.])
    for weight, gain_x, gain_y, bend in [(1, 1.1, 1.1, 0), (1, 1.1, 0.9, 0), (2, 1.3, 0.8, 0.3)]:
        z = x + weight * y
        # The extra x*y term is orthogonal to both x and y on these four points.
        u = 3 + gain_x * x + gain_y * weight * y + bend * x * y
        power = 1 + weight ** 2
        a = (gain_x + weight ** 2 * gain_y) / power
        v = ((gain_x - a) ** 2 + weight ** 2 * (gain_y - a) ** 2 + bend ** 2) / power
        scale = np.polyfit(z, u, 1)[0]
        inverse = u / scale - (u / scale - z).mean()
        best = np.polyval(np.polyfit(u, z, 1), u)
        errors = [np.mean((estimate - z) ** 2) / z.var() for estimate in (inverse, best)]
        np.testing.assert_allclose(errors, [v / a ** 2, v / (a ** 2 + v)], atol=1e-14)
        print(f"A = {a:g}, V = {v:g}  relative MSE  inverse {errors[0]:.8g}, direct {errors[1]:.8g}")
    # When the gain vanishes, averaging the target is optimal. The inverse does not exist.
    z, u = x + y, x - y
    assert np.dot(z, u) == 0
    np.testing.assert_allclose(np.polyval(np.polyfit(u, z, 1), u), z.mean(), atol=1e-14)


def check_bound():
    """Check the two offsets and the arithmetic of the bound. The general proof is in READINGS.md."""
    def peak(x):
        return 1 / math.sqrt(1 + 25 * (2 ** x - 2 ** (-x)) ** 2)

    d, a, tolerance = 16, 0.10, 0.01
    for t, expected in [(0.01, 10), (0.001, 0)]:
        drop = peak(a) - peak(a + 2 * t)
        required = max(0, math.ceil(d * (1 - 2 * tolerance / drop)))
        assert required == expected
        print(f"t = {t:g}  drop {drop:.8f}, lower bound at nine readings {drop * 7 / 32:.8f}, "
              f"necessary readings at least {required}")

    # Two inputs. The first measured row adds them, so it cannot see the direction (1, -1).
    w = np.array([[1, 1], [3, -2], [0, 1]])
    v = np.array([0.01, -0.01])
    x = np.array([a, -a])
    assert (w @ v)[0] == 0
    np.testing.assert_allclose(w @ x + w @ v, w @ (x + 2 * v) - w @ v)


def check_saved_results():
    """Recount static mismatch outcomes, keeping only controllers with no original falls."""
    folder = ROOT / "hardware_transfer/results/chip_errors"
    rows = []
    for path in sorted(folder.glob("*.tsv")):
        with path.open() as f:
            rows.extend(csv.DictReader(f, delimiter="\t"))
    eligible = [row for row in rows if int(row["falls_trained"]) == 0]
    failed = [sum(int(row[key]) > 0 for row in eligible)
              for key in ("falls_loaded", "falls_reread", "falls_measured")]
    assert (len(rows), len(eligible), failed) == (360, 347, [56, 0, 0])
    print(f"Stored CartPole results  {len(eligible)} eligible, failures {failed} (loaded, sums, full)")


if __name__ == "__main__":
    check_counts()
    check_worst_error()
    check_fits()
    check_bound()
    check_saved_results()
