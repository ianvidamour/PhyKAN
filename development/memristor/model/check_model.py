"""Is the model of the memristor unit right? Eight checks, no training, about a minute. Press Run.

1  formula    the exact solution (unit.py) put back into the two equations, against the same formula with the library's
              omega function, and against an independent solution of the two equations (root finding)
2  gradient   the gradient of the exact solution, with respect to the input and to the five settings, against small
              differences
3  solver     the step-by-step solver of the paper's published code against the exact solution: were the data of the
              trained copy of the circuit right?
4  device     the law written in the Methods (sinh, both directions) against the law in the code (exp, one direction)
5  printed    the transfer equation printed in the Methods: does its curve turn?
6  curves     both equations fitted to the curves printed in the supplement (printed_curves.tsv)
7  repository the circuit file of the repository's memristor study against this folder's unit
8  copy       the paper's trained copy of the circuit against the exact solution, inside and outside the inputs it
              was trained on; and its gradient against the exact one
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))                                    # the repository

import numpy as np                                                          # noqa: E402
import torch                                                                # noqa: E402
from scipy.optimize import brentq, least_squares                            # noqa: E402
from scipy.special import wrightomega                                       # noqa: E402

from development.memristor.model import unit                                # noqa: E402
from development.memristor.model.unit import RANGES, REAL                   # noqa: E402

UNITS = 300                                     # random units of checks 1 to 3, inside the ranges of the paper's code
SWEPT = {"R": "R", "RS": "Rs", "RL": "RL", "alpha": "alpha", "Io": "I0"}    # panel of the supplement: the setting it varies
COPY = HERE / "trained_copy.npz"                # the paper's trained copy as plain numbers (read_trained_copy.py)


def as_tensors(chosen):
    return {name: torch.as_tensor(value, dtype=REAL) for name, value in chosen.items()}


def settings(numbers):
    """The five settings of unit.py, as plain arrays."""
    return {name: value.numpy() for name, value in unit.settings(torch.as_tensor(numbers, dtype=REAL)).items()}


def output(v, **chosen):
    """The exact solution of unit.py, for plain arrays."""
    return unit.output(torch.as_tensor(v, dtype=REAL), **as_tensors(chosen)).numpy()


def with_library(v, RL, R, Rs, alpha, I0):
    """The same formula written again with the library's omega function."""
    rho = RL / (R + RL)
    k = alpha * (rho * R + Rs)
    return rho * v - rho * R / k * wrightomega(np.log(k * I0) + alpha * (1 + rho) * v).real


def independent(v, RL, R, Rs, alpha, I0, both_directions):
    """The output as the root of the first equation, the current inside it as the root of the second; bisection."""
    def current_at(drive):
        if both_directions:
            rest = lambda i: i - I0 * np.sinh(alpha * (drive - Rs * i))     # noqa: E731
            low, high = (0.0, drive / Rs) if drive >= 0 else (drive / Rs, 0.0)
        else:
            rest = lambda i: i - I0 * np.exp(alpha * (drive - Rs * i))      # noqa: E731
            low, high = 0.0, max(I0, drive / Rs)
        return low if low == high else brentq(rest, low, high, xtol=1e-300, rtol=1e-15, maxiter=500)

    def first_equation(out, vin):
        return out - RL * ((vin - out) / R - current_at(out + vin))
    return np.array([brentq(first_equation, -abs(vin) - 1, abs(vin) + 1, args=(vin,), xtol=1e-15, rtol=1e-15,
                            maxiter=500) for vin in v])


def original_solver(v, RL, R, Rs, alpha, I0):
    """As in the paper's published code: least squares on the two equations, each input started from the last answer."""
    def rests(unknowns, vin):
        out, current = unknowns
        return np.array([out - RL * ((vin - out) / R - current),
                         current - I0 * np.exp(np.clip(alpha * ((out + vin) - current * Rs), -100, 100))])
    guess, found = np.array([0.0, 1e-6]), []
    for vin in v:
        guess = least_squares(rests, guess, args=(vin,), method="trf", max_nfev=5000).x
        found.append(guess[0])
    return np.array(found)


def printed(v, RL, R, Rs, alpha, I0):
    """The transfer equation as printed in the Methods: V = RL((v - V)/R + I), I = I0 exp(alpha((v - V) - Rs I))."""
    across = np.linspace(0, 1, 4001)                                        # v - V
    current = wrightomega(np.log(alpha * Rs * I0) + alpha * across).real / (alpha * Rs)
    out = RL * (across / R + current)
    return np.interp(v, across + out, out)


def check_formula(random):
    rests, library, roots = 0.0, 0.0, 0.0
    for numbers in random.random((UNITS, 5)):
        v = np.sort(random.random(25))
        chosen = settings(numbers)
        out = output(v, **chosen)
        current = unit.current(torch.as_tensor(v, dtype=REAL), **as_tensors(chosen)).numpy()
        first = out - chosen["RL"] * ((v - out) / chosen["R"] - current)
        second = current / (chosen["I0"] * np.exp(chosen["alpha"] * (out + v - chosen["Rs"] * current))) - 1
        rests = max(rests, np.abs(first).max(), np.abs(second).max())
        library = max(library, np.abs(out - with_library(v, **chosen)).max())
        roots = max(roots, np.abs(out - independent(v, both_directions=False, **chosen)).max())
    print(f"1  formula: {UNITS} random units, 25 inputs each: put back, the two equations hold to {rests:.0e}; the exact "
          f"solution differs from the library's omega by at most {library:.0e} V and from root finding by {roots:.0e} V")
    return max(rests, library, roots) < 1e-10


def exact_gradient(x):
    """Gradient of the exact solution with respect to the input x[:, 0] and the five numbers x[:, 1:]."""
    x = torch.as_tensor(x, dtype=REAL).requires_grad_(True)
    unit.output(x[:, 0], **unit.settings(x[:, 1:])).sum().backward()
    return x.grad.numpy()


def check_gradient(random):
    x = random.random((2000, 6))
    step = 1e-6
    by_differences = np.zeros_like(x)
    for column in range(6):
        up, down = x.copy(), x.copy()
        up[:, column] += step
        down[:, column] -= step
        by_differences[:, column] = (output(up[:, 0], **settings(up[:, 1:])) - output(down[:, 0], **settings(down[:, 1:]))) / (2 * step)
    gradient = exact_gradient(x)
    worst = np.abs(gradient - by_differences).max() / np.abs(gradient).max()
    print(f"2  gradient: 2,000 random points, the input and the five settings: the gradient agrees with small differences "
          f"to {worst:.0e} of its largest value")
    return worst < 1e-6


def check_solver(random):
    differences = []
    for numbers in random.random((100, 5)):
        v = np.sort(random.random(200))
        differences.append(np.abs(original_solver(v, **settings(numbers)) - output(v, **settings(numbers))).max())
    print(f"3  solver: 100 random units, 200 inputs each: the original solver and the exact solution differ by at most "
          f"{max(differences):.0e} V")
    return max(differences) < 1e-5


def check_device(random):
    same, halved, mirror = [], [], []
    v = np.linspace(0, 1, 21)
    for numbers in random.random((UNITS // 2, 5)):
        chosen = settings(numbers)
        both = independent(v, both_directions=True, **chosen)
        same.append(np.abs(both - output(v, **chosen)).max())
        halved.append(np.abs(both - output(v, **{**chosen, "I0": chosen["I0"] / 2})).max())
        mirror.append(np.abs(independent(-v, both_directions=True, **chosen) + both).max())
    print(f"4  device: for inputs from 0 to 1 V, sinh with I0 against exp with the same I0: up to {1000 * max(same):.0f} mV; "
          f"against exp with half the I0: up to {1000 * max(halved):.2f} mV")
    print(f"           for negative inputs a two-way device gives the mirror image (to {max(mirror):.0e} V); "
          f"a one-way device gives a straight line")
    return max(halved) < 1e-4


def check_printed(random):
    v = np.linspace(0, 1, 2001)
    turns_printed = sum((np.diff(printed(v, **settings(numbers))) < 0).any() for numbers in random.random((2000, 5)))
    turns_code = sum((np.diff(output(v, **settings(numbers))) < 0).any() for numbers in random.random((2000, 5)))
    print(f"5  printed: of 2,000 random units, the curve turns downwards in {turns_printed} with the printed equation "
          f"and in {turns_code} with the equations of the code")
    return turns_printed == 0 and turns_code > 1900


def fit(rows, swept, curve):
    """Least-squares fit of one panel: the swept setting free for every curve, the others shared. One resistance is
    held (RL = 1, or R = 3.75 where RL is swept), because the curve does not change when all three resistances are
    multiplied and I0 divided by the same number. Returns the root-mean-square and the largest misfit, and the values."""
    numbers = sorted(set(rows[:, 0].astype(int)))
    held = {"R": 3.75} if swept == "RL" else {"RL": 1.0}
    shared = [name for name in RANGES if name != swept and name not in held]

    def unpack(p):
        return dict(zip(shared, np.exp(p[:len(shared)]))), np.exp(p[len(shared):])

    def misfit(p):
        common, values = unpack(p)
        parts = []
        for number, value in zip(numbers, values):
            points = rows[rows[:, 0] == number]
            parts.append(curve(points[:, 1], **{**held, **common, swept: value}) - points[:, 2])
        return np.concatenate(parts)

    best = None
    for Rs in (0.02, 0.2, 1.0):
        for I0 in (1e-6, 1e-4, 1e-2):
            guess = {"R": 3.75, "RL": 1.0, "Rs": Rs, "alpha": 20.0, "I0": I0}
            first = np.full(len(numbers), guess[swept])
            if swept in ("R", "RL"):
                first = np.geomspace(0.5, 4, len(numbers)) if swept == "R" else np.geomspace(1, 60, len(numbers))
            with np.errstate(all="ignore"):
                found = least_squares(misfit, np.log([*[guess[name] for name in shared], *first]), method="lm", max_nfev=3000)
            if best is None or found.cost < best.cost:
                best = found
    return np.sqrt(np.mean(best.fun ** 2)), np.abs(best.fun).max(), unpack(best.x)


def check_curves():
    table = np.genfromtxt(HERE / "printed_curves.tsv", delimiter="\t", skip_header=1, dtype=str)
    pixel = 0.15 / 990                                                      # one pixel of the image, in volts
    print(f"6  curves: fit to the printed curves (one pixel of the images is {1000 * pixel:.2f} mV)")
    fine = True
    for panel, swept in SWEPT.items():
        rows = table[table[:, 0] == panel][:, 1:].astype(float)
        code_rms, code_worst, (common, values) = fit(rows, swept, output)
        printed_rms, _, _ = fit(rows, swept, printed)
        print(f"           panel {panel:<5} the code's equations {1000 * code_rms:5.2f} mV (largest {1000 * code_worst:4.1f}), "
              f"the printed equation {1000 * printed_rms:5.1f} mV; {swept} from {values.min():.3g} to {values.max():.3g}; "
              + ", ".join(f"{name} {value:.3g}" for name, value in common.items()))
        fine = fine and code_rms < 2 * pixel and printed_rms > 50 * code_rms
    return fine


def check_repository():
    from development.memristor.paper_unit import circuit
    v = np.linspace(-1, 1.5, 501)
    worst = 0.0
    for state in np.linspace(0, 1, 101):
        chosen = {"RL": circuit.RL, "R": circuit.R, "Rs": circuit.at_state(circuit.RESISTANCE, state),
                  "alpha": circuit.at_state(circuit.SHARPNESS, state), "I0": circuit.at_state(circuit.CURRENT, state)}
        theirs = circuit.response(torch.tensor(v), torch.tensor(state, dtype=torch.float64)).numpy()
        worst = max(worst, np.abs(theirs - output(v, **chosen)).max())
    print(f"7  repository: the study's circuit file and this folder's unit differ by at most {worst:.0e} V at its settings "
          f"(R {circuit.R}, RL {circuit.RL:g}: RL is outside the range {RANGES['RL']} of the paper's code)")
    return worst < 1e-9


def copy_output(numbers, x):
    """The trained copy: two hidden layers with the rectifier. x[:, 0] is the input voltage, x[:, 1:] the five numbers."""
    hidden = np.maximum(x @ numbers["weights_1"].T + numbers["offsets_1"], 0)
    hidden = np.maximum(hidden @ numbers["weights_2"].T + numbers["offsets_2"], 0)
    return (hidden @ numbers["weights_3"].T + numbers["offsets_3"])[:, 0]


def check_copy(random):
    if not COPY.exists():
        print(f"8  copy: not checked, {COPY.name} is not here (see read_trained_copy.py)")
        return True
    numbers = dict(np.load(COPY))
    inside = None
    for low, high, where in ((0.0, 1.0, "inside the inputs it was trained on"), (-0.5, 0.0, "below them"), (1.0, 1.5, "above them")):
        x = random.random((400000, 6)).astype(np.float32)
        x[:, 0] = random.uniform(low, high, len(x))
        error = copy_output(numbers, x) - output(x[:, 0].astype(float), **settings(x[:, 1:]))
        size = np.sqrt(np.mean(error ** 2))
        inside = size if inside is None else inside
        print(f"8  copy: inputs {low} to {high} V ({where}): root-mean-square error {1000 * size:.2f} mV, largest "
              f"{1000 * np.abs(error).max():.0f} mV, off by more than 5 mV at {100 * np.mean(np.abs(error) > 5e-3):.2f}% of the points")
    x = random.random((100000, 6)).astype(np.float32)
    step, slopes = 1e-3, np.zeros((len(x), 6))
    for column in range(6):
        up, down = x.copy(), x.copy()
        up[:, column] += step
        down[:, column] -= step
        slopes[:, column] = (copy_output(numbers, up) - copy_output(numbers, down)) / (2 * step)
    exact = exact_gradient(x)
    for name, columns in (("the input", slice(0, 1)), ("the five settings", slice(1, 6))):
        missed = np.sqrt(np.mean((slopes[:, columns] - exact[:, columns]) ** 2) / np.mean(exact[:, columns] ** 2))
        print(f"           gradient of the copy with respect to {name}: off by {100 * missed:.0f}% of the exact gradient (root mean square)")
    x = random.random((1000000, 6)).astype(np.float32)
    started = time.time()
    copy_output(numbers, x)
    between = time.time()
    output(x[:, 0].astype(float), **settings(x[:, 1:]))
    print(f"           a million evaluations on one processor: the copy {between - started:.2f} s, the exact solution "
          f"{time.time() - between:.2f} s")
    return inside < 2e-3


def main():
    random = np.random.default_rng(0)
    passed = [check_formula(random), check_gradient(random), check_solver(random), check_device(random),
              check_printed(random), check_curves(), check_repository(), check_copy(random)]
    print("all checks passed" if all(passed) else f"FAILED: checks {[k + 1 for k, ok in enumerate(passed) if not ok]}")


if __name__ == "__main__":
    main()
