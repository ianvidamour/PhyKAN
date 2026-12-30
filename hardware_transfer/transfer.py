"""Moves trained CartPole networks to the values the board allows, and tests them again. README.md explains the algorithm.

    trained network -> target of every node -> stretch, round, anneal -> read the node, correct scale and mean -> test

Two kinds of filter:
  fixed       fixed sharpness: gain, low-pass corner, high-pass corner. The corners come from the board's two lists.
  adjustable  adjustable sharpness: gain, centre, sharpness Q. Centre and Q are calculated from whole-number capacitors.
Every filter is a row of four numbers: gain, the two others, and the clock of the filter (Hz).

The simulated board of this file is perfect; chip_errors.py and chip_noise.py add errors and noise.
Run, from the main folder of the repository:
    python hardware_transfer/transfer.py fixed 19 1 10 6       (kind, parameters, networks 1 to 10, repeat 6)
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cartpole import method, setups as su
from cartpole.cartpole import STATE_SCALE, Task
from common.constants import EPS, S
from common.fast_trainer import bridge

BUDGET, CRITIC = 350000, 64                 # which stored networks: the longest training, the largest critic
GAIN_STEP, GAIN_LIMIT = 0.01, 1.5           # of the board (submitted paper, Methods)
LARGEST_GAIN = 1.4                          # the largest gain of every node after the stretch
MOVES = 6000                                # of the annealing, for every node
STATES = 400                                # on which every node is compared with the trained network

# ---------------------------------------------------------------- the filters and their allowed values

CLOCK = 4e6                                 # Hz, of the submitted board and of the trained networks' frequency correction
CLOCKS = (4e6, 2e6, 1e6)                    # the slower ones only where the first cannot make the filter
CLOSE = 0.005                               # "can make": centre and Q both within 0.5%
WARP = np.tan                               # how a filter's curve bends near its clock (bilinear transform)
CORNERS = [np.unique(np.load(HERE / "board_settings" / f"{name}FilterVals.npy")) for name in ("Low", "High")]
PRODUCTS = np.unique(np.outer(np.arange(1, 256), np.arange(1, 256)))        # of two capacitors


def curve(kind, f, filter_row):
    """Output of one filter for the frequencies f (Hz)."""
    gain, first, second, clock = filter_row
    if kind == "fixed":
        low, high = first, second
        return gain * low * f / np.sqrt((f ** 2 + high ** 2) * (f ** 2 + low ** 2))
    centre, sharpness = first, second
    x = f / centre
    if clock != CLOCK:
        # The trained network already has the correction for 4 MHz. A slower clock bends the curve more.
        bend = [WARP(np.pi * f / c) / WARP(np.pi * centre / c) for c in (clock, CLOCK)]
        x = x * bend[0] / bend[1]
    return gain / np.sqrt(1 + (sharpness * (x - 1 / x)) ** 2)


def node_sum(kind, f, filters):
    """Sum of the filters into one node. f: [state, filter]."""
    return sum(curve(kind, f[:, k], filters[k]) for k in range(len(filters)))


def capacitor_settings(centre, sharpness, clock, rng, tries=200000, width=0.3):
    """Values of centre and Q that whole-number capacitors (1 to 255) make, within a factor exp(width) of the given ones:
        centre = clock / (2 pi) sqrt(C2 C3 / (CA CB)),    Q = (1 / C4) sqrt(C2 CA CB / C3)
    (Baccigalupi and Liccardo, IMEKO TC4 2007, eqs. 7 and 9, for the chip before ours). Rows: centre, Q, CA CB, C2, C3, C4."""
    k = clock / (2 * np.pi)
    move_1, move_2 = np.exp(rng.uniform(-width, width, (2, tries)))
    c3, c4 = rng.integers(1, 256, (2, tries)).astype(float)
    c2 = np.rint(centre * sharpness * move_1 / k * c4)                      # centre x Q = k C2 / C4
    wanted = c3 * c4 * k * sharpness / centre * move_2                      # centre / Q = k C3 C4 / (CA CB)
    product = PRODUCTS[np.clip(np.searchsorted(PRODUCTS, wanted), 0, len(PRODUCTS) - 1)]
    # Half of the tries the other way round, first CA CB and then C3: it finds values the first way misses when C3 is small.
    half = tries // 2
    product[:half] = PRODUCTS[rng.integers(0, len(PRODUCTS), half)]
    c3[:half] = np.rint(product[:half] * centre / (c4[:half] * k * sharpness * move_2[:half]))
    possible = (c2 >= 1) & (c2 <= 255) & (c3 >= 1) & (c3 <= 255)
    c2, c3, c4, product = c2[possible], c3[possible], c4[possible], product[possible]
    f, q = k * np.sqrt(c2 * c3 / product), np.sqrt(c2 * product / c3) / c4
    # the vendor's range for the centre: clock / 500 to clock / 10
    near = (f >= clock / 500) & (f <= clock / 10) & (abs(np.log(f / centre)) < width) & (abs(np.log(q / sharpness)) < width)
    return np.stack([f, q, product, c2, c3, c4], 1)[near]


class Allowed:
    """The allowed values near one trained filter."""

    def __init__(self, kind, filter_row, rng):
        self.kind, self.clock = kind, CLOCK
        if kind == "fixed":
            return
        best = np.inf
        for clock in CLOCKS:
            table = capacitor_settings(filter_row[1], filter_row[2], clock, rng)
            if len(table) == 0:
                continue
            distance = abs(np.log(table[:, :2] / filter_row[1:3])).max(1).min()
            if distance < best:
                best, self.clock, self.table = distance, clock, table
            if best < CLOSE:
                break
        self.tree = cKDTree(np.log(self.table[:, :2]))

    def row(self, first, second):
        """The row of the table closest to a centre and a Q (adjustable filter only)."""
        return self.table[self.tree.query((np.log(first), np.log(second)))[1]]

    def nearest(self, first, second):
        if self.kind == "adjustable":
            return self.row(first, second)[:2]
        return [values[abs(values - wanted).argmin()] for values, wanted in zip(CORNERS, (first, second))]


# ---------------------------------------------------------------- the trained network

def sigmoid(u):
    return 1 / (1 + np.exp(-u / S))


def frequency(activity):
    """Frequency (Hz) sent to the filters for an activity between 0 and 1, as in common/phykan.py."""
    return CLOCK / np.pi * np.arctan(10 ** (3.65 + 1.5 * activity) / (CLOCK / np.pi))


class Trained:
    """A stored network: `filters` holds one array per layer, with a row for every filter."""

    def __init__(self, kind, parameters, repeat, number):
        name = f"PhyKAN {'Q ' if kind == 'adjustable' else ''}fixed {parameters}"
        folder = su.folder(name, CRITIC, repeat, BUDGET) / "test"
        file = sorted(folder.glob(f"*/net{number:04d}.npz"))[0]
        with np.load(file, allow_pickle=False) as z:
            weights, stats, lengths, self.steps = z["weights"][-1], z["stats"][-1], z["lengths"][-1], int(z["test_steps"])
        self.kind, self.setup = kind, su.make_setup(name)
        self.network = su.build(self.setup, 0).load(weights, stats)
        self.starts = method.evaluation_starts("test", repeat)
        layers = [*self.network.hidden, self.network.output]
        self.limits = [layer.limit for layer in layers]
        self.filters = []
        for layer in layers:
            values = [v.detach().numpy().reshape(-1) for v in layer.physical()]
            self.filters.append(np.stack([*values, np.full(len(values[0]), CLOCK)], 1))
        self.mean, self.sd = stats[:, 0], np.sqrt(stats[:, 1] + EPS)
        self.gamma = float(self.setup["value"])
        self.bias = weights[0]
        if len(layers) == 1:                            # without a hidden layer, the mean of the output is subtracted
            self.bias = self.bias - self.mean[0]
        self.falls = int((lengths < self.steps).sum())
        # The stored test must come out again. The sign of a length says how the run fell; older files do not have it.
        task = Task(su.radians(12), su.STANDARD_START)
        again = bridge.evaluate(self.network, task, weights, stats, self.starts, self.steps)
        assert np.array_equal(abs(again), abs(lengths)), f"stored test not reproduced: {file}"

    def node(self, layer, z):
        """Activity of a hidden node: the part the computer calculates."""
        return sigmoid(self.gamma * (z - self.mean[layer]) / self.sd[layer])[:, None]


# ---------------------------------------------------------------- the board (to be replaced by the real one)

class SimulatedBoard:
    """errors: what multiplies gain, first and second value of every filter on the chip (hidden from the algorithm).
    noise: random error of every reading of a node's sum, one standard deviation, in units of the sum."""

    def __init__(self, network, errors=None, noise=0.0, rng=None):
        self.kind, self.noise, self.rng = network.kind, noise, rng
        self.errors = errors if errors is not None else [np.ones((len(f), 3)) for f in network.filters]

    def real(self, layer, settings):
        """What the filters of a layer really do when these settings are loaded."""
        filters = settings.copy()
        filters[:, :3] *= self.errors[layer]
        return filters

    def read_node(self, layer, settings, f):
        """The sum of a node for the frequencies f [state, filter]."""
        z = node_sum(self.kind, f, self.real(layer, settings))
        if self.noise:
            z = z + self.noise * self.rng.normal(size=len(z))
        return z

    def measure(self, rng):
        """The errors of every filter, as found by sweeping it. A tenth of each error stays unknown: ASSUMED."""
        return [np.exp(np.log(e) * (1 + 0.1 * rng.normal(size=e.shape))) for e in self.errors]


# ---------------------------------------------------------------- the algorithm

def rounded(network, allowed):
    """Every value to the nearest allowed one, nothing else. Gains above the board's limit are scaled to it."""
    settings, corrections = [], []
    for filters, options, limit in zip(network.filters, allowed, network.limits):
        scale = GAIN_LIMIT / limit
        settings.append(round_filters(filters, options, scale))
        corrections.append((scale, 0.0))
    return settings, corrections


def round_filters(filters, options, scale):
    rows = []
    for (gain, first, second, _), option in zip(filters, options):
        rows.append([np.rint(gain * scale / GAIN_STEP) * GAIN_STEP, *option.nearest(first, second), option.clock])
    return np.array(rows)


def anneal(kind, settings, options, errors, f, target, rng):
    """Simulated annealing of the filters into one node: their sum should vary with the state as the target does.
    errors: of the filters, as measured. A constant difference does not count, because the computer removes it."""
    def output(k, row):
        return curve(kind, f[:, k], row * [*errors[k], 1])

    now = settings.copy()
    outputs = [output(k, now[k]) for k in range(len(now))]
    gap = sum(outputs) - target
    error = start = gap.std()
    best, best_error = now.copy(), error
    for move in range(MOVES):
        left = 1 - move / MOVES
        k, which = rng.integers(len(now)), rng.integers(3)
        trial = now[k].copy()
        if which == 0:
            steps = np.rint(trial[0] / GAIN_STEP) + rng.choice((-2, -1, 1, 2))
            trial[0] = np.clip(steps * GAIN_STEP, -GAIN_LIMIT, GAIN_LIMIT)
        else:
            wanted = trial[1:3].copy()
            wanted[which - 1] *= np.exp(rng.normal(0, 0.02 * left + 0.002))
            trial[1:3] = options[k].nearest(*wanted)
        new_output = output(k, trial)
        new_gap = gap - outputs[k] + new_output         # only this filter has changed
        new_error = new_gap.std()
        temperature = 0.02 * start * left ** 4 + 1e-30
        if new_error < error or rng.random() < np.exp((error - new_error) / temperature):
            now[k], outputs[k], gap, error = trial, new_output, new_gap, new_error
            if error < best_error:
                best, best_error = now.copy(), error
    return best


def transfer(network, states, allowed, board, rng, settings=None, errors=None):
    """Layer after layer: choose the settings, then read the node on the board and correct its scale and mean.
    settings: to start from (none: stretch and round the trained values).
    errors: of the filters, as measured, for the annealing; with settings but no errors, the settings stay as they are.
    Returns the settings of every layer and the corrections (scale, mean): the computer uses z / scale - mean."""
    chosen, corrections = [], []
    trained = board_activity = sigmoid(states)
    for layer, filters in enumerate(network.filters):
        target = node_sum(network.kind, frequency(trained), filters)
        f = frequency(board_activity)
        stretch = LARGEST_GAIN / abs(filters[:, 0]).max()
        row = round_filters(filters, allowed[layer], stretch) if settings is None else settings[layer]
        if settings is None or errors is not None:
            known = np.ones((len(filters), 3)) if errors is None else errors[layer]
            row = anneal(network.kind, row, allowed[layer], known, f, target * stretch, rng)
        reading = board.read_node(layer, row, f)
        scale = np.polyfit(target, reading, 1)[0]
        mean = (reading / scale - target).mean()
        chosen.append(row)
        corrections.append((scale, mean))
        if layer < len(network.filters) - 1:
            trained = network.node(layer, target)
            board_activity = network.node(layer, reading / scale - mean)
    return chosen, corrections


# ---------------------------------------------------------------- the test

def output(network, states, board, settings, corrections):
    """Output of the network with its filters on the board."""
    activity = sigmoid(states)
    for layer, (row, (scale, mean)) in enumerate(zip(settings, corrections)):
        z = board.read_node(layer, row, frequency(activity)) / scale - mean
        if layer < len(settings) - 1:
            activity = network.node(layer, z)
    return z + network.bias


def step(s, force):
    """One action of CartPole (0.1 s) for many states at once, as in cartpole/cartpole.py."""
    for _ in range(5):
        x, v, angle, w = s.T
        sin, cos = np.sin(angle), np.cos(angle)
        drive = (force + 0.05 * w ** 2 * sin) / 1.1
        turn = (9.8 * sin - cos * drive) / (0.5 * (4 / 3 - 0.1 * cos ** 2 / 1.1))
        v, w = v + 0.02 * (drive - 0.05 * turn * cos / 1.1), w + 0.02 * turn
        s = np.stack([x + 0.02 * v, v, angle + 0.02 * w, w], 1)
    return s


def run(network, starts, board, settings, corrections):
    """Falls among the starts, and the states visited (every step in the first 5 s, then every 2 s)."""
    s, visited = starts.copy(), []
    for t in range(network.steps):
        states = s / STATE_SCALE
        if t < 50 or t % 20 == 0:
            visited.append(states)
        s = step(s, 5 * np.tanh(output(network, states, board, settings, corrections)))
        s = s[(abs(s[:, 0]) <= 2.4) & (abs(s[:, 2]) <= su.STANDARD_ANGLE)]
        if len(s) == 0:
            break
    return len(starts) - len(s), np.concatenate(visited)


def prepare(kind, parameters, repeat, number):
    """A stored network, checked in this file's simulation; the states for the transfer and others to judge the action;
    the allowed values near every filter; the random numbers of the transfer."""
    network = Trained(kind, parameters, repeat, number)
    perfect, as_trained = SimulatedBoard(network), [(1.0, 0.0)] * len(network.filters)
    rng = np.random.default_rng([7, repeat, number])
    _, visited = run(network, rng.uniform(-0.05, 0.05, (40, 4)), perfect, network.filters, as_trained)   # not the test's starts
    visited = visited[rng.permutation(len(visited))]
    states, others = visited[:STATES], visited[STATES:2 * STATES]
    with torch.no_grad():
        stored = network.network(torch.as_tensor(others)).numpy()
    here = output(network, others, perfect, network.filters, as_trained)
    assert abs(here - stored).max() < 1e-7, "this file's network differs from the repository's"
    falls, _ = run(network, network.starts, perfect, network.filters, as_trained)
    assert abs(falls - network.falls) <= 1, f"stored test: {network.falls} falls, this file: {falls}"
    allowed = [[Allowed(kind, row, rng) for row in filters] for filters in network.filters]
    return network, states, others, allowed, rng


def judge(network, others, board, settings, corrections):
    """Falls in the network's own stored test, and the error of the action on other states (rms, % of the full force)."""
    wanted = np.tanh(network.network(torch.as_tensor(others)).detach().numpy())
    action = np.tanh(output(network, others, board, settings, corrections))
    falls, _ = run(network, network.starts, board, settings, corrections)
    return falls, 100 * np.sqrt(((action - wanted) ** 2).mean())


def save(folder, name, header, rows):
    folder = HERE / "results" / folder
    folder.mkdir(parents=True, exist_ok=True)
    np.savetxt(folder / f"{name}.tsv", rows, delimiter="\t", comments="", fmt="%.6g", header="\t".join(header))


if __name__ == "__main__":
    kind, parameters = sys.argv[1:3]
    first, last, repeat = (int(v) for v in sys.argv[3:6])
    torch.set_num_threads(1)
    rows, begin = [], time.time()
    for number in range(first, last + 1):
        network, states, others, allowed, rng = prepare(kind, parameters, repeat, number)
        board = SimulatedBoard(network)
        falls_rounded, error_rounded = judge(network, others, board, *rounded(network, allowed))
        falls, error = judge(network, others, board, *transfer(network, states, allowed, board, rng))
        slow = sum(option.clock != CLOCK for options in allowed for option in options)
        rows.append((repeat, number, network.falls, falls_rounded, falls, error_rounded, error, slow))
        print(f"{kind} {parameters} repeat {repeat} network {number}: falls of {len(network.starts)}: trained {network.falls}, "
              f"rounded {falls_rounded}, transferred {falls}; error {error_rounded:.2f}%, {error:.3f}%; "
              f"filters on a slower clock {slow}", flush=True)
    save("perfect", f"{kind}_{parameters}_repeat{repeat}_networks{first}-{last}",
         ("repeat", "network", "falls_trained", "falls_rounded", "falls_transferred", "error_rounded", "error_transferred",
          "filters_on_a_slower_clock"), rows)
    print(f"{time.time() - begin:.0f} s")
