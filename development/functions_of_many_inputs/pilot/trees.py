"""Forests of decision trees and boosted trees on the functions of proper.py: the rival that rivals.py left out.

Run in an exploratory folder on 31 December 2026, and copied here as it was run. Written in plain numpy: nothing is
installed for it.

WHY. rivals.py fitted a polynomial and three kinds of table to the test functions. Forests of decision trees, the
usual method for a table of data with many inputs, were not among them. Until they are fitted, "nothing without the
structure works on a hidden sum" covers only the rivals that were tried.

THE DATA. Exactly the cells of proper.py and rivals.py: seven kinds of function, 4, 8, 16 and 32 inputs, six functions
of each kind and size; 64 training points for every input, 1,024 validation points for every choice, 8,192 test
points, scored once. Score: the share of the function's variance that is missed (1 = no better than the mean).

A TREE cuts the range of one input in two, then each half again along the input that helps most there, and so on;
every final piece stores the mean of the training points that fall in it. Each cut is the one that lowers the
squared error most among all inputs and all places between two neighbouring training points (the exact search, no
binning).

THE TWO RIVALS.
    Forest          100 trees grown to the end, each on training points drawn with replacement; the answer is the
                    mean of the trees. Tried: every input offered at each cut, or a random third of them; pieces of at
                    least 1 or at least 5 points. The four combinations are compared on the validation points.
    Boosted trees   Small trees fitted one after another, each to what the trees before it still miss, each added
                    with a weight of 0.1; up to 2,000 trees. Tried: trees of 1, 2, 4 and 6 levels of cuts (1 level:
                    a sum of one stepped curve per input; 2 levels: pairs of inputs; and so on). The number of trees
                    and the levels are chosen on the validation points.

Run:    python trees.py check                   the tree against a search written separately, and known cases
        python trees.py run 4,8,16,32           every cell of these sizes; one file a cell in trees_results/
        python trees.py run 4,8,16,32 101       the same for some of the six functions, to run several side by side
        python trees.py report                  tables, with the networks and the other rivals beside them
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import proper                                                   # noqa: E402
import rivals                                                   # noqa: E402

RESULTS = HERE / "trees_results"
TREES = 100                                     # in a forest
LEAST = (1, 5)                                  # fewest training points in a final piece, forest
LEVELS = (1, 2, 4, 6)                           # levels of cuts in one boosted tree
MOST_TREES, STEP, PATIENCE = 2000, 0.1, 100     # boosted trees: at most, weight of each, rounds without gain before stopping
HOLD_BACK = 1.0                                 # boosted trees: a piece's mean is taken as if it held one more point at zero


# ---- One tree

def grow(x, order, target, weight, rng, levels=None, least=1, offered=None, hold_back=0.0):
    """One tree, grown a level at a time, every open piece of a level at once.

    x [point, input]; order [point, input]: the points sorted along each input; target [point]; weight [point]: how
    many times each point counts (0: not drawn). Returns the tree as arrays, one entry a node: the input it cuts
    (-1: a final piece), the place of the cut, the nodes below and above the cut, and the mean of its points."""
    count, D = x.shape
    weighted = weight * target
    cut_input, cut_place, below, above, mean = [-1], [0.0], [0], [0], [0.0]
    names = np.array([0])                           # the tree's number of each open piece
    piece = np.zeros(count, dtype=np.int64)         # the open piece of each point, counted from 0 at every level
    open_order, level = order, 0
    while len(names):
        pieces = len(names)
        # The open points along each input, sorted first by piece, then by the input's value.
        index = np.take_along_axis(open_order, np.argsort(piece[open_order], axis=0, kind="stable"), axis=0)
        owner = piece[index[:, 0]]                                  # the piece of each row; the same for every input
        first = np.searchsorted(owner, np.arange(pieces + 1))       # the row where each piece begins
        sum_t = np.vstack((np.zeros((1, D)), np.cumsum(weighted[index], axis=0)))
        sum_w = np.vstack((np.zeros((1, D)), np.cumsum(weight[index], axis=0)))
        all_t, all_w = sum_t[first[1:]] - sum_t[first[:-1]], sum_w[first[1:]] - sum_w[first[:-1]]
        for number, value in zip(names, all_t[:, 0] / (all_w[:, 0] + hold_back + 1e-300)):
            mean[number] = float(value)
        if levels is not None and level == levels:
            break
        # Every possible cut: between a row and the next one of the same piece, where the input's value changes.
        low_t, low_w = sum_t[1:] - sum_t[first[owner]], sum_w[1:] - sum_w[first[owner]]
        high_t, high_w = all_t[owner] - low_t, all_w[owner] - low_w
        value = np.take_along_axis(x, index, axis=0)
        allowed = np.zeros(index.shape, dtype=bool)
        allowed[:-1] = (owner[1:] == owner[:-1])[:, None] & (value[1:] > value[:-1])
        allowed &= (low_w >= least) & (high_w >= least)
        if offered is not None and offered < D:                     # a random choice of inputs for each piece
            allowed &= (np.argsort(rng.random((pieces, D)), axis=1) < offered)[owner]
        with np.errstate(divide="ignore", invalid="ignore"):        # by how much the cut lowers the squared error
            gain = (low_t ** 2 / (low_w + hold_back) + high_t ** 2 / (high_w + hold_back)
                    - (all_t ** 2 / (all_w + hold_back))[owner])
        gain = np.where(allowed, gain, -np.inf)
        row_gain, row_input = gain.max(axis=1), gain.argmax(axis=1)
        piece_gain = np.maximum.reduceat(row_gain, first[:-1])
        best = np.flatnonzero((row_gain == piece_gain[owner]) & (piece_gain[owner] > 1e-12))
        rows = best[np.unique(owner[best], return_index=True)[1]]   # the first best cut of each piece that has one
        cut, along = owner[rows], row_input[rows]
        place = (value[rows, along] + value[rows + 1, along]) / 2
        # The pieces that are cut get two new nodes each; their points move to the new pieces.
        new = len(cut_input) + np.arange(2 * len(cut))
        for number, a, p, lower, upper in zip(names[cut], along, place, new[0::2], new[1::2]):
            cut_input[number], cut_place[number], below[number], above[number] = int(a), float(p), int(lower), int(upper)
        cut_input += [-1] * len(new)
        cut_place += [0.0] * len(new)
        below += [0] * len(new)
        above += [0] * len(new)
        mean += [0.0] * len(new)
        position = np.full(pieces, -1)
        position[cut] = np.arange(len(cut))
        still = position[owner] >= 0
        points, at = index[still, 0], position[owner[still]]
        piece[points] = 2 * at + (x[points, along[at]] > place[at])
        is_open = np.zeros(count, dtype=bool)
        is_open[points] = True
        open_order = order.T[is_open[order.T]].reshape(D, -1).T     # the sorting along each input is kept
        names, level = new, level + 1
    return {"input": np.array(cut_input), "place": np.array(cut_place), "below": np.array(below),
            "above": np.array(above), "mean": np.array(mean)}


def answers(tree, x):
    """The tree's answer at each point: down from the first node to a final piece."""
    at, rows = np.zeros(len(x), dtype=np.int64), np.arange(len(x))
    while True:
        inner = tree["input"][at] >= 0
        if not inner.any():
            return tree["mean"][at]
        is_above = x[rows, tree["input"][at]] > tree["place"][at]
        at = np.where(inner, np.where(is_above, tree["above"][at], tree["below"][at]), at)


def numbers_of(tree):
    """Stored numbers: an input and a place for each cut, a mean for each final piece."""
    cuts = int((tree["input"] >= 0).sum())
    return 2 * cuts + (len(tree["input"]) - cuts)


# ---- The two rivals

def forest(parts, seed):
    (x, y), (x_val, y_val), (x_test, y_test) = parts
    count, D = x.shape
    order = np.argsort(x, axis=0, kind="stable")
    best = {}
    for offered in sorted({max(1, D // 3), D}):
        for least in LEAST:
            rng = np.random.default_rng([seed, offered, least])
            at_val, at_test, numbers = np.zeros(len(x_val)), np.zeros(len(x_test)), 0
            for _ in range(TREES):
                drawn = np.bincount(rng.integers(0, count, count), minlength=count).astype(float)
                tree = grow(x, order, y, drawn, rng, least=least, offered=offered)
                at_val += answers(tree, x_val) / TREES
                at_test += answers(tree, x_test) / TREES
                numbers += numbers_of(tree)
            rivals.keep(best, rivals.missed(at_val, y_val), lambda: rivals.missed(at_test, y_test),
                        offered=offered, least=least, numbers=numbers)
    return best


def boosted(parts, seed):
    (x, y), (x_val, y_val), (x_test, y_test) = parts
    order = np.argsort(x, axis=0, kind="stable")
    ones, rng = np.ones(len(x)), np.random.default_rng(seed)
    best = {}
    for levels in LEVELS:
        start = y.mean()
        now, at_val, at_test = np.full(len(x), start), np.full(len(x_val), start), np.full(len(x_test), start)
        found, numbers = {"validation": np.inf, "trees": 0}, 1
        for round_ in range(1, MOST_TREES + 1):
            tree = grow(x, order, y - now, ones, rng, levels=levels, hold_back=HOLD_BACK)
            now += STEP * answers(tree, x)
            at_val += STEP * answers(tree, x_val)
            at_test += STEP * answers(tree, x_test)
            numbers += numbers_of(tree)
            validation = rivals.missed(at_val, y_val)
            if validation < found["validation"]:
                found = {"validation": validation, "test": rivals.missed(at_test, y_test), "trees": round_,
                         "numbers": numbers}
            elif round_ - found["trees"] >= PATIENCE:
                break
        rivals.keep(best, found["validation"], lambda: found["test"], levels=levels, trees=found["trees"],
                    numbers=found["numbers"])
    return best


# ---- The runs

def file_of(kind, D, member):
    return RESULTS / proper.file_of(kind, D, member).name


def run(sizes, members=proper.MEMBERS):
    RESULTS.mkdir(exist_ok=True)
    for D in sizes:
        for kind in proper.KINDS:
            for member in members:
                file = file_of(kind, D, member)
                if file.exists():
                    continue
                began = time.time()
                parts = rivals.data_of(kind, D, member)
                result = {"kind": kind, "inputs": D, "member": member,
                          "Forest": forest(parts, member), "Boosted trees": boosted(parts, member)}
                result["seconds"] = time.time() - began
                file.write_text(json.dumps(result))
                print(f"{kind:18} {D:3} inputs, function {member}: forest {result['Forest']['test']:.4f}   boosted trees "
                      f"{result['Boosted trees']['test']:.4f} ({result['Boosted trees']['levels']} levels, "
                      f"{result['Boosted trees']['trees']} trees)   {result['seconds']:.0f} s", flush=True)
    print("finished", flush=True)


def report():
    """For each kind of function: the median over the functions of the share of variance missed, by number of inputs.
    Networks: the start one would keep (lowest validation error) of proper.py's finished cells."""
    def cells_of(folder, finished=lambda result: True):
        cells = {}
        for file in sorted(folder.glob("*.json")):
            result = json.loads(file.read_text())
            if finished(result):
                cells.setdefault((result["kind"], result["inputs"]), []).append(result)
        return cells

    trees, others = cells_of(RESULTS), cells_of(rivals.RESULTS)
    networks = cells_of(proper.RESULTS, lambda result: result["finished"])
    sizes = sorted({D for _, D in trees})

    def row(words, value, cells):
        line = f"  {words:34}"
        for D in sizes:
            found = [value(result) for result in cells.get((kind, D), [])]
            line += f"{'':>13}" if not found else f"{np.median(found):>10.4f} {len(found):<2}"
        print(line)

    for kind in proper.KINDS:
        print(f"\n{kind}\n  {'inputs':34}" + "".join(f"{D:>10}   " for D in sizes))
        for name in ("PhyKAN", "Additive", "Fixed peaks", "Standard"):
            row(name + " (network)", lambda r: r["measured"][name]["test"][int(np.argmin(r["measured"][name]["validation"]))], networks)
        row("Polynomial", lambda r: r["Polynomial"]["test"], others)
        row("Table per input", lambda r: r["Table per input"]["test"], others)
        row("Forest", lambda r: r["Forest"]["test"], trees)
        row("    its stored numbers", lambda r: r["Forest"]["numbers"], trees)
        row("Boosted trees", lambda r: r["Boosted trees"]["test"], trees)
        row("    levels of cuts", lambda r: r["Boosted trees"]["levels"], trees)
        row("    its stored numbers", lambda r: r["Boosted trees"]["numbers"], trees)


def check():
    rng = np.random.default_rng(0)
    x = rng.random((300, 5))
    y = np.sin(7 * x[:, 0]) + x[:, 1] * x[:, 2] + 0.3 * rng.standard_normal(300)
    order, ones = np.argsort(x, axis=0, kind="stable"), np.ones(300)

    # 1. The first cut against a search written separately: every input, every place, one at a time.
    tree = grow(x, order, y, ones, rng, levels=1)
    lowest = (np.inf, None, None)
    for a in range(5):
        places = np.unique(x[:, a])
        for place, following in zip(places[:-1], places[1:]):
            low = x[:, a] <= place
            error = ((y[low] - y[low].mean()) ** 2).sum() + ((y[~low] - y[~low].mean()) ** 2).sum()
            lowest = min(lowest, (error, a, (place + following) / 2))
    print(f"first cut: tree, input {tree['input'][0]} at {tree['place'][0]:.6f};   separate search, input {lowest[1]} "
          f"at {lowest[2]:.6f}")
    # 2. A tree grown to the end holds its own training points exactly.
    full = grow(x, order, y, ones, rng)
    print(f"tree grown to the end, on its own points: {rivals.missed(answers(full, x), y):.1e}")
    # 3. Each final piece stores the mean of its points, also with points counted several times.
    drawn = np.bincount(rng.integers(0, 300, 300), minlength=300).astype(float)
    small = grow(x, order, y, drawn, rng, levels=3)
    worst = 0.0
    for a_mean in np.unique(answers(small, x)):
        inside = answers(small, x) == a_mean
        worst = max(worst, abs(a_mean - (drawn[inside] * y[inside]).sum() / drawn[inside].sum()))
    print(f"means of the pieces with repeated points, largest difference: {worst:.1e}")
    # 4. Known cases, as fitted rivals.
    xs = [rng.random((count, 4)) for count in (512, 1024, 2048)]
    for words, function in (("one step in one input", lambda x: (x[:, 2] > 0.4).astype(float)),
                            ("sum of one smooth curve per input", lambda x: np.sin(6 * x).sum(axis=1)),
                            ("product of two inputs", lambda x: (x[:, 0] - 0.5) * (x[:, 1] - 0.5))):
        mean, deviation = function(xs[0]).mean(), function(xs[0]).std()
        parts = [(x, (function(x) - mean) / deviation) for x in xs]
        a, b = forest(parts, 1), boosted(parts, 1)
        print(f"{words:36} forest {a['test']:.4f}   boosted trees {b['test']:.4f} ({b['levels']} levels, {b['trees']} trees)")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*([int(number) for number in argument.split(",")] for argument in sys.argv[2:4]))
    else:
        {"check": check, "report": report}[sys.argv[1]]()
