"""The trivial rivals on the functions of proper.py: a polynomial and three kinds of table.

Run in an exploratory folder on 31 December 2026, evening, and copied here as it was run.

WHY. On the surgical robot a plain polynomial, fitted by least squares, did what the networks did
(../surgical_robot/README.md). So before the structure's wins on our own test functions are called wins, the same
trivial rivals are fitted to them: on the same points, with the same score.

THE DATA. Exactly the cells of proper.py: seven kinds of function, 4, 8, 16 and 32 inputs, six functions of each kind
and size. The same 64 training points for every input, the same 1,024 validation points for every choice, the same
8,192 test points, scored once. Score: the share of the function's variance that is missed (1 = no better than the
mean). No network is trained here.

THE RIVALS.
    Polynomial          Every product of the inputs up to a degree, one number for each, by least squares in one step.
                        Degrees 1 to 16. While there are fewer products than training points: plain least squares.
                        Beyond that: the same polynomial with a penalty on the size of its numbers (solved through the
                        training points, so it can be fitted whatever the number of products). Degree, penalty and
                        weighting of the high products are chosen on the validation points.
    Table per input     One table for every input, the tables added: 4, 8, 16 or 32 entries along the input, the answer
                        blended from the two neighbouring entries; least squares, with a penalty on the bends between
                        entries. What proper.py's "table_share" says such a table can explain, here fitted from the
                        training points.
    Grid                One table over all the inputs together: M entries along each, M^D entries; the answer blended
                        from the 2^D entries around the point; least squares with a penalty on the bends. Fitted with
                        4 and 8 inputs only. With 16 inputs the smallest grid, 2 entries along each, has 65,536 entries
                        for 1,024 training points, and one answer reads all of them.
    Stored points       The training points themselves as the table: the nearest one; the mean of the k nearest; a
                        plane through the k nearest. k is chosen on the validation points.

Run:    python rivals.py check                  each rival gets back a function it can hold exactly
        python rivals.py run 4,8,16,32          every cell of these sizes; one file a cell in rivals_results/
        python rivals.py run 32 101,102,103     the same for some of the six functions, to run several side by side
        python rivals.py report                 tables, with the networks of proper_results/ beside them
"""
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, vstack
from scipy.sparse.linalg import lsqr
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import proper                                                   # noqa: E402

RESULTS = HERE / "rivals_results"
DEGREES = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16)
PENALTIES = (1e-8, 1e-6, 1e-4, 1e-2, 1.0)       # on the size of the polynomial's numbers
GAINS = (0.3, 1.0, 3.0)                         # how much the high products weigh in the penalised polynomial
MOST_PRODUCTS = 2_500                           # plain least squares up to this many products
ENTRIES = (4, 8, 16, 32)                        # along one input, table per input
BEND_PENALTIES = (1e-6, 1e-4, 1e-2, 1.0)
GRID_ENTRIES = {4: (2, 3, 4, 5, 6), 8: (2, 3)}  # along each input, grid over all inputs
NEAREST = (1.2, 1.5, 2, 3, 4, 6, 8)             # k of the plane, in multiples of (inputs + 1)


def data_of(kind, D, member):
    """The training, validation and test points of proper.py for this cell, as arrays."""
    scale = proper.scale_of(kind, D, member)
    counts = (proper.POINTS_PER_INPUT * D, proper.VALIDATION, proper.TEST)
    parts = [proper.points(kind, D, member, part, count, scale) for part, count in enumerate(counts)]
    return [(x.numpy().astype(float), y.numpy().astype(float)) for x, y in parts]


def missed(answer, y):
    return float(np.mean((answer - y) ** 2))


def keep(best, validation, test, **choice):
    """The candidate with the lowest validation error so far; `test` is a function, called only for a new best."""
    if validation < best.get("validation", np.inf):
        best.clear()
        best.update(validation=validation, test=test(), **choice)


# ---- The polynomial

def products(x, degree):
    """Every product of the inputs up to this degree, [point, product]; the inputs are first put between -1 and 1."""
    x = 2 * x - 1
    columns = [np.ones(len(x))]
    for order in range(1, degree + 1):
        for chosen in itertools.combinations_with_replacement(range(x.shape[1]), order):
            columns.append(np.prod(x[:, chosen], axis=1))
    return np.column_stack(columns)


def polynomial(parts):
    (x, y), (x_val, y_val), (x_test, y_test) = parts
    count, D = x.shape
    best = {}
    for degree in DEGREES:                                      # plain least squares
        number = math.comb(D + degree, degree)
        if number > min(count, MOST_PRODUCTS):
            break
        design = products(x, degree)
        numbers = np.linalg.lstsq(design, y, rcond=None)[0]
        keep(best, missed(products(x_val, degree) @ numbers, y_val), lambda: missed(products(x_test, degree) @ numbers, y_test),
             degree=degree, products=number, fit="least squares")
    centred = [2 * a - 1 for a in (x, x_val, x_test)]           # with a penalty, through the training points
    inner, inner_val, inner_test = (a @ centred[0].T / D for a in centred)
    for degree in DEGREES:
        for gain in GAINS:
            kernel = (1 + gain * inner) ** degree
            for penalty in PENALTIES:
                try:
                    weights = np.linalg.solve(kernel + penalty * count * np.eye(count), y)
                except np.linalg.LinAlgError:
                    continue
                keep(best, missed((1 + gain * inner_val) ** degree @ weights, y_val),
                     lambda: missed((1 + gain * inner_test) ** degree @ weights, y_test),
                     degree=degree, products=math.comb(D + degree, degree), fit=f"penalty {penalty}, gain {gain}")
    return best


# ---- The table per input

def shares(x, entries):
    """[point, input, entry]: the share of each entry of an input's table in the answer (two neighbours share it)."""
    place = np.clip(x, 0, 1) * (entries - 1)
    cell = np.minimum(place.astype(int), entries - 2)
    part = place - cell
    design = np.zeros(x.shape + (entries,))
    np.put_along_axis(design, cell[..., None], (1 - part)[..., None], axis=2)
    np.put_along_axis(design, cell[..., None] + 1, part[..., None], axis=2)
    return design


def table_per_input(parts):
    (x, y), (x_val, y_val), (x_test, y_test) = parts
    D = x.shape[1]
    best = {}
    for entries in ENTRIES:
        design = shares(x, entries).reshape(len(x), -1)
        bend = np.zeros((entries - 2, entries))
        for row in range(entries - 2):
            bend[row, row:row + 3] = 1, -2, 1
        bends = np.kron(np.eye(D), bend.T @ bend)
        for penalty in BEND_PENALTIES:
            square = design.T @ design + penalty * len(x) * bends + 1e-9 * np.eye(design.shape[1])
            numbers = np.linalg.solve(square, design.T @ y)
            keep(best, missed(shares(x_val, entries).reshape(len(x_val), -1) @ numbers, y_val),
                 lambda: missed(shares(x_test, entries).reshape(len(x_test), -1) @ numbers, y_test),
                 entries=entries, numbers=D * entries, penalty=penalty)
    return best


# ---- The grid over all inputs

def blend(x, entries):
    """Sparse matrix [point, entries^D]: the 2^D entries around each point, with the share each has in the answer."""
    D = x.shape[1]
    place = np.clip(x, 0, 1) * (entries - 1)
    cell = np.minimum(place.astype(int), entries - 2)
    part = place - cell
    powers = entries ** np.arange(D)
    rows, columns, values = [], [], []
    for corner in range(2 ** D):
        upper = (corner >> np.arange(D)) & 1
        rows.append(np.arange(len(x)))
        columns.append(((cell + upper) * powers).sum(axis=1))
        values.append(np.prod(np.where(upper, part, 1 - part), axis=1))
    return coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
                      shape=(len(x), entries ** D)).tocsr()


def grid_bends(entries, D):
    """Sparse matrix: for every three neighbouring entries along one input, first - 2 middle + last."""
    index = np.arange(entries ** D).reshape((entries,) * D)
    blocks = []
    for axis in range(D):
        three = [np.take(index, range(shift, entries - 2 + shift), axis=axis).ravel() for shift in range(3)]
        rows = np.tile(np.arange(len(three[0])), 3)
        blocks.append(coo_matrix((np.repeat([1.0, -2.0, 1.0], len(three[0])), (rows, np.concatenate(three))),
                                 shape=(len(three[0]), entries ** D)))
    return vstack(blocks).tocsr()


def grid(parts):
    (x, y), (x_val, y_val), (x_test, y_test) = parts
    D = x.shape[1]
    best = {}
    for entries in GRID_ENTRIES.get(D, ()):
        at_points, at_val, at_test = blend(x, entries), blend(x_val, entries), blend(x_test, entries)
        bend = grid_bends(entries, D) if entries > 2 else None
        for penalty in (1.0, 0.1, 0.01, 0.001):
            if bend is None:                                    # two entries along each input: no bends; a small penalty on size
                system = vstack((at_points, np.sqrt(penalty * 1e-3) * coo_matrix(np.eye(entries ** D)))).tocsr()
            else:
                system = vstack((at_points, np.sqrt(penalty) * bend)).tocsr()
            target = np.concatenate((y, np.zeros(system.shape[0] - len(y))))
            numbers = lsqr(system, target, atol=1e-8, btol=1e-8, iter_lim=3000)[0]
            keep(best, missed(at_val @ numbers, y_val), lambda: missed(at_test @ numbers, y_test),
                 entries=entries, numbers=entries ** D, penalty=penalty)
    return best


# ---- The stored points

def fit_near(stored, asked, distance, index, k, plane):
    """The answer at each asked point from its k nearest stored points: their mean, or a plane through them; the nearer
    ones weigh more."""
    x, y = stored
    if k == 1:
        return y[index[:, 0]]
    answers = np.empty(len(asked))
    for at in range(0, len(asked), 500):
        rows = slice(at, at + 500)
        weight = (1 - (distance[rows, :k] / (distance[rows, k:k + 1] + 1e-12)) ** 3) ** 3
        if not plane:
            answers[rows] = (weight * y[index[rows, :k]]).sum(axis=1) / weight.sum(axis=1)
            continue
        away = x[index[rows, :k]] - asked[rows, None, :]
        design = np.concatenate((np.ones(away.shape[:2] + (1,)), away), axis=-1) * np.sqrt(weight)[..., None]
        square = np.einsum("qkf,qkg->qfg", design, design)
        square += 1e-9 * np.trace(square, axis1=1, axis2=2)[:, None, None] * np.eye(square.shape[-1])
        right = np.einsum("qkf,qk->qf", design, y[index[rows, :k]] * np.sqrt(weight))
        answers[rows] = np.linalg.solve(square, right[..., None])[:, 0, 0]
    return answers


def stored_points(parts):
    (x, y), (x_val, y_val), (x_test, y_test) = parts
    count, D = x.shape
    tree = cKDTree(x)
    ks = {"mean": [k for k in (1, 2, 3, 4, 6, 8, 12, 16, 24) if k < count],
          "plane": sorted({min(int(round(m * (D + 1))), count - 1) for m in NEAREST})}
    most = max(max(group) for group in ks.values()) + 1
    near_val, near_test = tree.query(x_val, k=most), tree.query(x_test, k=most)
    found = {"numbers": count * (D + 1), "nearest one": {"test": missed(y[near_test[1][:, 0]], y_test)}}
    for name, group in ks.items():
        best = {}
        for k in group:
            keep(best, missed(fit_near((x, y), x_val, *near_val, k, name == "plane"), y_val),
                 lambda: missed(fit_near((x, y), x_test, *near_test, k, name == "plane"), y_test), k=k)
        found[name] = best
    return found


# ---- The runs

RIVALS = {"Polynomial": polynomial, "Table per input": table_per_input, "Grid": grid, "Stored points": stored_points}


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
                parts = data_of(kind, D, member)
                result = {"kind": kind, "inputs": D, "member": member,
                          **{name: rival(parts) for name, rival in RIVALS.items()}}
                result["seconds"] = time.time() - began
                file.write_text(json.dumps(result))
                print(f"{kind:18} {D:3} inputs, function {member}: polynomial {result['Polynomial']['test']:.4f} (degree "
                      f"{result['Polynomial']['degree']})   table per input {result['Table per input']['test']:.4f}   "
                      f"{result['seconds']:.0f} s", flush=True)
    print("finished", flush=True)


def report():
    """For each kind of function: the median over the functions of the share of variance missed, by number of inputs.
    Networks: the start one would keep (lowest validation error) of proper.py's finished cells."""
    rivals, networks = {}, {}
    for file in sorted(RESULTS.glob("*.json")):
        result = json.loads(file.read_text())
        rivals.setdefault((result["kind"], result["inputs"]), []).append(result)
    for file in sorted(proper.RESULTS.glob("*.json")):
        result = json.loads(file.read_text())
        if result["finished"]:
            networks.setdefault((result["kind"], result["inputs"]), []).append(result)
    sizes = sorted({D for _, D in rivals})

    def row(words, value, cells):
        line = f"  {words:42}"
        for D in sizes:
            found = [value(result) for result in cells.get((kind, D), [])]
            found = [v for v in found if v is not None]
            line += f"{'':>13}" if not found else f"{np.median(found):>10.4f} {len(found):<2}"
        print(line)

    for kind in proper.KINDS:
        print(f"\n{kind}\n  {'inputs':42}" + "".join(f"{D:>10}   " for D in sizes))
        for name in ("PhyKAN", "Additive", "Fixed peaks", "Standard"):
            row(name + " (network)", lambda r: r["measured"][name]["test"][int(np.argmin(r["measured"][name]["validation"]))], networks)
        row("Polynomial", lambda r: r["Polynomial"]["test"], rivals)
        row("    its degree", lambda r: r["Polynomial"]["degree"], rivals)
        row("Table per input", lambda r: r["Table per input"]["test"], rivals)
        row("Grid over all inputs", lambda r: r["Grid"].get("test"), rivals)
        row("Stored points, the nearest one", lambda r: r["Stored points"]["nearest one"]["test"], rivals)
        row("Stored points, plane through the nearest", lambda r: r["Stored points"]["plane"]["test"], rivals)


def check():
    """Each rival gets back a function it can hold exactly."""
    rng = np.random.default_rng(0)
    xs = [rng.random((count, 4)) for count in (256, 300, 500)]
    for words, function in (("second-order polynomial", lambda x: (x @ np.arange(1.0, 5.0)) ** 2 + x[:, 0] * x[:, 3]),
                            ("sum of kinked curves, kinks at the entries", lambda x: np.abs(x - 1 / 3).sum(axis=1)),
                            ("product of (1 + input)", lambda x: np.prod(1 + x, axis=1)),
                            ("plane", lambda x: x @ np.arange(1.0, 5.0))):
        mean, deviation = function(xs[0]).mean(), function(xs[0]).std()
        parts = [(x, (function(x) - mean) / deviation) for x in xs]
        found = {name: rival(parts) for name, rival in RIVALS.items()}
        print(f"{words:44} polynomial {found['Polynomial']['test']:.1e}   table per input "
              f"{found['Table per input']['test']:.1e}   grid {found['Grid']['test']:.1e}   plane through the nearest "
              f"{found['Stored points']['plane']['test']:.1e}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*([int(number) for number in argument.split(",")] for argument in sys.argv[2:4]))
    else:
        {"check": check, "report": report}[sys.argv[1]]()
