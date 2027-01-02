"""The networks on the simulated cavities: the structure, standard networks, the published network, the formula.

Exploratory folder, 31 December 2026. The data are those of simple.py (plant.problem): the same training, validation
and test points. Score: the share of the true function's variance that is missed, on 8,192 settings without noise.

WHAT IS COMPARED.
    PhyKAN, Additive, Fixed peaks       the structure with filters, sigmoid units, or peaks at fixed places.
        "plain sum"                     one curve for each cavity, the curves added: 4 elements a curve, 193 numbers
        "2 hidden sums"                 16 inputs, two hidden sums, one output: 3 and 5 elements, 319 numbers
    Standard, 193 / Standard, 319       units that each see all 16 gradients, with the same number of trained numbers
                                        (within 5%): sigmoid or SiLU, one or two layers, sums standardised or not
    Formula                             the Fowler-Nordheim law with two emitters for each cavity, constants fitted
                                        (65 numbers). It is the plain sum with the physics as the element.
    Published                           the network of the source: 16 gradients and a quantile -> 550 units
                                        (leaky ReLU, slope 0.3) -> dropout 0.4 -> output; penalty 4e-5 on the weights;
                                        quantile loss with the quantile drawn anew for every reading; answer at the
                                        median. About 10,500 numbers. NOT STATED in the source and chosen here: Adam,
                                        256 readings a step, inputs and outputs put on a common scale.
    Published, no dropout               the same without dropout, to see what the dropout costs.

THE SAME CARE FOR EVERY ONE: the protocol of ../inputs_scaling/proper.py, whose code is used unchanged for all but the
published network (which needs random dropout; it follows the same steps in its own loop). 5,000 steps of Adam; the
validation error every 100 steps, the best weights kept. Each version: 5 starts at each rate from 0.001 to 0.1, the
rate with the lowest median validation error, further rates when the best is at the edge. For each row the version
with the lowest median validation error; then 10 new starts at its rate. Reported: the start with the lowest
validation error, and the median of the ten.

Run:    python networks.py time                 seconds for one tuning at 200 and 800 readings
        python networks.py worker 200,800       works through the cells with these numbers of readings (several
                                                workers share the cells); one file a cell in results/
        python networks.py report
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
import proper                   # noqa: E402    the networks of the structure and the tuning, used unchanged

import plant                    # noqa: E402

RESULTS, CLAIMS = HERE / "results", HERE / "claims"
PLAIN, HIDDEN = (4,), (3, 5)                    # elements on a connection: plain sum; into and after a hidden sum
HIDDEN_SUMS = 2
UNITS, SLOPE, DROPOUT, PENALTY, BATCH = 550, 0.3, 0.4, 4e-5, 256


# ---- The formula: the plain sum with the physics as the element

class Formula:
    """dose = sum over cavities and two emitters of  a (G / G0)^2.5 exp(-k (1 / G - 1 / G0)),  G0 the set point.
    Trained numbers: a (dose at the set point, in reading noises) and k (MV/m) of every emitter, and a constant."""

    def __init__(self, one, scale):
        self.low = torch.tensor(one["set_point"] - plant.BELOW, dtype=torch.float32)
        self.set_point = torch.tensor(one["set_point"], dtype=torch.float32)
        self.mean, self.spread = scale
        self.parameters = plant.CAVITIES * 2 * 2 + 1

    def start(self, seed):
        torch.manual_seed(seed)
        height = torch.empty(plant.CAVITIES, 2).uniform_(0.0, 3.0)             # softplus of it: 0.7 to 3 reading noises
        steep = torch.empty(plant.CAVITIES, 2).uniform_(0.5, 3.0)              # times 100 MV/m
        return torch.cat((height.reshape(-1), steep.reshape(-1), torch.zeros(1)))

    def predict(self, weights, x, training=None):
        count = plant.CAVITIES * 2
        height = torch.nn.functional.softplus(weights[:count]).view(plant.CAVITIES, 2)
        steep = 100 * torch.nn.functional.softplus(weights[count:2 * count]).view(plant.CAVITIES, 2)
        gradient = (self.low + (plant.BELOW + plant.ABOVE) * x)[:, :, None]                    # [point, cavity, 1]
        ratio = gradient / self.set_point[:, None]
        part = height * ratio ** 2.5 * torch.exp(-steep * (1 / gradient - 1 / self.set_point[:, None]))
        return (part.sum(dim=(1, 2)) + weights[-1] - self.mean) / self.spread


# ---- The published network, in its own loop because of the dropout

def published(data, seed, dropout):
    """Tuned and measured with the steps of proper.py. Returns the row of the result."""
    def train(rates, seeds):
        (x, y), (x_val, y_val), (x_test, y_test) = data
        rows = [(rate, s) for rate in rates for s in seeds]
        inner, bias, outer, last = [], [], [], []
        for _, s in rows:                                           # the usual start of the library the source used
            torch.manual_seed(s)
            limit = np.sqrt(6 / (plant.CAVITIES + 1 + UNITS))
            inner.append(torch.empty(plant.CAVITIES + 1, UNITS).uniform_(-limit, limit))
            limit = np.sqrt(6 / (UNITS + 1))
            outer.append(torch.empty(UNITS).uniform_(-limit, limit))
        weights = [torch.stack(inner), torch.zeros(len(rows), UNITS), torch.stack(outer), torch.zeros(len(rows))]
        rate = torch.tensor([r for r, _ in rows])
        mean, square = [torch.zeros_like(w) for w in weights], [torch.zeros_like(w) for w in weights]

        def answer(w, points, quantile, mask=None):
            """[row, point]. points: [point, 16] between 0 and 1; quantile: [row, point] or a number."""
            both = torch.cat(((2 * points - 1).expand(len(rows), -1, -1),
                              torch.as_tensor(quantile).expand(len(rows), len(points))[..., None] * 2 - 1), dim=2)
            hidden = torch.nn.functional.leaky_relu(both @ w[0] + w[1][:, None, :], SLOPE)
            if mask is not None:
                hidden = hidden * mask
            return (hidden * w[2][:, None, :]).sum(dim=2) + w[3][:, None]

        def error_on(w, points, target):
            total = 0.0
            for at in range(0, len(points), 1024):
                total = total + ((answer(w, points[at:at + 1024], 0.5) - target[at:at + 1024]) ** 2).sum(dim=1)
            return total / len(points)

        generator = torch.Generator().manual_seed(seed)
        best, kept = torch.full((len(rows),), float("inf")), [w.clone() for w in weights]
        for step in range(1, proper.ITERATIONS + 1):
            chosen = torch.randint(0, len(x), (min(BATCH, len(x)),), generator=generator)
            quantile = torch.rand(len(rows), len(chosen), generator=generator)
            mask = None
            if dropout:
                mask = (torch.rand(len(rows), len(chosen), UNITS, generator=generator) > dropout) / (1 - dropout)
            weights = [w.requires_grad_(True) for w in weights]
            off = y[chosen] - answer(weights, x[chosen], quantile, mask)
            loss = (off * (quantile - (off < 0).float())).mean(dim=1) + PENALTY * ((weights[0] ** 2).sum(dim=(1, 2)) + (weights[2] ** 2).sum(dim=1))
            gradient = torch.autograd.grad(loss.sum(), weights)
            weights = [w.detach() for w in weights]
            for i, g in enumerate(gradient):
                mean[i] = 0.9 * mean[i] + 0.1 * g
                square[i] = 0.999 * square[i] + 0.001 * g ** 2
                shape = (-1,) + (1,) * (g.dim() - 1)
                weights[i] = weights[i] - rate.view(shape) * (mean[i] / (1 - 0.9 ** step)) / ((square[i] / (1 - 0.999 ** step)).sqrt() + 1e-8)
            if step % proper.CHECK_EVERY == 0:
                with torch.no_grad():
                    validation = error_on(weights, x_val, y_val)
                better = validation < best
                best = torch.where(better, validation, best)
                for i in range(4):
                    kept[i][better] = weights[i][better]
        with torch.no_grad():
            test = error_on(kept, x_test, y_test)
        shape = (len(rates), len(seeds))
        return best.view(shape).tolist(), test.view(shape).tolist()

    seeds = range(seed, seed + proper.TUNING_STARTS)
    rates = [0.0001, 0.0003, 0.001, 0.003, 0.01]
    validation, _ = train(rates, seeds)
    while True:
        medians = np.median(validation, axis=1)
        chosen = int(np.argmin(medians))
        if chosen not in (0, len(rates) - 1) or rates[chosen] in (proper.LADDER[0], proper.LADDER[-1]):
            break
        place = proper.LADDER.index(rates[chosen])
        more = list(proper.LADDER[max(place - 2, 0):place] if chosen == 0 else proper.LADDER[place + 1:place + 3])
        more_validation, _ = train(more, seeds)
        rates, validation = (more + rates, more_validation + validation) if chosen == 0 else (rates + more, validation + more_validation)
    validation, test = train([rates[chosen]], range(seed + 500, seed + 500 + proper.STARTS))
    return {"version": "as published" if dropout else "no dropout", "parameters": (plant.CAVITIES + 2) * UNITS + UNITS + 1,
            "rate": rates[chosen], "test": test[0][int(np.argmin(validation[0]))], "median_test": float(np.median(test[0])),
            "all_tests": test[0]}


# ---- One cell

def rows_of(version, one, scale):
    """{row: {version of it: network}}"""
    D = plant.CAVITIES
    found = {}
    for name, element in proper.ELEMENTS.items():
        counts = tuple(proper.PEAKS_FOR_A_FILTER * c for c in PLAIN) if element == "peak" else PLAIN
        starts = ("usual",) if element == "peak" else ("usual", "common")
        found[f"{name}, plain sum"] = {f"{how} start": proper.Wired(element, (D, 1), counts, how=how) for how in starts}
    found["Formula"] = {"two emitters a cavity": Formula(one, scale)}
    budgets = {"Standard, 193": found["PhyKAN, plain sum"]["usual start"].parameters}
    if version == "energy":
        for name, element in proper.ELEMENTS.items():
            counts = tuple(proper.PEAKS_FOR_A_FILTER * c for c in HIDDEN) if element == "peak" else HIDDEN
            found[f"{name}, 2 hidden sums"] = {
                f"{how} start, {word} node": proper.Wired(element, (D, HIDDEN_SUMS, 1), counts, slope, how)
                for how in ("usual", "common") for word, slope in (("narrow", proper.NARROW), ("wide", proper.WIDE))}
        budgets["Standard, 319"] = found["PhyKAN, 2 hidden sums"]["usual start, narrow node"].parameters
    for row, budget in budgets.items():
        found[row] = {f"{unit}, {layers}{word}": proper.standard(D, unit, budget, second, normalisation)
                      for unit in ("sigmoid", "silu") for layers, second in (("1 layer", 0), ("2 layers", 4))
                      for word, normalisation in (("", "none"), (", sums standardised", "fixed"))}
    return found


def cell(number, version, readings, seed=1):
    """Every row on one problem. Stored after every row, so a stopped cell goes on where it was."""
    torch.set_num_threads(1)
    file = RESULTS / f"networks_{version}_{number}_{readings}.json"
    result = json.loads(file.read_text()) if file.exists() else {"stretch": number, "version": version, "readings": readings, "rows": {}}
    parts, scale = plant.problem(number, version, readings)
    data = [(torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)) for x, y in parts]
    result["noise"] = float(1 / scale[1] ** 2)
    began = time.time()

    def done(row, values):
        result["rows"][row] = values
        file.write_text(json.dumps(result))
        print(f"{version:6} stretch {number} {readings:5} readings  {row:26} {values['parameters']:6} numbers   best start "
              f"{100 * values['test']:8.3f}%   median {100 * values['median_test']:8.3f}%   {values['version']:34} "
              f"{(time.time() - began) / 60:6.1f} min", flush=True)

    for row, group in rows_of(version, plant.stretch(number), scale).items():
        if row in result["rows"]:
            continue
        tuned = {name: proper.tune(one, data, seed) for name, one in group.items()}
        name = min(tuned, key=lambda n: tuned[n]["median_validation"])
        measured = proper.measure(group[name], data, tuned[name]["rate"], seed)
        chosen = int(np.argmin(measured["validation"]))
        done(row, {"version": name, "parameters": group[name].parameters, "rate": tuned[name]["rate"],
                   "test": measured["test"][chosen], "median_test": float(np.median(measured["test"])),
                   "all_tests": measured["test"]})
    for row, dropout in (("Published", DROPOUT), ("Published, no dropout", 0.0)):
        if row not in result["rows"]:
            done(row, published(data, seed, dropout))
    result["finished"] = True
    file.write_text(json.dumps(result))


def worker(sizes):
    CLAIMS.mkdir(exist_ok=True)
    for readings in sizes:
        for version in plant.VERSIONS:
            for number in plant.STRETCHES:
                claim = CLAIMS / f"{version}_{number}_{readings}"
                try:
                    os.close(os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                except FileExistsError:
                    continue
                cell(number, version, readings)


ROWS = ("PhyKAN, plain sum", "Additive, plain sum", "Fixed peaks, plain sum", "Formula", "PhyKAN, 2 hidden sums",
        "Additive, 2 hidden sums", "Fixed peaks, 2 hidden sums", "Standard, 193", "Standard, 319", "Published",
        "Published, no dropout")


def report():
    for version in plant.VERSIONS:
        print(f"\nVersion '{version}': share of the true function's variance missed, in percent. Best start; median of "
              f"the stretches finished (their number in brackets).")
        print(f"{'':28}" + "".join(f"{r:>14}" for r in plant.READINGS))
        for row in ROWS:
            line = ""
            for readings in plant.READINGS:
                cells = [json.loads(f.read_text()) for f in sorted(RESULTS.glob(f"networks_{version}_*_{readings}.json"))]
                values = [c["rows"][row]["test"] for c in cells if row in c["rows"]]
                line += f"{100 * np.median(values):10.3f} ({len(values)})" if values else f"{'-':>14}"
            if line.strip("- "):
                print(f"{row:28}" + line)


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    if sys.argv[1] == "worker":
        worker([int(n) for n in sys.argv[2].split(",")])
    elif sys.argv[1] == "report":
        report()
    else:
        torch.set_num_threads(1)
        for readings in (200, 800):
            parts, scale = plant.problem(1, "sum", readings)
            data = [(torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)) for x, y in parts]
            group = rows_of("sum", plant.stretch(1), scale)
            for row in ("PhyKAN, plain sum", "Formula", "Standard, 193"):
                one = next(iter(group[row].values()))
                began = time.time()
                tuned = proper.tune(one, data, 1)
                print(f"{readings:5} readings  {row:22} one tuning {time.time() - began:6.1f} s   rates {tuned['rates']}   "
                      f"best {tuned['rate']}   validation {100 * tuned['median_validation']:.3f}%", flush=True)
            began = time.time()
            row = published(data, 1, DROPOUT)
            print(f"{readings:5} readings  Published              all of it  {time.time() - began:6.1f} s   rate {row['rate']}   "
                  f"test {100 * row['test']:.3f}%", flush=True)
