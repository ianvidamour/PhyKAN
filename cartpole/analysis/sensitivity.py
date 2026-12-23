"""Do the conclusions depend on how the learning rate is picked? (cartpole/METHODOLOGY.md, section 5)

    python cartpole/analysis/sensitivity.py     writes cartpole/results/budget/analysis/sensitivity.json

The criterion (common/selection.py): the rate with the most picking networks that never drop; on a tie the highest
mean score 0.9 ** drops; then the smaller rate. Every pick of the six repeats is made again in two other ways, from
the same stored picking networks:
  tie_break_0.5     the same criterion with 0.5 ** drops on a tie: every drop halves the score;
  earlier_criterion the mean score 0.9 ** drops alone, then the smaller rate (the criterion until 23 December 2026).
Where a pick changes, the result is taken from 450 final networks trained at the other rate (trained here if they are
not stored; their seeds do not depend on the rate, so network k at both rates starts from the same seeds).
Then the main test is run again (pooled.compare).

The scores are compared as exact fractions: 0.5 ** 96 and 0.5 ** 100 differ, but a sum of them with ordinary
floating-point numbers near 1 does not show it.
"""
import json
import multiprocessing as mp
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cartpole import setups as su                                              # noqa: E402
from cartpole.analysis.budget450 import GROUPS, REFERENCE                      # noqa: E402
from cartpole.analysis.pooled import compare, output_file                      # noqa: E402
from cartpole.run_budget import folder, train_one                              # noqa: E402
from common.selection import (BUDGETS, RATES, HIGHER_RATE, LOWER_RATE, TUNING_NETWORKS, TEST_NETWORKS,  # noqa: E402
                              PICK_TEST_STEPS, FINAL_TEST_STEPS)

REPEATS = 6
LABELS = [REFERENCE] + GROUPS["silu"] + GROUPS["relu"]
OUT = su.ANALYSIS / "sensitivity.json"


def total_score(drops, penalty):
    return sum(penalty ** int(d) for d in drops)


def never(drops):
    return int((drops == 0).sum())


CRITERIA = {        # what decides between two rates, from the drops of each rate's picking networks; larger is better
    "main": lambda d: (never(d), total_score(d, Fraction(9, 10))),
    "tie_break_0.5": lambda d: (never(d), total_score(d, Fraction(1, 2))),
    "earlier_criterion": lambda d: total_score(d, Fraction(9, 10)),
}


def setup_of(label):
    return su.make_setup(label, pick_test_steps=PICK_TEST_STEPS, final_test_steps=FINAL_TEST_STEPS, backend="fast")


def drops(where, stage, rate, networks, steps):
    """Drops, from the 100 starts, of each stored network of one stage and rate."""
    out = []
    for k in range(1, networks + 1):
        with np.load(su.run_file(where, stage, rate, k), allow_pickle=False) as d:
            assert int(d["network"]) == k and float(d["rate"]) == rate and int(d["test_steps"]) == steps
            out.append(int((d["lengths"][-1] < steps).sum()))
    return np.array(out)


def best(found, criterion):
    """The best rate; from the smallest rate up, so a full tie keeps the smaller rate."""
    chosen = None
    for rate in sorted(found):
        if chosen is None or criterion(found[rate]) > criterion(found[chosen]):
            chosen = rate
    return chosen


def pick(repeat, label, budget, name, pool):
    """The rate this criterion picks, with the method's extra rates (0.3 if 0.1 wins, 0.0001 if 0.0003 wins)."""
    where = folder(repeat, setup_of(label), budget)
    found = {r: drops(where, "tuning", r, TUNING_NETWORKS, PICK_TEST_STEPS) for r in RATES}
    first = best(found, CRITERIA[name])
    extra = {max(RATES): HIGHER_RATE, min(RATES): LOWER_RATE}.get(first)
    if extra is not None:
        train(pool, repeat, label, budget, "tuning", extra, TUNING_NETWORKS)
        found[extra] = drops(where, "tuning", extra, TUNING_NETWORKS, PICK_TEST_STEPS)
    return best(found, CRITERIA[name])


def train(pool, repeat, label, budget, stage, rate, networks):
    """Train the networks that are not stored yet."""
    s = setup_of(label)
    where = folder(repeat, s, budget)
    jobs = [(s, where, stage, rate, k, budget, repeat) for k in range(1, networks + 1)
            if not su.run_file(where, stage, rate, k).exists()]
    if jobs:
        pool.map(train_one, jobs, chunksize=1)


def verdict(c):
    if c["cmh_holm"] >= 0.05:
        return "not significant"
    return "PhyKAN better" if c["nodrop"][0] > c["nodrop"][1] else "PhyKAN worse"


def analyse(pool):
    main = {group: json.loads(output_file(REPEATS, group).read_text()) for group in GROUPS}
    places = [(r, label, b) for r in range(1, REPEATS + 1) for label in LABELS for b in BUDGETS]
    stored = {}
    for r, label, b in places:
        stored[r, label, b] = json.loads((folder(r, setup_of(label), b) / "choice.json").read_text())["chosen"]
        assert pick(r, label, b, "main", pool) == stored[r, label, b], ("stored pick not reproduced", r, label, b)
    result = {"picks": len(places)}
    for name in ("tie_break_0.5", "earlier_criterion"):
        # start from the no-drop counts of the main analysis, and replace those of the changed picks
        counts = {**main["silu"]["per_repeat"], **main["relu"]["per_repeat"]}
        counts = {label: [list(row) for row in counts[label]] for label in LABELS}     # [budget][repeat]
        changed = []
        for r, label, b in places:
            rate = pick(r, label, b, name, pool)
            if rate == stored[r, label, b]:
                continue
            train(pool, r, label, b, "test", rate, TEST_NETWORKS)
            n = never(drops(folder(r, setup_of(label), b), "test", rate, TEST_NETWORKS, FINAL_TEST_STEPS))
            row = counts[label][BUDGETS.index(b)]
            changed.append(dict(repeat=r, budget=b, setup=label, rate=[stored[r, label, b], rate],
                                nodrop=[row[r - 1], n]))
            row[r - 1] = n
        runs = [{"nodrop": {label: [row[r] for row in counts[label]] for label in LABELS}} for r in range(REPEATS)]
        comparisons = {group: compare(runs, GROUPS[group]) for group in GROUPS}
        differ = [f"{a['budget'] // 1000}k {a['other']}" for group in GROUPS
                  for a, m in zip(comparisons[group], main[group]["comparisons"]) if verdict(a) != verdict(m)]
        result[name] = dict(changed_picks=changed, different_conclusions=differ,
                            nodrop={label: [sum(row) for row in counts[label]] for label in LABELS},
                            comparisons=comparisons)
    return result


if __name__ == "__main__":
    import torch
    torch.set_num_threads(1)
    with mp.get_context("fork").Pool(4) as workers:
        out = analyse(workers)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    for name in ("tie_break_0.5", "earlier_criterion"):
        d = out[name]
        print(f"{name}: {len(d['changed_picks'])} of {out['picks']} picks change; conclusions that change: "
              f"{d['different_conclusions'] or 'none'}   (rate and no-drop networks of 450: main -> {name})")
        for c in d["changed_picks"]:
            print(f"  repeat {c['repeat']} {c['budget'] // 1000:3d}k {c['setup']:13} {c['rate'][0]:g} -> {c['rate'][1]:g}"
                  f"   {c['nodrop'][0]} -> {c['nodrop'][1]}")
