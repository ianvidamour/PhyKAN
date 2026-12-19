"""Does the result depend on the particular test starts? The 450 final networks of the 4 setups, re-tested from
their saved weights (no training) from 100 new starts, from their own address (common/seeds.py: NEW_TEST_STARTS).

    python cartpole/checks/new_test_starts.py        writes cartpole/results/budget/new_test_starts.json

Same test as the method (1000 steps = 100 s, actions without noise); same statistics (Fisher's exact test on the
no-drop counts, Holm over the 3 comparisons within each budget).
"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cartpole import setups as su                                      # noqa: E402
from cartpole.analysis import budget450                                # noqa: E402
from cartpole.cartpole import Task, STANDARD_START                     # noqa: E402
from cartpole.run_budget import folder, test_seed                      # noqa: E402
from common import seeds                                               # noqa: E402
from common.selection import BUDGETS, TEST_STARTS, PICK_TEST_STEPS, FINAL_TEST_STEPS  # noqa: E402
from common.stats import fisher, holm_within                                  # noqa: E402

NEW_SEED = seeds.single_seed((seeds.NEW_TEST_STARTS, 1))     # new starts for the repeat-1 networks
OUT = su.RESULTS / "budget" / "new_test_starts.json"


def starts(seed):
    env = Task(su.radians(12), STANDARD_START).make(seed)
    return np.array([env.reset() for _ in range(TEST_STARTS)], dtype="d")


def drops(job):
    """Drops of every final network of one setup and budget, from the new starts."""
    from common.fast_trainer import bridge
    label, budget = job
    setup = su.make_setup(label, pick_test_steps=PICK_TEST_STEPS, final_test_steps=FINAL_TEST_STEPS)
    where = folder(1, setup, budget)
    rate = json.loads((where / "choice.json").read_text())["chosen"]
    task, tests, out = Task(su.radians(12), STANDARD_START), starts(NEW_SEED), []
    for f in sorted((where / "test" / f"lr{rate:.12g}").glob("*.npz"), key=lambda p: int(p.stem[3:])):
        with np.load(f, allow_pickle=False) as d:
            lengths = bridge.evaluate(su.build(setup, 0), task, d["weights"][-1], d["stats"][-1],
                                      tests, FINAL_TEST_STEPS)
        out.append(int((lengths < FINAL_TEST_STEPS).sum()))
    return label, budget, out


def main():
    assert NEW_SEED != test_seed(1)
    labels = [budget450.REFERENCE] + budget450.OTHERS
    with mp.get_context("fork").Pool(4) as pool:
        found = pool.map(drops, [(n, b) for n in labels for b in BUDGETS], chunksize=1)
    d = {(n, b): x for n, b, x in found}
    nodrop = {n: [sum(x == 0 for x in d[(n, b)]) for b in BUDGETS] for n in labels}
    tests = [(b, s, fisher(nodrop[labels[0]][i], nodrop[s][i], budget450.NETWORKS))
             for i, b in enumerate(BUDGETS) for s in budget450.OTHERS]
    adjusted = holm_within([p for *_, p in tests], [b for b, *_ in tests])
    result = dict(seed=NEW_SEED, nodrop=nodrop, drops={n: [int(sum(d[(n, b)])) for b in BUDGETS] for n in labels},
                  comparisons=[dict(budget=b, silu=s, nodrop=[nodrop[labels[0]][BUDGETS.index(b)], nodrop[s][BUDGETS.index(b)]],
                                    fisher=p, fisher_holm=h) for (b, s, p), h in zip(tests, adjusted)])
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print("no-drop networks of 450, new test starts")
    print(f"{'':14}" + "".join(f"{b // 1000:>6}k" for b in BUDGETS))
    for n in labels:
        print(f"{n:14}" + "".join(f"{k:7d}" for k in nodrop[n]))
    for c in result["comparisons"]:
        if c["fisher_holm"] < 0.05:
            print(f"{c['budget'] // 1000}k  PhyKAN fixed vs {c['silu']}: {c['nodrop'][0]} vs {c['nodrop'][1]}, "
                  f"Fisher Holm p = {c['fisher_holm']:.2g}")


if __name__ == "__main__":
    main()
