"""Does the code reproduce the stored protocol-1 results (results/budget) exactly?

Protocol 1 only: its networks were trained by the trainer of git tag seven-budgets, and the current code
(protocol 2, faster trainer, sets from TEST_MASTER) differs from it in rounding and in the test starts. Run
this file from that tag:

    git checkout seven-budgets && sh common/fast_trainer/build.sh && python cartpole/checks/reproduce.py

1. Rule      hand-made cases of the score, the rate choice and the Holm correction; every seed of repeats
             1 to 6 (all networks, all streams, the test starts) distinct, and the same each time it is made.
2. Picks     every stored learning-rate choice of the six repeats recomputed from the stored networks: same rate,
             same share of networks that never drop, same mean score.
3. Networks  networks retrained from scratch are bit-identical to the stored ones: weights, normalisation
             statistics and test episode lengths. Per setup, one picking network and one final network
             (50k budget); one more final network from the second batch.
4. Analysis  the 450-network analysis gives exactly the stored silu_repeat1.json.
Prints PASS or FAIL per part and exits with 1 if any part fails.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cartpole import setups as su                                           # noqa: E402
from cartpole import run_budget as rb                                       # noqa: E402
from cartpole.analysis import budget450                                     # noqa: E402
from common import seeds                                                    # noqa: E402
from common.selection import (RATES, HIGHER_RATE, LOWER_RATE, BUDGETS, TUNING_NETWORKS, TEST_NETWORKS,  # noqa: E402
                              PICK_TEST_STEPS, FINAL_TEST_STEPS, choose, drop_score)
from common.stats import holm                                               # noqa: E402

torch.set_num_threads(1)
REPEATS = range(1, 7)
SETUPS = ["PhyKAN fixed", "PhyKAN BN 0.197", "PhyKAN BN 1", "SiLU fixed 0.394", "SiLU fixed 1", "SiLU BN", "SiLU none",
          "ReLU none", "ReLU fixed 1", "ReLU BN"]


def report(name, ok, detail=""):
    print(f"{name:11} {'PASS' if ok else 'FAIL'}  {detail}", flush=True)
    return ok


def rule():
    ok = drop_score([500] * 100, 500) == 1.0 and drop_score([500] * 99 + [12], 500) == 0.9
    ok &= round(drop_score([500] * 90 + [3] * 10, 500), 4) == 0.3487 and drop_score([1000] * 99 + [600], 1000) == 0.9
    ok &= choose({0.001: [1.0] * 20 + [0.0] * 5, 0.003: [1.0] * 22 + [0.0] * 3, 0.01: [1.0] * 21 + [0.0] * 4})[0] == 0.003
    ok &= choose({0.001: [1.0] * 25, 0.003: [1.0] * 25, 0.01: [0.5] * 25})[0] == 0.001
    # the share that never drops decides, even against a higher mean score
    ok &= choose({0.001: [1.0] * 20 + [0.0] * 5, 0.003: [1.0] * 15 + [0.9] * 10})[0] == 0.001
    # equal shares: the higher mean score decides
    ok &= choose({0.001: [1.0] * 20 + [0.0] * 5, 0.003: [1.0] * 20 + [0.9] * 5})[0] == 0.003
    ok &= holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    places = [rb.address(repeat, b, "tuning", r, k) for repeat in REPEATS for b in BUDGETS
              for r in RATES + [HIGHER_RATE, LOWER_RATE] for k in range(1, TUNING_NETWORKS + 1)]
    places += [rb.address(repeat, b, "test", k=k) for repeat in REPEATS for b in BUDGETS
               for k in range(1, TEST_NETWORKS + 1)]
    ok &= len(set(places)) == len(places)
    every = [v for a in places for v in seeds.network_seeds(a).values()] + [rb.test_seed(r) for r in REPEATS]
    every.append(seeds.single_seed((seeds.NEW_TEST_STARTS, 1)))
    ok &= len(set(every)) == len(every)
    ok &= seeds.network_seeds(places[0]) == seeds.network_seeds(places[0])
    return report("1 Rule", ok, f"scores, choice, Holm; {len(every):,} seeds of {len(places):,} networks "
                  "and the test starts all distinct")


def picks():
    # six repeats of the seven setups that are compared; the three others in repeat 1, up to 300k
    n, bad = 0, []
    for where in sorted(su.NETWORKS.glob("repeat_*/*/*/*/*/budget_*/choice.json")):
        info = json.loads(where.read_text())
        rates = list(RATES)
        for extra in (HIGHER_RATE, LOWER_RATE):
            if str(extra) in info["tuning"]:
                rates.append(extra)
        ks = range(1, TUNING_NETWORKS + 1)
        chosen, rep = choose({r: rb.scores(where.parent, "tuning", r, ks, info["pick_test_steps"]) for r in rates})
        n += 1
        if chosen != info["chosen"] or any(rep[r][key] != info["tuning"][str(r)][key] for r in rates
                                           for key in ("never_drop", "mean")):
            bad.append(str(where.parent.relative_to(su.NETWORKS)))
    return report("2 Picks", not bad and n == len(BUDGETS) * 6 * 7 + 6 * 3, f"{n} stored choices recomputed"
                  + (f"; differ: {bad}" if bad else ""))


def identical(new, old_file):
    with np.load(old_file, allow_pickle=False) as d:
        return all(np.array_equal(new[k][-1], d[k][-1]) for k in ("weights", "stats", "lengths"))


def networks():
    results, ok = [], True
    for label in SETUPS:
        setup = su.make_setup(label, pick_test_steps=PICK_TEST_STEPS, final_test_steps=FINAL_TEST_STEPS)
        where = rb.folder(1, setup, 50_000)
        rate = json.loads((where / "choice.json").read_text())["chosen"]
        a = rb.address(1, 50_000, "tuning", rate, 1)
        same = identical(rb.train_network(setup, rate, a, 50_000, PICK_TEST_STEPS, 1), su.run_file(where, "tuning", rate, 1))
        a = rb.address(1, 50_000, "test", k=1)
        same &= identical(rb.train_network(setup, rate, a, 50_000, FINAL_TEST_STEPS, 1), su.run_file(where, "test", rate, 1))
        ok &= same
        results.append(f"{label}: {'identical' if same else 'DIFFER'}")
    setup = su.make_setup("PhyKAN fixed", pick_test_steps=PICK_TEST_STEPS, final_test_steps=FINAL_TEST_STEPS)
    where = rb.folder(1, setup, 50_000)
    rate = json.loads((where / "choice.json").read_text())["chosen"]
    a = rb.address(1, 50_000, "test", k=100)                      # from the second batch of final networks
    same = identical(rb.train_network(setup, rate, a, 50_000, FINAL_TEST_STEPS, 1), su.run_file(where, "test", rate, 100))
    ok &= same
    results.append(f"final network 100: {'identical' if same else 'DIFFER'}")
    return report("3 Networks", ok, "; ".join(results))


def analysis():
    stored = json.loads((su.ANALYSIS / "silu_repeat1.json").read_text())
    return report("4 Analysis", budget450.analyse() == stored and budget450.NETWORKS == TEST_NETWORKS,
                  "silu_repeat1.json recomputed")


if __name__ == "__main__":
    passed = [rule(), picks(), networks(), analysis()]
    print("ALL PASS" if all(passed) else "SOME FAIL")
    sys.exit(0 if all(passed) else 1)
