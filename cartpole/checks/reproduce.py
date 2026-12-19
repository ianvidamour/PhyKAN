"""Does the code reproduce the stored results exactly? Run after any change to the code.

    python cartpole/checks/reproduce.py

1. Rule      hand-made cases of the score, the rate choice and the Holm correction; run numbers unique and
             clear of every other seed.
2. Picks     every stored learning-rate choice recomputed from the stored networks: same rate, same means.
3. Networks  networks retrained from scratch are bit-identical to the stored ones: weights, normalisation
             statistics and test episode lengths. Per setup, one picking network and one final network
             (50k budget); one more final network from the second batch.
4. Analysis  the 450-network analysis gives exactly the stored results450.json.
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
from common.selection import (RATES, HIGHER_RATE, BUDGETS, TUNING_NETWORKS, TEST_NETWORKS,  # noqa: E402
                              PICK_TEST_STEPS, FINAL_TEST_STEPS, TEST_SEED, choose, drop_score)
from common.stats import holm                                               # noqa: E402

torch.set_num_threads(1)
SETUPS = ["PhyKAN fixed", "PhyKAN BN 0.197", "PhyKAN BN 1", "SiLU fixed 0.394", "SiLU fixed 1", "SiLU BN", "SiLU none"]


def report(name, ok, detail=""):
    print(f"{name:11} {'PASS' if ok else 'FAIL'}  {detail}", flush=True)
    return ok


def rule():
    ok = drop_score([500] * 100, 500) == 1.0 and drop_score([500] * 99 + [12], 500) == 0.9
    ok &= round(drop_score([500] * 90 + [3] * 10, 500), 4) == 0.3487 and drop_score([1000] * 99 + [600], 1000) == 0.9
    ok &= choose({0.001: [1.0] * 20 + [0.0] * 5, 0.003: [1.0] * 22 + [0.0] * 3, 0.01: [1.0] * 21 + [0.0] * 4})[0] == 0.003
    ok &= choose({0.001: [1.0] * 25, 0.003: [1.0] * 25, 0.01: [0.5] * 25})[0] == 0.001
    ok &= holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    runs = [rb.run_number(repeat, b, "tuning", r, k) for repeat in rb.BASE for b in BUDGETS
            for r in RATES + [HIGHER_RATE] for k in range(1, TUNING_NETWORKS + 1)]
    runs += [rb.run_number(repeat, b, "test", k=k) for repeat in rb.BASE for b in BUDGETS for k in range(1, 1500)]
    ok &= len(set(runs)) == len(runs) and 0 < min(runs) and max(runs) < 100_000
    ok &= seeds.WARMUP + 100_000 <= TEST_SEED
    return report("1 Rule", ok, f"scores, choice, Holm; {len(runs)} run numbers unique, below 100,000, "
                  "test seed clear of the training seeds")


def picks():
    n, bad = 0, []
    for where in sorted((su.RESULTS / "budget" / "repeat_1").glob("*/*/*/*/budget_*/choice.json")):
        info = json.loads(where.read_text())
        rates = RATES + ([HIGHER_RATE] if str(HIGHER_RATE) in info["tuning"] else [])
        runs = {r: [rb.run_number(1, info["budget"], "tuning", r, k) for k in range(1, TUNING_NETWORKS + 1)] for r in rates}
        chosen, rep = choose({r: rb.scores(where.parent, "tuning", r, runs[r], info["pick_test_steps"]) for r in rates})
        n += 1
        if chosen != info["chosen"] or any(rep[r]["mean"] != info["tuning"][str(r)]["mean"] for r in rates):
            bad.append(str(where.parent.relative_to(su.RESULTS)))
    return report("2 Picks", not bad and n == 6 * len(SETUPS), f"{n} stored choices recomputed"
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
        run = rb.run_number(1, 50_000, "tuning", rate, 1)
        same = identical(rb.train_network(setup, rate, run, 50_000, PICK_TEST_STEPS), su.run_file(where, "tuning", rate, run))
        run = rb.run_number(1, 50_000, "test", k=1)
        same &= identical(rb.train_network(setup, rate, run, 50_000, FINAL_TEST_STEPS), su.run_file(where, "test", rate, run))
        ok &= same
        results.append(f"{label}: {'identical' if same else 'DIFFER'}")
    setup = su.make_setup("PhyKAN fixed", pick_test_steps=PICK_TEST_STEPS, final_test_steps=FINAL_TEST_STEPS)
    where = rb.folder(1, setup, 50_000)
    rate = json.loads((where / "choice.json").read_text())["chosen"]
    run = rb.run_number(1, 50_000, "test", k=100)                 # from the second batch of final networks
    same = identical(rb.train_network(setup, rate, run, 50_000, FINAL_TEST_STEPS), su.run_file(where, "test", rate, run))
    ok &= same
    results.append(f"final network {run}: {'identical' if same else 'DIFFER'}")
    return report("3 Networks", ok, "; ".join(results))


def analysis():
    stored = json.loads((su.RESULTS / "budget" / "results450.json").read_text())
    return report("4 Analysis", budget450.analyse() == stored and budget450.NETWORKS == TEST_NETWORKS,
                  "results450.json recomputed")


if __name__ == "__main__":
    passed = [rule(), picks(), networks(), analysis()]
    print("ALL PASS" if all(passed) else "SOME FAIL")
    sys.exit(0 if all(passed) else 1)
