"""The 450 final networks per budget of the 4 setups compared (cartpole/METHODOLOGY.md).

    python cartpole/analysis/budget450.py              writes cartpole/results/budget/results450.json and prints the tables
    python cartpole/analysis/budget450.py --repeat 2   the same for repeat 2 (new seeds): results450_repeat2.json

Per setup and budget: no-drop networks, total drops, mean score, chosen rate.
PhyKAN fixed against each SiLU setup, at each budget. Each budget is its own system with its own chosen rates,
so the correction is within each budget, over its 3 comparisons:
  no-drop counts: Fisher's exact test, two-sided, Holm over 3 per budget ("fisher", "fisher_holm");
  network scores: paired sign-flip permutation, Holm over 3 per budget ("p", "holm").
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cartpole import setups as su                       # noqa: E402
from cartpole.run_budget import folder                  # noqa: E402
from common.selection import (BUDGETS, TEST_NETWORKS as NETWORKS, FINAL_TEST_STEPS as TEST_STEPS,  # noqa: E402
                              PICK_TEST_STEPS, drop_score)
from common.stats import fisher, holm_within, paired_comparison  # noqa: E402

REFERENCE = "PhyKAN fixed"
OTHERS = ["SiLU none", "SiLU fixed 1", "SiLU BN"]


def out_path(repeat=1):
    return su.RESULTS / "budget" / ("results450.json" if repeat == 1 else f"results450_repeat{repeat}.json")


def load(label, budget, repeat=1):
    """Chosen rate, network numbers, test lengths [networks, starts] and scores of the final networks."""
    where = folder(repeat, su.make_setup(label, pick_test_steps=PICK_TEST_STEPS, final_test_steps=TEST_STEPS), budget)
    rate = json.loads((where / "choice.json").read_text())["chosen"]
    files = sorted((where / "test" / f"lr{rate:.12g}").glob("*.npz"), key=lambda p: int(p.stem[3:]))
    assert len(files) == NETWORKS, (label, budget, len(files))
    runs, lengths = [], []
    for f in files:
        with np.load(f, allow_pickle=False) as d:
            assert int(d["test_steps"]) == TEST_STEPS
            runs.append(int(d["network"]))
            lengths.append(d["lengths"][-1])
    lengths = np.array(lengths)
    return rate, runs, lengths, np.array([drop_score(x, TEST_STEPS) for x in lengths])


def fisher_comparisons(nodrop):
    """PhyKAN fixed against each SiLU setup at each budget on the no-drop counts {setup: [count per budget]}:
    Fisher's exact test, two-sided, Holm over the 3 comparisons within each budget. Used here, by the new-starts
    check and by the figures."""
    rows = []
    for i, budget in enumerate(BUDGETS):
        for silu in OTHERS:
            pair = [nodrop[REFERENCE][i], nodrop[silu][i]]
            rows.append(dict(budget=budget, silu=silu, nodrop=pair, fisher=fisher(pair[0], pair[1], NETWORKS)))
    corrected = holm_within([row["fisher"] for row in rows], [row["budget"] for row in rows])
    for row, value in zip(rows, corrected):
        row["fisher_holm"] = value
    return rows


def analyse(repeat=1):
    labels = [REFERENCE] + OTHERS
    data = {n: {b: load(n, b, repeat) for b in BUDGETS} for n in labels}
    for b in BUDGETS:
        assert all(data[n][b][1] == data[REFERENCE][b][1] for n in labels), "networks not paired by network number"
    out = {"nodrop": {}, "drops": {}, "score": {}, "rate": {}, "comparisons": []}
    for n in labels:
        out["nodrop"][n] = [int((data[n][b][2] == TEST_STEPS).all(axis=1).sum()) for b in BUDGETS]
        out["drops"][n] = [int((data[n][b][2] < TEST_STEPS).sum()) for b in BUDGETS]
        out["score"][n] = [float(data[n][b][3].mean()) for b in BUDGETS]
        out["rate"][n] = [data[n][b][0] for b in BUDGETS]
    # score test: paired sign-flip permutation, Holm within each budget
    scores = [paired_comparison(data[REFERENCE][b][3], data[s][b][3]) for b in BUDGETS for s in OTHERS]
    score_holm = holm_within([c["p"] for c in scores], [b for b in BUDGETS for s in OTHERS])
    # no-drop test: Fisher, Holm within each budget (same order: budget, then SiLU setup)
    for row, c, h in zip(fisher_comparisons(out["nodrop"]), scores, score_holm):
        out["comparisons"].append(dict(budget=row["budget"], silu=row["silu"], diff=c["mean_difference"], p=c["p"],
                                       holm=h, nodrop=row["nodrop"], fisher=row["fisher"],
                                       fisher_holm=row["fisher_holm"]))
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=1)
    repeat = ap.parse_args().repeat
    out = analyse(repeat)
    out_path(repeat).write_text(json.dumps(out, indent=1))
    print(f"no-drop networks of {NETWORKS} (rate)")
    for n, v in out["nodrop"].items():
        print(f"{n:13}", "  ".join(f"{x:3d} ({r:g})" for x, r in zip(v, out["rate"][n])))
    print(f"total drops (of {NETWORKS * 100:,} test episodes)")
    for n, v in out["drops"].items():
        print(f"{n:13}", "  ".join(f"{x:5d}" for x in v))
    print("PhyKAN fixed vs SiLU: score difference, p, Holm p | no-drop, Fisher p, Fisher Holm p (Holm over 3 within each budget)")
    for c in out["comparisons"]:
        print(f"{c['budget'] // 1000:4}k {c['silu']:13} {c['diff']:+.3f}  {c['p']:.2g}  {c['holm']:.2g} | "
              f"{c['nodrop'][0]}/{c['nodrop'][1]}  {c['fisher']:.2g}  {c['fisher_holm']:.2g}")
