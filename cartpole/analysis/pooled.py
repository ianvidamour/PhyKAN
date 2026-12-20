"""Repeats pooled (cartpole/METHODOLOGY.md, section 9).

    python cartpole/analysis/pooled.py               pools repeats 1-3 and writes pooled.json
    python cartpole/analysis/pooled.py --repeats 6   pools repeats 1-6 and writes pooled_6.json

Reads each repeat's results450.json, results450_repeat2.json, ... (written by budget450.py).
Per setup and budget: the no-drop networks in each repeat, their sum, and the chosen rates.
PhyKAN fixed against each SiLU setup, at each budget on its own: exact Cochran-Mantel-Haenszel test on the no-drop
counts (Fisher's test within each repeat, combined over the repeats), two-sided, Holm over the 3 comparisons within
the budget. compare() does this for any list of repeats and is also used by subsampling.py and the figures.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cartpole.analysis.budget450 import NETWORKS, OTHERS, REFERENCE, out_path  # noqa: E402
from common.selection import BUDGETS                                          # noqa: E402
from common.stats import cmh_exact, holm_within                               # noqa: E402

SETUPS = [REFERENCE] + OTHERS


def output_file(count):
    folder = out_path(1).parent
    return folder / "pooled.json" if count == 3 else folder / f"pooled_{count}.json"


def load_repeats(count):
    """The per-repeat results (results450*.json) of repeats 1..count."""
    return [json.loads(out_path(r).read_text()) for r in range(1, count + 1)]


def compare(runs):
    """PhyKAN fixed against each SiLU setup at each budget, pooled over the given repeats.
    Returns one dict per comparison: budget, silu, summed no-drop counts, p and Holm p (within the budget)."""
    rows = []
    for i, budget in enumerate(BUDGETS):
        for silu in OTHERS:
            phykan_counts = [run["nodrop"][REFERENCE][i] for run in runs]
            silu_counts = [run["nodrop"][silu][i] for run in runs]
            p = cmh_exact(phykan_counts, silu_counts, [NETWORKS] * len(runs))
            rows.append(dict(budget=budget, silu=silu, nodrop=[sum(phykan_counts), sum(silu_counts)], cmh=p))
    corrected = holm_within([row["cmh"] for row in rows], [row["budget"] for row in rows])
    for row, value in zip(rows, corrected):
        row["cmh_holm"] = value
    return rows


def analyse(count):
    runs = load_repeats(count)
    out = dict(repeats=list(range(1, count + 1)), networks=NETWORKS * count, per_repeat={}, rate={}, nodrop={})
    for setup in SETUPS:
        out["per_repeat"][setup] = [[run["nodrop"][setup][i] for run in runs] for i in range(len(BUDGETS))]
        out["rate"][setup] = [[run["rate"][setup][i] for run in runs] for i in range(len(BUDGETS))]
        out["nodrop"][setup] = [sum(counts) for counts in out["per_repeat"][setup]]
    out["comparisons"] = compare(runs)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    count = ap.parse_args().repeats
    out = analyse(count)
    output_file(count).write_text(json.dumps(out, indent=1) + "\n")
    print(f"repeats {out['repeats']}: no-drop networks of {out['networks']}")
    for setup in SETUPS:
        print(f"{setup:13}", "  ".join(f"{x:5d}" for x in out["nodrop"][setup]))
    print("PhyKAN fixed vs SiLU: exact CMH p, Holm over 3 within each budget")
    for c in out["comparisons"]:
        print(f"{c['budget'] // 1000:4}k {c['silu']:13} {c['nodrop'][0]}/{c['nodrop'][1]}  {c['cmh']:.2g}  {c['cmh_holm']:.2g}")
