"""Repeats pooled (cartpole/METHODOLOGY.md, section 9).

    python cartpole/analysis/pooled.py               pools repeats 1-3 and writes pooled.json
    python cartpole/analysis/pooled.py --repeats 6   pools repeats 1-6 and writes pooled_6.json
    python cartpole/analysis/pooled.py --repeats 6 --group relu   PhyKAN against ReLU: pooled_6_relu.json

Reads each repeat's results450.json, results450_repeat2.json, ... (written by budget450.py).
Per setup and budget: the no-drop networks in each repeat, their sum, and the chosen rates.
PhyKAN fixed against each SiLU setup (or each ReLU setup), at each budget on its own: exact Cochran-Mantel-Haenszel test on the no-drop
counts (Fisher's test within each repeat, combined over the repeats), two-sided, Holm over the 3 comparisons within
the budget. compare() does this for any list of repeats and is also used by subsampling.py and the figures.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cartpole.analysis.budget450 import GROUPS, NETWORKS, OTHERS, REFERENCE, out_path  # noqa: E402
from common.selection import BUDGETS                                          # noqa: E402
from common.stats import cmh_exact, holm_within                               # noqa: E402


def output_file(count, group="silu"):
    """pooled.json (3 repeats), pooled_6.json (6) for SiLU; pooled_6_relu.json for ReLU."""
    name = "pooled" if count == 3 else f"pooled_{count}"
    if group != "silu":
        name += f"_{group}"
    return out_path(1).parent / f"{name}.json"


def load_repeats(count, group="silu"):
    """The per-repeat results (results450*.json) of repeats 1..count."""
    return [json.loads(out_path(r, group).read_text()) for r in range(1, count + 1)]


def compare(runs, others=OTHERS):
    """PhyKAN fixed against each of `others` at each budget, pooled over the given repeats.
    Returns one dict per comparison: budget, other, summed no-drop counts, p and Holm p (within the budget)."""
    rows = []
    for i, budget in enumerate(BUDGETS):
        for other in others:
            phykan_counts = [run["nodrop"][REFERENCE][i] for run in runs]
            other_counts = [run["nodrop"][other][i] for run in runs]
            p = cmh_exact(phykan_counts, other_counts, [NETWORKS] * len(runs))
            rows.append(dict(budget=budget, other=other, nodrop=[sum(phykan_counts), sum(other_counts)], cmh=p))
    corrected = holm_within([row["cmh"] for row in rows], [row["budget"] for row in rows])
    for row, value in zip(rows, corrected):
        row["cmh_holm"] = value
    return rows


def analyse(count, group="silu"):
    runs = load_repeats(count, group)
    out = dict(repeats=list(range(1, count + 1)), networks=NETWORKS * count, per_repeat={}, rate={}, nodrop={})
    for setup in [REFERENCE] + GROUPS[group]:
        out["per_repeat"][setup] = [[run["nodrop"][setup][i] for run in runs] for i in range(len(BUDGETS))]
        out["rate"][setup] = [[run["rate"][setup][i] for run in runs] for i in range(len(BUDGETS))]
        out["nodrop"][setup] = [sum(counts) for counts in out["per_repeat"][setup]]
    out["comparisons"] = compare(runs, GROUPS[group])
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--group", choices=sorted(GROUPS), default="silu")
    args = ap.parse_args()
    count = args.repeats
    out = analyse(count, args.group)
    output_file(count, args.group).write_text(json.dumps(out, indent=1) + "\n")
    print(f"repeats {out['repeats']}: no-drop networks of {out['networks']}")
    for setup in [REFERENCE] + GROUPS[args.group]:
        print(f"{setup:13}", "  ".join(f"{x:5d}" for x in out["nodrop"][setup]))
    print(f"PhyKAN fixed vs {args.group}: exact CMH p, Holm over 3 within each budget")
    for c in out["comparisons"]:
        print(f"{c['budget'] // 1000:4}k {c['other']:13} {c['nodrop'][0]}/{c['nodrop'][1]}  {c['cmh']:.2g}  {c['cmh_holm']:.2g}")
