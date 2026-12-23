"""The two repeats compared, setup by setup (cartpole/METHODOLOGY.md).

    python cartpole/analysis/repeats.py     writes cartpole/results/budget/analysis/silu_repeat1_vs_2.json and prints the table

For every setup and budget (4 x 7 = 28 pairs): no-drop networks of 450 in repeat 1 and in repeat 2, the rate
each repeat chose, and Fisher's exact test on the two no-drop counts, two-sided, Holm over the 28 pairs.
Pairs where both repeats chose the same rate show how much two repeats differ from the runs alone;
pairs where the rate differed show whether the other rate changed the outcome.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cartpole.analysis.budget450 import NETWORKS, OTHERS, REFERENCE, out_path  # noqa: E402
from common.selection import BUDGETS  # noqa: E402
from common.stats import fisher, holm  # noqa: E402

OUT = out_path(1).parent / "silu_repeat1_vs_2.json"


def analyse():
    r1, r2 = (json.loads(out_path(r).read_text()) for r in (1, 2))
    rows = [dict(setup=s, budget=b, nodrop=[r1["nodrop"][s][i], r2["nodrop"][s][i]],
                 rate=[r1["rate"][s][i], r2["rate"][s][i]],
                 fisher=fisher(r1["nodrop"][s][i], r2["nodrop"][s][i], NETWORKS))
            for s in [REFERENCE] + OTHERS for i, b in enumerate(BUDGETS)]
    for r, h in zip(rows, holm([r["fisher"] for r in rows])):
        r["same_rate"] = r["rate"][0] == r["rate"][1]
        r["fisher_holm"] = h
    return rows


if __name__ == "__main__":
    rows = analyse()
    OUT.write_text(json.dumps(rows, indent=1))
    print("setup          budget  rate 1 / rate 2   no-drop 1 / 2   Fisher p   Holm p (over all pairs)")
    for r in rows:
        print(f"{r['setup']:13} {r['budget'] // 1000:5}k  {r['rate'][0]:7g} / {r['rate'][1]:<7g}{' ' if r['same_rate'] else '*'}"
              f"   {r['nodrop'][0]:4d} / {r['nodrop'][1]:<4d}   {r['fisher']:8.2g}   {r['fisher_holm']:.2g}")
    print("* the two repeats chose different rates")
