"""All repeats pooled (cartpole/METHODOLOGY.md, section 9).

    python cartpole/analysis/pooled.py --repeats 3   pools repeats 1-3 (results450.json, results450_repeat{2,3}.json)
                                                     and writes pooled.json (the default)
    python cartpole/analysis/pooled.py --repeats 6   pools repeats 1-6 and writes pooled_6.json

Per setup and budget: no-drop networks summed over the repeats, and per repeat.
PhyKAN fixed against each SiLU setup at each budget: exact Cochran-Mantel-Haenszel test on the no-drop counts
(Fisher's test within each repeat, combined over repeats), two-sided, Holm over the 3 comparisons within each budget.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cartpole.analysis.budget450 import NETWORKS, OTHERS, REFERENCE, out_path  # noqa: E402
from common.selection import BUDGETS                                          # noqa: E402
from common.stats import cmh_exact, holm_within                               # noqa: E402

OUT = out_path(1).parent / "pooled.json"


def analyse(count):
    repeats = list(range(1, count + 1))
    runs = [json.loads(out_path(r).read_text()) for r in repeats]
    labels = [REFERENCE] + OTHERS
    out = dict(repeats=repeats, networks=NETWORKS * len(repeats),
               per_repeat={n: [[d["nodrop"][n][i] for d in runs] for i in range(len(BUDGETS))] for n in labels},
               rate={n: [[d["rate"][n][i] for d in runs] for i in range(len(BUDGETS))] for n in labels})
    out["nodrop"] = {n: [sum(x) for x in out["per_repeat"][n]] for n in labels}
    tests = [(b, s, cmh_exact(out["per_repeat"][REFERENCE][i], out["per_repeat"][s][i], [NETWORKS] * len(runs)))
             for i, b in enumerate(BUDGETS) for s in OTHERS]
    out["comparisons"] = [dict(budget=b, silu=s, nodrop=[out["nodrop"][REFERENCE][BUDGETS.index(b)],
                                                         out["nodrop"][s][BUDGETS.index(b)]], cmh=p, cmh_holm=h)
                          for (b, s, p), h in zip(tests, holm_within([p for *_, p in tests], [b for b, *_ in tests]))]
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    count = ap.parse_args().repeats
    out = analyse(count)
    (OUT if count == 3 else OUT.with_name(f"pooled_{count}.json")).write_text(json.dumps(out, indent=1) + "\n")
    print(f"repeats {out['repeats']}: no-drop networks of {out['networks']}")
    for n, v in out["nodrop"].items():
        print(f"{n:13}", "  ".join(f"{x:5d}" for x in v))
    print("PhyKAN fixed vs SiLU: exact CMH p, Holm over 3 within each budget")
    for c in out["comparisons"]:
        print(f"{c['budget'] // 1000:4}k {c['silu']:13} {c['nodrop'][0]}/{c['nodrop'][1]}  {c['cmh']:.2g}  {c['cmh_holm']:.2g}")
