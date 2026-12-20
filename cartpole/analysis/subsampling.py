"""How many repeats are needed to reach the same conclusions as all six (subsampling, without repetition).

    python cartpole/analysis/subsampling.py    reads results450.json, results450_repeat{2..6}.json, writes subsampling.json

For k = 1..6 we take every set of k repeats out of the 6 (itertools.combinations: 6, 15, 20, 15, 6, 1 sets), never the
same repeat twice (subsampling: Politis, Romano & Wolf 1999; the delete-d jackknife of Shao & Wu 1989). For each set
we run exactly the test of the main analysis: at each budget, PhyKAN fixed against each SiLU setup on the no-drop
counts, Fisher's exact test within each repeat combined over the repeats (exact Cochran-Mantel-Haenszel; for one repeat
this is scipy.stats.fisher_exact), two-sided, Holm over the 3 comparisons within the budget, p < 0.05.
The verdict of a comparison is "PhyKAN better", "SiLU better" or "not significant". We count, for each k, the fraction of
sets whose verdict is the same as with all six repeats.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scipy.stats import fisher_exact                                            # noqa: E402

from cartpole.analysis.budget450 import NETWORKS, OTHERS, REFERENCE, out_path  # noqa: E402
from common.selection import BUDGETS                                          # noqa: E402
from common.stats import cmh_exact, holm_within                               # noqa: E402

REPEATS = 6
OUT = out_path(1).parent / "subsampling.json"


def verdicts(runs):
    """{(budget, silu): verdict} for the given repeats (list of results450 dicts)."""
    tests = []
    for i, b in enumerate(BUDGETS):
        for s in OTHERS:
            a = [d["nodrop"][REFERENCE][i] for d in runs]
            c = [d["nodrop"][s][i] for d in runs]
            p = (fisher_exact([[a[0], NETWORKS - a[0]], [c[0], NETWORKS - c[0]]])[1] if len(runs) == 1
                 else cmh_exact(a, c, [NETWORKS] * len(runs)))
            tests.append((b, s, p, sum(a) - sum(c)))
    adjusted = holm_within([p for _, _, p, _ in tests], [b for b, *_ in tests])
    return {(b, s): ("not significant" if h >= 0.05 else "PhyKAN better" if diff > 0 else "SiLU better")
            for (b, s, _, diff), h in zip(tests, adjusted)}


def analyse():
    runs = [json.loads(out_path(r).read_text()) for r in range(1, REPEATS + 1)]
    full = verdicts(runs)
    out = {"six_repeats": {f"{b // 1000}k {s}": v for (b, s), v in full.items()}, "agreement": {}, "sets": {}}
    for k in range(1, REPEATS + 1):
        sets = list(combinations(range(REPEATS), k))
        found = [verdicts([runs[i] for i in c]) for c in sets]
        out["sets"][k] = len(sets)
        out["agreement"][k] = {f"{b // 1000}k {s}": sum(f[(b, s)] == full[(b, s)] for f in found) / len(sets)
                               for (b, s) in full}
    return out


if __name__ == "__main__":
    out = analyse()
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    keys = list(out["six_repeats"])
    print(f"{'comparison':22} {'six repeats':16}" + "".join(f"  k={k}" for k in range(1, REPEATS + 1)))
    for key in keys:
        print(f"{key:22} {out['six_repeats'][key]:16}" +
              "".join(f" {100 * out['agreement'][k][key]:4.0f}" for k in range(1, REPEATS + 1)))
