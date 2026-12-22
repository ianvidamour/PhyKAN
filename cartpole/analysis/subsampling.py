"""How many repeats are needed to reach the same conclusions as all six (subsampling, without repetition).

    python cartpole/analysis/subsampling.py    writes analysis/subsampling.json

For k = 1..6 we take every set of k repeats out of the 6 (6, 15, 20, 15, 6 and 1 sets), never the same repeat twice
(subsampling: Politis, Romano & Wolf 1999; the delete-d jackknife of Shao & Wu 1989). For each set we run exactly the
test of the main analysis (pooled.compare: exact Cochran-Mantel-Haenszel on the no-drop counts, which is Fisher's test
for one repeat; Holm over the 3 comparisons within each budget; p < 0.05). The verdict of a comparison is
"PhyKAN better", "SiLU better" or "not significant". For each k we count the fraction of sets whose verdict is the
same as with all six repeats.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cartpole.analysis.pooled import compare, load_repeats, output_file  # noqa: E402

REPEATS = 6
OUT = output_file(3).parent / "subsampling.json"


def verdicts(runs):
    """{"50k SiLU none": verdict, ...} for the given repeats."""
    result = {}
    for c in compare(runs):
        if c["cmh_holm"] >= 0.05:
            verdict = "not significant"
        elif c["nodrop"][0] > c["nodrop"][1]:
            verdict = "PhyKAN better"
        else:
            verdict = "SiLU better"
        result[f"{c['budget'] // 1000}k {c['other']}"] = verdict
    return result


def analyse():
    runs = load_repeats(REPEATS)
    full = verdicts(runs)
    out = {"six_repeats": full, "agreement": {}, "sets": {}}
    for k in range(1, REPEATS + 1):
        sets = list(combinations(range(REPEATS), k))
        same = {key: 0 for key in full}
        for chosen in sets:
            found = verdicts([runs[i] for i in chosen])
            for key in full:
                if found[key] == full[key]:
                    same[key] += 1
        out["sets"][k] = len(sets)
        out["agreement"][k] = {key: same[key] / len(sets) for key in full}
    return out


if __name__ == "__main__":
    out = analyse()
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{'comparison':22} {'six repeats':16}" + "".join(f"  k={k}" for k in range(1, REPEATS + 1)))
    for key, verdict in out["six_repeats"].items():
        print(f"{key:22} {verdict:16}" + "".join(f" {100 * out['agreement'][k][key]:4.0f}" for k in range(1, REPEATS + 1)))
