"""Paired tests of the fair comparison (fans_fair.py): mean of three starts per set, 20 sets, random signs, two-sided, Holm within each table."""
import pickle
from pathlib import Path
import numpy as np
RESULTS = Path(__file__).resolve().parent / "results"
rng = np.random.default_rng(5); signs = rng.choice([-1, 1], (200000, 20))
COLS = {0: "before", 3: "100 readings", 5: "400 readings"}
for d in ("0.02", "0.01"):
    V, pick, how = pickle.load(open(RESULTS / f"fans_fair_{d}.pkl", "rb")); rows = []
    for a in ("PhyKAN 55", "PhyKAN 109"):
        for b in ("Additive sigmoid 109", "Standard sigmoid 105", "Table 109", "Table 235"):
            for c, name in COLS.items():
                x, y = V[a].mean(1)[:, c], V[b].mean(1)[:, c]; g = np.log(x / y); p = (1 + (np.abs(signs @ g) >= abs(g.sum()) - 1e-12).sum()) / 200001
                rows.append([a, b, name, np.median(x), np.median(y), int((x < y).sum()), p])
    order = np.argsort([r[-1] for r in rows]); top = 0
    for k, i in enumerate(order): top = max(top, min(1, rows[i][-1] * (len(rows) - k))); rows[i].append(top)
    print("damping", d); [print(f"  {r[0]:11} against {r[1]:21} {r[2]:13} {r[3]:6.1%} {r[4]:6.1%}  better in {r[5]:2d}/20  p {r[7]:.4f}") for r in rows]
