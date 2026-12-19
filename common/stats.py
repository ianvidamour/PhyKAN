"""Statistics used by the analyses.

paired_comparison  difference of means of paired values (a - b), 95% bootstrap interval (BOOT resamples),
                   two-sided sign-flip permutation p (FLIPS random flips); both with seed SEED.
fisher             two-sided Fisher's exact test on two counts out of n.
holm               Holm correction of a list of p-values.
wilson             95% Wilson interval of a proportion.
"""
import numpy as np
from scipy.stats import fisher_exact

BOOT, FLIPS, SEED = 10_000, 100_000, 0


def paired_comparison(a, b):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    idx = np.random.default_rng(SEED).integers(0, len(d), (BOOT, len(d)))
    flips = np.random.default_rng(SEED).choice([-1.0, 1.0], (FLIPS, len(d)))
    p = float((np.abs((flips * d).mean(1)) >= abs(d.mean()) - 1e-12).mean()) if d.any() else 1.0
    return dict(mean_difference=float(d.mean()), ci95=np.percentile(d[idx].mean(1), [2.5, 97.5]).tolist(),
                runs_better=int((d > 0).sum()), runs_worse=int((d < 0).sum()), runs_equal=int((d == 0).sum()),
                p=p)


def fisher(k1, k2, n):
    return float(fisher_exact([[k1, n - k1], [k2, n - k2]])[1])


def holm(p):
    p = np.asarray(p, dtype=float)
    adj, running = np.empty_like(p), 0.0
    for i, k in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - i) * p[k]))
        adj[k] = running
    return adj.tolist()


def wilson(k, n, z=1.96):
    k = np.asarray(k, dtype=float)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half
