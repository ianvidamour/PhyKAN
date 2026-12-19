"""Statistics used by the analyses.

paired_comparison  difference of means of paired values (a - b), 95% bootstrap interval (BOOT resamples),
                   two-sided sign-flip permutation p (FLIPS random flips); both with seed SEED.
fisher             two-sided Fisher's exact test on two counts out of n.
cmh_exact          exact Cochran-Mantel-Haenszel test: Fisher's test within each repeat, combined over repeats.
cmh_asymptotic     the usual large-sample Cochran-Mantel-Haenszel chi-square (with continuity correction).
holm               Holm correction of a list of p-values.
holm_within        Holm correction applied separately within each group (e.g. each budget).
wilson             95% Wilson interval of a proportion.
"""
import numpy as np
from scipy.stats import chi2, fisher_exact, hypergeom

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


def holm_within(p, groups):
    """Holm over the p-values that share a group, separately for each group; same order as p."""
    out = [None] * len(p)
    for g in dict.fromkeys(groups):
        idx = [i for i, x in enumerate(groups) if x == g]
        for i, h in zip(idx, holm([p[i] for i in idx])):
            out[i] = h
    return out


def wilson(k, n, z=1.96):
    k = np.asarray(k, dtype=float)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def cmh_exact(k1, k2, n):
    """k1[r], k2[r]: no-drop counts of the two setups in repeat r, each out of n[r] networks.

    Within a repeat, given the total number of no-drop networks t = k1 + k2, the count of setup 1 follows a
    hypergeometric distribution if the setups do not differ. Summed over repeats, these independent counts give
    the distribution of the total count of setup 1, which we compare with its observed value. The two-sided p adds
    the probabilities of all totals no more likely than the observed one, as in Fisher's test, which this equals
    for one repeat."""
    dist, observed = np.array([1.0]), 0
    for a, b, m in zip(k1, k2, n):
        t = a + b
        lo = max(0, t - m)
        dist = np.convolve(dist, hypergeom.pmf(np.arange(lo, min(t, m) + 1), 2 * m, t, m))
        observed += a - lo
    return float(min(1.0, dist[dist <= dist[observed] * (1 + 1e-7)].sum()))


def cmh_asymptotic(k1, k2, n):
    num = var = 0.0
    for a, b, m in zip(k1, k2, n):
        t, N = a + b, 2 * m
        num += a - m * t / N
        var += m * m * t * (N - t) / (N * N * (N - 1)) if N > 1 else 0.0
    return float(chi2.sf((abs(num) - 0.5) ** 2 / var, 1)) if var > 0 else 1.0
