"""Statistics used by the analyses.

paired_comparison  difference of means of paired values (a - b), 95% bootstrap interval (BOOT resamples),
                   two-sided sign-flip permutation p (FLIPS random flips); both with seed SEED.
fisher             two-sided Fisher's exact test on two counts out of n.
cmh_exact          exact Cochran-Mantel-Haenszel test: Fisher's test within each repeat, combined over repeats.
holm               Holm correction of a list of p-values.
holm_within        Holm correction applied separately within each group (e.g. each budget).
wilson             95% Wilson interval of a proportion.
"""
import numpy as np
from scipy.stats import fisher_exact, hypergeom

BOOT, FLIPS, SEED = 10_000, 100_000, 0


def paired_comparison(a, b):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    # 95% bootstrap interval of the mean difference
    resamples = np.random.default_rng(SEED).integers(0, len(d), (BOOT, len(d)))
    ci95 = np.percentile(d[resamples].mean(axis=1), [2.5, 97.5]).tolist()
    # sign-flip permutation test: flip the sign of each difference at random, FLIPS times
    if d.any():
        flips = np.random.default_rng(SEED).choice([-1.0, 1.0], (FLIPS, len(d)))
        flipped_means = np.abs((flips * d).mean(axis=1))
        p = float((flipped_means >= abs(d.mean()) - 1e-12).mean())
    else:
        p = 1.0
    return dict(mean_difference=float(d.mean()), ci95=ci95, runs_better=int((d > 0).sum()),
                runs_worse=int((d < 0).sum()), runs_equal=int((d == 0).sum()), p=p)


def fisher(k1, k2, n):
    return float(fisher_exact([[k1, n - k1], [k2, n - k2]])[1])


def holm(p):
    """Holm correction: the smallest p is multiplied by the number of tests, the next by one less, and so on;
    a corrected p is never smaller than the one before it, and never above 1."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    corrected = np.empty(m)
    largest_so_far = 0.0
    for rank, i in enumerate(np.argsort(p)):          # from the smallest p upwards
        largest_so_far = max(largest_so_far, min(1.0, (m - rank) * p[i]))
        corrected[i] = largest_so_far
    return corrected.tolist()


def holm_within(p, groups):
    """Holm correction applied separately to each group (e.g. each budget); returned in the same order as p."""
    corrected = [None] * len(p)
    for group in sorted(set(groups)):
        members = [i for i in range(len(p)) if groups[i] == group]
        for i, value in zip(members, holm([p[i] for i in members])):
            corrected[i] = value
    return corrected


def wilson(k, n, z=1.96):
    k = np.asarray(k, dtype=float)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def cmh_exact(k1, k2, n):
    """Exact Cochran-Mantel-Haenszel test. k1[r], k2[r]: no-drop counts of the two setups in repeat r, each of n[r].

    Within one repeat, given the total number of no-drop networks t = k1 + k2, the count of setup 1 follows a
    hypergeometric distribution if the setups do not differ (this is Fisher's test). The repeats are independent, so
    the distribution of the total count of setup 1 over all repeats is the convolution of these distributions. The
    two-sided p adds the probabilities of all totals no more likely than the observed one, as Fisher's test does;
    for one repeat it is Fisher's test."""
    total_distribution = np.array([1.0])      # distribution of the summed count, shifted so that index 0 = lowest
    observed_index = 0
    for a, b, m in zip(k1, k2, n):
        t = a + b
        lowest, highest = max(0, t - m), min(t, m)            # possible counts of setup 1 in this repeat
        this_repeat = hypergeom.pmf(np.arange(lowest, highest + 1), 2 * m, t, m)
        total_distribution = np.convolve(total_distribution, this_repeat)
        observed_index += a - lowest
    observed_probability = total_distribution[observed_index]
    as_or_less_likely = total_distribution <= observed_probability * (1 + 1e-7)   # tolerance for round-off
    return float(min(1.0, total_distribution[as_or_less_likely].sum()))
