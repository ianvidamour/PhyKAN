"""Statistics shared by the studies.

mcnemar            exact McNemar test of paired yes/no outcomes: two-sided binomial test on the discordant pairs (CartPole).
paired_comparison  difference of means of paired values (a - b), 95% bootstrap interval (BOOT resamples),
                   two-sided sign-flip permutation p (FLIPS random flips); both with seed SEED (Fourier).
holm               Holm correction of a list of p-values.
wilson             95% Wilson interval of a proportion.
"""
import numpy as np
from scipy.stats import binomtest

BOOT, FLIPS, SEED = 10_000, 100_000, 0


def mcnemar(a, b):
    """a, b: paired yes/no outcomes (same seeds). Of the pairs that differ, how many favour a and how many b, and the
    two-sided exact p-value that they are equally likely (1 when no pair differs)."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    only_a, only_b = int((a & ~b).sum()), int((b & ~a).sum())
    p = binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else 1.0
    return only_a, only_b, float(p)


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


def wilson(k, n, z=1.96):
    k = np.asarray(k, dtype=float)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half
