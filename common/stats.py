"""Statistics used by the analysis (cartpole/figures/figure_protocol2).

mcnemar   exact McNemar test of paired yes/no outcomes: two-sided binomial test on the discordant pairs.
holm      Holm correction of a list of p-values.
wilson    95% Wilson interval of a proportion.
"""
import numpy as np
from scipy.stats import binomtest


def mcnemar(a, b):
    """a, b: paired yes/no outcomes (same seeds). Of the pairs that differ, how many favour a and how many b, and the
    two-sided exact p-value that they are equally likely (1 when no pair differs)."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    only_a, only_b = int((a & ~b).sum()), int((b & ~a).sum())
    p = binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else 1.0
    return only_a, only_b, float(p)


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
