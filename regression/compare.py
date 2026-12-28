"""Compare final test errors, preserving the pairing of complete training draws.

Run with Python, pandas, NumPy and SciPy. Each network contributes one test MSE.
The test concerns the geometric mean ratio of MSEs, not the plotted medians.
"""

import sys
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp, t, binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))         # the repository, for common/
from common.stats import holm      # noqa: E402

ROOT = Path(__file__).resolve().parent
KEY = ["seed", "task", "depth", "filters"]


def paired_log_errors(filename, first, second):
    runs = pd.read_csv(ROOT / "data" / filename, float_precision="round_trip")
    errors = runs.pivot(index=KEY, columns="mode", values="test_mse")
    assert (errors > 0).all().all()
    assert errors.groupby(level="seed").size().eq(24).all()
    # Negative numbers mean the first method had lower test MSE.
    return np.log(errors[first] / errors[second])


def test(log_ratios):
    """Each input value belongs to a distinct seed. Test E[log ratio] = 0."""
    sample = np.asarray(log_ratios)
    n = len(sample)
    mean = sample.mean()
    se = sample.std(ddof=1) / np.sqrt(n)
    margin = se * t.ppf(0.975, n-1)
    result = ttest_1samp(sample, 0.0, alternative="two-sided")
    smaller = int((sample < 0).sum())
    n_nontied = int((sample != 0).sum())
    # The sign test concerns frequency, a separate question from the mean log ratio.
    return dict(n_seeds=n, ratio=np.exp(mean), ci_low=np.exp(mean-margin),
                ci_high=np.exp(mean+margin), change_percent=100*np.expm1(mean),
                t=result.statistic, df=n-1, p=result.pvalue, first_lower=smaller,
                sign_p=binomtest(smaller, n_nontied, 0.5).pvalue)


def save(rows, name, adjust=True):
    table = pd.DataFrame(rows)
    if adjust:
        # Holm familywise adjustment within this set of comparisons.
        for key in ("p", "sign_p"):
            table[key + "_holm"] = holm(table[key])
    table.to_csv(ROOT / "results" / (name + ".csv"), index=False)
    print(name)
    print(table.to_string(index=False))


if __name__ == "__main__":
    # The 100 draws are independent across seeds. Within a seed keep all
    # architectures and functions together. Each task has total weight 1/6.
    ratios = paired_log_errors("common_rate.csv", "fixed", "learned")
    task_scores = ratios.groupby(level=["seed","task"]).mean().unstack()
    assert task_scores.shape == (100,6) and task_scores.notna().all().all()
    overall = task_scores.mean(axis=1)
    save([dict(first="fixed", second="learned", **test(overall))], "overall", False)
    save([dict(task=task, **test(task_scores[task])) for task in task_scores], "by_task")
    detail = []
    for (task,depth,k), group in ratios.groupby(level=["task","depth","filters"]):
        detail.append(dict(task=task, depth=depth, filters=k, **test(group)))
    save(detail, "by_setting")

    # Earlier exploratory comparison. Rates were validated separately for
    # each method and architecture. These tests compare the resulting procedures.
    rows = []
    for a,b in combinations(["fixed","learned","standard","plain"],2):
        values = paired_log_errors("four_methods.csv", a, b)
        per_task = values.groupby(level=["seed","task"]).mean().unstack()
        assert per_task.shape == (32,6) and per_task.notna().all().all()
        rows.append(dict(first=a, second=b, **test(per_task.mean(axis=1))))
    save(rows, "four_method_pairs")
