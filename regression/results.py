"""Recalculate the numerical comparisons in the four-page report, without training."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))         # the repository, for common/
from common.stats import holm      # noqa: E402

data = Path(__file__).resolve().parent / "data"
setting = ["task", "depth", "filters"]


def read(name):
    return pd.read_csv(data / (name + ".csv"), float_precision="round_trip")


# The opening example uses Adam at 0.003 for both depths.
curve = read("learning")
print("Final median test MSE for the opening example")
print(curve[curve["update"] == 1000].groupby(["mode", "depth"]).mse.median())
units = read("units").query("depth == 12 and layer == 12")
print("Median spread across examples and count of units always outside")
for name, subset in units.groupby(["mode", "update"]):
    assert len(subset) == 160
    print(name, subset.input_sd.median(), (subset.inside == 0).sum())

# Take a median over three validation runs for each rate, method and setting.
v = read("validation")
keys = setting + ["mode"]
assert v.groupby(keys + ["rate"]).size().eq(3).all()
loss = v.groupby(keys + ["rate"]).mse.median().unstack()
best = loss.idxmin(axis=1)
finalists = loss[loss.index.get_level_values("mode").isin(["fixed", "learned"])]
by_task = np.log(finalists).groupby(level="task").mean()
scores = np.exp(by_task.mean(axis=0))
print("Validation geometric means for each common learning rate")
print(scores)
assert scores.idxmin() == 0.003


def test_errors(filename, n):
    df = read(filename)
    assert df.groupby(keys).size().eq(n).all()
    if filename == "common_rate":
        assert df.rate.eq(0.003).all()
    else:
        rates = df.groupby(keys).rate.first()
        assert df.groupby(keys).rate.nunique().eq(1).all()
        assert rates.eq(best.reindex(rates.index)).all()
    paired = df.pivot(index=setting + ["seed"], columns="mode", values="test_mse")
    assert paired.shape[0] == 24 * n and not paired.isna().any().any()
    return paired, paired.groupby(level=setting).median()


_, first = test_errors("four_methods", 32)
print("Number of settings with the lowest median error, by depth")
print(pd.crosstab(first.index.get_level_values("depth"), first.idxmin(axis=1)))
separate, local = test_errors("separate_rates", 100)
paired, common = test_errors("common_rate", 100)
assert separate.index.equals(paired.index)
for method in ("fixed", "learned"):
    difference = local[method] - common[method]
    same = best.xs(method, level="mode").eq(0.003)
    assert difference.eq(0).equals(same)
    print(method, "separate rate better, worse, identical rate",
          (difference < 0).sum(), (difference > 0).sum(), same.sum())

print("Median test errors with a common rate")
print(common.to_string())
print("Lower median with fixed parameters", (common.fixed < common.learned).sum(), "of 24")

# One sign per independently fitted pair. The test concerns the probability
# of a lower error for a matched pair, not equality of the two medians.
assert (paired.fixed != paired.learned).all()
lower = (paired.fixed < paired.learned).groupby(level=setting).sum()
assert lower.sum() == 1479
p = lower.map(lambda n: binomtest(int(n), 100, 0.5).pvalue).sort_values()
adjusted = pd.Series(holm(p), index=p.index)
table = pd.DataFrame({"lower_fixed": lower, "p": p, "holm_p": adjusted})
print(table.to_string())
print("Pairs with lower error for fixed parameters", lower.sum(), "of", len(paired))
print("Settings favouring fixed, learned, unresolved")
print(((table.holm_p < .05) & (table.lower_fixed > 50)).sum(),
      ((table.holm_p < .05) & (table.lower_fixed < 50)).sum(),
      (table.holm_p >= .05).sum())
params = read("parameters")
print("Learned parameters on the twelve-layer cosine benchmark")
print(params.query("task == 'cosine' and depth == 12 and filters == 2 and layer == 12"))
