# Distinguishing the effects of reparameterization and filter sharpness

**How much of the improvement remains if the new filter obeys the original sharpness limit?**

In this comparison, on 20 of the 60 functions of each family, the reparameterized filter with the original limit gave a modest improvement. Allowing sharper filters gave the larger improvement in all three families at every budget when selecting by validation.

**Results are missing.** The original and the restricted filter have been run on functions 221–240 only. The other 40 functions of each family (201–220 and 241–260) have not been run. The full Q filter is measured on all 60 in the main study.

![Test error for the original, restricted and full Q filters at five training budgets](figures/reparametrization.png)

[Vector figure (PDF)](figures/reparametrization.pdf) · [Per-function results](results/comparison.csv)

## What changed?

- **Original filter, light teal, circles.** We train the gain $G$ and the two cutoff frequencies $L,H$. They determine the sharpness $Q=\sqrt{LH}/(L+H)\leq 0.5$.
- **Restricted Q filter, medium teal, squares.** We train the signed peak amplitude $A$, centre frequency $f_c$ and sharpness $Q$, with $0.1<Q\leq 0.5$.
- **Full Q filter, dark teal, diamonds.** We train the same three parameters over the [standard Fourier range](../METHODOLOGY.md), $0.1<Q<10$.

The [shared derivation](../../common/FILTER_PARAMETERISATION.md) explains the bound. The first comparison also changes how the gain and frequency limits constrain the response. It cannot isolate the effect of optimization alone. The second comparison keeps the Q filter's parameterization and initialization fixed. The restricted run caps the raw weight for $Q$ after every Adam update during tuning and final training. Both Q filters start at $Q=0.5$.

## What the curves show

At 10,000 iterations, test NRMSE changed as follows from original to restricted to full Q.

- **Smooth** ($\alpha=4$) — 1.50% → 1.31% → 0.64%.
- **Less smooth** ($\alpha=2$) — 12.94% → 12.54% → 5.45%.
- **Rough** ($\alpha=1$) — 46.85% → 45.94% → 32.84%.

Full Q gave lower error than restricted Q on every one of the 20 functions per family at each of the five budgets. This held both for the validation-selected start and for the median across starts. Each function appears at all five budgets. These are repeated measurements on a subset of the existing evaluation functions.

## How we compared the filters

We used the sum-only PhyKAN with five inputs, four filters per input and an output bias. All three models have 61 trainable parameters. We paired functions 221–240 within each family and used the five main budgets of 500, 1,000, 2,000, 5,000 and 10,000 iterations.

The comparison uses the [Fourier models](../smoothness/models.py), [training protocol](../smoothness/protocol.py) and [shared filter constants](../../common/phykan.py). For each filter, function and budget, tuning selects the rate with the lowest median validation MSE across 25 tuning starts. Each of 25 fresh starts keeps its checkpoint with the lowest validation error. The figure uses the test MSE of the start selected by the lowest validation error. The second score uses the median test MSE across the same 25 fresh starts.

The target has population variance one and mean zero. For each score we compute $100\sqrt{\mathrm{MSE}}$ per function and plot the geometric mean over functions at each budget. The panels have different vertical scales. The main Fourier study reports the median across starts as its headline score.

## Reproduce the figure

From this directory, with the Fourier dependencies installed, run

```sh
python analyse.py
python figure.py
```

The committed CSVs contain the validation and test errors for each start. These two commands rebuild the comparison and both figures without training or access to the raw archives.

- [Original scores](results/original/scores.csv) and [restricted scores](results/restricted/scores.csv) come from this comparison.
- [Full Q scores](results/full_scores.csv) come directly from the main Fourier measurement files for the same functions. The comparison reuses those runs.
- [Comparison](results/comparison.csv) includes both scores, the tuned rate and the zero-based index of the validation-selected start.

### Local archives and optional training

`python run.py` checks which raw files are present. The repository excludes raw NPZ archives from Git. With the six archives of this comparison and the three matching full-Q measurement archives available, `python analyse.py --export` refreshes the score CSVs and comparison from those files.

Only `python run.py --train` launches training. It uses the Fourier Metal trainer for missing original and restricted archives and skips completed files. The full-Q reference stays in the main Fourier results. No main-study files are written.
