# Width, interactions and output saturation

This study tests whether a second hidden node helps recover interactions under a fixed filter budget, and whether output parameters can stay away from their bounds without adding trainable weights. The original model and earlier sweeps remain unchanged. All studies use the continuous response. Hardware gain limits, quantised cutoffs and physical noise are outside this comparison.

## Protocol

For independent coordinates on the unit cube let gᵢ(xᵢ) be a zero-mean unit-variance sum of 100 harmonics, random phases and amplitude k⁻⁴. Define

    A = Σ gᵢ / √d
    B = gⱼ gₖ
    f = √(1−ρ) A + √ρ B

A and B have zero covariance on the full cube. Hence ρ is the interaction share of the full-domain variance. It does not describe the variance conditional on the held-out quadrant. In the CSV files, add means ρ = 0, suffix :0 indicates coordinates 1 and 2, and :2 indicates 3 and 4. For example, 0.25:2 gives one quarter of the variance to the interaction of x₃ and x₄.

The missing quadrant consists of x₁ ≥ 0.5 and x₂ ≥ 0.5 together. This tests unfamiliar combinations for the first pair, while the second pair is seen throughout its range. Each run uses 256 Sobol training points, 512 separate validation points from the same support, and two clean tests with 1,024 points each. The iid column measures unseen points in the training support and missing measures the excluded quadrant. Labels for training and validation receive independent Gaussian noise of the stated SD relative to full-domain signal SD. The training objective is mean squared error with full-batch Adam at 0.01. Checkpoints are 500, 1,000, 2,000, 4,000, 6,000 and 8,000 steps. The lowest validation MSE selects each model's checkpoint. Validation also selects among width-30 sigmoid, SiLU and ReLU MLPs. No test scores enter checkpoint selection.

The exploratory screens use seeds 300–307. The confirmation uses seeds 400–419. Each seed defines one phase draw and matched design, noise and initialisation streams. Runs share these streams across target mixtures. Different widths change the initialisation shape. There is one initialisation per target, so the interval includes initialisation variability but cannot separate it from target variability. The 20 fresh functions check the specific one- versus two-node comparison and output scaling. They do not independently confirm the rankings of all layouts.

For summaries, report medians of clean scores across functions. In [paired.csv](paired.csv), a ratio greater than one favours the candidate. Compute the exponential of the mean across targets of log(baseline MSE / candidate MSE). The pointwise 95% intervals are percentiles over 10,000 paired resamples of the target seeds. Comparisons share functions and intervals are not adjusted for multiplicity.

## What changes at fixed budget

With width h, d inputs, m filters on each input edge and n on each output edge, the trainable count is 3h(dm+n). All models in the 5D width study have a single hidden layer, 70 filters and 210 trainable parameters. The CSV label 2:5/10 means width two with five filters per input edge and ten per output edge. A missing width prefix indicates one node.

| Width | m / n | Total input / output filters | Missing MSE, additive | 1% on x₁,x₂ | 25% on x₁,x₂ | 25% on x₃,x₄ |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10 / 20 | 50 / 20 | 0.00055 | 0.04098 | 0.73499 | 0.23528 |
| 2 | 5 / 10 | 50 / 20 | 0.00071 | 0.00332 | 0.06621 | 0.01142 |
| 5 | 2 / 4 | 50 / 20 | 0.00152 | 0.00367 | 0.13699 | 0.01606 |
| 10 | 1 / 2 | 50 / 20 | 0.01309 | 0.06039 | 0.26029 | 0.06751 |
| 1 | 8 / 30 | 40 / 30 | 0.00040 | 0.04146 | 0.71891 | 0.23966 |
| 2 | 4 / 15 | 40 / 30 | 0.00076 | 0.00367 | 0.03999 | 0.01531 |

![Width and saturation screens](width_and_saturation.png)

The first four rows keep the allocation between layers constant. The other two test a larger output allocation. Two nodes preserve enough filters to model each coordinate while allowing two separate nonlinear summaries. This is a plausible explanation for the gains. The table cannot identify what each node encodes. With only one input filter, the existing initialisation places its raw cutoff near −1, so the widest model may also be sensitive to initialisation. The interaction grid does not locate an exact crossover below 1%.

## How to change the output without adding weights

The implementation wraps the existing PhyKAN in [OutputScale](experiment.py). For a chosen fixed constant c, train against the original labels using the loss below and use the same conversion during inference.

```python
prediction = c * model(inputs)[-1]
loss = torch.nn.functional.mse_loss(prediction, labels)
```

Use the external optimiser as in experiment.py. The original model's custom training method computes its own unscaled loss. Changing only the final predictions of trained weights would produce a different experiment. Fixed scaling changes the available output amplitude and the gradients. Interpreting it as a readout calibration requires the relevant physical dynamic range. The trainable variant instead starts one shared scalar at 1. It increases the count to 211.

Output saturation measures the fraction of gain and cutoff parameters whose internal sigmoid value is below 0.01 or above 0.99. The gain and cutoff columns split this statistic. The slope column averages 4q(1−q), the sigmoid derivative relative to its maximum. The final_sat column in summaries uses step 8,000. Other statistics use the validation-selected checkpoint. The cap intervention projects raw output parameters into [−2,2] after each update. For the current sigmoid temperature of 0.5 this ensures q lies within [0.018,0.982], so its zero saturation count is guaranteed. It did not improve the median additive 12/10 score in the screen.

## Reproduction

Run in this directory using the project Python environment with CUDA. Each training script skips completed CSV files. Copy just the Python files to a fresh sibling directory to change settings or rerun from scratch. Training uses the model factories and designs in the previous Generalisation_Study. The staged training loop adds scaling, projected updates and separate gain and cutoff statistics to that study's batched CUDA procedure.

```bash
python experiment.py
python saturation.py
python confirm.py
python followup.py
python scale_check.py
python verify.py
python report.py
```

The training code checks three batched updates against a single-network reference for the first member, the final optimiser step and finiteness. Verification checks the target formula against the previous study, support geometry, complete paired records, parameter counts and consistency of saturation components. Each experiment folder holds one CSV per configuration with all six checkpoints. Summaries are regenerated from those CSVs.

## Fresh-function width comparison

Here the comparison is locked to width 1 with 10/20 filters and width 2 with 5/10 filters. Both have the same total number of filters in each layer. In the table, the ratios compare the missing-quadrant errors of the reference against the two-node model. Each row uses the same 20 functions at the indicated noise level.

| Target | Noise | One node / two nodes [95% interval] | Two-node wins over one | Dense MLP / two nodes | Two-node wins over MLP |
|---|---:|---:|---:|---:|---:|
| Additive | 0% | 0.74 [0.61, 0.90] | 4/20 | 14.31 | 20/20 |
| Additive | 20% | 0.40 [0.34, 0.48] | 0/20 | 5.98 | 20/20 |
| 25% on x₁, x₂ | 0% | 21.55 [10.60, 37.81] | 18/20 | 16.37 | 18/20 |
| 25% on x₁, x₂ | 20% | 12.33 [7.23, 19.28] | 18/20 | 18.15 | 19/20 |
| 25% on x₃, x₄ | 0% | 27.99 [23.14, 33.83] | 20/20 | 5.21 | 20/20 |
| 25% on x₃, x₄ | 20% | 12.09 [10.94, 13.28] | 20/20 | 8.55 | 20/20 |

![Confirmation of width comparison](confirmation.png)

The gain appears in the training support as well. With clean labels on the x₃,x₄ interaction, median in-support test MSE fell from 0.2283 to 0.0080 and missing-quadrant MSE fell from 0.2398 to 0.0087. When the interaction coincides with the missing quadrant, the two-node model still incurs an extrapolation cost. Its clean median rises from 0.0057 in support to 0.0322 in the missing quadrant.

A practical decision is to give both widths the same training and validation splits. Choose the width and checkpoint by validation MSE. In this retrospective comparison [validation](width_choices.csv) selected two nodes in 78 of 80 interaction conditions and one node in 34 of 40 additive conditions. These are repeated measurements on 20 target draws. This is evidence for the usefulness of validation, not an estimate of a universal interaction detector.

## Dimension follow-up

The clean eight-seed screen changes the number of dimensions while holding training samples at 256. Each cell gives the median missing-quadrant MSE for the 25% x₁,x₂ interaction. In the second comparison the model budgets change with dimension but remain identical between the two widths in each row.

| Dimension | 210 params, width 1 | 210 params, width 2 | 10/20, width 1 | 5/10, width 2 | Parameters at fixed filters |
|---|---:|---:|---:|---:|---:|
| 2 | 0.01053 | 0.02340 | 0.01247 | 0.02731 | 120 |
| 5 | 0.73499 | 0.06621 | 0.73499 | 0.06621 | 210 |
| 8 | 0.90361 | 0.06421 | 0.89544 | 0.06732 | 300 |

With two dimensions the interacting pair accounts for all input coordinates. In larger dimensions the model must also preserve the remaining additive signal. This may help explain why a second summary is useful. The coordinate functions are reweighted as dimension increases, and the eight-seed comparison cannot establish the mechanism.

At 420 parameters in 5D the [extra filters](double_summary.csv) made little difference with one node. Its clean median error for the x₁,x₂ interaction was 0.743 versus 0.735 at 210. With two nodes, increasing the filters from 5/10 to 10/20 reduced that error from 0.0662 to 0.0235. Widths four and five produced 0.0369 and 0.0458 at 420 parameters. This is a small exploratory comparison. There is no indication that width alone should be maximised.

## Output calibration on 20 functions

The [scale summary](scale_summary.csv) uses the unmodified prediction (×1), fixed scale factors, and a shared learned multiplier. The two-node ×4 and one-node learned comparisons were added after seeing the screen and use the same 20 draws. All other columns below use the same checkpoint as the corresponding prediction.

| Additive, 12/10 | Added weights | Clean saturation | Clean missing MSE | Noisy saturation | Noisy missing MSE |
|---|---:|---:|---:|---:|---:|
| ×1 | 0 | 60% | 0.002273 | 53.3% | 0.008501 |
| ×2 | 0 | 16.7% | 0.000644 | 15.0% | 0.007403 |
| ×4 | 0 | 6.7% | 0.000569 | 1.7% | 0.007369 |
| Learned | 1 | 13.3% | 0.000504 | 6.7% | 0.006966 |

For the original 12/10 model, fixed ×4 improved the paired clean error by 3.96× [3.16, 5.02] and noisy error by 1.24× [1.13, 1.37]. At the clean checkpoint the median fraction of extreme output gains dropped from 80% to zero and extreme cutoffs from 50% to 10%. The learned multiplier provided another 1.16× [1.06, 1.28] over fixed ×4 on clean data and 1.02× [0.98, 1.07] under noise. Prefer the fixed version if minimising trainable parameters.

For width two with 5/10 filters, fixed ×2 is a reasonable first choice. It lowered median saturation from roughly 32–33% to 10–13% across the four interaction conditions. On x₃,x₄ the clean and noisy improvements were 1.66× [1.41, 1.96] and 1.16× [1.09, 1.25]. On x₁,x₂ they were 1.35× [0.98, 1.95] and 1.22× [0.96, 1.59]. The latter intervals include parity. Fixed ×4 further reduced saturation, but yielded no clear missing-quadrant gain over ×2. Reducing saturation does not guarantee lower test error. A single node still struggled with interactions after scaling, so the two interventions address distinct limitations.

In total 2,128 fits passed the coverage and consistency checks. All tests are simulated on unit-variance targets. Before using a fixed output conversion for a different target scale, set units from training data and check the readout range. For an unknown task, keep model selection within the training support and reserve the excluded region for the final evaluation.
