# Training a deep PhyKAN

The reported experiments train the original filter's gain and two cutoff frequencies. The [shared derivation](../common/FILTER_PARAMETERISATION.md) shows how these determine amplitude, centre frequency and sharpness and describes the alternative Q filter.

The five-page report is `report/PhyKAN_short.pdf`. All paths here are relative to this folder, `regression/` of the repository: the code is at the top, the measurements in `data/`, the comparisons computed from them in `results/`, the figures in `figures/` and the report in `report/`.

## Run the example

phykan.py needs only PyTorch and the shared code in `common/` of this repository: the rule's constants (`common/constants.py`) and the filters of the paper (`common/phykan.py`). It runs on the CPU with double precision. We tested it with Python 3.12 and PyTorch 2.8.

    python -m pip install torch
    python phykan.py

The default trains two 12-layer networks on the cosine map, starting with identical filters and using the same examples and batches. One passes the raw sums to the sigmoid. The other uses the fixed rule. This is one paired run from the example on pages 1 and 3. The reported medians there used 32 runs. Output from the single example is in `results/example.txt`.

    python phykan.py --depth 12 --filters 2 --runs 32
    python phykan.py --task arm --depth 6 --filters 6 --methods fixed learned --runs 100 --seed 8201

The second command runs one of the 24 settings on page 5. Running 100 fits per method can take a long time on a laptop. The saved data let you check the comparisons without retraining. The original experiments used a compiled implementation for speed. The Python example implements the same model in PyTorch. Rounding differences can change individual training trajectories.

## Follow the rule in the code

1. The constants in `common/constants.py` turn the two choices about sigmoid sensitivity into a scale.
2. normaliser() sets the scale and offset on standard batch normalisation. The four method names are plain, standard, learned and fixed. Only the fixed version freezes the two affine parameters. The learned version starts from the same values. The standard version starts at gamma equal to one.
3. FilterBank (`common/phykan.py`) computes real filter magnitudes, multiplies them by signed gains and adds the responses. PhyKAN.forward places normalisation between the incoming sum and each hidden sigmoid.
4. fit() updates all filter parameters. PhyKAN.calibrate uses training features only. inference_coefficients() gives the two constants per unit for the calibrated affine map.

For K filters per connection, each raw gain starts uniformly in [−0.5/K, 0.5/K]. The two raw cutoffs start at the same K evenly spaced centres from −1 to 1 with independent uniform perturbations in [−0.005, 0.005]. These are the original filter settings in all four comparisons. FilterBank.physical maps them to the physical parameters, with the values of the paper.

## Check the report using the saved data

    python -m pip install numpy pandas scipy matplotlib
    python results.py
    python figures.py
    python node_plot.py

The first script recalculates the reported comparisons, including the matched sign tests. The second regenerates the three experimental figures in `figures/`. The last script checks the two limits of the sigmoid and plots the activity and derivative on page 3 (`figures/node.pdf`). To edit the report, use `report/PhyKAN_short.tex` and compile it from `report/` with XeLaTeX with Open Sans and Liberation Serif installed.

All runs use batches of 32. The six task names in the data are cosine, arm, friedman, wave, bump and feedback, in the order of the benchmark table. The file parameters.csv summarises learned parameters by layer across 500 values, five units per fitted network and 100 networks.

| File under data | Measurements |
| --- | --- |
| learning.csv | Test MSE every 50 updates for the opening example, at Adam rate 0.003 |
| units.csv | Mean and spread of each unit's sigmoid input and activity spread, measured across test inputs before and after training. The inside column is the fraction inside the sensitive interval. |
| validation.csv | Three validation errors per setting, method and rate, seeds 301–303 |
| four_methods.csv | Errors for Figure 3, 32 runs per method and setting, seeds 3101–3132. Each row identifies the separately chosen rate. |
| separate_rates.csv | Two methods with separate validation choices, seeds 8201–8300 |
| common_rate.csv | The same two methods and seeds at 0.003 for Figure 4 |

In the final two files, the 3,100 fits where both procedures selected 0.003 are shared. Only the remaining 1,700 fits were repeated at 0.003. The reported sign tests compare fixed with learned at 0.003 within each setting. A setting specifies one target function, depth and filter count. The six tasks assess continuous regression with no added noise.

## Statistical evidence

    python compare.py

The two questions are how much the test error changed and how often one method gave the lower error. The report uses the first question. The additional sign tests answer the second.

For one run, divide the fixed network’s test MSE by that of the matched network learning the scale and offset. Take the natural logarithm. Average these log ratios across the architectures tested on a function, then average the six function results. Do this once for each of the 100 independent seeds. A negative value favours fixed. Reusing the same seed across settings means the 2,400 ratios cannot be treated as 2,400 independent observations.

The null hypothesis is that this mean log ratio is zero. The alternative is that it differs from zero. We use a two-sided paired t-test on the log scale and exponentiate the estimated mean and its 95% confidence limits. The ratio is a geometric mean across matched runs. The lines in the figures are medians and describe a different feature of the data. The t-test uses independent seeds and a normal approximation for their average. All tests are exploratory. Uncertainty covers fresh draws of data and initial filters for the same six functions, conditional on the selected training procedure. It does not cover new tasks, or uncertainty from selecting the learning rate.

The geometric mean ratio was 0.8963 with a 95% confidence interval of 0.8760 to 0.9171. This corresponds to 10.4% lower error, with limits of 8.3% and 12.4% lower. The paired test gave t(99) = −9.48 and p = 1.50 × 10⁻¹⁵.

| Function | Fixed / learned test MSE | Individual 95% CI | Holm-adjusted p |
| --- | ---: | ---: | ---: |
| Cosine map | 0.753 | 0.705–0.804 | <0.001 |
| Three-link arm | 0.880 | 0.860–0.900 | <0.001 |
| Friedman 1 | 1.033 | 1.011–1.055 | 0.0077 |
| Two-cycle sine | 0.954 | 0.878–1.038 | 0.2723 |
| Localised peak | 0.875 | 0.804–0.953 | 0.0077 |
| Four inputs | 0.908 | 0.883–0.933 | <0.001 |

At the common rate 0.003, the fixed method had lower error on four functions and higher error on Friedman 1; the sine result is inconclusive. With a rate chosen separately for each method, Friedman 1 goes the other way (ratio 0.962) and so does the sine (1.037, learned ahead); the overall advantage of the fixed method is larger. The table averages the architectures tested within each function. Individual architectures may differ. In the last hidden layer of the 12-layer cosine network with two filters the medians over 500 learned values were gamma = 0.469 and beta = −0.086, compared with 0.197 and zero before training.

The t-tests for the six functions use Holm correction (`common/stats.py`) across six comparisons. The 24 setting-specific t-tests use their own Holm correction. The tests across the six pairs of methods in the 32-run screen form another family. Confidence intervals in the tables are individual intervals. The final column for each test family gives the adjusted p-value.

The exact two-sided sign test asks whether a lower error is equally likely for the two methods. The fixed network gave the smaller geometric mean across tasks on 81 of the 100 seeds. The sign test on those 100 comparisons gives p = 2.70 × 10⁻¹⁰. Within the 24 settings the sign tests after Holm adjustment favoured fixed in 13 settings, learned in one, and left ten unresolved.

`compare.py` writes these to `results/`. The file overall.csv contains the overall estimate. The files by_task.csv and by_setting.csv contain comparisons at Adam rate 0.003. The file four_method_pairs.csv contains the six exploratory comparisons between methods in the 32-run experiment, for which Adam rates were selected separately. The numerator in each ratio is the first method. In the task and setting files it is fixed. A negative change_percent means lower error for the first method. The fields p and p_holm refer to the paired t-test, while sign_p and sign_p_holm refer to sign tests.
