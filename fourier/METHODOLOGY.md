# Methodology

## 1. Hypotheses

### H1. Smoothness

**The smoother the target curve, the larger the accuracy advantage of PhyKAN, sigmoid and SiLU over ReLU.** All three can bend smoothly. ReLU builds curves from straight segments.

### H2. Turning points

**As networks get smaller, PhyKAN and SiLU retain more accuracy than sigmoid on curves with peaks and troughs.** A single PhyKAN filter or SiLU unit can change direction. A single sigmoid cannot.

### H3. Peak shape

A single PhyKAN filter and a single SiLU unit can both form a peak. We expect the advantage to switch as the shape of the two sides changes.

**H3a. PhyKAN** fits a symmetric peak more accurately than SiLU when both sides level off at the same height.

**H3b. SiLU** fits an asymmetric peak more accurately than PhyKAN when one side levels off and the other continues at a nearly constant slope.

![Two example targets with the same peak position and height. Both sides flatten in H3a, while only the left side flattens in H3b.](figures/figure_peak_shapes/outputs/peak_shapes.png)

## 2. The families of functions

Every function has five inputs in [0, 1] and is a sum of one curve per input, y = f₁(x₁) + … + f₅(x₅). Each curve is a sum of 100 cosine waves with random phases. Wave k has amplitude k^(−α). Under independent uniform inputs, each target has mean zero and variance one, so predicting zero gives a population mean squared error of one.

All three families are infinitely differentiable because the sums are finite. The figure's labels “smooth”, “less smooth” and “not smooth” refer to the appearance of the curves. The quantity we vary is the rate of spectral decay. The first harmonic accounts for a fraction $1 / \sum_{k=1}^{100} k^{-2\alpha}$ of the variance. Changing α also changes the prominence of small peaks and troughs. The experiment does not vary these properties independently.

Each value of α defines a **family**. The random phases give the **members** of the family. We pick the architectures on some members, and we measure the kept ones on different members.

| Spectral decay | α | Variance in first harmonic | Members for picking | New members for measuring |
|---|---|---|---|---|
| Fast | 4 | 99.59% | 60 | 60 |
| Intermediate | 2 | 92.39% | 60 | 60 |
| Slow | 1 | 61.16% | 60 | 60 |

**Data.** Each member has its own points, spread evenly over the inputs (scrambled Sobol sequence), without noise. All networks get the same members and the same points.

| Points | Number | Used for |
|---|---|---|
| Training | 1,280 | Training the weights |
| Validation | 320 | Every choice: when to stop, the learning rate, the architecture |
| Test | 16,384 | The final error, and nothing else |

## 3. The networks

Three **kinds of network** are compared: the PhyKAN, the additive network and the standard network. The additive and the standard network come with three kinds of unit: sigmoid, SiLU and ReLU. The PhyKAN and the additive network are built without a hidden layer (only a sum), with 1 hidden layer and with 2 hidden layers. The standard network is built with 1 and with 2 hidden layers; without a hidden layer it would be a linear model with 6 parameters. Each PhyKAN is built with two kinds of filter: the corner filter and the Q filter (below).

An **architecture** is all of this together: the hidden layers, the unit and the normalisation. With the filter of the PhyKAN, there are 51 of them, with 60 to 65 trained parameters each and a trained bias at the output. A hidden layer of the PhyKAN and of the additive network is one node: the sum, normalised by the rule of the PhyKAN, through a sigmoid.

| Network | Without a hidden layer | With 1 hidden layer | With 2 hidden layers | Normalisation | Architectures |
|---|---|---|---|---|---|
| PhyKAN | 4 filters per input (61) | 3 filters per input, then 5 (61) | 3 filters per input, then 2, then 3 (61) | its own fixed rule, at each hidden layer | 6 (corner or Q filter) |
| Additive: sigmoid, SiLU, ReLU | 4 units per input (61; batch: 3) | 3 units per input, then 5 (61; batch: 2, then 5) | 3 units per input, then 2, then 3 (61; batch: 2, then 2, then 3) | none, fixed or batch | 27 |
| Standard: sigmoid, SiLU, ReLU | – | 9 units (64; batch: 8, 65) | 6 then 3 units (61; batch: 6 then 2, 61) | none, fixed or batch | 18 |

Agreed on 27 December 2026; the Q filter was added the same day. The 29 architectures of the first version are the columns without and with 1 hidden layer, with the corner filter. The counts in brackets come from `Network.parameters` in `smoothness/networks.py`.

**The values of the paper.** As in the paper (arXiv:2606.23742, section 4.2, Eqs. 3, 6, 7 and 22), an input x is sent as the frequency 10^(3.65 + 1.5 x), the corners are 10^(3.65 + 1.9 σ), and the gains of the filters before a hidden node lie in ±1.5; the values are shared by the repository (`common/phykan.py`). Until 27 December 2026 this study used those of Ian's later Fourier scripts (`Review_Responses/Smoothness_Checks`: 10^(3.65 + 1.9 x) and gains ±1), which he tuned for the hardware; the six PhyKANs were then run again with the paper's values, and the other networks did not change.

**The two filters.** Both have 3 trained parameters, so the PhyKANs have the same size with either. The [shared derivation](../common/FILTER_PARAMETERISATION.md) gives the change of parameters and proves the original bound on sharpness.

- *Corner filter:* g f l / √((h² + f²)(l² + f²)), with a gain g, a low corner l and a high corner h.
- *Q filter:* A / √(1 + Q²(f/f_c − f_c/f)²), with a gain A, a centre f_c and a sharpness Q between 0.1 and 10. The sharpness is trained for each filter.

When both cutoffs equal $f_c$, the corner filter is exactly the Q filter with $Q=0.5$ and half the gain. The small independent perturbations applied to the cutoffs make this match approximate at initialisation. Training changes both the parameters that the optimiser adjusts and the range of attainable responses.

**Normalisation.** For additive and standard units, the fixed variant centres the weighted input and divides by the square root of its variance plus 10⁻⁵, then adds a trained bias. The batch variant also learns a scale per unit before adding the bias. It uses fewer units to keep the parameter count comparable. Validation and test predictions use training-set statistics.

The PhyKANs with hidden layers and the additive networks with units after a sum standardise each sum, multiply by a fixed scale of approximately 0.197 and apply a sigmoid of width 0.5. The sum-only PhyKANs have no such step. PhyKANs with and without hidden layers differ in depth, allocation of filters and normalisation, so their comparison cannot isolate the effect of normalisation.

**Output gains.** All PhyKANs use a gain of 30 tanh(r) for each output filter, where r is its raw gain parameter. The other networks have unconstrained output weights. At 10,000 iterations the median across runs of the largest absolute output gain in the kept PhyKAN (Q filter, no hidden layer) is 2.2, 2.4 and 4.7 for α = 4, 2 and 1 (largest 3.8, 6.5 and 14.8), well inside the limit of 30. The gain limit affects both the attainable responses and how an update to r changes the gain. Hardware feasibility remains open.

## 4. Training one network

- **Error:** mean squared error on all 1,280 training points at every iteration.
- **Optimiser:** Adam (0.9, 0.999, 10⁻⁸), with a learning rate that stays constant during training.
- **Budget.** The main limits are 500, 1,000, 2,000, 5,000 and 10,000 iterations. Each limit applies to a single fit. It excludes the cost of architecture selection and learning-rate tuning.
- **Weights that are kept:** every 100 iterations the validation error is measured. The network keeps the weights with the lowest validation error so far, and that lowest value is its validation error.
- **Initialisation.** PhyKAN starts both raw corner parameters near the same evenly spaced grid on [−1, 1], with independent uniform perturbations of up to 0.005. The Q filter starts with its centre at the low-pass cutoff, Q = 0.5 and half the original filter gain. The code divides the random raw gains of the output filters by 30 before applying the gain transformation. Additive and standard networks use the default PyTorch linear-layer initialisation. Trained scales start at 1 and the final output bias at 0. These choices give different initial responses. Matching parameter counts alone cannot separate the effects of filter shape and initialisation.

## 5. Stage one: pick the architecture

In each family of functions, the architectures of each kind compete with each other, with validation data only. One run of 10,000 iterations also gives the validation error at 500, 1,000, 2,000 and 5,000, because it is measured every 100 iterations. So the choice is made at every budget from the same runs.

1. **Train** every architecture on every member, with 25 networks at each of six learning rates: 0.0003, 0.001, 0.003, 0.01, 0.03 and 0.1.
2. **Best learning rate, at every budget.** For each architecture, member and budget, keep the rate with the lowest median validation error by that budget. If it is the smallest or the largest rate tried, train at the next one too, until it is not at the edge. This is checked at every budget, not only at 10,000.
3. **Average** the errors of each architecture over the members (geometric mean), at every budget.
4. **The global winner** of each kind is the architecture with the lowest average at 10,000, among the 6 PhyKANs, among the 27 additive networks and among the 18 standard networks. Every other architecture of the same kind that is not significantly different from it (p ≥ 0.05, the test of section 8, with Holm's correction over the architectures of that kind) is kept as well ("tied").
5. **Local winners.** At each shorter budget (500, 1,000, 2,000, 5,000), the same rule finds the best architecture of each kind and those tied with it. Every one of them that is not already kept is kept as well. This holds for the PhyKAN as for the others.

The kept architectures are those that were best, or not significantly worse than the best, at some budget. The list is fixed before any test data is used. A fast learner that loses at 10,000 but is competitive at 500 is kept; an architecture that was never competitive on validation is not. All 51 architectures are listed with their validation errors at every budget in `figures/figure_smoothness/extracted_data/candidates.tsv`.

This screening rule does not establish equivalence. Choosing a list rather than a single configuration, and keeping tied architectures and local winners, is our own rule.

## 6. Stage two: train the kept architectures on new members

The kept architectures, global and local winners, are evaluated on **60 new members of each family** (201–260). These functions are disjoint from the 60 used for selection (1–60). The final figure uses the entries in `figures/figure_smoothness/extracted_data/winners.tsv`. In the figure the winner of each kind is drawn with a thick line, and every other kept architecture (tied or local) with a thin one.

The other architectures may also be trained on the new members and shown, as a description only. They take no part in the tests and do not change the list.

The code selects a learning rate for each new member, architecture and budget. Tuning uses the same 25 starts across rates and reads each budget from the corresponding prefix of the validation curves. When any budget requires an extra rate, the code considers that rate at all budgets for that member and architecture. The final runs use fresh starts for each budget.

**A longer run.** The same architectures were trained from fresh starts for 20,000 iterations after two curves met at 10,000 in earlier results. This exploratory budget participates in the shared tuning search. The figure reports no significance tests at 20,000.

## 7. Measuring the performance

1. For every new member and budget, train 25 **new** networks of each architecture at its tuned learning rate, with new starting weights.
2. Measure each one once on the test points.
3. The result for that member is the median of the 25 test errors.

In the figure, a line is the median over the members and a band is the middle half of them.

## 8. The significance test

In each family and at each budget, every kept PhyKAN is compared with every kept additive and standard network: global winners, tied ones and local winners. The winner gets the star: a PhyKAN that is significantly better than all of them, or an additive network that is significantly better than every kept PhyKAN. The comparison is paired, because all networks learn the same members.

1. For each member, take the difference between the logarithms of the two test errors.
2. Test whether the mean difference is zero, with a two-sided sign-flip permutation test (100,000 random flips).
3. Correct the p-values at that budget with Holm's method, over all comparisons of that budget. Each budget is a question of its own ("is the PhyKAN better at this budget?"), so the correction is made for each budget. Significant means p < 0.05.

The size of the difference is given as a ratio of errors with a 95% bootstrap interval (10,000 resamples). The unit of the test is the member, not the single network. The Wilcoxon signed-ranks test is reported as a check.

## 9. Where each step comes from

| Step | Source |
|---|---|
| Everything that is tuned uses data kept apart from the test data | Salzberg (1997), section 3.3 |
| Choose on some members of a family, measure on different members of the same family | Eggensperger, Lindauer and Hutter (2019), sections 2.2, 4.2 and 5.1 |
| Several networks with different starting weights for each new member | Eggensperger et al. (2019), section 4.1 |
| Every network compared is tuned, with the same learning-rate search | Eggensperger et al. (2019), section 2.1 |
| New starting weights and new data in every repeat | Bouthillier et al. (2021) |
| The unit of the test is the problem and not the single run; Holm's correction against one control method; Wilcoxon test | Demšar (2006) |

Keeping tied architectures and local winners is our own rule.

## 10. What limits the conclusions

- **The conclusions hold for these families of functions.** All members are sums of one curve per input, which is also the structure of the additive networks and of the PhyKAN with only a sum.
- **Search opportunities differ.** The three groups contain 6 PhyKANs, 27 additive and 18 standard networks. A larger group has more chances to contain a good architecture. Evaluation on new functions removes the luck of picking the best of many on validation, but leaves the difference in search effort in place. The imbalance favours the rivals. To show its size, for each kind the best validation result is reported against the number of architectures tried.
- **The Q filter was added after the results with the corner filter had been seen.** It went through the same two stages as every other architecture, on the same functions, and its test functions were never used before; but the decision to try it was made after earlier results.
- **The gain limit of 30 may be more than the hardware can provide** (see the note in section 3).
- **At most 2 hidden layers** are compared at this size, and the standard network has no version without a hidden layer.

## 11. How the hypotheses could be tested

We formulated these predictions after reviewing the results. Sections 2–8 describe the existing experiment. A confirmatory study would use new functions and a comparison rule agreed in advance.

### H1. Smoothness

Here, smoother means that more of the target variance lies in the low harmonics. H1 leaves the relative ranking of PhyKAN, sigmoid and SiLU open.

Keep each pair of competitors fixed across α at comparable size and training budget. For each smooth unit, estimate how the log ratio of ReLU error to its error changes between α = 1 and α = 4. A positive change supports the prediction for that pair. Report the intermediate case as well.

### H2. Turning points

Compare additive models with the same number of inputs, units per input and trainable parameters. Reduce the size of every model. Compare the change in relative error on targets with and without a turning point. Use a common training budget. To claim parameter savings, specify an accuracy threshold in advance and compare the smallest models reaching it. The present 61–65 parameter comparison cannot establish such savings.

### H3. Peak shape

A band-pass filter falls away on either side of its peak. Inverted SiLU has one asymptotically linear side. Only the part of each response inside [0, 1] matters here. Either unit may fit a particular peak well within that interval.

Compare one filter with one SiLU unit on the same targets, with the same freedom to shift and scale the output. H3a predicts lower approximation error for PhyKAN. H3b predicts lower error for SiLU, averaged over both the original and reflected orientations. A smaller PhyKAN lead on asymmetric peaks alone would fall short of H3b.

The [illustrations](figures/figure_peak_shapes/make_figure.py) use polynomials independent of either model. They show two examples, not a benchmark. A fair test should include intermediate shapes, asymmetric peaks that flatten on both sides, and peaks with different widths and positions. Specify these cases before fitting. Assess single-unit approximation separately from performance after a fixed number of Adam updates.

### What could explain a change of leader during training?

**Initialisation and optimisation.** For a fixed pair, does the early error gap change when the initialisation changes? Examine the same training trajectories over time and vary the learning rate from the same starts. A separate intervention would compare the original initialisations with a control that matches the initial output mean and variation on the training inputs, without using the labels. Apply the same tuning effort to both models. Matching output scale leaves differences in feature shape, gradients and parameterisation.

**Selection.** The first figure followed architectures selected at 10,000 iterations only, and could omit fast learners. The local winners of section 5 address this. Switching competitors across budgets would answer a different question. For a test of a specific mechanism, keep the pair fixed and report all planned budgets. A difference in significance between budgets alone does not establish a change in the size of an effect.

**Scope.** Parameter counts and training iterations do not measure circuit area or energy. Hardware efficiency requires a separate comparison at matched accuracy.

## 12. Status (27 December 2026)

Done, for all 51 architectures:

- **Stage one** with the edge rule at every budget. `tune_model` tunes for all budgets and continues saved files, training only the missing rates. When the rule was applied to the first 29 architectures, 1,865 function and rate pairs were added; none of the 33,718 earlier ones changed, and neither did the kept networks.
- **New code:** the additive network with 2 hidden layers, and the Q filter, each with graphics-card code. Both versions of the training code agree (`smoothness/checks/engines.py`: first gradient, weights and validation error after 100 steps; and the whole protocol at 500 iterations).
- **A bug fixed in `tune`.** A fresh run asked for three rates outside the six (300, 10⁻⁷ and 3 × 10⁻⁷) before any result existed. Fresh runs now start with the six rates only, and neighbours are added from real validation results. In the files that were run with the bug, none of the 2,320 learning-rate choices that were checked changed, so they were not run again. `choose.py` reads the rates by their place on the ladder, so the extra rates cannot act as neighbours.
- **`choose.py`, stage two, `compare.py` and the figure.** 21 networks are kept; the Q-filter PhyKAN without a hidden layer is the PhyKAN winner in all three families, and the Q-filter PhyKANs with 1 and 2 hidden layers are local winners for smooth and less smooth functions. Every kept PhyKAN is significantly better than every kept rival at every budget (170 comparisons; the Wilcoxon test agrees on all of them).

Still to do: the search-effort curve of section 10. The previous files are in `obsolete/backup_2026-12-27_before_local_winners/`.

## References

- Bouthillier, X. et al. (2021). Accounting for Variance in Machine Learning Benchmarks. MLSys.
- Demšar, J. (2006). Statistical Comparisons of Classifiers over Multiple Data Sets. Journal of Machine Learning Research 7, 1–30.
- Eggensperger, K., Lindauer, M. and Hutter, F. (2019). Pitfalls and Best Practices in Algorithm Configuration. Journal of Artificial Intelligence Research 64, 861–893.
- Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. Scandinavian Journal of Statistics 6, 65–70.
- Salzberg, S. L. (1997). On Comparing Classifiers: Pitfalls to Avoid and a Recommended Approach. Data Mining and Knowledge Discovery 1, 317–327.
