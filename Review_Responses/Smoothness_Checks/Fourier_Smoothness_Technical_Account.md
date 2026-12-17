# Fourier smoothness experiments

Internal technical account for discussing hypotheses about PhyKAN and MLP prediction error. The main comparisons use trainable parameter count as the model budget. The clean-target experiments measure fit on the training points. The label-noise experiments also measure recovery of the clean target on a separate test design.

## What the experiments vary

Each target sums 100 Fourier harmonics per input coordinate. Harmonic $k$ has amplitude $k^{-\alpha}$ and a phase drawn uniformly for the run seed. Increasing $\alpha$ reduces the contribution of higher frequencies, which is the operational definition of smoothness here. The generator normalises the target to unit variance over the unit domain. In 2D–5D the coordinate functions add, so the targets contain no cross-coordinate interactions. [1D generator](Fourier_1D.py) · [Multidimensional generator](Fourier_ND.py)

The 1D benchmark uses the sorted union of a 256-point grid and 1,024 midpoint samples. The higher-dimensional benchmark takes the first $d$ coordinates of 1,280 points from a fixed scrambled 5D Sobol design. The run seed sets both the target phases and model initialisation. Models in each setting see the same target for each seed, while the variation across seeds includes both sources. The main 1D grid uses ten seeds and twelve $\alpha$ values from 1 to 4. The main clean 2D–5D grid uses three seeds and $\alpha$ values of 1, 2 and 4. Adam uses the full batch, a learning rate of 0.01 and an MSE objective. The PhyKAN fits disable the two optional penalties. [1D fit protocol](Fourier_1D_KAN_test.py) · [MLP fit protocol](Fourier_1D_MLP_test.py) · [Multidimensional benchmark](Fourier_ND_benchmark.py)

## Clean fits by model budget, depth and smoothness

**1D, one hidden layer.** The PhyKAN has shape `[1, 1, 1]` and three trainable parameters per filter. The MLP has three trainable parameters per hidden unit and no output bias. This gives exact parameter matches. At 8,000 Adam steps, sigmoid achieves the lowest median MSE in 109 of 120 settings over the shared budgets of 6–96 parameters. At 30,000 steps it leads in 111 of those 120 settings. ReLU leads in 59 of the 60 settings at the five added budgets of 276–996 parameters. Wider 1D ReLU networks can express more breakpoints in a piecewise-linear fit, which illustrates a capability available at larger widths. [8,000-step comparison](results/Baseline_Comparisons/Shared/1D/Fourier_1D_adam_comparison/fit_mse_8000_steps.png) · [30,000-step comparison](results/Training_Budget_Studies/Shared/1D/Fourier_1D_adam_30k_results/fit_mse_30000_steps.png)

The three smooth model families behave differently at small budgets. Across the original budgets up to 96 parameters, sigmoid beats ReLU in 1,137 of 1,200 paired runs, SiLU in 1,048 and PhyKAN in 474. At 48–96 parameters the PhyKAN–ReLU comparison shifts with smoothness. PhyKAN beats ReLU in 11 of 40 paired runs at $\alpha=1$, 12 at $\alpha=2$, 21 at $\alpha=3$, 27 at $\alpha=3.5$ and 31 at $\alpha=4$. At $\alpha=3.5$ and 96 parameters, PhyKAN has the lowest median of the four models, with MSE $9.02\times10^{-5}$ compared with sigmoid’s $9.19\times10^{-5}$. This was its sole lowest median among the original 120 settings at 30,000 steps. [30,000-step per-model runs](results/Training_Budget_Studies/Shared/1D/Fourier_1D_adam_30k_results)

**1D crossover follow-up.** All 360 fits at 141, 186 and 231 parameters are complete. They use all four models, the ten original seeds, $\alpha$ of 1, 2 and 4, and the same 30,000-step protocol. ReLU retains the lowest median at every larger sampled budget after its first lead at each $\alpha$. At $\alpha=4$ it leads the median at 231 parameters even though it is the lowest-error model in only four of ten individual seed comparisons. PhyKAN has the lowest median at the preceding 186-parameter budget. [Crossover results](results/Training_Budget_Studies/Shared/1D/Fourier_1D_adam_30k_crossover_results)

| Fourier decay $\alpha$ | First sampled budget where ReLU has lowest median MSE | ReLU lowest MSE among all four models, by seed | ReLU paired wins over sigmoid / SiLU / PhyKAN |
| --- | ---: | ---: | --- |
| 1 | 276 | 6 of 10 | 6 / 7 / 8 |
| 2 | 141 | 8 of 10 | 8 / 9 / 8 |
| 4 | 231 | 4 of 10 | 5 / 6 / 6 |

![Median 1D training MSE versus parameter count at three Fourier decay values](figures/technical_account/1d_budget_crossover.png)

*Figure 1. Lines show medians over ten seeds and ribbons show the middle 50%. The shaded budget range contains the three additional budgets. Each dashed line marks the first sampled ReLU lead in median MSE. Vertical scales vary by panel.*

**2D–5D, 30,000 Adam steps.** The completed sweep contains 3,024 fits across four models, three depths and seven budget tiers per dimension. The one-hidden-layer comparison matches trainable parameter counts exactly. The deeper comparisons use nominal budgets and the actual counts shown in the run table. The counts below describe the sampled settings, with three seeds per model in each setting. [Sweep design](Fourier_ND_adam_30k_sweep.py) · [Completed clean runs](results/Training_Budget_Studies/Shared/Multidimensional/Fourier_ND_adam_30k_matched_depth_results/runs.csv)

| Hidden layers | Most frequent lowest median at the two original tiers | Most frequent lowest median at the five added tiers |
| --- | --- | --- |
| One | Sigmoid, 19 of 24 | ReLU, 42 of 60 |
| Two | SiLU, 11 of 24 | SiLU, 33 of 60 |
| Three | SiLU, 13 of 24 | SiLU, 54 of 60 |

At 8,000 steps on the original tiers, sigmoid leads in 15 of 24 one-hidden-layer settings. PhyKAN leads in 10 of 24 two-hidden-layer settings and 12 of 24 three-hidden-layer settings, the highest count at each of those depths. Extending Adam to 30,000 steps changes the rankings at the original tiers as well as providing the comparison at larger budgets. [8,000-step depth runs](results/Hyperparameter_Tuning/Shared/Multidimensional/Fourier_ND_depth_3hidden_results/runs.csv)

At the added one-hidden-layer tiers, ReLU leads in 14 of 20 settings at $\alpha=1$ and 19 of 20 at $\alpha=2$. PhyKAN leads in 11 of 20 at $\alpha=4$, including all five added tiers in both 4D and 5D. At three hidden layers PhyKAN leads in all six 5D settings at the two original tiers. SiLU leads in 14 of the 15 added 5D settings at that depth. This makes budget and depth part of any hypothesis about which model gains from greater target smoothness. [One-hidden 5D fits](results/Training_Budget_Studies/Shared/Multidimensional/Fourier_ND_adam_30k_matched_depth_results/fit_mse_5d_depth1_30000.png) · [Three-hidden 5D fits](results/Training_Budget_Studies/Shared/Multidimensional/Fourier_ND_adam_30k_matched_depth_results/fit_mse_5d_depth3_30000.png)

![Share of 2D to 5D settings with lowest median MSE by model, budget tier and depth](figures/technical_account/nd_budget_depth.png)

*Figure 2. Each bar pools dimensions 2–5 and decay values 1, 2 and 4 at one depth. There are 24 settings per original-tier bar and 60 per added-tier bar. Segment labels show counts where space permits. Seed medians are based on three fits per model and setting.*

## PhyKAN capacity and allocation

In the two-hidden-layer width sweep, increasing filters per edge reduced mean fit MSE in all 96 adjacent comparisons at fixed width after 8,000 Adam steps. Increasing width at fixed filters reduced it in 103 of 108 adjacent comparisons. Both changes add parameters. In the separate exact-210-parameter 5D study, the best one-node layout had the lowest mean MSE among 23 bias-free one-hidden-layer layouts at each of the twelve $\alpha$ values. At $\alpha=4$, its mean MSE was $3.32\times10^{-5}$ with 10 filters per input edge and 20 on the outgoing edge. The best width-two layout achieved $4.36\times10^{-5}$. The one-node layout with only one filter per input edge and 65 on the outgoing edge was last at every $\alpha$. A hypothesis for this additive target family is that a narrow model can use its budget effectively when it assigns enough filters to the edges that process the separate coordinates. The exact-budget layout results use 500 Adam steps followed by L-BFGS. [Width study](results/Hyperparameter_Tuning/KANs/Multidimensional/Fourier_ND_KAN_width_results/summary.csv) · [Exact-budget layout study](results/Hyperparameter_Tuning/KANs/Multidimensional/Fourier_5D_KAN_210_layout_results/summary.csv)

The node-bias ablation holds each edge layout fixed and adds a trainable bias to each receiving node. At 8,000 steps, biases lower mean MSE in 20, 15, 14 and 12 of 24 settings for zero through three hidden layers. Mean improvements can be sensitive to one seed. The extended width study also shows checkpoint sensitivity in a single 5D run at $\alpha=4$. Its recorded MSE was $7.91\times10^{-5}$ at 99,950 steps and $1.60\times10^{-3}$ at 100,000. The 50,000-step file is a prefix of that same trace. [Bias ablation](results/Hyperparameter_Tuning/KANs/Multidimensional/Fourier_ND_KAN_bias_3hidden_results/runs.csv) · [Extended trace](results/Hyperparameter_Tuning/KANs/Multidimensional/Fourier_ND_KAN_width_results/learning_curves/extended_100k/runs.csv)

![PhyKAN mean MSE by width and filters, and by best layout within a fixed parameter budget](figures/technical_account/phykan_filter_allocation.png)

*Figure 3. Left shows mean MSE across three seeds at 8,000 Adam steps. Parameter count changes with both axes. Right shows the minimum mean MSE across tested allocations at each width and decay value. All layouts in that panel use 210 parameters and 500 Adam steps followed by L-BFGS.*

## Sensitivity to the training procedure

The optimiser studies ask how the MSE attained changes with training. The main L-BFGS procedure tracks the best objective and checks improvement over five optimiser calls against the greater of $10^{-9}$ and $10^{-6}$ times the previous best MSE. The verified 1D sweep also checks a longer plateau after the first one. At the shared 1D budgets, sigmoid has the lowest median best MSE in 105 of 120 settings after 500 Adam steps followed by L-BFGS, with SiLU leading the other 15. Across the 3,648 paired PhyKAN warm-start and cold-start L-BFGS cases, the median ratio of their best MSEs is 0.996. This documents the typical warm-start effect and leaves room for larger changes in individual settings. [Stopping rule](Fourier_KAN_lbfgs_sweep.py) · [Verified 1D results](results/Optimizer_Comparisons/Shared/1D/Fourier_1D_adam_lbfgs_results/runs.csv) · [PhyKAN warm-start results](results/Optimizer_Comparisons/KANs/Multidimensional/Fourier_KAN_adam_lbfgs_results/runs.csv)

![Distributions of paired fit-error ratios for the Adam and L-BFGS training procedures](figures/technical_account/optimizer_fit_error.png)

*Figure 4. Left compares the best observed Adam–L-BFGS objective with the 30,000-step Adam endpoint at the exact shared 1D budgets of 6–96 parameters. Right compares the best observed L-BFGS objectives with and without the 500-step Adam warm-up across the PhyKAN sweep. Dots are medians, thick bars span the 25th–75th percentiles and thin bars span the 10th–90th percentiles. A ratio of one represents equal MSE.*

## Clean prediction from noisy training labels

The noise experiments add Gaussian noise to the training labels and evaluate against the original clean function at 1,280 points from a separately scrambled Sobol design. The noise draw is shared across models at a given dimension and run seed, and its scale changes with the noise level. Zero, 1, 2.5, 5, 10 and 20% denote noise standard deviations relative to the unit target standard deviation. The useful readouts are the achieved clean held-out MSE and its change relative to zero noise in the same setting. [Noise data and evaluation code](Fourier_noisy_comparison.py)

**Broad sweep after Adam and L-BFGS.** The fixed-5% study evaluated the candidate architectures. For the six-level sweep, each family’s variant was selected by median clean training fit within each dimension, nominal budget and $\alpha$. The chosen variant was held fixed across noise levels. Each noisy fit uses 500 Adam steps followed by L-BFGS and evaluates the checkpoint with the lowest observed objective on the training labels. The choices can differ across families. For example, the most frequently selected PhyKAN in 2D–5D has two hidden layers, in 11 of 24 settings, while sigmoid uses one hidden layer in 23 of 24. The sweep measures the performance of those selected configurations. [Selection and reuse logic](Fourier_noise_sweep.py) · [Fixed-5% runs](results/Noise_Robustness/Shared/1D_and_ND/Fourier_noisy_target_results/runs.csv) · [Six-level runs](results/Noise_Robustness/Shared/1D_and_ND/Fourier_noise_sweep_results/runs.csv)

In 1D, PhyKAN has no lowest-median settings at either zero or 20% noise. Sigmoid leads in 6 of 9 and 7 of 9, respectively. In 2D–5D, PhyKAN rises from 1 of 24 to 9 of 24 lowest-median settings, and sigmoid goes from 21 to 13. PhyKAN’s lowest-error settings at 20% are concentrated at the smoother end and the higher budget tier. Among 5D cases it leads in 3 of 6 at 20%, all at 210 parameters. It leads in 2 of 6 in each of 2D, 3D and 4D. [Noise sweep summary](results/Noise_Robustness/Shared/1D_and_ND/Fourier_noise_sweep_results/summary.csv)

The full fixed-5% study also supports the 1D result at the original budgets. Restricting it to the four one-hidden-layer models at exact shared parameter counts, sigmoid leads in 107 of 120 settings and SiLU in 13. [Fixed-5% 1D comparison](results/Noise_Robustness/Shared/1D_and_ND/Fourier_noisy_target_results/1d_comparison.png)

The same fixed-5% study lets us look within families across the tested one-, two- and three-hidden-layer layouts in 2D–5D. At each dimension, nominal budget and $\alpha$, the two-hidden-layer PhyKAN has the lowest median among the three bias-free PhyKAN layouts in 15 of 24 settings, five of eight at each $\alpha$. One hidden layer has the lowest median within the sigmoid family in 22 of 24 settings and within each of the SiLU and ReLU families in 13 of 24. These are comparisons among the tested layouts, whose widths, filter allocations and sometimes actual parameter counts change with depth. [Fixed-5% architecture runs](results/Noise_Robustness/Shared/1D_and_ND/Fourier_noisy_target_results/runs.csv)

| 2D–5D settings grouped by $\alpha$ | PhyKAN lowest median at 0% | PhyKAN lowest median at 20% | PhyKAN median of the per-setting 20% / 0% MSE ratios |
| --- | --- | --- | --- |
| 1 | 1 of 8 | 1 of 8 | 1.03 |
| 2 | 0 of 8 | 2 of 8 | 1.13 |
| 4 | 0 of 8 | 6 of 8 | 7.77 |

At 20% noise, PhyKAN leads in seven of twelve higher-tier settings and two of twelve lower-tier settings. The lead at $\alpha=4$ coexists with substantial relative deterioration from low zero-noise errors. The corresponding median ratio at $\alpha=4$ is 102.26 for sigmoid, 20.54 for SiLU and 1.37 for ReLU. Ratios and absolute errors answer different questions when the starting errors vary. [Noise response figure](results/Noise_Robustness/Shared/1D_and_ND/Fourier_noise_sweep_results/multidimensional_noise_response.png) · [Noise sweep runs](results/Noise_Robustness/Shared/1D_and_ND/Fourier_noise_sweep_results/runs.csv)

![Lowest held-out error counts by model across noise levels and Fourier decay values](figures/technical_account/noise_wins_by_smoothness.png)

*Figure 5. Each point counts the settings in which a family has the lowest median clean held-out MSE. A panel contains eight settings across dimensions 2–5 and two budget tiers. Model variants selected on clean fit stay fixed across noise levels.*

**Controlled 5D Adam sweep.** The separate study holds depth at three hidden layers, parameter count at exactly 210, and training at 30,000 Adam steps. It uses three seeds and seven $\alpha$ values from 1 to 4 for all six noise levels. PhyKAN has the lowest median clean held-out MSE in all 42 settings, including the seven zero-noise settings, and wins 117 of 126 individual seed comparisons. At $\alpha=4$, its median goes from $4.93\times10^{-4}$ to $2.09\times10^{-3}$ from zero to 20% noise. The best competing median at 20% is SiLU’s $1.04\times10^{-2}$. This is evidence about one exact-budget, matched-depth comparison on the additive 5D targets. [Controlled 5D code](Fourier_5D_adam_noise_sweep.py) · [Verified 5D runs](results/Noise_Robustness/Shared/Multidimensional/Fourier_5D_adam_noise_results/runs.csv) · [α = 4 noise response](results/Noise_Robustness/Shared/Multidimensional/Fourier_5D_adam_noise_results/noise_response_30000_steps.png)

![Clean held-out MSE across Gaussian label-noise levels for the controlled five-dimensional comparison](results/Noise_Robustness/Shared/Multidimensional/Fourier_5D_adam_noise_results/noise_response_30000_steps.png)

*Figure 6. At $\alpha=4$, PhyKAN shows the lowest median clean held-out MSE at each noise level. Its median MSE at 20% noise is 4.24 times its zero-noise median. The bars span the three seeds.*
