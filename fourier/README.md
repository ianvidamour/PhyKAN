# Small PhyKANs on smooth, less smooth and not smooth functions

Which network learns best, with about the same number of parameters (61 to 65), when the function to learn is smooth, less smooth or not smooth?

The PhyKANs use the values of the paper (arXiv:2606.23742, section 4.2), shared by the whole repository in `common/phykan.py`: an input x is sent as the frequency 10^(3.65 + 1.5 x), the filter corners are 10^(3.65 + 1.9 σ), and the gains of the filters before a hidden node are limited to ±1.5. The filters into the output may reach ±30 (our own choice). Until 27 December 2026 this study used the values of Ian's later Fourier scripts (10^(3.65 + 1.9 x), gains ±1); the PhyKANs were then run again with the paper's values.

![The two stages](figures/figure_process/outputs/process.png)

**The method in short.** A family is all functions with the same smoothness (α); its members differ in their random phases. The full method is in `METHODOLOGY.md`.

1. *Pick.* There are 51 architectures: 6 PhyKANs (0, 1 or 2 hidden layers, each with the corner filter or the Q filter), 27 additive and 18 standard networks. In each family, the architectures of one kind compete on 60 functions, on validation data, at every budget (500 to 10,000 iterations). Kept: the winner at 10,000 and those tied with it, and every architecture that was the best or tied at a shorter budget (local winners).
2. *Measure.* Only the kept architectures are trained on 60 new functions of the same family, at every budget, with the learning rate tuned again for each function and budget, and scored once on test points.

At each budget, every kept PhyKAN is compared with every kept additive and standard network (paired sign-flip test over the 60 functions, Holm correction); the winner gets the star.

## Results

- **The PhyKAN with the Q filter wins everywhere.** Without a hidden layer, it is significantly better than every kept additive and standard network in all three families and at every budget.
- **Smooth functions:** its error is 3.0 to 17 times lower than that of the kept additive networks, and 22 to 85 times lower than that of the standard networks.
- **Less smooth functions:** 2.1 to 4.0 times lower than the additive networks, 4.6 to 9.2 times lower than the standard networks.
- **Not smooth functions:** 1.2 to 1.8 times lower than the additive networks, 1.7 to 2.3 times lower than the standard networks.
- **The Q-filter PhyKANs with 1 and 2 hidden layers** are kept as local winners (smooth functions: 1,000 and 2,000 iterations, and 500 to 2,000; less smooth functions: 500). Both are also significantly better than every kept additive and standard network at every budget.
- **The PhyKAN with the corner filter** is beaten by the Q filter in every family, so it is not kept. On less smooth and not smooth functions it is also worse than the best additive network (validation error 0.018 against 0.0084, and 0.23 against 0.15); the PhyKAN result rests on the Q filter.

The error of each kept network divided by that of the PhyKAN winner (the Q filter without a hidden layer, in all three families), for each number of iterations (geometric mean over the 60 new functions). Above 1, the PhyKAN is better; n.s.: not significant. The last word of a name is the normalisation; (tied): not significantly different from the winner at 10,000; (local): the best or tied only at a shorter budget.

| Functions | Against | 500 | 1,000 | 2,000 | 5,000 | 10,000 |
|---|---|---|---|---|---|---|
| Smooth | Additive, sigmoid, none | 15 | 17 | 13 | 7.21 | 5.25 |
| Smooth | Additive, sigmoid, 2 hidden layers, none (local) | 3.52 | 5.07 | 6.83 | 6.45 | 6.58 |
| Smooth | Additive, sigmoid, 1 hidden layer, none (local) | 3.71 | 4.89 | 6.6 | 6.86 | 6.8 |
| Smooth | Additive, sigmoid, 1 hidden layer, batch (local) | 3.01 | 4.45 | 6.51 | 9.25 | 13 |
| Smooth | Standard, sigmoid, batch | 23 | 33 | 44 | 61 | 85 |
| Smooth | Standard, sigmoid, 2 hidden layers, batch (tied) | 22 | 31 | 45 | 63 | 81 |
| Less smooth | Additive, sigmoid, batch | 2.08 | 2.08 | 2.19 | 2.22 | 2.39 |
| Less smooth | Additive, sigmoid, none (tied) | 3.97 | 3.54 | 3.4 | 2.71 | 2.4 |
| Less smooth | Standard, sigmoid, none | 9.21 | 8.28 | 7.76 | 7.77 | 8.16 |
| Less smooth | Standard, sigmoid, batch (tied) | 4.59 | 5.53 | 6.61 | 7.38 | 8.35 |
| Not smooth | Additive, sigmoid, none | 1.78 | 1.64 | 1.57 | 1.39 | 1.25 |
| Not smooth | Additive, sigmoid, batch (local) | 1.23 | 1.27 | 1.3 | 1.32 | 1.31 |
| Not smooth | Standard, sigmoid, none | 2.26 | 2.21 | 2.17 | 2.12 | 2.06 |
| Not smooth | Standard, sigmoid, batch (tied) | 1.68 | 1.87 | 2 | 2.11 | 2.1 |

`figures/figure_smoothness/extracted_data/tests.tsv` has the confidence intervals, the corrected p-values, and a Wilcoxon test as a check. The two tests agree on all 170 comparisons.

## Stage one: all 51 architectures

Validation error at 10,000 iterations (geometric mean over the 60 functions for picking). **Bold:** the winner of its kind, and those tied with it. *Italic:* a local winner, the best or tied at a shorter budget (in brackets). Only these go to stage two. `figures/figure_smoothness/extracted_data/candidates.tsv` has the validation errors at every budget.

| Architecture | Normalisation | Smooth | Less smooth | Not smooth |
|---|---|---|---|---|
| PhyKAN Q | none | **6e-05** | **0.0039** | **0.12** |
| PhyKAN Q, 1 hidden layer | its own | *0.00011* (1,000, 2,000) | *0.0077* (500) | 0.16 |
| PhyKAN Q, 2 hidden layers | its own | *0.00012* (500 to 2,000) | *0.0078* (500) | 0.16 |
| PhyKAN | none | 0.00028 | 0.018 | 0.23 |
| PhyKAN, 1 hidden layer | its own | 0.0007 | 0.022 | 0.24 |
| PhyKAN, 2 hidden layers | its own | 0.00091 | 0.022 | 0.24 |
| Additive, sigmoid | none | **0.00036** | **0.0085** | **0.15** |
| Additive, sigmoid, 2 hidden layers | none | *0.00041* (2,000, 5,000) | 0.0093 | 0.16 |
| Additive, sigmoid, 1 hidden layer | none | *0.00043* (2,000, 5,000) | 0.0094 | 0.16 |
| Additive, sigmoid, 1 hidden layer | batch | *0.00075* (500 to 2,000) | 0.018 | 0.21 |
| Additive, sigmoid, 2 hidden layers | batch | 0.00077 | 0.018 | 0.21 |
| Additive, SiLU | batch | 0.00099 | 0.014 | 0.19 |
| Additive, sigmoid | batch | 0.0011 | **0.0084** | *0.15* (500 to 5,000) |
| Additive, SiLU | none | 0.0014 | 0.017 | 0.19 |
| Additive, SiLU, 1 hidden layer | none | 0.0033 | 0.019 | 0.21 |
| Additive, SiLU, 2 hidden layers | none | 0.0038 | 0.02 | 0.21 |
| Additive, SiLU, 1 hidden layer | fixed | 0.007 | 0.047 | 0.3 |
| Additive, sigmoid, 1 hidden layer | fixed | 0.0072 | 0.049 | 0.31 |
| Additive, SiLU, 2 hidden layers | fixed | 0.0073 | 0.048 | 0.3 |
| Additive, sigmoid, 2 hidden layers | fixed | 0.0079 | 0.05 | 0.31 |
| Additive, ReLU | fixed | 0.011 | 0.026 | 0.22 |
| Additive, SiLU, 1 hidden layer | batch | 0.012 | 0.043 | 0.27 |
| Additive, SiLU, 2 hidden layers | batch | 0.013 | 0.044 | 0.28 |
| Additive, SiLU | fixed | 0.015 | 0.059 | 0.33 |
| Additive, ReLU, 1 hidden layer | fixed | 0.025 | 0.049 | 0.27 |
| Additive, ReLU, 2 hidden layers | fixed | 0.03 | 0.054 | 0.28 |
| Additive, ReLU | batch | 0.042 | 0.071 | 0.29 |
| Additive, sigmoid | fixed | 0.084 | 0.14 | 0.4 |
| Additive, ReLU, 1 hidden layer | batch | 0.2 | 0.23 | 0.44 |
| Additive, ReLU, 2 hidden layers | batch | 0.22 | 0.25 | 0.45 |
| Additive, ReLU | none | 0.26 | 0.28 | 0.49 |
| Additive, ReLU, 1 hidden layer | none | 0.46 | 0.47 | 0.63 |
| Additive, ReLU, 2 hidden layers | none | 0.56 | 0.58 | 0.7 |
| Standard, sigmoid | batch | **0.0046** | **0.032** | **0.24** |
| Standard, sigmoid, 2 hidden layers | batch | **0.0047** | 0.045 | 0.31 |
| Standard, sigmoid | none | 0.0051 | **0.031** | **0.24** |
| Standard, SiLU | none | 0.02 | 0.051 | 0.28 |
| Standard, SiLU | batch | 0.023 | 0.054 | 0.29 |
| Standard, sigmoid, 2 hidden layers | none | 0.043 | 0.096 | 0.34 |
| Standard, SiLU | fixed | 0.045 | 0.093 | 0.38 |
| Standard, SiLU, 2 hidden layers | batch | 0.045 | 0.083 | 0.33 |
| Standard, sigmoid | fixed | 0.046 | 0.1 | 0.39 |
| Standard, SiLU, 2 hidden layers | fixed | 0.055 | 0.093 | 0.35 |
| Standard, SiLU, 2 hidden layers | none | 0.061 | 0.092 | 0.32 |
| Standard, ReLU | fixed | 0.066 | 0.095 | 0.35 |
| Standard, ReLU, 2 hidden layers | fixed | 0.08 | 0.11 | 0.37 |
| Standard, ReLU | batch | 0.081 | 0.11 | 0.37 |
| Standard, sigmoid, 2 hidden layers | fixed | 0.092 | 0.14 | 0.41 |
| Standard, ReLU, 2 hidden layers | batch | 0.094 | 0.14 | 0.39 |
| Standard, ReLU | none | 0.11 | 0.15 | 0.41 |
| Standard, ReLU, 2 hidden layers | none | 0.22 | 0.26 | 0.48 |

## Running it

Needs Python 3.13, PyTorch, NumPy, SciPy and Matplotlib; the shared code in `common/` of the repository (the rule's
constants, the statistics and figkit). Every script below runs with VS Code's Run button, or with `python <path>` from
the top folder of the repository; the settings are at the top of each script.

| To get | Press Run on | Time |
|---|---|---|
| Stage one: the 51 architectures trained, the kept networks chosen | `fourier/run_stage1_choose.py` | with stage two, about 3 hours on an Apple laptop |
| Stage two: the kept networks trained on new functions, the values and the tests | `fourier/run_stage2_measure.py` | |
| The tables of the figure, again from the stored runs (no training) | `fourier/figures/figure_smoothness/extract_data.py` | minutes |
| The main figure, from the tables | `fourier/figures/figure_smoothness/make_figure.py` | seconds |
| The two stages, drawn | `fourier/figures/figure_process/make_figure.py` | seconds |
| One filter's width, analytic (no training) | `fourier/figures/figure_filter_width/make_figure.py` | seconds |
| Sharpness of the original and the Q filter, analytic (no training) | `fourier/figures/figure_filter_sharpness/make_figure.py` | seconds |
| Peak shapes of the target functions, illustration | `fourier/figures/figure_peak_shapes/make_figure.py` | seconds |

Each figure folder holds its script, `figure.toml` (its geometry) and `outputs/` (PNG and PDF); `figure_smoothness/`
also holds `extracted_data/` (the tables it draws). Figure texts live in the manuscript, not here.

There are two versions of the training code, and they train the same networks (`python smoothness/checks/engines.py`
compares them): **Apple laptop** (`ENGINE = "laptop"`, the default) uses the graphics card; **any computer**
(`ENGINE = "generic"`) is plain PyTorch, much slower, and `smoothness/run.py --part 2/8` shares the work between
computers. A run can be stopped at any time: running the same script again continues it.

`obsolete/` is kept on disk only and is not in git: the earlier Fourier work (before this study), including an older
attempt at fast training written in C (`fast_run`), and the backups made while this study was built. Nothing in this
study uses it.

## The files

| File | What it does |
|---|---|
| `run_stage1_choose.py`, `run_stage2_measure.py` | The two stages, each with its settings at the top |
| `smoothness/networks.py`, `models.py` | The formulas of the networks and of both filters; the 51 architectures |
| `smoothness/functions.py`, `seeds.py` | The functions, their data points, and every random seed |
| `smoothness/protocol.py`, `run.py` | Tuning, training and testing; the command that trains |
| `smoothness/training/generic.py`, `laptop.py` | The two versions of the training code |
| `choose.py`, `compare.py` | Stage one: the kept networks. Stage two: the values and the significance tests |
| `figures/phykan_design.py` | The design shared by the study's figures, on top of figkit |
| `figures/figure_smoothness/extracted_data/candidates.tsv`, `winners.tsv` | All 51 architectures with their validation errors at every budget; the kept networks and their role (stage two trains these) |
| `figures/figure_smoothness/extracted_data/errors.tsv`, `tests.tsv` | Every value of panels e and f, g, h; every test |
| `figures/figure_smoothness/extracted_data/functions.tsv` | Panels b to d: function 1 of each family |

`results/` has every training run: 459 files for stage one (`results/choose/`) and 123 for stage two (`results/measure/`). The figure and the tests use 63 of them, for the 21 kept networks of the three families; the other 60 are networks kept in earlier versions of the study. `results/logs/` has the output of the runs. With these files, `choose.py` and `compare.py` run without any training.
