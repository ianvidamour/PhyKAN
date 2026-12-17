# Fourier smoothness experiments

This folder contains the reproducible Fourier smoothness studies and their plotters. Run
scripts directly with Python from any working directory; default result and source paths
are resolved relative to this file by `Fourier_result_paths.py`.

## Saved experiment data

Results are grouped first by **study purpose**, then by model family (`KANs`, `MLPs`, or
`Shared`), dimensionality, and experiment folder. `Hyperparameter_Tuning` is one study
category; optimizer, noise, training-budget, and baseline results have their own top-level
categories. Shared folders contain direct KAN/MLP comparisons or studies spanning both.

The result-folder tree is:

```text
results/
├── Baseline_Comparisons/
│   └── Shared/
│       └── 1D/
│           └── Fourier_1D_adam_comparison/
├── Hyperparameter_Tuning/
│   ├── KANs/
│   │   ├── 1D/
│   │   │   ├── Fourier_1D_KAN_hidden_results_12x10/
│   │   │   ├── Fourier_1D_KAN_results/
│   │   │   └── Fourier_1D_KAN_results_12x12/
│   │   └── Multidimensional/
│   │       ├── Fourier_5D_KAN_210_layout_results/
│   │       ├── Fourier_ND_KAN_bias_3hidden_results/
│   │       ├── Fourier_ND_KAN_bias_results/
│   │       └── Fourier_ND_KAN_width_results/
│   │           └── learning_curves/
│   │               ├── extended_100k/
│   │               └── extended_50k/
│   ├── MLPs/
│   │   └── 1D/
│   │       ├── Fourier_1D_MLP_relu_results_12x12/
│   │       ├── Fourier_1D_MLP_results_12x12/
│   │       └── Fourier_1D_MLP_sigmoid_results_12x12/
│   └── Shared/
│       └── Multidimensional/
│           ├── Fourier_ND_depth_3hidden_results/
│           ├── Fourier_ND_depth_results/
│           ├── Fourier_ND_depth_standard_results/
│           └── Fourier_ND_results/
├── Noise_Robustness/
│   └── Shared/
│       ├── 1D_and_ND/
│       │   ├── Fourier_noise_sweep_results/
│       │   └── Fourier_noisy_target_results/
│       └── Multidimensional/
│           └── Fourier_5D_adam_noise_results/
├── Optimizer_Comparisons/
│   ├── KANs/
│   │   └── Multidimensional/
│   │       ├── Fourier_KAN_adam_lbfgs_results/
│   │       │   └── structure_figures/
│   │       ├── Fourier_KAN_lbfgs_results/
│   │       ├── Fourier_ND_KAN_capacity_adam_lbfgs_results/
│   │       └── Fourier_ND_KAN_optimizer_results/
│   ├── MLPs/
│   │   └── Multidimensional/
│   │       └── Fourier_MLP_adam_lbfgs_results/
│   └── Shared/
│       ├── 1D/
│       │   └── Fourier_1D_adam_lbfgs_results/
│       └── Multidimensional/
│           ├── Fourier_ND_depth_adam_lbfgs_results/
│           └── Fourier_ND_single_hidden_adam_lbfgs_results/
└── Training_Budget_Studies/
    └── Shared/
        ├── 1D/
        │   └── Fourier_1D_adam_30k_results/
        │       ├── kan_hidden/
        │       ├── relu/
        │       ├── sigmoid/
        │       └── silu/
        └── Multidimensional/
            └── Fourier_ND_adam_30k_matched_depth_results/
```

### Where each experiment lives

- **Hyperparameter tuning:** `Fourier_1D_KAN*` contains 1D PhyKAN filter and hidden-layer
  sweeps; `Fourier_1D_MLP*` contains SiLU, ReLU, and sigmoid width sweeps. The
  multidimensional KAN folders contain width, node-bias, and architecture-layout studies.
  Shared `Fourier_ND*` depth folders compare KAN and MLP architectures. Producers include
  `Fourier_1D_KAN_test.py`, `Fourier_1D_KAN_hidden_test.py`,
  `Fourier_1D_MLP_test.py`, `Fourier_ND_benchmark.py`, and
  `Fourier_ND_KAN_width_test.py`.
- **Optimizer comparisons:** KAN-only and MLP-only L-BFGS/Adam-plus-L-BFGS sweeps are
  separated under their model branches. Shared multidimensional folders compare optimizer
  behavior across architectures. Main producers are `Fourier_KAN_lbfgs_sweep.py`,
  `Fourier_MLP_lbfgs_sweep.py`, `Fourier_1D_adam_lbfgs_sweep.py`, and
  `Fourier_ND_adam_lbfgs_sweep.py`.
- **Noise robustness:** `Fourier_noisy_target_results` and `Fourier_noise_sweep_results`
  hold noisy-target training and noise-level sweeps; `Fourier_5D_adam_noise_results`
  evaluates noise in 5D. These studies compare model families, so they are in `Shared`.
  Producers include `Fourier_noisy_comparison.py`, `Fourier_noise_sweep.py`, and
  `Fourier_5D_adam_noise_sweep.py`.
- **Training-budget studies:** the `Fourier_*30k*` folders compare models trained for
  extended Adam budgets, separated into 1D and multidimensional experiments.
- **Baseline comparisons:** `Fourier_ND_results` contains the original multidimensional
  KAN/MLP benchmark; `Fourier_1D_adam_comparison` stores its cached 8,000-step plot.

Each experiment folder keeps its run CSVs, summaries, plots, logs, and checkpoints together.
The standard manifest names are `runs.csv` and `summary.csv`; specialized outputs such as
`comparison.csv`, `time_to_target.csv`, learning curves, and checkpoints stay beside them.

`result_directory()` in `Fourier_result_paths.py` defines the purpose/family/dimensionality
routing used by both writers and readers. All default script paths use this helper, while
`--output-dir` can still override a destination. The helper retains fallback reads for
older flat `results/<experiment>` trees and legacy sibling result folders.

## Adam-only comparison plots

Run `Plot_Fourier_1D_adam.py` and `Plot_Fourier_ND_adam.py` to plot the cached
8,000-step Adam checkpoints. The 1D plot compares one-hidden-layer models at each
shared trainable parameter count. The 2D–5D plot compares one, two and three
hidden layers in separate panels. Both plot error against Fourier decay α.

## Core implementation

- `Fourier_1D.py` and `Fourier_ND.py`: generate the 1D and multidimensional targets.
- `PhyKAN_Util_v2.py`: PhyKAN implementation used by the benchmark.
- `PhyKAN_Util_lbfgs.py`: L-BFGS extension used by the optimiser comparisons.
- `Fourier_result_paths.py`: shared result-location policy and legacy result fallbacks.

## Entry points and data flow

- `Fourier_1D_KAN_test.py`: baseline 1D PhyKAN size sweep. Its fitting, data, and CSV
  helpers are imported by `Fourier_1D_KAN_hidden_test.py`, `Fourier_1D_MLP_test.py`,
  `Fourier_1D_KAN_trace.py`, `Fourier_ND_benchmark.py`, and the width experiments.
- `Fourier_ND_benchmark.py`: multidimensional depth, node-bias, and model-comparison
  sweep. Its model/data interfaces feed `Fourier_KAN_lbfgs_sweep.py`,
  `Fourier_MLP_lbfgs_sweep.py`, and `Fourier_ND_KAN_optimizer_test.py`.
- `Fourier_KAN_lbfgs_sweep.py` and `Fourier_MLP_lbfgs_sweep.py`: L-BFGS and
  Adam-warm-up runs over completed Adam manifests.
- `Fourier_noisy_comparison.py` reads those reference sweeps and evaluates noisy
  targets. `Fourier_noise_sweep.py` consumes the noisy-reference fits for the full
  noise sweep.
- `Fourier_ND_KAN_width_test.py` runs the width study, and
  `Fourier_ND_KAN_width_curves.py` replay-checks and extends selected checkpoints.
- `Plot_Fourier_KAN_MLP_comparison.py`, `Plot_Fourier_KAN_structure.py`, and
  `Plot_Fourier_noisy_comparison.py` consume cached CSV results rather than retraining.

The primary produced files are `runs.csv`, `summary.csv`, and PNG figures. All
Fourier result directories are stored under `Smoothness_Checks/results`.
`Fourier_result_paths.py` retains a legacy fallback so externally supplied older
result trees remain readable, but scripts created in this repository write to
the canonical results directory.

## Verification

Run the focused tests:

```bash
uv run python -m unittest discover -s Review_Responses/Smoothness_Checks -p 'test_*.py'
```

Use an explicit `--output-dir` for a dry or experimental rerun. Sweep scripts resume
from compatible CSVs and validate manifests before training missing fits.
