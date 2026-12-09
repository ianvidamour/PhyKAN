# Fourier smoothness experiments

This folder contains the reproducible Fourier smoothness studies and their plotters. Run
scripts directly with Python from any working directory; default result and source paths
are resolved relative to this file by `Fourier_result_paths.py`.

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
