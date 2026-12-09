# Review-response experiments

This folder contains response studies, their executable scripts, explanatory
notebooks, and reproducibility artefacts. Start with a study notebook for the
scientific question and comparison; use the Python entry points for batch or HPC
runs.

## Study map

- `Smoothness_Checks/`: Fourier smoothness, architecture, optimiser, and label-noise
  studies. `Smoothness_Checks_Overview.ipynb` explains the fixed/varied/measured
  quantities. Scripts produce resumable `runs.csv`, `summary.csv`, and figures.
- `CartPole_2filt/`: continuous CartPole DDPG and PPO comparison. The active
  DDPG sweep uses `KAN_CartPole_continuous_HPC.py` and `run_ddpg_sweep.py`; PPO
  uses `KAN_CartPole_continuous_PPO.py` and `run_ppo_sweep.py`.
  `CartPole_Review_Overview.ipynb` explains rollout, state, and trial-length
  semantics.
- `SiLU_Cartpole/`: standard neural-network DDPG baseline. Use
  `NN_CartPole_continuous_HPC.py`; `SiLU_Cartpole_Overview.ipynb` explains how it
  relates to the PhyKAN CartPole runs.
- `PV_equal_penalty/`: PV-control KAN, MLP, and experimentally interpolated filter
  studies. `PV_Review_Overview.ipynb` records the state, lookup transition,
  policy-specific rewards, and normalised-power metric.

## Shared inputs and results

`shared/filters/` contains lookup arrays reused by experiment families. Cached
CSV, NPY, PT, JSON completion markers, and PNG figures are scientific evidence or
resume inputs and are intentionally not ignored.

All Fourier result directories are stored under `Smoothness_Checks/results`.
Study-specific path resolvers retain legacy input compatibility for external
older result trees without relying on root-level copies in this repository.

## Historical scripts

`CartPole_2filt/KAN_CartPole_continuous_HPC_2L.py` is retained as a historical
two-layer DDPG route. The active sweep review found no confirmed importer. It has
not been moved to `Legacy` because path and output provenance should be approved
separately.

## Transient files

This folder ignores Python bytecode, process PID files, sweep lock files, and
training logs. These files are runtime state rather than scientific source.
Existing tracked bytecode remains tracked until a separate explicit cleanup is
approved; this ignore rule prevents newly generated caches from accumulating.
