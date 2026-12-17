# Photovoltaic Control

Continuous-action reinforcement-learning experiments for controlling photovoltaic operating conditions with PhyKAN actor-critic models and MLP baselines.

## Data layout

Saved simulation results live under `HPC_Data/`. The model family is the first branch for tuning data, followed by architecture and experiment variant. Width and run identifiers are stored at the leaf level.

```text
HPC_Data/
├── Archives/
│   ├── KANs/
│   │   ├── PV_PhyKAN_Architecture_Sweep.zip
│   │   └── PV_PhyKAN_LR_Followups.zip
│   └── MLPs/
│       ├── PV_MLP_1L_LR_Tuning.zip
│       └── PV_MLP_1L_LR_Expanded.zip
├── Control/
│   └── Matched_Penalty/
│       ├── KANs/1L_6filt/                 # actor, critic, prediction .pt checkpoints
│       └── MLPs/
│           ├── 1L/Learning_Rate_Pilot.json
│           └── 2L/                       # actor, critic, prediction .pt checkpoints
├── Hyperparameter_Tuning/
│   ├── Combined_Selection_Records/        # preserved combined legacy summaries
│   ├── KANs/
│   │   ├── Architecture_Sweep/
│   │   │   ├── 1L_2filt/N=<width>, run <n>/{actor,critic,prediction}.pt
│   │   │   ├── 2L_2filt/N=<width>, run <n>/{actor,critic,prediction}.pt
│   │   │   └── 2L_6filt/N=<width>, run <n>/{actor,critic,prediction}.pt
│   │   └── Learning_Rate_Followups/<architecture>/{tuning,scaled,adaptive}/<trial>.json
│   └── MLPs/
│       ├── 1L/Learning_Rate/
│       │   ├── Tuning/                    # initial LR grid and selection summary
│       │   ├── Expanded/                  # expanded LR grid and logs
│       │   └── Adaptive/                  # adaptive LR search by width
│       └── 2L/Learning_Rate_Followups/
│           ├── tuning/                    # matched-penalty 2L MLP LR trials
│           └── adaptive/                  # adaptive LR trials and summary
```

`KANs/Learning_Rate_Followups` has separate `1L_2filt`, `2L_2filt`, `1L_6filt`, and `2L_6filt` branches. Each contains the rate-selection trials and summary; scaled runs and adaptive rounds are present when they were run. The MLP 2L follow-up branch contains its own tuning and adaptive results. Trial JSON records carry the model, architecture, rates, seeds, parameter count, episode settings, and score.

The architecture sweep covers widths `2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20`, with ten runs per width. It varies hidden-layer count and filters per edge. Each completed leaf stores the three checkpoints; each architecture folder also stores `scores.npy`. The current sweep has 359 actor checkpoint leaves out of 360 planned jobs, so one job is not represented as complete.

The `Control/Matched_Penalty` directory contains the supplementary control series. The KAN checkpoints use the one-hidden-layer, six-filter control trainer, which applies a `-10` voltage-boundary penalty. The two-hidden-layer MLP checkpoints use a `-1` penalty. Filenames retain network width and run number. The MLP pilot JSON is kept under the corresponding MLP branch.

The ZIP files under `HPC_Data/Archives/` are portable snapshots of earlier experiment bundles. They are retained separately from the extracted/current result directories. `run_pv_mlp_lr_expansion_local.py` reads the expanded MLP bundle from `Archives/MLPs/` and writes new records to `Hyperparameter_Tuning/MLPs/1L/Learning_Rate/Expanded/`.

## Shared inputs and analysis outputs

`state_data.npy`, `power_data.npy`, and `current_data.npy` are shared simulation inputs. `LowFilterVals.npy` and `HighFilterVals.npy` are symlinks to `../shared/filters/`. These files remain beside the source scripts because training code resolves them relative to the project directory. The experimental filter-response arrays expected by `Interpolation_model_PV.py` under `PV_Transfer/` are not present in this folder, so that experimental scoring path needs its input bundle before it can be rerun.

Aggregate score arrays (`PV_*_scores.npy`), plots, and the review notebook remain at the project root because the processing and plotting scripts read and write them there. They summarize experiments rather than individual trials.

## Main files and imports

- `KAN_PV_Control_continuous_HPC_Matched_Penalty.py` and `MLP_PV_Control_continuous_HPC.py`: supplementary KAN and MLP control training.
- `KAN_PV_Control_architecture_sweep.py`: PhyKAN architecture sweep and scoring.
- `PV_LR_Tuning/`: MLP and PhyKAN learning-rate runners, helpers, and Slurm launchers.
- `Process_PV_scores_KAN.py` and `Process_PV_scores_MLP.py`: score saved matched-penalty checkpoints.
- `Plot_PV.py`: plot the aggregate score arrays.
- `PhyKAN_Util_actorcritic.py` and `pv_support.py`: shared model and PV environment helpers.

Scripts remain in their original locations so local imports remain stable. Path constants derive from each script's location; the tuning modules add the project root to `sys.path` when they need the shared PhyKAN utilities.

## PhyKAN depth and filter sweep

Submit the three independent arrays from this directory.

```bash
sbatch PV_Control_1L_2filt.sh
sbatch PV_Control_2L_2filt.sh
sbatch PV_Control_2L_6filt.sh
```

Each array uses the `-1` training penalty, the 12 widths listed above, and ten runs per width. Each hidden layer uses the selected width, and the filter count applies to every edge in actor, critic, and prediction networks. Training uses 2,000 episodes and the existing learning rates. In this checkout, filter lookup symlinks resolve to `../shared/filters/`.

The PhyKAN architecture sweep, learning-rate grid, adaptive search, and parameter-budget follow-ups use the same `-1` voltage-boundary training reward.

To train one job in an active PyTorch environment, run `python KAN_PV_Control_architecture_sweep.py train 1L_2filt 0`. Completed jobs can be resubmitted and are skipped when their checkpoint directory exists. Once an array has completed, score its checkpoints with `python KAN_PV_Control_architecture_sweep.py evaluate 1L_2filt` (replace the architecture as needed). Each score is the mean normalized power over 50 recorded steps and 100 evaluation episodes, using the run number as the evaluation seed.
