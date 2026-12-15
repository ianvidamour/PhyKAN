# Photovoltaic Control

Continuous-action reinforcement-learning experiments for controlling photovoltaic operating conditions with PhyKAN actor-critic models and MLP baselines.

## Main Files

- `KAN_PV_Control_continuous_HPC_Matched_Penalty.py`: train PhyKAN actor and critic networks.
- `MLP_PV_Control_continuous_HPC.py`: train the MLP comparison model.
- `PV_Control_MLP_Matched_Penalty.sh`: repeat all 160 MLP jobs with the `-1` voltage-boundary penalty used by the PhyKAN baseline.
- `Process_PV_scores_KAN.py` and `Process_PV_scores_MLP.py`: process saved training scores.
- `Plot_PV.py`: plot processed KAN, MLP, and experimental results.
- `Interpolation_model_PV.py`: inspect learned filter transfer behaviour.
- `PhyKAN_Util_actorcritic.py`: actor-critic model utilities.

The training scripts load `state_data.npy`, `power_data.npy`, `current_data.npy`, `LowFilterVals.npy`, and `HighFilterVals.npy` as reference state data for the reinforcement learning environment, and the look-up tables for experimental hardware respectively. The training scripts accept an integer experiment index as an input argument that selects a network size and run number. Run from this directory, and make sure the required data files and a compatible PyTorch/CUDA environment are available.

`PV_KAN_scores.npy` preserves the PhyKAN results used in the shared panel b comparison. The `Matched_Penalty` training run is processed separately into `PV_KAN_Matched_Penalty_scores.npy` so the two training configurations are not silently overwritten.

The original MLP jobs retain the `-10` penalty and untagged checkpoint names. Run `MLP_PV_Control_continuous_HPC.py --matched-penalty` for the `-1` penalty; those checkpoints include `Matched_Penalty` in their names and are processed with `Process_PV_scores_MLP.py --matched-penalty` into `PV_MLP_Matched_Penalty_scores.npy`.

## PhyKAN depth and filter sweep

Submit the three independent arrays from this directory.

```bash
sbatch PV_Control_1L_2filt.sh
sbatch PV_Control_2L_2filt.sh
sbatch PV_Control_2L_6filt.sh
```

Every array uses the `-1` training penalty at the voltage boundary, the original 12 PhyKAN widths (`2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20`), and 10 runs per width. Array indices `0`–`119` cycle through the widths for each run. Each hidden layer has the selected width, and the same filter count applies to every edge in the actor, critic and prediction networks. Training uses the original 2,000 episodes and learning rates. In the repository checkout, the filter lookup symlinks resolve to `../shared/filters/`.

To train a single job in an active PyTorch environment, run `python KAN_PV_Control_architecture_sweep.py train 1L_2filt 0`. Completed jobs can be resubmitted and are skipped when their checkpoint directory already exists.

Once an array has completed, score its checkpoints with the corresponding command.

```bash
python KAN_PV_Control_architecture_sweep.py evaluate 1L_2filt
python KAN_PV_Control_architecture_sweep.py evaluate 2L_2filt
python KAN_PV_Control_architecture_sweep.py evaluate 2L_6filt
```

Each architecture has its own folder under `HPC_Data/PhyKAN_architecture_sweep/`. It contains the actor, critic and prediction checkpoints for each width and run, plus a `scores.npy` array of shape `(12, 10)`. Each score is the mean of the normalised power over 50 recorded steps and 100 evaluation episodes, using the run number as the evaluation seed as in the original PhyKAN analysis.
