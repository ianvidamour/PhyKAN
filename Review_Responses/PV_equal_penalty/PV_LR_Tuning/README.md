# PV learning-rate and parameter-budget follow-ups

Submit each Bash file directly through the workload manager, as for the earlier PV arrays. The job working directory can be either the extracted bundle root or its `PV_LR_Tuning/` subdirectory. Each file declares its own array bounds and uses the same Anaconda module and `pytorch2` environment as the earlier PV jobs.

## Submission order

1. Submit the five `PV_tune_*.sh` files. Each declares `0–26`, with one task for each learning-rate pair and seed. The PhyKANs use width 20 and the MLP uses width 1,000. The grid crosses `0.3×`, `1×` and `3×` each baseline learning rate with training seeds 0–2. The PhyKAN baseline rates are `1e-3` for the actor and `1e-2` for the critic. The MLP rates are `1e-4` and `1e-3`, respectively.
2. After all five tuning arrays finish, submit `PV_select_learning_rates.sh`. This is a one-task array that selects the learning-rate pair with the highest mean normalised power for each architecture, among pairs that scored on all three repeats. It writes a `tuning_summary.json` inside each model branch, with that model’s scores and winning learning-rate pair.
3. After the selection job finishes, submit the eight `PV_scale_*.sh` files. Each declares `0–9` and specifies one PhyKAN architecture and one actor parameter budget in its filename. Each reads its learning rates from `tuning_summary.json`. These jobs use training seeds 10–19 and a distinct set of evaluation seeds.

| PhyKAN architecture | Width for ~10,000 | Actor parameters | Width for ~100,000 | Actor parameters |
| --- | ---: | ---: | ---: | ---: |
| 1 hidden layer, 2 filters | 333 | 9,990 | 3,333 | 99,990 |
| 2 hidden layers, 2 filters | 38 | 9,804 | 127 | 100,584 |
| 1 hidden layer, 6 filters | 111 | 9,990 | 1,111 | 99,990 |
| 2 hidden layers, 6 filters | 21 | 9,828 | 72 | 99,792 |

Widths are per hidden layer. Parameter budgets count the actor's filter gains and cut-offs. Each trial trains for 2,000 episodes with the −1 voltage-boundary penalty and evaluates over 100 simulated episodes of 50 recorded steps. Each job writes a JSON record with its learning rates, seeds, parameter count and score under `HPC_Data/Hyperparameter_Tuning/KANs/Learning_Rate_Followups/<architecture>/` by default for PhyKAN trials and `HPC_Data/Hyperparameter_Tuning/MLPs/2L/Learning_Rate_Followups/` for MLP trials. Numerical failures due to non-finite losses or scores are recorded as failed trials. Completed jobs are skipped if resubmitted with the same settings.

If you supply `--output-dir /path/to/results` as a script argument, use the same directory for every stage. Pass `--retry-failed` after the launcher name to rerun a task with a recorded numerical failure. Use `python PV_LR_Tuning/run_pv_lr_followups.py tune --model 1L_2filt --dry-run` to list the local array indices and settings for one architecture without starting training.

The grid, adaptive search, and budget runs all use the shared `-1` training penalty at or beyond 0 V and 200 V. New trial JSON records include `voltage_boundary_penalty`.
