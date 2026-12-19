# Six-axis forward kinematics at the original training budget

The reference scripts are [ForwardKinematics_HPC_2L.py](../../../Six_axis_Robot_Noised/ForwardKinematics_HPC_2L.py), [PhyKAN_Util.py](../../../Six_axis_Robot_Noised/PhyKAN_Util.py) and [Plot_results_prenoise_to_true.py](../../../Six_axis_Robot_Noised/Plot_results_prenoise_to_true.py).

## Fixed task

Use all six stored pre-noise inputs, the three unscaled Cartesian labels derived after joint perturbation and the source split. Shuffle the first 15,000 rows with the run number, train on 12,000 and validate on the other 3,000. Score clean coordinates on the last 5,000 rows. Do not change features, split geometry or label units. The primary measurement is mean squared error across points and coordinates at the final weights with continuous readout, as in the repository. Also measure discrete readout to check whether conclusions depend on the readout. No test checkpoint selection.

## Controlled comparisons

The baseline uses [6,12,12,3], six filters per edge, raw hidden sums and the original 0.01 Adam rate decaying by 0.99 after updates 1, 1001, …, 99001. Keep the original magnitude and entropy penalty and gradient stability penalty, each with coefficient 0.00001. Use batches of 500 sampled with replacement, 80,000 continuous updates and 20,000 discrete updates with the source straight-through rules. Use the robot lookup tables and original frequency encoder. Do not add target standardisation, hidden normalisation, output multipliers or early stopping.

Compare the following against that reference at k = 0.05 on runs 0, 1 and 2.

- Late decay keeps the architecture, reducing the scheduled rate to 30% after update 40,000 and 10% after 70,000.
- Wider keeps the original schedule and changes both hidden widths to 15, another original robot sweep setting. This changes the parameter count and computation per update.

Choose the alternative with lower geometric mean noisy validation MSE at 100,000 steps across the three runs. Confirm against the reference on runs 3, 4 and 5 at k = 0.01, 0.05 and 0.1. Report every pair, geometric means as in the source plotting script, and median and 95th percentile distance summaries. k is the bound of the uniform perturbation in radians. Each dataset contains different poses. The three runs per level share their 5,000 test cases. The test data have appeared in prior experiments. This is a matched comparison on the existing benchmark, not an independent new sample of robots.

## Implementation

Fix initialisation seed 81000 + run and a common GPU draw stream (1701) because the source fixes the NumPy split but leaves Torch randomness unspecified. The accelerated implementation uses the real magnitude of the two complex factors and a sorted nearest-cutoff lookup. Verify the forward values, gradients and gradients including stability against the original PyTorch code in both modes. Re-score saved filters using the repository CPU model. Floating-point reduction order, discrete rounding near boundaries and the GPU Adam implementation can change individual trajectories. No bit-for-bit replication of historical learning curves is assumed.

The superseded 8,000-step continuous screen was interrupted. It contributes no results or model choices.

## Additional schedule check

The original and late-decay screening runs agreed on the first logged validation score but diverged before the rate was changed. A short independent replay of the first 1,001 updates did not reproduce the discrepancy. Its cause remains unresolved. Keep the original screening decision fixed. Repeat the schedule comparison at k = 0.05 on the same three screening splits by saving the filters and Adam moments at 40,000 updates and continuing the two schedules from this common state with the same remaining batches. This is a sensitivity check on noisy validation data. It adds no independent test data.

## Retrospective selection analysis

After seeing the mixed confirmation results, check whether choosing the lower validation MSE within a matched pair predicts the lower final clean error. Apply the same rule using validation at 8,000 and 80,000 steps for comparison. The fixed-width comparison remains primary. After scoring the confirmation fits, selection_check.py also examines the screening pairs. Report those separately because the screen determined which architecture advanced. The validation rule needs a prospective repeat.
