# Discrete-phase learning rate

## Design fixed before test scoring

Repeat the [original task and protocol](../protocol.md) on run numbers 6, 7, 8 and 9. These are new split and initialisation seeds, using the same underlying poses and reserved test rows as earlier work. Within each combination of width (12, 15) and angular noise bound (0.01, 0.05, 0.1 radians), run the original continuous phase once. The prior filters alone cannot restore Adam. Save the new filters, Adam state and a digest of the entire subsequent sequence of minibatch indices. Reload from disk for every continuation, including the control. All 96 final models receive 100,000 updates each, sharing their first 80,000 within 24 matched sets.

Multiply the scheduled rate by 1, 0.3, 0.1 or 0.03 starting at update 80,001. Preserve exponential decay and the original 20,000 discrete updates. The multiplier is the only intervention. There is no early stopping, change to the input or target representation, normalisation or additional penalty.

Select one multiplier by the lowest geometric mean continuous-readout validation MSE across all 24 final fits per setting. Save this choice before reading true coordinates. The primary contrast is its final continuous-readout MSE against the 1× control on the same 5,000 clean test poses per dataset. Report geometric means of paired ratios and counts of improvements. Repeat for discrete readout as a diagnostic, keeping the same choice. Compare to the 80,000-update state in each mode. The first-update jump uses noisy validation only. The 80,000-update state is a diagnostic reference and is never a candidate.

Also check the previous validation-based width rule on the 12 new pairs at 1×, then describe its performance under the chosen rate. Do not select by test scores. The fixed test sets, related widths and overlapping splits limit independence. No confidence interval based on treating fits as independent is justified.

## Reproduction

From Robot_Tuning, run `python switch_train.py` on a CUDA device, then `python switch_score.py` on CPU. The trainer reuses the checked GPU implementation. It skips a stage if both the corresponding CSV and weights already exist. Use an empty output directory for a fresh experiment. Preserve the original robot data and lookup files. The scoring script verifies branch equality, rates and step counts before selection and restores saved filters in the repository model. The notebook reads the resulting CSVs. In the score file factor 0 denotes the unmodified 80,000-update checkpoint, never a zero learning rate.

## Numerical replay

After training, run `python switch_verify.py` and `python switch_trace.py` from Robot_Tuning with CUDA available to regenerate the original indices. The first script restores Adam moments in the source CPU trainer and checks the first ten updates for run 6 at k = 0.01. The second records discrete filter-choice differences for the width-15 control before each update and checks eager GPU training against the captured run. A single rounded gain differed before update 80,003 and more choices diverged afterwards. The CPU and GPU trajectories are numerically sensitive. Use the CPU rescores of the saved weights to verify scoring independently of training reproducibility.
