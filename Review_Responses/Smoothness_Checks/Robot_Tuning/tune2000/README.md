# Six-axis forward kinematics under 2,000 parameters

## Fixed experiment

Use the original six inputs, noisy training XYZ labels and clean XYZ test labels, no input sigmoid or target rescaling. Use all 100,000 updates, batch size 500 sampled with replacement, both penalties at 0.00001. Adam decays by gamma after update 1 and every 1,000 updates thereafter. From update 80,001 multiply the scheduled learning rate by 0.3 and use discrete training with Adam state retained. The primary endpoint is continuous-readout coordinate MSE at the final weights. Measure discrete readout separately.

A gain and two cutoffs per filter make 1,998 the largest multiple of three below 2,000. Count active filter values using model.filter_params. Thresholds are inactive. The budget applies to one deployed model, excluding Adam state and fixed lookup tables.

## Search plan

1. Screen five allocations at k = 0.05 using runs 0–2. Reference is [6,6,8,3] with six filters. Include [6,12,3] with six, [6,9,9,3] with four, [6,12,10,3] and [6,9,14,3] with three. Use Adam at 0.01 and gamma 0.99.
2. Rank by geometric mean final noisy validation MSE. Vary initial learning rate on the leading architecture, then vary gamma at the best rate. Refine the rate at the best gamma and check transfer to the runner-up layout. Retain the incumbent at each step.
3. Compare the best two distinct configurations from the screen and the reference on runs 3–5 at k = 0.01, 0.05 and 0.1. Select the final configuration by geometric mean noisy validation MSE across these nine cases. Confirm on runs 6–9 at all three levels against the reference. Keep these validation and test sets distinct from model selection. All runs reuse the repository test poses. These are independent starts with overlapping training sets, not independent test datasets.
4. Score final weights using the repository CPU implementation. For each noise level export one tuned model using the lowest final continuous validation MSE among the four confirmation fits. Report the configuration comparison across all starts separately. No ensembling, checkpoint selection or tuning on clean targets.

The implementation uses the checked batched GPU trainer and fused Adam. The original constructor hard-codes gamma at 0.99. The study explicitly sets the PyTorch scheduler in the model factory and computes the same rates for GPU replay. Filter rounding can amplify numerical differences across devices. Run the scripts in Robot_Tuning, with original robot data and the CUDA dependencies installed. Use a fresh output directory for new runs.

## Execution

Run the following from Robot_Tuning. The search script also runs the initial screen if its outputs are absent. Previously completed groups with the same identifiers are reused. Use a separate empty output directory when changing the implementation.

```bash
python tune2000_check.py
python tune2000_search.py
python tune2000_control.py
python tune2000_score.py
```

The initial rates are 0.005, 0.01 and 0.02. Try gamma 0.97, 0.98, 0.99 and 0.995 at the leading rate. Test 0.7 and 1.4 times the leading rate at the selected gamma and transfer the best schedule to the second-ranked architecture. The extra control repeats the selected architecture at 0.01 and 0.99 on the same final runs. This control was added during the rate search before selecting finalists. The reference, this control and the tuned model all have the same 0.3 discrete multiplier. Each run uses seed 81000 + run for initialisation and the common CUDA batch index stream seeded at 1701.

The final model files contain unbatched CPU tensors for one fit each and their architectural settings. Inference needs the repository class and lookup tables, NumPy and PyTorch. No GPU or Triton is needed. From the Smoothness_Checks directory, use the original six pre-noise inputs in repository units.

```python
from Robot_Tuning.tune2000.predict import predict
xyz = predict(x, noise=0.05, discrete=False)
```

Use the noise setting that matches the problem. Each file represents a separate model trained on its own dataset. The files are inference snapshots and contain no Adam moments.
