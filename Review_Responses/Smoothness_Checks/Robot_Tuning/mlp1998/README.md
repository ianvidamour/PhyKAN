# Equal-parameter MLP comparison

The original [robot MLP](../../../../Six_axis_Robot_Noised/ForwardKinematics_MLP_2L.py) uses hidden ReLUs, a linear XYZ output, Adam at 0.001 and plain coordinate MSE. Use these conventions and include all biases. Each candidate uses exactly 1,998 trainable scalars, matching the tuned PhyKAN. Varying widths and depths allows an exact count. The balanced three-hidden-layer model is the reference at the original constant rate. This is a new baseline under the budget.

Use the same stored pre-noise inputs, unscaled noisy training targets, train/validation splits (12,000 / 3,000), all 100,000 updates, replacement batches of 500, seed 81000 + run for initialisation and the identical GPU index stream seeded at 1701. MLP training is continuous. No PhyKAN penalties, discretisation or associated learning-rate drop are appropriate for this MLP. For gamma below one, apply exponential decay after update 1 and every 1,000 updates thereafter.

## Validation-only decisions

1. Screen five exact layouts on k = 0.05 and runs 0–2 at constant 0.001. Rank geometric mean final noisy validation MSE. For the leading layout also try constant 0.0005 and 0.003. At the leading rate try gamma 0.99, 0.97 and 0.95. Refine the leading rate by factors 0.6 and 1.6, then transfer the leading schedule to the runner-up layout. If this duplicates a prior setting, use 0.001 and 0.97 on the runner-up.
2. Compare the two leading configurations and reference across all three noise levels on runs 3–5. If the reference already qualifies, add the third-ranked setting. Select the shared configuration by geometric mean final noisy validation MSE before loading any clean targets.
3. Repeat on runs 6–9 at each noise level. Compare with the reference and the winning layout at constant 0.001 where distinct. If the selected schedule is already the default, use 0.99 decay as the third repeat configuration. This control was specified after screening, before choosing the winner on runs 3–5, to preserve the 102-fit budget. For deployment retain one model per noise level selected by final noisy validation among the four repeats. Report all starts in the primary comparison.
4. Match the new models by noise and run against the existing 1,998-parameter PhyKAN, using continuous readout at the final weights in both cases. Recheck the saved PhyKAN predictions and compare clean MSE and Euclidean distance errors over the same last 5,000 poses per noise dataset. The same poses and overlapping training sets recur across runs. The ratios are descriptive.

## Reproduction

Run the following from Robot_Tuning in the source repository with PyTorch, CUDA, Triton, NumPy and pandas. Reuse of existing checkpoints assumes unchanged code and seeds. For new training, use a fresh copy with the output CSV, JSON and PT files in mlp1998 omitted. Preserve the previous tune2000 directory for comparison.

```bash
python mlp1998_check.py
python mlp1998_search.py
python mlp1998_control.py
python mlp1998_score.py
```

For inference only, use predict.py beside the three exported model files with CPU PyTorch. From the study directory, pass one six-value input or a batch in the original pre-noise units.

```python
from Robot_Tuning.mlp1998.predict import predict
xyz = predict(x, noise=0.05)
```

Each noise level uses a separate fitted model. No ensemble is deployed.
