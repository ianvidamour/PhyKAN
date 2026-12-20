# Equal-parameter scaling on six-axis forward kinematics

## Design

Use the greatest multiple of three at or below each requested budget, because the robot uses three trainable quantities per filter. Each MLP includes all weights and biases. The dense PhyKAN has thresholds disabled, six pre-noise inputs, two or three hidden layers and three XYZ outputs. Each layer uses the same number of filters per edge. The MLP uses dense ReLU hidden layers and a linear output. The exact-count restriction changes the feasible layouts at each budget. See layouts.csv for every candidate.

Keep the existing inputs, unscaled noisy training labels, source splits, all 100,000 Adam updates and batches of 500 with replacement. For each run, shuffle rows 0–14,999 by the run number and use 12,000 for training and 3,000 for noisy validation. For clean scoring, take the last 5,000 true positions. Torch initialisation seed is 81000 + run and the common GPU batch stream seed is 1701. The MLP trains continuously on coordinate MSE. The PhyKAN retains the source magnitude and entropy penalty and gradient stability term, both at 0.00001. It uses 80,000 continuous updates and 20,000 discrete updates with a 0.3 rate multiplier and Adam state carried over. The primary score uses continuous readout at the final weights. The CSV also contains secondary discrete scores for PhyKAN.

## Search

For each budget and family the search script performs the following stages.

1. Compare five layouts at k = 0.05 with runs 0–2. Defaults are Adam 0.01 with gamma 0.99 for PhyKAN and constant 0.001 for the MLP. For the leading layout test rates 0.005 and 0.02 for PhyKAN or 0.0005 and 0.003 for the MLP. At the leading rate add gamma 0.98, 0.97 and 0.995 for PhyKAN or 0.99, 0.97 and 0.95 for the MLP. Decay follows update 1 and every 1,000 updates thereafter. Refine the rate by factors 0.7 and 1.4 for PhyKAN or 0.6 and 1.6 for MLP. Try the leading schedule on the runner-up layout. If this duplicates the default, try gamma 0.97 on it. This gives 13 settings × 3 starts.
2. Check the best two settings and the first layout at its default on runs 3–5 at each of k = 0.01, 0.05 and 0.10 radians. Fill any duplicate with the next ranked setting. Choose one setting by geometric mean final noisy validation MSE across nine fits and write selected.json.
3. Repeat on runs 6–9 at each k. Include the first layout at default and the selected layout at default, filling duplicates from the validation finalists. These three configurations × 12 fits complete the 102-fit search. The winner column always means the setting chosen in stage 2. The selected column identifies the best validation fit within that setting for each k. The primary comparison includes all four repeats, independent of export selection.

The benchmark has been used before and the 5,000 test poses per dataset are common to all starts. The datasets contain different poses across noise levels. Equal active parameters, searches and updates do not imply equal compute, latency or physical cost.

## Reproduction

From Robot_Tuning in the source repository with the original data and lookup tables, run these scripts with the same environment as the earlier studies (PyTorch with CUDA and Triton, NumPy and pandas). Training groups with completed weights and logs are reused. Use clean output directories to start over. The aggregate script also reads the earlier mlp1998/test.csv comparison.

```bash
python scaling_check.py
python scaling_search.py
python scaling_score.py
python scaling_summary.py
```

A single training search can be requested with e.g. `python scaling_search.py 10000_mlp`. Score both families at a given size with `python scaling_score.py 10000`. The same-state CPU checks cover each saved endpoint. The individual model files store only inference weights and metadata. Each noise-specific export represents one network. They are not a single ensemble.

For CPU inference, use the following from Smoothness_Checks. Inputs are six pre-noise values in the original stored units. The PhyKAN needs the original Six_axis_Robot_Noised class and both lookup tables. The MLP only needs the loader, PyTorch and NumPy.

```python
from Robot_Tuning.scaling.predict import predict
xyz = predict(x, budget=10000, family='phykan', noise=0.05)
xyz_mlp = predict(x, budget=10000, family='mlp', noise=0.05)
```
