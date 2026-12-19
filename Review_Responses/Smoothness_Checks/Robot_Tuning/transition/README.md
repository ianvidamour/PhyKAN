# A gradual switch to discrete PhyKAN filters

## Fixed comparison

Use the [previous rate study](../switch/README.md) at 0.3× the scheduled learning rate in all three arms and the archived sensitivity comparison. Restore its filters, Adam moments, step count and remaining sampled batch sequence after update 80,000. Retain the unmodified task and 100,000-update budget. Widths 12 and 15, noise bounds 0.01, 0.05 and 0.1 radians, and runs 6–9 give 24 matched states. The test sets have been used previously.

- Abrupt is a fresh 0.3× branch through the same interpolation code at weight one with fully discrete training for 20,000 updates.
- Ramp linearly interpolates each physical gain and cutoff between its current continuous value and the value obtained by the original rounding or lookup. At discrete-phase update j from 1 to 20,000 the weight on the discrete setting is min(1, (j − 0.5) / 10,000). This midpoint convention gives exactly 15,000 summed weights. Use the identity straight-through gradient through the interpolation. The last 10,000 updates are fully discrete.
- Delayed uses continuous filters for 5,000 more updates and then fully discrete filters for 15,000. Its sum of interpolation weights matches the ramp. This match is unweighted. Exponential decay means the learning-rate-weighted sums differ slightly. The network response is nonlinear in these parameters.

The primary comparison is the ratio of final continuous-readout clean test MSE for ramp versus abrupt. Compare ramp to delayed to assess whether the gradual transition itself helps. Also report delayed versus abrupt, discrete readout results, upper-tail Euclidean error and behaviour at the switch. Never evaluate a blended model at inference. Use geometric means of paired ratios and counts of improvements, with no test-driven checkpoint selection. Shared poses and overlapping splits make the observations dependent.

## Amendment during replay validation

Initially the archived 0.3× runs were to serve as the control. In the width-12, k = 0.01 replay all four validation scores matched through update 80,030 but two differed by 80,100. Endpoint equivalence on a batch does not imply identical trajectories. Before evaluating any new clean test scores, add a complete abrupt arm with the same interpolation code as both alternatives. Use this for the main comparison and report the original archived control separately. This amendment followed inspection of the first group’s noisy validation results. The exact source of the divergence remains unresolved.

## Reproduction

From Robot_Tuning in the original repository, retain the switch study branch.pt, 0.3.csv and 0.3.pt files for each width and noise. Run the following with the original data, CUDA PyTorch and Triton available.

```bash
python transition_check.py
python transition_train.py
python transition_replay.py
python transition_control.py
python transition_score.py
```

The endpoint check uses a batch of 500 from each run at the lowest noise level. The optional replay retrains the abrupt control at width 12 and k = 0.01 for comparison with the archive. The control script completes the remaining abrupt runs. The scoring script checks archived test scores against switch/scores.csv. The training script skips completed outputs. For fresh training use a clean output directory. Scoring restores weights and calculates validation and clean test metrics with the original CPU PhyKAN. The notebook reads saved CSVs without needing CUDA.
