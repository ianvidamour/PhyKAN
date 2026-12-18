# Generalisation study

The clearest advantage occurs when predicting new combinations of coordinates of a smooth additive Fourier function. A dense MLP can narrow the gap using weight decay. A coordinate-wise MLP closes most of the gap with noisy training labels. This is evidence that matching the structure of the target matters. The data do not establish a general ranking across functions.

## Confirmation

The comparison fixes 210 trainable parameters, one hidden layer and 256 training samples. The PhyKAN has one node and 10/20 filters, chosen from previous results. Each dense MLP has 30 hidden units. We use full-batch Adam at 0.01, no penalties, float32 CUDA and the project's existing continuous filter model. At each of 500, 1,000, 2,000, 4,000, 6,000 and 8,000 updates, we measure validation MSE. Each fit uses an independent in-support validation design of 512 points shared between models and corrupted at the training noise level. Select the checkpoint and, for dense MLPs, the activation (sigmoid, SiLU or ReLU) by this criterion alone. All test scores are against the clean function. No test metric enters selection.

The 20 fresh target seeds 100–119 each determine a separate phase draw, design and noise realisation via separate seed ranges. All models see the same data and each repeats with three initialisations. Each clean/noisy pair starts at the same weights. The target is the [5D unit-variance additive Fourier sum](../Fourier_ND.py) with 100 harmonics per coordinate and α = 4. Noise SD is relative to the full-cube target SD. 1,024 points are used per evaluation region. The unit cube is the known physical domain and input encoding is unchanged.

* **Unseen combinations** exclude the upper quadrant of the first two coordinates, x₁ ≥ 0.5 and x₂ ≥ 0.5. Both coordinate ranges appear separately during training. The in-support result below uses this training design.
* **Interior gap** removes 0.4 ≤ x₁ < 0.6. Other coordinates cover the unit interval.
* **Extrapolation** trains with x₁ in [0.1, 0.9) and evaluates to either side. The left and right tests share the other four coordinates. The four distance bands on each side have width 0.025, numbered from the training boundary outward.

The three splits train separate models. Unlike the pilot, the quadrant test has no simultaneous restriction to the central cube. This isolates the two changes in support. The test concerns extrapolation beyond training support within the known domain, not continuation to arbitrary distances.

| Region | Clean MLP / PhyKAN MSE [95% interval] | 20% noise MLP / PhyKAN MSE [95% interval] | PhyKAN wins at 20% |
|---|---:|---:|---:|
| In support | 6.74 [5.66, 8.15] | 4.32 [3.77, 4.88] | 20/20 |
| Missing quadrant | 24.25 [18.36, 32.27] | 13.30 [9.93, 17.51] | 20/20 |
| Interior gap | 7.04 [5.29, 9.26] | 2.75 [2.20, 3.46] | 20/20 |
| Left boundary | 4.76 [3.38, 6.76] | 8.26 [5.16, 12.96] | 20/20 |
| Right boundary | 7.68 [5.42, 10.75] | 5.43 [3.63, 7.93] | 18/20 |

Average the paired log MSE ratios over initialisations within each target, then across targets and exponentiate. A target win means that its average log ratio is positive. Intervals use 10,000 bootstrap resamples of the 20 target blocks with seed 774. They describe variation over the sampled functions and associated designs, conditional on the chosen protocol. They are pointwise without multiplicity correction. The noisy missing quadrant was the primary comparison. The medians in the tables and right panel pool individual fits and are distinct from the paired geometric estimates.

![Paired comparison and structural controls](generalisation.png)

## Why this matters for overfitting

In the primary designs, compare changes in train predictions between fits with noisy and clean labels. Project the change onto the actual added noise vector, dividing by its squared norm. A value of one indicates a change with the full noise component in that direction. This statistic can exceed one or be negative and is not a variance fraction.

At step 8,000, median coefficients are 0.129 for PhyKAN, 0.595 for sigmoid, 0.416 for SiLU and 0.435 for ReLU. The coordinate-wise sigmoid network scores 0.121. The [endpoint scores](endpoint.csv) include the corresponding clean errors. For example, dense sigmoid fits the noisy labels more closely than PhyKAN (0.0157 versus 0.0341), yet produces much greater clean error on the same training points (0.0233 versus 0.00494). Low projection alone could indicate underfitting. Here PhyKAN also predicts clean unseen targets more accurately.

[Additional controls](controls_summary.csv) use the same primary data, so they are follow-ups on those targets. Allowing the dense MLP to choose between Adam weight decay 0 and 0.0001 using validation MSE reduces the noisy missing-quadrant ratio to 6.63. Giving each coordinate its own width-14 sigmoid MLP and summing the outputs uses exactly 210 parameters. This reduces the noisy ratio to 1.09 [0.99, 1.20] and the clean ratio to 2.45 [2.06, 2.87]. There is little evidence here for an advantage under noise over this structured alternative. Intervals spanning one do not establish equivalence.

## Reproduction and checks

Use the project's Python environment with a CUDA-compatible PyTorch installation. Run from this directory. Training reuses existing files by name. Use a fresh sibling folder containing copies of the Python files to change settings or repeat training from scratch.

```bash
python study.py
python structural_control.py
python controls.py
python capacity.py
python verify.py
python analyse.py primary edge gap
python report.py
```

Training uses vectorised independent model states with summed per-model mean losses, fused Adam and CUDA graph replay. Each batch checks three updates of its first member against an unbatched model and verifies the final optimiser step. Seeds, initialisation indices and checkpoints are in each CSV. Each adjacent NumPy file contains predictions on training points in checkpoint, batch and sample order. Flattening the first two axes gives CSV row order. Timing includes setup, validation and device sharing. It should not be used for speed comparisons. The verification script reconstructs the primary train labels and clean errors from saved predictions and checks split support. Analysis verifies the four distance bands reproduce each boundary score.

## Exploratory results and limits

The [screen results](screen_summary.csv) use seeds 200–207 with one initialisation per function. The common reference uses the same 5D missing quadrant, 256 training points, α = 4 and 210 parameters. Each screen changes the indicated factor. Variants share data and are not independent replications. Across this folder there are 3,504 fits including repeated diagnostic runs, each with six checkpoints. The pilot is separate.

### Architecture and learning

[Layout medians](layouts_summary.csv) come from validation-selected checkpoints for each layout. Widths before a colon specify multiple nodes. Otherwise each hidden layer has width one. A single 14 means no hidden layer. Filter counts follow the colon, separated by slashes. MLP suffixes give widths. All models here have 210 parameters except width [11,11] MLPs with 209. We also compared all ten PhyKAN layouts against the nine dense MLP layouts using validation scores to choose within each family. PhyKAN won on 8/8 targets at both noise levels. The geometric ratios were 53.2 clean and 13.5 noisy. These are exploratory estimates from a small sample and unequal numbers of candidates.

| PhyKAN | Clean missing MSE | Noisy missing MSE | Clean output saturation at step 8,000 |
|---|---:|---:|---:|
| 8/30 | 0.000305 | 0.00864 | 10% |
| 10/20 | 0.000458 | 0.00867 | 18% |
| 12/10 | 0.001223 | 0.00964 | 65% |
| Two nodes, 4/15 | 0.000531 | 0.01368 | Unmeasured |
| Two layers, 10/10/10 | 0.000710 | 0.00902 | 42% |

[Layer diagnostics](diagnostics_summary.csv) record the fraction of raw gain and cutoff parameters whose sigmoid transform falls below 0.01 or above 0.99, before the gain is mapped to signed values. Near these limits the transform has a small derivative. The median fraction of extreme first hidden activations was zero. The proportion of first-layer filter pairs on each edge with absolute response correlation above 0.99 was roughly 5–6% on clean data. The most conspicuous issue is output parameter saturation in 12/10. Saturation could also be a consequence of fitting with fewer filters. The 8/30 layout has greater endpoint gradient fluctuations under noise, so keep 10/20 as the confirmation baseline. Neither a tenfold learning-rate reduction at step 4,000 nor weight decay 0.0001 improved the reference PhyKAN median missing-quadrant error here.

### Scope of the advantage

* Under the same missing-quadrant test the 10/20 advantage over dense MLPs persisted at α = 2 (9.48× clean, 13.92× noisy), at 5% noise (24.24×) and with 1,280 training points (14.31× clean, 18.82× noisy). The earlier clean in-sample ranking therefore cannot predict performance in an unobserved region.
* With 5/10, 10/20, 18/36 and 40/80 filters the budgets are 105, 210, 378 and 840. Under noise, median missing MSE was 0.01118, 0.00867, 0.00837 and 0.00861. Diminishing gains above 210 make it a useful starting budget.
* Using the interior gap across 1D, 2D, 3D, 5D and 8D, the noisy ratios were 0.63, 1.06, 1.96, 3.12 and 25.32. The 2D MLP has 208 parameters and the other models have 210. Filter allocation and MLP width change with dimension. At 8D the dense MLP has a large absolute error (median 0.273 versus 0.00945). This is evidence about a constrained budget and fixed data count. It cannot isolate the effect of dimension itself.
* For an additive target A and standardised coordinate functions gᵢ, use √(1−ρ) A + √ρ gᵢgⱼ. At ρ = 0.25 on coordinates 1 and 2 both models struggled in the missing quadrant. On coordinates 3 and 4 the dense MLP won 8/8 clean trials (ratio 0.157). At ρ = 1 on the first pair PhyKAN won only 5/8 and median errors were high. The advantage does not extend consistently to interactions.
* The two non-periodic functions use centred, unit-variance sums of exp(−3xᵢ) and exp(−3 mean(x)). Each has eight designs and initialisations for one fixed function. The additive exponential favoured the dense MLP on clean labels and PhyKAN under noise. The additive MLP beat PhyKAN on both. The coupled exponential favoured the dense MLP in all eight cases at both noise levels.

The most useful next comparison is a controlled interaction sweep between ρ = 0 and 0.25, with 8/30, 10/20, a wider PhyKAN, dense and additive MLPs. Hold the function, input design and initialisation draws independently repeatable. The present study does not estimate an interaction threshold, compare alternative optimisers at equal compute, or cover the full factorial grid.
