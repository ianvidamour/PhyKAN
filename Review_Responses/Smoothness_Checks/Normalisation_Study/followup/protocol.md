# When does hidden normalisation help?

Plan fixed before examining seeds 500–519. These 20 synthetic 5D Fourier targets are independent of the earlier screens. We use the interaction study's additive component and product mixture, unit cube, missing upper quadrant of coordinates 1 and 2, 256 training, 512 validation and 1,024 clean test points per region. The same seed determines phase, design, standard Gaussian noise and one start per layout. Noise is scaled to 0, 0.05 or 0.20 of the full-domain target SD, independently for training and validation. The interaction variance shares are 0, 5%, 10% and 25% on coordinates 1 and 2, plus 25% on coordinates 3 and 4. Conditions reuse seeds.

Use 2:5/10 (210 parameters), 2:10/20 and 4:5/10 (420 each). Compare the original with hidden normalisation on direct inputs within each layout. Include the supplied input sigmoid plus hidden normalisation for 4:5/10 as a secondary check. Total 2,100 fits. Reuse the interaction training loop and validation checkpoint selection. Full-batch Adam, scalar learning rate 0.01, 500, 1000, 2000, 4000, 6000 and 8000 steps. Statistics are per node and per fit, frozen from training for evaluation. No tuning of scale, architecture or learning rate on these targets.

## Decision and uncertainty

The primary contrast is 4:5/10, clean, 25% on the first pair, missing-quadrant MSE. Use the paired geometric mean original / hidden across seeds and a pointwise 95% percentile bootstrap interval. Values above 1 favour hidden normalisation. Count wins and report both absolute medians. Use 20,000 resamples with seed 557, reusing each target block across all settings.

For the 45 direct-input contrasts also compute simultaneous 95% bands by the bootstrap 95th percentile of the maximum absolute centred mean log-ratio error standardised by each contrast's original standard error. Classify a benefit or penalty only when the band excludes 1. Unresolved is not equivalent. Secondary analyses are descriptive. Compare changes in log ratios across architectures at the primary condition using paired seeds, check clean in-support MSE, examine the supplied method at four nodes and compare the final checkpoint with validation selection. No continuous threshold is inferred between grid points.

## Deployment check

For each layout and target choose between original and hidden by the lower validation loss across all twelve checkpoints (original wins ties). Compare this rule with each fixed method on clean missing-quadrant MSE. Average log losses equally over the 15 conditions within seed before resampling the 20 seeds. Test errors never select a model. This weighting describes this experiment only. It does not assume independent replicates across conditions or identify a mechanism.
