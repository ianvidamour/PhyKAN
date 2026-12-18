# Transfer study

This plan precedes the new fits. Keep the refined summary and its old experiments unchanged.

1. Synthetic screen. On seeds 600–611, reuse the 5D interaction study's additive, 10% and 25% first-pair functions with 0% and 20% noise. Compare 2:5/10 and 4:5/10 at Adam 0.01 for 8,000 steps. Try direct hidden sums and per-node normalisation at γ = 0.197081…, 0.5 and 1.0. All use direct inputs, multiplier 1. Select each checkpoint by noisy in-support validation. Compare validation selection over all four options against raw and the original γ on clean missing quadrants. Use paired geometric ratios and descriptive pointwise 95% seed bootstrap intervals. Check how often the training hidden sums go outside the original half-slope region. Larger γ relaxes the original bound.
2. Robot forward kinematics. Use k=0.1 with runs 0–4, the repository split, noisy labels for training and validation and true coordinates for testing. Standardise each output using training labels alone. Start with widths 2, 4, 8 and six filters per edge, direct inputs, the four hidden treatments, multiplier 1 and Adam 0.01. Refine the validation winner per split over output multipliers 1, 2, 4 then Adam rates 0.003, 0.01, 0.03. Also check a second hidden layer at the winning width. Compare to fixed width 4 raw and the raw model at the selected first-stage width. Recalibrate on training only. Use matched batches of 500 with replacement and a short 4,000-update continuous-filter budget. Select on noisy validation MSE in physical coordinates. Report test coordinate MSE and median and 95th percentile Euclidean error. This tests a tuning procedure under a common budget, not the historical 100,000-step discrete hardware run.
Score each application using its own metric. Report variability across starts or training runs. No pooling across tasks. Hardware and new RL training are outside these checks.

> Reproducing the PV follow-up scripts from scratch also requires the local `PV_Seed_Diagnostics`, `PV_Local_LR_Sweep` and `PV_Local_LR_Heatmap` experiment outputs under `../PV_equal_penalty/`. This study includes its derived PV tables, not those upstream training archives.

## Secondary PV check added after reviewing the archive

The PV diagnostic report already examined the training seeds. Use fresh simulator draws (seed 202702, 1,024 starts, same curve pool) to re-evaluate both rates on training seeds 3–5. Keep episode 2,000 as the endpoint and test a separate rule selecting a checkpoint by archived 256-draw power from episodes 250–2,000 on the 50-episode grid. This checks dependence on starts and checkpoint choice. It cannot provide independent confirmation across training seeds or unseen curves.

## Exploratory lower scales

The planned validation screen never chose γ = 0.5 or 1. Add 0.05 and 0.1 on the same 12 targets, keeping the planned analysis separate. These are post hoc comparisons on reused data.

## Robot search limits

After examining the planned comparison, check unnormalised two-hidden-layer models at widths 8 and 12, scale 1 and Adam 0.01 to 8,000 updates. Report noisy validation only. Do not change the chosen recipe or rescore on test.

## Expanded PV and robot transfer checks

Restrict control analysis to PV. Use the completed six-filter, critic-action-scaled local search. Verify the rate choice from the nine pairs at width 20 (seeds 0–2). At those rates select width on primary-bank means across seeds 10–14, also selecting the smallest width within one percentage point of the highest mean. Evaluate seeds 15–19 using the same 512 fresh simulator draws (seed 202704) at every width, preserving the simulator curve pool. Compare with widths 2 and 20. This is a replay using an existing archive, not a blind prospective study.

On the k=0.05 robot data repeat the repository split for runs 0–4. Test the validation-only follow-up's two-layer widths 8 and 12 with six filters per edge, raw and γ≈0.197 at both widths, scale 1 and Adam 0.01, up to 8,000 steps. Compare against the width-four, one-layer raw model trained up to 8,000 steps and a fixed two-layer width-eight raw candidate. Also compare at fixed width 12. Select each checkpoint and the transfer winner solely by noisy validation. Do not use test labels to refine choices. Treat this as transfer across measurement noise and data draws from the same generator.

## PV checkpoint rescue

The selected six-filter width 20 transferred poorly to seeds 15–19. With that width and those same trained actors locked, inspect episodes 100–2,000 in steps of 100 on 256 new draws (202705). Compare validation-selected versus final snapshots on a separate 1,024 draws (202706). This exploratory check tests checkpoint choice conditional on those existing training runs.
