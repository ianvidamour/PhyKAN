# CartPole: summary

![Six repeats pooled](../../../figures/figure_pooled/outputs/figure_pooled_6.png)

**Result.** With 19 parameters, PhyKAN gives the most reliable controller once it is trained enough. From 150k training steps on it comes first at every budget. At 250k and 300k, 98.0% and 98.7% of PhyKAN networks hold the pole for the full 100 s from all 100 starts, against 93–95% for the SiLU setups.

**Significance.** PhyKAN is significantly better than all three SiLU setups at 150k, 250k and 300k (p < 0.01 for every comparison), and better than SiLU none and SiLU fixed 1 at 200k (p < 0.01). At 200k it is also ahead of SiLU with batch normalisation, without significance (p = 0.056). At 100k SiLU with batch normalisation is ahead; at 50k the differences are at the edge of significance in both directions. At those small budgets no setup is yet a reliable controller.

**ReLU.** The same study with ReLU (none, fixed 1, batch normalisation; six repeats, same seeds) is a clear result: PhyKAN is significantly better than all three ReLU setups at every budget, from 50k on (every Holm p below 10⁻⁸), and ahead of each in every repeat. The best ReLU setup, fixed scale 1, reaches 87–91% from 150k on, against 95–99% for PhyKAN.

**How.** Each setup gets its own learning rate at each budget: the rate with the most networks, out of 25, that never drop the pole. Then 450 new networks are trained at that rate and tested. There are six training budgets, from 50k to 300k steps, and each budget is compared on its own. The whole procedure was run six times with new seeds, all drawn from one root number, so each point in the figure is 2700 final networks (6 × 450). The networks used to pick the rate are never used in the comparison.

**Statistics.** Fisher's exact test on the no-drop counts within each repeat, combined over the six repeats (exact Cochran–Mantel–Haenszel test), with Holm over the 3 comparisons within each budget, separately for SiLU and for ReLU (two questions). The conclusions do not depend on the details of how the rate is picked: they are the same with the earlier criterion (mean score) and with another tie-break parameter.

Full report: `REPORT.md`. Method: `cartpole/METHODOLOGY.md`.
