# CartPole: summary

![Three repeats pooled](../../figures/figure_pooled/outputs/figure_pooled.png)

**Result.** With 19 parameters, PhyKAN gives the most reliable controller once it is trained enough. From 150k training steps on it comes first. At 250k and 300k, 99% of PhyKAN networks (1334 and 1335 of 1350) hold the pole for the full 100 s from all 100 starts.

**Significance.** PhyKAN is significantly better than all three SiLU setups at 150k, 250k and 300k (p < 0.01, < 0.01 and 0.02), and better than SiLU fixed 1 at 200k (p < 0.01). At 50k and 100k, SiLU with batch normalisation is ahead, but at those budgets no setup is yet a reliable controller.

**How.** Each setup gets its own learning rate, picked fairly at each budget with 25 networks per rate. Then 450 new networks are trained at that rate and tested. There are six training budgets, from 50k to 300k steps, and each budget is compared on its own. For each setup and budget, each repeat has 450 final networks. The whole procedure was run three times with new seeds, all drawn from one root number, so each point in the figure is 1350 final networks (3 × 450). The networks used to pick the rate are never used in the comparison. The three repeats agree with one another and with the earlier version of the method.

**Statistics.** Fisher's exact test on the no-drop counts within each repeat, combined over the three repeats (exact Cochran–Mantel–Haenszel test), with Holm over the 3 comparisons within each budget.

Full report: `REPORT_450.md`. Method: `cartpole/METHODOLOGY.md`.
