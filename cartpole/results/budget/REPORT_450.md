# CartPole: PhyKAN against SiLU at fixed training budgets

![Six repeats pooled: the method (a) and no-drop networks per training budget (b)](../../figures/figure_pooled/outputs/figure_pooled_6.png)

## Result

From 150k steps on, PhyKAN comes first at every budget. At 250k and 300k, 98.0% and 98.7% of PhyKAN networks hold the pole for the full 100 s from every one of the 100 starts, against 93–95% for the SiLU setups. PhyKAN levels off by 250k, so a larger budget would not change the picture.

At 150k, 250k and 300k PhyKAN is significantly better than all three SiLU setups (Holm p < 0.01 for every comparison). At 200k it is significantly better than SiLU none and SiLU fixed 1, and ahead of SiLU with batch normalisation without significance (p = 0.056). At 100k SiLU with batch normalisation is significantly ahead. At 50k the differences are at the edge of significance in both directions (PhyKAN ahead of SiLU none, SiLU with batch normalisation ahead of PhyKAN, both p = 0.04998). At these small budgets no setup is yet a reliable controller.

All networks have 19 trainable parameters (23 for SiLU with batch normalisation, whose normalisation adds four).

## The method

For each setup and each training budget, we first pick the learning rate. We train 25 new networks at each of six rates (0.0003 to 0.1, with 0.3 added if 0.1 wins), each for exactly the budget, and test each network from the same 100 starts for 50 s. A network's score is 0.9 to the power of its number of drops, so a controller is rewarded for never dropping, not for mostly working. The rate with the highest mean score over its 25 networks wins; an exact tie goes to the smaller rate.

We then train 450 new networks at the chosen rate and test each from 100 starts for 100 s (1000 steps). A network with no drop holds the pole for the full 100 s from all 100 starts. The networks used to pick the rate are never used again.

This whole procedure is one repeat. We ran it six times. Each repeat has its own networks and its own test starts, and picks its own rates. There are six training budgets, from 50k to 300k steps, and each budget is compared on its own. For each setup and budget, each repeat has 450 final networks, so each point in the figure is 2700 final networks (6 × 450).

**Seeds.** Every random number comes from one root number through numpy's SeedSequence. Each network has an address (repeat, budget, picking or final, rate, network number), and from the root and the address it gets its own six seeds: the starts, the actor, the critic, the exploration noise, the minibatch order and the warmup. The six repeats are six addresses under the root. Setups share addresses, so the comparisons are paired.

**Statistics.** At each budget we compare PhyKAN with each SiLU setup on the number of networks with no drop. Within each repeat this is Fisher's exact test. We combine the six repeats exactly (the exact Cochran–Mantel–Haenszel test, which is Fisher's test within each repeat combined over the repeats). When several tests are made, some come out significant by chance, so the p-values are corrected for the number of tests (Holm correction). Each budget is its own system, trained for a different length with its own chosen rates, so the correction counts the 3 comparisons within each budget. An earlier version of this analysis counted all 18 comparisons (3 × 6 budgets) together, which was the wrong number and has been corrected.

Full detail: `cartpole/METHODOLOGY.md`.

## No-drop networks, six repeats pooled (of 2700)

| Setup | 50k | 100k | 150k | 200k | 250k | 300k |
|---|---|---|---|---|---|---|
| PhyKAN fixed | 2226 (82.4%) | 2437 (90.3%) | 2557 (94.7%) | 2602 (96.4%) | 2647 (98.0%) | 2665 (98.7%) |
| SiLU none | 2158 (79.9%) | 2394 (88.7%) | 2478 (91.8%) | 2541 (94.1%) | 2558 (94.7%) | 2572 (95.3%) |
| SiLU fixed 1 | 2196 (81.3%) | 2405 (89.1%) | 2429 (90.0%) | 2522 (93.4%) | 2508 (92.9%) | 2559 (94.8%) |
| SiLU BN | 2292 (84.9%) | 2526 (93.6%) | 2481 (91.9%) | 2573 (95.3%) | 2522 (93.4%) | 2575 (95.4%) |

## Holm p-values, PhyKAN against each SiLU setup

Exact Cochran–Mantel–Haenszel test on the no-drop counts, two-sided, Holm over 3 within each budget. Bold: below 0.05.

| Budget | vs SiLU none | vs SiLU fixed 1 | vs SiLU BN |
|---|---|---|---|
| 50k | **0.04998** | 0.31 | **0.04998** (SiLU ahead) |
| 100k | 0.12 | 0.17 | **< 0.0001** (SiLU ahead) |
| 150k | **< 0.0001** | **< 0.0001** | **< 0.0001** |
| 200k | **< 0.01** | **< 0.0001** | 0.06 |
| 250k | **< 0.0001** | **< 0.0001** | **< 0.0001** |
| 300k | **< 0.0001** | **< 0.0001** | **< 0.0001** |

## No-drop networks in each repeat (of 450), repeats 1 to 6

| Setup | 50k | 100k | 150k | 200k | 250k | 300k |
|---|---|---|---|---|---|---|
| PhyKAN fixed | 366, 353, 377, 373, 386, 371 | 395, 407, 418, 405, 405, 407 | 430, 428, 441, 393, 439, 426 | 424, 440, 442, 421, 443, 432 | 446, 441, 447, 438, 444, 431 | 446, 444, 445, 447, 442, 441 |
| SiLU none | 370, 372, 377, 297, 370, 372 | 387, 415, 403, 399, 410, 380 | 423, 414, 415, 395, 432, 399 | 429, 428, 435, 427, 419, 403 | 436, 438, 426, 418, 411, 429 | 436, 432, 429, 437, 442, 396 |
| SiLU fixed 1 | 371, 375, 375, 358, 364, 353 | 401, 400, 410, 403, 404, 387 | 412, 425, 420, 394, 410, 368 | 417, 416, 411, 417, 432, 429 | 421, 425, 419, 409, 425, 409 | 432, 430, 424, 435, 426, 412 |
| SiLU BN | 390, 396, 366, 386, 389, 365 | 423, 427, 425, 418, 416, 417 | 418, 412, 432, 417, 417, 385 | 443, 432, 434, 421, 427, 416 | 430, 424, 435, 407, 410, 416 | 440, 442, 436, 434, 428, 395 |

## Chosen learning rates over the six repeats (number of repeats in brackets)

| Setup | 50k | 100k | 150k | 200k | 250k | 300k |
|---|---|---|---|---|---|---|
| PhyKAN fixed | 0.01 (5), 0.003 (1) | 0.003 (6) | 0.003 (5), 0.01 (1) | 0.003 (4), 0.001 (2) | 0.003 (5), 0.001 (1) | 0.003 (5), 0.001 (1) |
| SiLU none | 0.1 (5), 0.03 (1) | 0.03 (3), 0.1 (3) | 0.1 (4), 0.03 (2) | 0.03 (4), 0.1 (2) | 0.03 (4), 0.01 (1), 0.1 (1) | 0.01 (3), 0.03 (2), 0.1 (1) |
| SiLU fixed 1 | 0.03 (4), 0.01 (2) | 0.01 (4), 0.03 (2) | 0.03 (3), 0.01 (2), 0.003 (1) | 0.01 (3), 0.03 (2), 0.003 (1) | 0.003 (5), 0.01 (1) | 0.01 (3), 0.003 (3) |
| SiLU BN | 0.01 (4), 0.03 (2) | 0.01 (6) | 0.003 (3), 0.01 (2), 0.03 (1) | 0.01 (5), 0.003 (1) | 0.003 (4), 0.03 (1), 0.01 (1) | 0.003 (3), 0.01 (2), 0.03 (1) |

From 100k on, PhyKAN picks 0.003 in 25 of the 30 cases. Where a setup picks different rates in different repeats, the rates scored almost the same in its picking.

## The same networks from new test starts

The 450 final networks per point of repeat 1, with their stored weights, were tested again from 100 new starting positions (`cartpole/checks/new_test_starts.py`, `new_test_starts.json`). The picture is the same. At 250k PhyKAN is significantly ahead of all three SiLU setups, and at 150k and 300k of SiLU fixed 1. The original starts did not flatter PhyKAN.

## The other three setups (repeat 1, 50 final networks each)

PhyKAN with batch normalisation (from 0.197 or from 1) and SiLU with the fixed scale 0.394 were run with 50 final networks. They are clearly weaker, so they were not extended to 450. No-drop networks of 50, chosen rate in brackets:

| Setup | 50k | 100k | 150k | 200k | 250k | 300k |
|---|---|---|---|---|---|---|
| PhyKAN fixed (first 50) | 43 (0.01) | 44 (0.003) | 47 (0.003) | 47 (0.001) | 50 (0.003) | 50 (0.003) |
| PhyKAN BN from 0.197 | 14 (0.001) | 25 (0.001) | 19 (0.001) | 32 (0.003) | 38 (0.003) | 47 (0.003) |
| PhyKAN BN from 1 | 14 (0.001) | 26 (0.001) | 28 (0.003) | 30 (0.003) | 37 (0.003) | 38 (0.003) |
| SiLU fixed 0.394 | 17 (0.03) | 30 (0.01) | 42 (0.01) | 47 (0.01) | 46 (0.01) | 48 (0.01) |

## Supplement: how many repeats are needed

![Same verdict as all six repeats, for each number of repeats](../../figures/figure_subsampling/outputs/figure_subsampling.png)

We asked how many repeats would have been enough to reach the conclusions of all six. For each number of repeats k from 1 to 6, we took every set of k repeats out of the six, never the same repeat twice, because two different repeats never give exactly the same numbers. That makes 6, 15, 20, 15, 6 and 1 sets, and the method is known as subsampling (Politis, Romano and Wolf, 1999; the delete-d jackknife of Shao and Wu, 1989). For each set we ran exactly the test of the main analysis, and counted how often its verdict (PhyKAN better, SiLU better, or not significant) was the same as with all six repeats. The dashed line marks 80%, the usual standard for statistical power.

The number of repeats needed depends on the size of the lead. At 250k and 300k, where PhyKAN leads by 3.3 to 5 percentage points, 3 repeats give the six-repeat verdict in every one of the 20 possible sets. At 150k and 200k, where the leads are 2.3 to 3 points, 4 to 5 repeats are needed. Leads of about 2.5 points or less at the smallest budgets are not reliably detected even with fewer than six repeats. For future studies we keep six repeats as the default; the number needed is set by the smallest lead one wants to show.

Code: `cartpole/analysis/subsampling.py` (`subsampling.json`); figure: `cartpole/figures/figure_subsampling/`.

## Files

- `figures/figure_pooled/`: the figure above (`figure_pooled_6`) and its caption.
- `figures/figure_subsampling/`, `subsampling.json` (`analysis/subsampling.py`): the supplement.
- `pooled_6.json` (`analysis/pooled.py --repeats 6`): the pooled counts, the rates and every p-value.
- `results450.json`, `results450_repeat2.json` … `results450_repeat6.json` (`analysis/budget450.py --repeat n`): each repeat on its own.
- `repeat_n/standard_12deg/`: every network's settings, weights and test lengths.
