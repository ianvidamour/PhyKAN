# CartPole: PhyKAN against SiLU and ReLU at fixed training budgets

![Six repeats pooled: the method (a) and no-drop networks per training budget (b)](../../../figures/figure_pooled/outputs/figure_pooled_6.png)

## Result

From 150k steps on, PhyKAN comes first at every budget. At 300k and 350k, 98.7% and 99.5% of PhyKAN networks hold the pole for the full 100 s from every one of the 100 starts, against 93–97% for the SiLU setups.

At 150k, 250k, 300k and 350k PhyKAN is significantly better than all three SiLU setups (Holm p < 0.01 for every comparison). At 200k it is significantly better than SiLU none and SiLU fixed 1, and ahead of SiLU with batch normalisation without significance (p = 0.056). At 100k SiLU with batch normalisation is significantly ahead. At 50k the differences are at the edge of significance in both directions (PhyKAN ahead of SiLU none, SiLU with batch normalisation ahead of PhyKAN, both p = 0.04998). At these small budgets no setup is yet a reliable controller.

Against ReLU the picture is clearer still: PhyKAN is significantly better than all three ReLU setups at every budget, from 50k on, and ahead of each of them in every one of the six repeats (section "PhyKAN against ReLU" below).

All networks have 19 trainable parameters (23 with batch normalisation, whose normalisation adds four).

## The method

For each setup and each training budget, we first pick the learning rate. We train 25 new networks at each of six rates (0.0003 to 0.1, with 0.3 added if 0.1 wins and 0.0001 added if 0.0003 wins), each for exactly the budget, and test each network from the same 100 starts for 50 s. The rate with the most networks that never drop wins. This is the same criterion by which the final networks are judged. On a tie, each network scores 0.9 to the power of its number of drops and the rate with the highest mean score wins; if that ties too, the smaller rate wins.

We then train 450 new networks at the chosen rate and test each from 100 starts for 100 s (1000 steps). A network with no drop holds the pole for the full 100 s from all 100 starts. The networks used to pick the rate are never used again.

This whole procedure is one repeat. We ran it six times. Each repeat has its own networks and its own test starts, and picks its own rates. There are seven training budgets, from 50k to 350k steps, and each budget is compared on its own. For each setup and budget, each repeat has 450 final networks, so each point in the figure is 2700 final networks (6 × 450).

**Seeds.** Every random number comes from one root number through numpy's SeedSequence. Each network has an address (repeat, budget, picking or final, rate, network number), and from the root and the address it gets its own six seeds: the starts, the actor, the critic, the exploration noise, the minibatch order and the warmup. The six repeats are six addresses under the root. Setups share addresses, so the comparisons are paired.

**Statistics.** At each budget we compare PhyKAN with each SiLU setup on the number of networks with no drop. Within each repeat this is Fisher's exact test. We combine the six repeats exactly (the exact Cochran–Mantel–Haenszel test, which is Fisher's test within each repeat combined over the repeats). When several tests are made, some come out significant by chance, so the p-values are corrected for the number of tests (Holm correction). Each budget is its own system, trained for a different length with its own chosen rates, so the correction counts the 3 comparisons within each budget. An earlier version of this analysis counted all 18 comparisons (3 × 6 budgets) together, which was the wrong number and has been corrected. PhyKAN against SiLU and PhyKAN against ReLU are two separate questions, each with its own three variants, so each has its own correction over 3 at each budget; this was decided before any ReLU result was seen.

Full detail: `cartpole/METHODOLOGY.md`.

## No-drop networks, six repeats pooled (of 2700)

| Setup | 50k | 100k | 150k | 200k | 250k | 300k | 350k |
|---|---|---|---|---|---|---|---|
| PhyKAN fixed | 2226 (82.4%) | 2437 (90.3%) | 2557 (94.7%) | 2602 (96.4%) | 2647 (98.0%) | 2665 (98.7%) | 2686 (99.5%) |
| SiLU none | 2158 (79.9%) | 2394 (88.7%) | 2451 (90.8%) | 2551 (94.5%) | 2558 (94.7%) | 2572 (95.3%) | 2624 (97.2%) |
| SiLU fixed 1 | 2180 (80.7%) | 2405 (89.1%) | 2478 (91.8%) | 2500 (92.6%) | 2513 (93.1%) | 2559 (94.8%) | 2539 (94.0%) |
| SiLU BN | 2292 (84.9%) | 2526 (93.6%) | 2497 (92.5%) | 2573 (95.3%) | 2522 (93.4%) | 2575 (95.4%) | 2512 (93.0%) |

## Holm p-values, PhyKAN against each SiLU setup

Exact Cochran–Mantel–Haenszel test on the no-drop counts, two-sided, Holm over 3 within each budget. Bold: below 0.05.

| Budget | vs SiLU none | vs SiLU fixed 1 | vs SiLU BN |
|---|---|---|---|
| 50k | **0.04998** | 0.11 | **0.04998** (SiLU ahead) |
| 100k | 0.12 | 0.17 | **< 0.0001** (SiLU ahead) |
| 150k | **< 0.0001** | **< 0.0001** | **< 0.001** |
| 200k | **< 0.01** | **< 0.0001** | 0.06 |
| 250k | **< 0.0001** | **< 0.0001** | **< 0.0001** |
| 300k | **< 0.0001** | **< 0.0001** | **< 0.0001** |
| 350k | **< 0.0001** | **< 0.0001** | **< 0.0001** |

## No-drop networks in each repeat (of 450), repeats 1 to 6

| Setup | 50k | 100k | 150k | 200k | 250k | 300k | 350k |
|---|---|---|---|---|---|---|---|
| PhyKAN fixed | 366, 353, 377, 373, 386, 371 | 395, 407, 418, 405, 405, 407 | 430, 428, 441, 393, 439, 426 | 424, 440, 442, 421, 443, 432 | 446, 441, 447, 438, 444, 431 | 446, 444, 445, 447, 442, 441 | 449, 447, 449, 445, 447, 449 |
| SiLU none | 370, 372, 377, 297, 370, 372 | 387, 415, 403, 399, 410, 380 | 415, 414, 415, 376, 432, 399 | 429, 428, 435, 427, 419, 413 | 436, 438, 426, 418, 411, 429 | 436, 432, 429, 437, 442, 396 | 436, 434, 438, 440, 437, 439 |
| SiLU fixed 1 | 355, 375, 375, 358, 364, 353 | 401, 400, 410, 403, 404, 387 | 412, 425, 420, 394, 429, 398 | 417, 416, 411, 395, 432, 429 | 421, 425, 419, 409, 430, 409 | 432, 430, 424, 435, 426, 412 | 428, 423, 427, 411, 427, 423 |
| SiLU BN | 390, 396, 366, 386, 389, 365 | 423, 427, 425, 418, 416, 417 | 418, 412, 432, 417, 417, 401 | 443, 432, 434, 421, 427, 416 | 430, 424, 435, 407, 410, 416 | 440, 442, 436, 434, 428, 395 | 407, 416, 409, 424, 436, 420 |

## Chosen learning rates over the six repeats (number of repeats in brackets)

| Setup | 50k | 100k | 150k | 200k | 250k | 300k | 350k |
|---|---|---|---|---|---|---|---|
| PhyKAN fixed | 0.01 (5), 0.003 (1) | 0.003 (6) | 0.003 (5), 0.01 (1) | 0.003 (4), 0.001 (2) | 0.003 (5), 0.001 (1) | 0.003 (5), 0.001 (1) | 0.001 (5), 0.003 (1) |
| SiLU none | 0.1 (5), 0.03 (1) | 0.03 (3), 0.1 (3) | 0.1 (4), 0.01 (1), 0.03 (1) | 0.03 (4), 0.1 (1), 0.01 (1) | 0.03 (4), 0.01 (1), 0.1 (1) | 0.01 (3), 0.03 (2), 0.1 (1) | 0.01 (6) |
| SiLU fixed 1 | 0.01 (3), 0.03 (3) | 0.01 (4), 0.03 (2) | 0.01 (3), 0.003 (2), 0.03 (1) | 0.03 (2), 0.003 (2), 0.01 (2) | 0.003 (6) | 0.01 (3), 0.003 (3) | 0.01 (4), 0.003 (2) |
| SiLU BN | 0.01 (4), 0.03 (2) | 0.01 (6) | 0.003 (4), 0.01 (2) | 0.01 (5), 0.003 (1) | 0.003 (4), 0.03 (1), 0.01 (1) | 0.003 (3), 0.01 (2), 0.03 (1) | 0.003 (3), 0.03 (2), 0.001 (1) |

From 100k to 300k, PhyKAN picks 0.003 in 25 of the 30 cases; at 350k it picks 0.001 in 5 of the 6. The other setups pick different rates in different repeats more often: rates next to each other often give similar controllers, and 25 networks per rate cannot always tell them apart. This noise is part of the method, and the six repeats include it.

## Does the way of picking the rate matter?

We made every pick again in two other ways, from the same picking networks. Where a pick changed, we took the result from 450 final networks trained at the other rate, and ran the main test again (`analysis/sensitivity.py`).

| Way of picking | Picks that change (of 294) | Conclusions that change (of 42) |
|---|---|---|
| Tie-break 0.5 instead of 0.9 | 2 (both ReLU fixed 1) | 0 |
| Mean score 0.9^d alone (the criterion until 23 December 2026) | 17 (10 SiLU, 7 ReLU) | 0 |

No PhyKAN pick changes in either. With the tie-break 0.5, the two changed cases went from 390 to 329 and from 412 to 411 no-drop networks of 450.

## PhyKAN against ReLU

![PhyKAN against ReLU, six repeats pooled](../../../figures/figure_pooled/outputs/figure_pooled_6_relu.png)

We first concentrated on SiLU because we expected it to be the stronger competitor. To answer the question for the other common activation, we ran ReLU in the same three variants: no normalisation, the fixed scale 1, and batch normalisation from 1. The method, the six repeats, the budgets and the seeds are the same as for SiLU, so each ReLU network is paired with the PhyKAN and SiLU networks of the same address, and the PhyKAN numbers are the same networks as above.

PhyKAN is significantly better than all three ReLU setups at every budget. The largest Holm-corrected p-value of the 21 comparisons is 2.5 × 10⁻⁹ (100k, against ReLU fixed 1); every other is smaller. PhyKAN has more no-drop networks than each ReLU setup in all 42 cases of budget and repeat. The best ReLU setups, fixed scale 1 and batch normalisation, stay at or below 91% at every budget, while PhyKAN reaches 95% at 150k and 99.5% at 350k; without normalisation ReLU stays below 67% at every budget. Unlike SiLU, ReLU with batch normalisation is not ahead of PhyKAN even at 50k.

**The lower rate.** At 250k and 300k ReLU without normalisation picked 0.0003, the lowest rate of the grid, in three cases (repeat 4 at 300k, repeat 5 at 250k, repeat 6 at 300k). The method tried a higher rate when the highest won, but no lower rate when the lowest won. We added the mirror rule for every setup: if 0.0003 wins, 25 new networks are trained at 0.0001 and the choice is made again. No other setup had picked 0.0003, so only these three cases were affected. In all three, 0.0001 scored far below 0.0003 (mean score 0.16 against 0.68, 0.12 against 0.60, 0.12 against 0.80), so no choice and no result changed. At 350k, 0.0003 won again in repeats 1 and 5; 0.0001 was tried and lost clearly (8 of 25 networks never drop, against 19 and 18 at 0.0003), so 0.0003 was kept.

No-drop networks, six repeats pooled (of 2700):

| Setup | 50k | 100k | 150k | 200k | 250k | 300k | 350k |
|---|---|---|---|---|---|---|---|
| PhyKAN fixed | 2226 (82.4%) | 2437 (90.3%) | 2557 (94.7%) | 2602 (96.4%) | 2647 (98.0%) | 2665 (98.7%) | 2686 (99.5%) |
| ReLU none | 771 (28.6%) | 988 (36.6%) | 1352 (50.1%) | 1579 (58.5%) | 1750 (64.8%) | 1777 (65.8%) | 1804 (66.8%) |
| ReLU fixed 1 | 1761 (65.2%) | 2292 (84.9%) | 2350 (87.0%) | 2446 (90.6%) | 2353 (87.1%) | 2442 (90.4%) | 2421 (89.7%) |
| ReLU BN | 1625 (60.2%) | 1981 (73.4%) | 2266 (83.9%) | 2365 (87.6%) | 2319 (85.9%) | 2423 (89.7%) | 2448 (90.7%) |

No-drop networks in each repeat (of 450), repeats 1 to 6:

| Setup | 50k | 100k | 150k | 200k | 250k | 300k | 350k |
|---|---|---|---|---|---|---|---|
| ReLU none | 139, 143, 124, 109, 150, 106 | 147, 158, 153, 161, 209, 160 | 229, 237, 230, 245, 204, 207 | 264, 282, 243, 279, 246, 265 | 281, 313, 284, 304, 259, 309 | 301, 324, 272, 293, 308, 279 | 277, 320, 299, 321, 280, 307 |
| ReLU fixed 1 | 277, 281, 298, 304, 317, 284 | 379, 390, 388, 382, 378, 375 | 408, 400, 404, 347, 405, 386 | 417, 418, 401, 397, 409, 404 | 387, 380, 406, 382, 389, 409 | 407, 415, 414, 400, 412, 394 | 402, 416, 406, 395, 407, 395 |
| ReLU BN | 291, 287, 208, 258, 303, 278 | 330, 351, 262, 349, 364, 325 | 391, 371, 383, 368, 380, 373 | 389, 391, 396, 396, 392, 401 | 397, 401, 341, 385, 402, 393 | 405, 410, 407, 399, 401, 401 | 413, 407, 410, 404, 411, 403 |

Chosen learning rates over the six repeats (number of repeats in brackets):

| Setup | 50k | 100k | 150k | 200k | 250k | 300k | 350k |
|---|---|---|---|---|---|---|---|
| ReLU none | 0.01 (3), 0.003 (2), 0.03 (1) | 0.03 (4), 0.003 (1), 0.01 (1) | 0.001 (4), 0.01 (2) | 0.001 (3), 0.01 (2), 0.003 (1) | 0.001 (4), 0.003 (1), 0.0003 (1) | 0.001 (2), 0.0003 (2), 0.003 (1), 0.01 (1) | 0.001 (3), 0.0003 (2), 0.003 (1) |
| ReLU fixed 1 | 0.03 (3), 0.01 (2), 0.003 (1) | 0.01 (6) | 0.01 (4), 0.03 (1), 0.003 (1) | 0.003 (5), 0.01 (1) | 0.001 (3), 0.01 (2), 0.003 (1) | 0.003 (3), 0.01 (2), 0.001 (1) | 0.001 (3), 0.003 (2), 0.01 (1) |
| ReLU BN | 0.01 (3), 0.003 (2), 0.001 (1) | 0.01 (3), 0.003 (2), 0.001 (1) | 0.01 (5), 0.003 (1) | 0.01 (3), 0.003 (3) | 0.01 (3), 0.003 (2), 0.001 (1) | 0.003 (4), 0.01 (2) | 0.003 (6) |

Code: `analysis/budget450.py --group relu`, `analysis/pooled.py --repeats 6 --group relu` (`analysis/relu_pooled6.json`); figure: `figures/figure_pooled/make_figure.py --repeats 6 --group relu`.

## The same networks from new test starts

The 450 final networks per point of repeat 1, with their stored weights, were tested again from 100 new starting positions (`cartpole/checks/new_test_starts.py`, `analysis/new_test_starts.json`). The picture is the same as with the original starts. At 250k and 350k PhyKAN is significantly ahead of all three SiLU setups, and at 150k and 300k of SiLU fixed 1; at 100k and 200k SiLU with batch normalisation is significantly ahead, as it is in this repeat with the original starts. The original starts did not flatter PhyKAN.

## The other three setups (repeat 1, 50 final networks each)

PhyKAN with batch normalisation (from 0.197 or from 1) and SiLU with the fixed scale 0.394 were run with 50 final networks, up to 300k. They are clearly weaker, so they were not extended to 450. No-drop networks of 50, chosen rate in brackets:

| Setup | 50k | 100k | 150k | 200k | 250k | 300k |
|---|---|---|---|---|---|---|
| PhyKAN fixed (first 50) | 43 (0.01) | 44 (0.003) | 47 (0.003) | 47 (0.001) | 50 (0.003) | 50 (0.003) |
| PhyKAN BN from 0.197 | 14 (0.001) | 25 (0.001) | 19 (0.001) | 32 (0.003) | 38 (0.003) | 47 (0.003) |
| PhyKAN BN from 1 | 14 (0.001) | 26 (0.001) | 28 (0.003) | 30 (0.003) | 37 (0.003) | 38 (0.003) |
| SiLU fixed 0.394 | 17 (0.03) | 30 (0.01) | 42 (0.01) | 47 (0.01) | 46 (0.01) | 48 (0.01) |

## Supplement: how many repeats are needed

![Same verdict as all six repeats, for each number of repeats](../../../figures/figure_subsampling/outputs/figure_subsampling.png)

We asked how many repeats would have been enough to reach the conclusions of all six. For each number of repeats k from 1 to 6, we took every set of k repeats out of the six, never the same repeat twice, because two different repeats never give exactly the same numbers. That makes 6, 15, 20, 15, 6 and 1 sets, and the method is known as subsampling (Politis, Romano and Wolf, 1999; the delete-d jackknife of Shao and Wu, 1989). For each set we ran exactly the test of the main analysis, and counted how often its verdict (PhyKAN better, SiLU better, or not significant) was the same as with all six repeats. The dashed line marks 80%, the usual standard for statistical power.

The number of repeats needed depends on the size of the lead, measured against how often the networks drop. From 250k to 350k, where PhyKAN leads by 2.3 to 6.4 percentage points, 3 repeats give the six-repeat verdict in every one of the 20 possible sets, except for one set against SiLU none at 250k. At 350k even 2 repeats are enough: only 0.5% of PhyKAN networks drop, so a lead of 2.3 points over SiLU none is already clear. At 150k and 200k, where the significant leads are 1.9 to 3.9 points, 2 to 5 repeats are needed to reach the 80% line. Leads of about 2.5 points or less at 50k need all six. For future studies we keep six repeats as the default; the number needed is set by the smallest lead one wants to show.

Code: `cartpole/analysis/subsampling.py` (`analysis/subsampling.json`); figure: `cartpole/figures/figure_subsampling/`.

## Files

This report is in `cartpole/results/budget/report/`, with the summary and the PDFs of both. The figures and their caption are in `cartpole/figures/figure_pooled/` (`figure_pooled_6` for SiLU, `figure_pooled_6_relu` for ReLU). Next to the report:

- `analysis/silu_pooled6.json` (`analysis/pooled.py --repeats 6`): the pooled counts, the rates and every p-value; `analysis/relu_pooled6.json` (`--group relu`) the same for ReLU.
- `analysis/silu_repeat1.json` … `analysis/silu_repeat6.json` (`analysis/budget450.py --repeat n`): each repeat on its own; `analysis/relu_repeat1.json` … `analysis/relu_repeat6.json` (`--group relu`) the same for ReLU.
- `analysis/sensitivity.json` (`analysis/sensitivity.py`): the other two ways of picking the rate, with every changed pick.
- `analysis/subsampling.json` (`analysis/subsampling.py`, figure in `figures/figure_subsampling/`): the supplement.
- `analysis/new_test_starts.json`: the new test starts; `analysis/silu_pooled3.json` and `analysis/silu_repeat1_vs_2.json`: the first three repeats pooled, and repeat 1 against repeat 2.
- `networks/repeat_n/standard_12deg/`: every rate choice (`choice.json`) and every network's settings, weights and test lengths (the `.npz` files are not in git).
