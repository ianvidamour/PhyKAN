# CartPole: PhyKAN against SiLU at fixed training budgets

![Three repeats pooled: no-drop networks per training budget](../../figures/figure_pooled/outputs/figure_pooled.png)

## Result

From 150k steps on, PhyKAN comes first. At 250k and 300k, about 99% of PhyKAN networks hold the pole for the full 100 s from every one of the 100 starts (1334 and 1335 of 1350). At 150k, 250k and 300k PhyKAN is significantly ahead of all three SiLU setups. At 200k it is significantly ahead of SiLU fixed 1 and level with the other two. At the two smallest budgets, 50k and 100k, SiLU with batch normalisation is ahead, but at those budgets no setup is yet a reliable controller.

All networks have 19 trainable parameters (23 for SiLU with batch normalisation, whose normalisation adds four).

The three repeats agree with one another (small dots in the figure) and with version 1 of the method, which used different seeds.

## The method

For each setup and each training budget, we first pick the learning rate. We train 25 new networks at each of six rates (0.0003 to 0.1, with 0.3 added if 0.1 wins), each for exactly the budget, and test each network from the same 100 starts for 50 s. A network's score is 0.9 to the power of its number of drops, so a controller is rewarded for never dropping, not for mostly working. The rate with the highest mean score over its 25 networks wins; an exact tie goes to the smaller rate.

We then train 450 new networks at the chosen rate and test each from 100 starts for 100 s (1000 steps). A network with no drop holds the pole for the full 100 s from all 100 starts. The networks used to pick the rate are never used again.

This whole procedure is one repeat. We ran it three times. Each repeat has its own networks and its own test starts, and picks its own rates.

**Seeds.** Every random number comes from one root number through numpy's SeedSequence. Each network has an address (repeat, budget, picking or final, rate, network number), and from the root and the address it gets its own six seeds: the starts, the actor, the critic, the exploration noise, the minibatch order and the warmup. The three repeats are three addresses under the root. There are six training budgets, and each budget is compared on its own. For each setup and budget, each repeat has 450 final networks, so each point in the figure is 1350 final networks (3 × 450). Setups share addresses, so the comparisons are paired.

**Statistics.** At each budget we compare PhyKAN with each SiLU setup on the number of networks with no drop. Within each repeat this is Fisher's exact test. We combine the three repeats exactly (the exact Cochran–Mantel–Haenszel test, which is Fisher's test within each repeat combined over the repeats). Each budget is its own system, trained for a different length with its own chosen rates, so the correction for multiple comparisons is Holm over the 3 comparisons within each budget. An earlier version of this analysis corrected over all 18 comparisons at once, which treated the six budgets as one question. That was the wrong family and has been corrected.

Full detail: `cartpole/METHODOLOGY.md`.

## No-drop networks, three repeats pooled (of 1350), each repeat in brackets (of 450)

| Setup | 50k | 100k | 150k | 200k | 250k | 300k |
|---|---|---|---|---|---|---|
| PhyKAN fixed | 1096 (366, 353, 377) | 1220 (395, 407, 418) | 1299 (430, 428, 441) | 1306 (424, 440, 442) | 1334 (446, 441, 447) | 1335 (446, 444, 445) |
| SiLU none | 1119 (370, 372, 377) | 1205 (387, 415, 403) | 1252 (423, 414, 415) | 1292 (429, 428, 435) | 1300 (436, 438, 426) | 1297 (436, 432, 429) |
| SiLU fixed 1 | 1121 (371, 375, 375) | 1211 (401, 400, 410) | 1257 (412, 425, 420) | 1244 (417, 416, 411) | 1265 (421, 425, 419) | 1286 (432, 430, 424) |
| SiLU BN | 1152 (390, 396, 366) | 1275 (423, 427, 425) | 1262 (418, 412, 432) | 1309 (443, 432, 434) | 1289 (430, 424, 435) | 1318 (440, 442, 436) |

## Holm p-values, PhyKAN against each SiLU setup

Exact Cochran–Mantel–Haenszel test on the no-drop counts, two-sided, Holm over 3 within each budget. Bold: below 0.05.

| Budget | vs SiLU none | vs SiLU fixed 1 | vs SiLU BN |
|---|---|---|---|
| 50k | 0.46 | 0.46 | **0.01** (SiLU ahead) |
| 100k | 0.74 | 0.74 | **0.00024** (SiLU ahead) |
| 150k | **0.00028** | **0.00082** | **0.0016** |
| 200k | 0.38 | **< 0.0001** | 0.83 |
| 250k | **< 0.0001** | **< 0.0001** | **< 0.0001** |
| 300k | **< 0.0001** | **< 0.0001** | **0.02** |

## Chosen learning rates, repeats 1 / 2 / 3

| Setup | 50k | 100k | 150k | 200k | 250k | 300k |
|---|---|---|---|---|---|---|
| PhyKAN fixed | 0.01 / 0.01 / 0.01 | 0.003 / 0.003 / 0.003 | 0.003 / 0.003 / 0.003 | 0.001 / 0.003 / 0.003 | 0.003 / 0.003 / 0.003 | 0.003 / 0.003 / 0.003 |
| SiLU none | 0.1 / 0.1 / 0.1 | 0.03 / 0.1 / 0.1 | 0.03 / 0.1 / 0.1 | 0.03 / 0.03 / 0.03 | 0.03 / 0.03 / 0.01 | 0.01 / 0.03 / 0.01 |
| SiLU fixed 1 | 0.03 / 0.01 / 0.03 | 0.03 / 0.03 / 0.01 | 0.03 / 0.01 / 0.01 | 0.03 / 0.03 / 0.003 | 0.003 / 0.003 / 0.003 | 0.01 / 0.003 / 0.01 |
| SiLU BN | 0.01 / 0.01 / 0.03 | 0.01 / 0.01 / 0.01 | 0.003 / 0.003 / 0.01 | 0.01 / 0.01 / 0.01 | 0.003 / 0.003 / 0.003 | 0.003 / 0.01 / 0.003 |

PhyKAN picks the same rate in all three repeats at every budget except 200k, where repeat 1 picked 0.001. Where a SiLU setup picks different rates in different repeats, the two rates scored almost the same in its picking.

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

## Files

- `figures/figure_pooled/`: the figure above and its caption.
- `figures/figure_budget/`: the method as a diagram, and repeat 1 on its own.
- `pooled.json` (`analysis/pooled.py`): the pooled counts, the rates and every p-value.
- `results450.json`, `results450_repeat2.json`, `results450_repeat3.json` (`analysis/budget450.py --repeat n`): each repeat on its own.
- `repeat_n/standard_12deg/`: every network's settings, weights and test lengths.
