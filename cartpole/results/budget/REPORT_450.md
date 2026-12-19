# CartPole, training budget: 450 final networks per budget

![The process (a) and no-drop networks per budget (b)](../../figures/figure_budget/outputs/figure_budget.png)

## Result

From 150k steps on, PhyKAN fixed has the most networks that never drop.
At 300k, 448 of 450 PhyKAN fixed networks never drop: significantly better than all three SiLU setups.
At 200k it is significantly better than SiLU fixed 1. At the other points the differences are not statistically significant.

PhyKAN fixed either learns the task fully or not at all: at 300k its 2 failing networks drop from every start.

## No-drop networks (of 450), chosen learning rate in brackets

| Setup | 50k | 100k | 150k | 200k | 250k | 300k |
|---|---|---|---|---|---|---|
| PhyKAN fixed | 377 (0.01) | 405 (0.003) | 431 (0.003) | 439 (0.003) | 440 (0.001) | 448 (0.003) |
| SiLU none | 364 (0.1) | 404 (0.1) | 419 (0.03) | 423 (0.03) | 424 (0.01) | 431 (0.01) |
| SiLU fixed 1 | 369 (0.01) | 416 (0.01) | 421 (0.01) | 418 (0.003) | 427 (0.003) | 422 (0.01) |
| SiLU BN | 400 (0.01) | 427 (0.01) | 412 (0.03) | 424 (0.003) | 427 (0.003) | 432 (0.003) |

## p-values: PhyKAN fixed vs each SiLU, on the no-drop counts

Fisher's exact test, Holm-corrected over the 18 comparisons. Bold: below 0.05.

| Budget | vs SiLU none | vs SiLU fixed 1 | vs SiLU BN |
|---|---|---|---|
| 50k | 0.95 | 1 | 0.29 (SiLU BN ahead) |
| 100k | 1 | 0.95 (SiLU ahead) | 0.11 (SiLU BN ahead) |
| 150k | 0.65 | 0.91 | 0.14 |
| 200k | 0.14 | **0.022** | 0.18 |
| 250k | 0.13 | 0.29 | 0.29 |
| 300k | **0.0032** | **0.00001** | **0.0056** |

## Total drops (of 45,000 test episodes: 450 networks × 100 starts)

| Setup | 50k | 100k | 150k | 200k | 250k | 300k |
|---|---|---|---|---|---|---|
| PhyKAN fixed | 7013 | 4444 | 1785 | 1003 | 1000 | 200 |
| SiLU none | 7292 | 3525 | 1337 | 1043 | 2588 | 1900 |
| SiLU fixed 1 | 7284 | 2460 | 1149 | 1610 | 1218 | 218 |
| SiLU BN | 4359 | 1457 | 1914 | 893 | 682 | 1046 |

## The other three setups (50 final networks each)

Same method, run with 50 final networks. They are clearly weaker, so they were not extended to 450.
No-drop networks of 50, chosen rate in brackets; PhyKAN fixed's first 50 networks for comparison.

| Setup | 50k | 100k | 150k | 200k | 250k | 300k |
|---|---|---|---|---|---|---|
| PhyKAN fixed (first 50) | 40 (0.01) | 44 (0.003) | 48 (0.003) | 48 (0.003) | 47 (0.001) | 50 (0.003) |
| PhyKAN BN 0.197 | 17 (0.001) | 18 (0.01) | 27 (0.001) | 33 (0.003) | 42 (0.003) | 44 (0.003) |
| PhyKAN BN 1 | 19 (0.001) | 18 (0.001) | 16 (0.001) | 31 (0.003) | 37 (0.003) | 43 (0.003) |
| SiLU fixed 0.394 | 12 (0.003) | 32 (0.01) | 19 (0.003) | 43 (0.01) | 37 (0.03) | 47 (0.01) |

## Method (full detail: `cartpole/METHODOLOGY.md`)

- **How the learning rate is picked** (per setup and budget):
  - 6 rates, 25 new networks per rate, each trained for exactly the budget. Only the network at the end counts.
  - Each network is tested from the same 100 starts for 50 s. Its score decays exponentially with the number of
    drops d: **score = P^d, with penalty P = 0.9** (no drop = 1, 1 drop = 0.9, 10 drops = 0.35).
    The principle: the controller must be reliable, not merely mostly work, so every drop costs a factor P.
  - A rate's score is the mean over its 25 networks. The highest wins; an exact tie goes to the smaller rate.
- 450 new networks trained at the chosen rate, each tested from the same 100 starts for 1000 steps (100 s).
- No drop = the network holds the pole for the full 100 s from all 100 starts.
- Networks of different setups share run numbers (same seeds).

## Files

- `../../figures/figure_budget/`: the figure (figkit), its caption and its extracted data.
- `results450.json`: the no-drop counts, drops, scores, chosen rates and every p-value. It also holds a second test, on the score P^drops (paired sign-flip permutation, Holm over 18). At 300k that test agrees: PhyKAN fixed is significantly better than all three SiLU.
- `repeat_1/standard_12deg/`: every network's test lengths.
- `../../analysis/budget450.py`: the statistics.

## Stability: new test starts, and the whole method run again

Figures: cartpole/figures/figure_stability (the result three ways) and cartpole/figures/figure_repeats (the two repeats setup by setup).

**New test starts.** The 450 final networks per point of the first repeat, with their stored weights, were tested from 100 new starting positions (test seed 2,000,000; `cartpole/checks/new_test_starts.py`). PhyKAN fixed stays on top from 150k on and reaches 445 of 450 at 300k; at 300k it is significantly ahead of SiLU fixed 1 (401) and SiLU BN (412), and ahead of SiLU none (431) without significance (Fisher, Holm over 18: p = 2e-9, 2e-6 and 0.08). The original 100 starts did not flatter PhyKAN.

**Second repeat.** The whole method was run again with new runs (run numbers from 75,000 in place of 50,000): the rate picked again with 25 new networks per rate, then 450 new networks at the chosen rate (`python cartpole/run_budget.py --repeat 2 ...`; analysis `python cartpole/analysis/budget450.py --repeat 2`, results450_repeat2.json). At 300k PhyKAN fixed again has 448 of 450 networks with no drop and is significantly ahead of all three SiLU setups (Fisher, Holm over 18: p = 0.0008 against SiLU none, 0.008 against SiLU fixed 1, 0.014 against SiLU BN).

**Where the two repeats chose different rates.** PhyKAN fixed chose the same rate at 5 of the 6 budgets; at 300k the second repeat's picking tied 0.001 and 0.003, and the smaller rate won, with the same outcome as the first repeat (448 and 448). The SiLU setups chose the same rate at only 2 or 3 of 6 budgets. To see whether a different rate changed the outcome, we compare the two repeats' no-drop counts at every setup and budget, 24 pairs, Fisher's exact test with Holm over the 24 (`cartpole/analysis/repeats.py`, repeats.json). Where both repeats chose the same rate, no pair differs significantly, which is how much two repeats differ from the runs alone. Where the rate differed, 10 of 12 pairs do not differ significantly either: there the rates are near-equivalent for that setup, and the picking cannot, and need not, separate them with 25 networks per rate. The two exceptions are SiLU BN at 50k and 100k, where the second repeat chose 0.003 in place of 0.01 and ended lower (322 against 400, and 393 against 427; Holm p = 2e-9 and 0.002). There the second repeat's picking was unlucky for SiLU BN, so PhyKAN's significant lead over SiLU BN at 50k in that repeat comes partly from it. Two further pairs come close (SiLU fixed 1 at 100k, Holm p = 0.07; SiLU BN at 250k, 0.06), both with a different rate. Not significantly different does not prove equivalent; separating such close rates would need far more networks in the picking, or the whole method run many times.

The rate choice is steady for PhyKAN and changeable for SiLU. We read this as following from reliability: a SiLU network's score varies more from network to network, so the mean over 25 networks is noisier and the best rate can change between repeats. At 300k, where the conclusion is drawn, the repeats agree for every setup.
