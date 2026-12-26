# CartPole: methods

This is the full method behind `results/budget/report/REPORT.md` and its figures (protocol 1). The revised protocol (protocol 2, `results/budget_protocol2_repeat_sets`) is described in `methods/methods.pdf`.

## What is compared, and the result

We compare PhyKAN with standard networks (SiLU and ReLU) at a given training budget, each trained with the
learning rate that suits it at that budget. What we compare is how many of the trained networks are reliable
controllers: networks that never drop the pole.

From 150k training steps on, PhyKAN with the fixed normalisation has the most networks that never drop. At 350k,
2686 of its 2700 networks (six repeats) never drop, which is significantly better than all three SiLU setups and
all three ReLU setups.

## The process at a glance

![The process (a) and the result (b)](figures/figure_pooled/outputs/figure_pooled_6.png)

For each setup and each training budget, separately:

```
 1. Pick the learning rate      25 new networks per rate, trained for the budget
                                 → test each one (100 starts, 50 s) → the rate with the most networks that never drop wins
 2. Train the final networks     450 new networks at the chosen rate, same budget
 3. Test them                    the same 100 starts, 100 s each → count drops
 4. Repeat                       steps 1-3 six times, every time with new seeds
 5. Compare                      PhyKAN fixed against each SiLU setup and each ReLU setup, at every budget
```

Principles:
- **The controller is the network at the end of training.** Only the end counts, not how fast it got there.
- **The learning rate is part of the training recipe.** It is chosen with one set of networks and
  measured on another, new set, so a rate that was lucky when picked gains nothing.
- **Every network is new.** No network is used twice, and no seed is shared between picking and
  measuring.

## 1. Task

Continuous CartPole, as in the arXiv:2606.23742 repository (`cartpole/cartpole.py`; the same physics
for the C++ trainer is in `cartpole/cartpole.hpp`).

- **Physics:** cart 1 kg, pole 0.1 kg, pole half-length 0.5 m, g = 9.8 m/s².
  - The force is 5 N × the action, with the action in [−1, 1].
  - Each action is held for 5 semi-implicit Euler sub-steps of 0.02 s, so **one step = 0.1 s** of
    simulated time.
- **Failure (a drop):** the pole leans past 12° (0.2095 rad), or the cart leaves ±2.4 m.
- **Starts:** all four state variables (position, velocity, angle, angular velocity) are uniform in ±0.05.
- **Reward during training:**
  - each step, 1 − |x| − 0.1|ẋ| − |θ| − 0.5|θ̇|;
  - −1 at a failure, which ends the episode.
- **Training episodes:** at most 500 steps (50 s).
- **What the network sees:** each state variable divided by (2.4, 3.0, 0.418, 5.0).

## 2. Networks

| Name | Network | Shape | Normalisation of the hidden layers | Trainable parameters |
|---|---|---|---|---|
| PhyKAN fixed | PhyKAN, 1 filter per edge | 4-1-1-1 | fixed rule, scale 0.197 | 19 |
| SiLU none | SiLU MLP | 4-2-2-1 | none (hidden biases instead) | 19 |
| SiLU fixed 1 | SiLU MLP | 4-2-2-1 | fixed, scale 1 | 19 |
| SiLU BN | SiLU MLP | 4-2-2-1 | batch normalisation, scale learned from 1 | 23 |
| ReLU none | ReLU MLP | 4-2-2-1 | none (hidden biases instead) | 19 |
| ReLU fixed 1 | ReLU MLP | 4-2-2-1 | fixed, scale 1 | 19 |
| ReLU BN | ReLU MLP | 4-2-2-1 | batch normalisation, scale learned from 1 | 23 |

These seven were run to 450 final networks in each of six repeats. Three more setups ran with 50 final networks only, up to 300k,
and they are clearly weaker: PhyKAN BN 0.197, PhyKAN BN 1 and SiLU fixed 0.394 (table in `report/REPORT.md`).

**PhyKAN** (`common/phykan.py`; Methods 4.2–4.4 of the paper):
- Each edge is a band-pass filter: a high-pass and a low-pass first-order stage and a gain. That is
  3 parameters, with the gain in [−1.5, 1.5] and corner frequencies 10^(3.65 + 1.9σ).
- Activities are frequency-encoded, including the FPAA clock warp.
- Each node is a sigmoid h = 1 / (1 + exp(−u / S)) with S = 0.5. Hidden nodes have no bias, and the
  inputs pass through the same sigmoid first.

**SiLU and ReLU MLPs** (`common/mlp.py`): linear layers with orthogonal starting weights and zero biases, SiLU
or ReLU activation.

**Normalisation** (`common/normalisation.py`):
- Each hidden unit computes u = γ (z − μ) / √(var + 10⁻⁵) + β.
- **Fixed:** γ is held at its value.
- **Batch normalisation:** γ starts at its value and is learned. β starts at 0 and is learned for
  batch normalisation and for MLPs.
- **μ and var:** during PPO updates they come from each minibatch, with gradient. For acting they
  are stored values: set on random-action states before the first rollout, then updated on each
  rollout's states after every update.
- **The fixed rule's scale** (`common/constants.py`): γ₀ = T√δ = 0.197081 and β₀ = 0, derived below.

### Where the fixed scale comes from

**From the sigmoid to the sensitive interval.** We first need to define how much of the slope we
wish to retain. Let u be the input to the sigmoid and h the activity of the hidden unit. The local
slope tells us how much the activity changes per unit change in u. For the PhyKAN sigmoid, s = 0.5 and

  h = σₛ(u) = 1 / (1 + e^(−u/s)),  σₛ′(u) = h(1 − h) / s.

The maximum slope is 1/(4s), at h = 1/2, that is, u = 0. To retain at least a fraction ρ of it, we require

  σₛ′(u) / σₛ′(0) = 4h(1 − h) = 1 − (2h − 1)² ≥ ρ.

Thus |2h − 1| ≤ √(1 − ρ). Writing q = √(1 − ρ), the activity lies between (1 − q)/2 and (1 + q)/2.
Inverting the sigmoid gives u = s log[h/(1 − h)], and substituting the endpoints gives

  |u| ≤ T,  T = s log[(1 + q)/(1 − q)].

We choose to retain at least half the maximum slope. With ρ = 0.5 this gives T = 0.881374.

**Centring the sums.** For one hidden unit, let z_b be the sum of its incoming filter responses for
example b. Over m examples we compute

  μ = (1/m) Σ z_b,  v = (1/m) Σ (z_b − μ)².

Subtracting μ places the mean at the point of maximum slope. We then multiply the differences by a
positive number a, so the sigmoid receives u_b = a(z_b − μ). Its inputs now have variance a²v.
Increasing a gives more variation, but it can also move more examples outside [−T, T].

**Limiting the fraction outside the interval.** Suppose r examples fall outside. Each of them
contributes more than T² to the sum of the u_b², and the other examples contribute non-negative
terms. It follows that

  r T² ≤ Σ u_b² = a² Σ (z_b − μ)² = m a² v,  so  r/m ≤ a²v / T².

We choose to allow at most a fraction δ = 0.05 outside the interval. In a PPO minibatch of 64 this
permits 3 examples, since 4 would give 6.25%. We guarantee this by making the upper bound at most δ.
For v > 0,

  a²v / T² ≤ δ ⟺ a ≤ T√δ / √v.

We use the largest multiplier allowed by this bound; a particular batch may permit more. We add
ε = 10⁻⁵ to the variance to avoid division by zero. This reduces the multiplier and preserves the bound.

**The resulting batch normalisation.**

  u_b = T√δ · (z_b − μ) / √(v + ε),  γ₀ = 0.881374 × √0.05 = 0.197081,  β₀ = 0.

This is ordinary batch normalisation with a fixed scale γ₀ and offset β₀. The choice of ρ sets the
minimum slope, and δ sets the tolerated fraction below it. These are design choices. All hidden units
use the same γ₀, but each unit's multiplier changes with the variation in its own sums at every
update. If all sums are identical, rescaling cannot create variation.

For a SiLU unit the same steps give 2γ₀ = 0.394, because its sigmoid has width 1 instead of 0.5.

## 3. Training

PPO (`common/ppo.py`, following the paper's repository), in double precision:

| Setting | Value |
|---|---|
| Rollout | 1024 steps |
| Update | 10 passes over the rollout, minibatches of 64 |
| Discount, GAE | 0.99, 0.95 |
| Clip ratio | 0.2 |
| Gradient-norm clip | 0.5 |
| Policy | Gaussian on a pre-tanh action, mean = the network's output, one learned log σ; action = tanh(sample) |
| σ | starts at 0.6, kept in [0.1, e] |
| Critic | SiLU MLP 4-64-64-1, no normalisation, the same for every setup, its own Adam rate 0.001 |
| Actor optimiser | Adam, at the learning rate being tested |
| Episode ends | a failure ends without bootstrapping; the 500-step cap bootstraps; advantages never cross an episode end |

**Trainer:** a compiled C++ version of the same PPO (`common/fast_trainer/`). It agrees with the
PyTorch version to rounding (about 10⁻¹⁴) in 22 test cases. One network trained to 300k steps takes
about 7 s.

**Budgets:** 50k, 100k, 150k, 200k, 250k, 300k and 350k training steps. Every network trains from scratch
to exactly its budget. The 350k budget was added on 23 December 2026, after the first six had been analysed, to
see whether the differences hold with longer training. It follows the same method, and its seeds come from the
same root; it was added after the others in the list of budgets, so the seeds of the first six are unchanged.

## 4. The test

- **100 starting positions,** the same for every network, setup and budget of a repeat. They are drawn like
  training starts (uniform in ±0.05), from the repeat's own test-start seed (section 7).
- **The controller acts without noise:** the action is tanh of the network's output.
- **A drop** is a test episode that fails before its end.
- **Test length:**
  - when picking the rate, 500 steps (50 s) per start;
  - for the final networks, **1000 steps (100 s) per start**, twice the training episode.

## 5. Picking the learning rate

(`common/selection.py`; the code is `choose()`.)

**The networks.** For each setup and budget we train 25 new networks at each of six rates (0.0003, 0.001, 0.003,
0.01, 0.03, 0.1), each for exactly the budget, and test each one from the 100 starts for 50 s.

**The criterion.** A good controller does not drop the pole. We therefore pick the rate with the most networks that
never drop, out of its 25. This is the same criterion by which we judge the final networks.

**Ties.** Two rates can have equally many networks that never drop. We then look at how badly their other networks
fail. A network that drops from d of its 100 starts scores 0.9^d, and the rate with the highest mean score over its
25 networks wins. Every drop multiplies the score by 0.9, so the first drops cost the most. A network that fails
half of its starts scores practically nothing (0.005). Doing better than that earns a score that rises steeply
towards 1, the score of a network that never drops. If the scores are equal too, the smaller rate wins.

**Rates at the edge.** If 0.1 wins, 25 new networks are trained at 0.3 and the choice is made again over all seven
rates. If 0.0003 wins, the same is done with 0.0001. In protocol 1 this happened once, with no further extension.
In protocol 2 (24 December 2026, `cartpole/run_budget.py`) the extension continues, one rate at a time
(0.3, 1, 3, ... above; 0.0001, 0.00003, ... below), for as long as the winning rate is the highest or the lowest
rate tried, with no limit. (The lower rate
was added on 21 December 2026, after ReLU without normalisation picked 0.0003 in three cases; it applies to every
setup, and no other setup had picked 0.0003.)

Every pick is stored in `choice.json`, with the share that never drops, the mean score and its standard error for
every rate.

**When the criterion was adopted.** Until 23 December 2026 the mean score alone picked the rate, while the final
networks were judged by whether they never drop. Picking and testing used slightly different criteria. We adopted
the present one so that both use the same. This was after the results with the earlier criterion were known, so we
report what changed: 14 of the 252 picks (7 setups, 6 budgets, 6 repeats). For each of them 450 new final networks
were trained at the new rate. All 36 comparisons led to the same conclusion. With the 350k budget added, 17 of the
294 picks differ between the two criteria, and all 42 comparisons lead to the same conclusion.

**Sensitivity to the tie-break parameter.** The 0.9 was fixed before any result. To see whether the conclusions
depend on it, we repeated the analysis with 0.5, where every drop halves the score. All PhyKAN and SiLU picks stayed
the same. Two of the 126 ReLU picks changed, both for ReLU with fixed scale 1. New final networks were trained at
the new rates: in one case the share that never drops fell from 86.7% to 73.1%, in the other it did not change
(91.6% and 91.3%). All 42 comparisons led to the same conclusion.

Both comparisons are made by `analysis/sensitivity.py` and stored in `sensitivity.json`.

**The numbers of networks.** The 25 picking networks per rate are a compromise between noise and computing time.
Rates next to each other often give similar controllers, and 25 networks cannot always tell them apart, so the
picked rate can differ between repeats. The 450 final networks were chosen to detect a gap of 5 percentage points
within one repeat, and the six repeats to detect the smaller gaps and to include the noise of the picking.

## 6. The final networks

- **450 new networks** are trained at the chosen rate, for the same budget.
- Each is tested from the 100 starts for 100 s.
- In repeat 1 the SiLU and PhyKAN networks were made in two batches with the same procedure: first 50, then
  400 more. The second batch added networks and changed nothing in the first.

## 7. Seeds

**What needs randomness.** Training one network uses randomness in six places: the actor's start
weights, the critic's start weights, the starting positions of the training episodes, the noise on the
actions, the order of the minibatches, and the states that set the first normalisation. Each of these
streams needs its own seed, and no two networks should share a seed. The test starts need one more.

**One root number.** We derive every seed from a single root number, drawn once at random with numpy
(`np.random.SeedSequence().entropy`) and recorded in `common/seeds.py`. We did not choose it. Each
network has an address that says where it sits in the experiment: (repeat, budget, picking or final,
rate, network number k). The final networks do not depend on the chosen rate, so their address has no
rate. The test starts have the address (test starts, repeat).

**From root and address to seeds.** numpy's `SeedSequence` takes the root and the address and mixes
them, by repeated multiplication with large odd constants and folding of the high bits onto the low
bits, so that a change in any input changes the output completely. From the mixed state it hands out
one 64-bit seed per stream. The same root and address always give the same seeds, which makes every
network reproducible, and any other address gives unrelated seeds. This is the method numpy
recommends for many independent streams. We use 64-bit seeds because with some 70,000 seeds, 32-bit
ones would coincide by chance with odds near even; with 64 bits a coincidence is practically
impossible. The code checks that all seeds of the six repeats are distinct.

**Repeats.** A repeat is one complete run of the method. Changing the repeat number changes every
seed, the test starts included, so a second repeat tests whether the conclusions survive a new draw of
all the randomness. The main result pools six repeats; any further repeat only needs its number.

**Paired setups.** All setups use the same addresses, so PhyKAN network k and SiLU network k of
the same repeat, budget and stage train from the same episode starts and the same noise. Their
networks still differ, because the network types differ. This pairing is what the paired test in
section 9 uses.

## 8. The two measures

1. **No-drop networks:** how many of the final networks never drop from any of the 100 starts. The figures and the
   conclusions use this.
2. **Score:** the mean of 0.9^d per network (d = drops), as in the tie-break of the picking. It also gives credit to
   networks that drop only a few times. It is reported for each repeat, next to the first measure.

Most networks are all-or-nothing: they either never drop or drop from every start.

## 9. Statistical tests

At each budget, PhyKAN fixed is compared with each SiLU setup and with each ReLU setup. Each budget is its own system,
trained for a different length and with its own chosen learning rates, and asks its own question.
So the correction for multiple comparisons is made within each budget, over its 3 comparisons.

ReLU (added 20 December 2026, decided before any ReLU result was seen). The same three variants are
run with ReLU: no normalisation, fixed scale 1, batch norm from 1. They answer a second question,
PhyKAN vs ReLU, beside the first, PhyKAN vs SiLU. Each question has its own family: at each budget,
Holm over the 3 SiLU comparisons, and separately Holm over the 3 ReLU comparisons. The three
variants of each activation are not arbitrary extra tests; they are that model's fair versions.

- **On no-drop networks, within one repeat:** Fisher's exact test [1], two-sided, on the counts out of 450.
  Holm-corrected over the 3 comparisons at that budget [2].
- **On the score, within one repeat:** paired sign-flip permutation test [3] on the per-network score differences. The
  pairs are networks with the same network number (section 7). Two-sided, 100,000 random flips, seed 0.
  Holm-corrected over the 3 comparisons at that budget [2].
- **On no-drop networks, over the six repeats (the main result):** within each repeat, given the total number of no-drop networks of the two
  setups, the count of PhyKAN fixed follows the hypergeometric distribution of Fisher's test if the
  setups do not differ. The repeats are independent, so the total count over repeats has the
  convolution of these distributions, which we compute exactly and compare with the observed total
  (the exact Cochran–Mantel–Haenszel test; with one repeat it is Fisher's test). Holm within each
  budget, as above (`common/stats.py`, `cmh_exact`).
- The first plan had only the score test. The no-drop test was added because the figure shows no-drop counts, and
  it is the one we draw conclusions from. Within a single repeat the two tests do not always agree
  (`silu_repeat1.json` has both).

The intervals in the figures are 95% Wilson intervals [4, 5] for a proportion.

The code is `common/stats.py` (Fisher's test from SciPy, `scipy.stats.fisher_exact`).

References:
1. A. Agresti (1992). A survey of exact inference for contingency tables. *Statistical Science* 7(1), 131–153. https://doi.org/10.1214/ss/1177011454
2. S. Holm (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6(2), 65–70. https://www.jstor.org/stable/4615733
3. M. D. Ernst (2004). Permutation methods: a basis for exact inference. *Statistical Science* 19(4), 676–685. https://doi.org/10.1214/088342304000000396
4. E. B. Wilson (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association* 22(158), 209–212. https://doi.org/10.1080/01621459.1927.10502953
5. L. D. Brown, T. T. Cai, A. DasGupta (2001). Interval estimation for a binomial proportion. *Statistical Science* 16(2), 101–133. https://doi.org/10.1214/ss/1009213286

## 10. Code checks

- **Reproduction** (`cartpole/checks/reproduce.py`, about 1 minute; run after any change to the code):
  - the score, the rate choice (with its ties) and the Holm correction on hand-made cases;
  - every seed of repeats 1 to 6 (all networks, all streams, the test starts) distinct;
  - all 270 stored learning-rate choices of the six repeats recomputed from the stored networks: same rate, same
    shares and means;
  - networks retrained from scratch are bit-identical to the stored ones (weights, normalisation
    statistics, test episode lengths): one picking and one final network per setup, and one final
    network of the second batch;
  - the analysis recomputes `analysis/silu_repeat1.json` exactly.
- **Two trainers** (`cartpole/checks/agreement.py`): the compiled trainer and plain PyTorch are
  compared in 22 cases, with a limit of 10⁻¹² on every parameter. All the setups of this study are within it. One
  case is outside it: a larger PhyKAN shape that we do not use (4-3-3-3-1), with a difference of 10⁻¹¹ and identical
  episodes. The difference is rounding: in that case a falling pole amplifies the last digit of the action, and
  moving only that digit in PyTorch already changes its result about 100 times more than in most other seeds.
- **Drift** (`cartpole/checks/drift/`): over long training, rounding-level differences grow. The plain
  PyTorch trainer against itself, with one weight nudged by 10⁻¹⁴, diverges the same way. So a single
  network is reproducible bit for bit only on the same machine; results over many networks are what count.

## 11. Reproducing

Build the trainer once (needs a C++ compiler; PyTorch supplies the matrix library):

```
sh common/fast_trainer/build.sh
```

Python packages used: numpy, scipy, torch, matplotlib.

1. Repeats 1 to 6 of the seven setups compared, 450 final networks each (`--repeat 1`, then 2, 3, 4, 5, 6):
   ```
   python cartpole/run_budget.py --repeat 1 --only phykan/fixed_0.197 silu/no_normalisation silu/fixed_1/ silu/batchnorm_from_1 relu/
   ```
2. The three other setups of repeat 1, 50 final networks each:
   ```
   python cartpole/run_budget.py --repeat 1 --test-networks 50 --only phykan/batchnorm silu/fixed_0.394
   ```
3. Statistics: each repeat (`--repeat 1` to 6, `--group silu` and `relu`), the six repeats pooled, and the
   sensitivity analysis:
   ```
   python cartpole/analysis/budget450.py --repeat 1 --group silu
   python cartpole/analysis/pooled.py --repeats 6 --group silu
   python cartpole/analysis/pooled.py --repeats 6 --group relu
   python cartpole/analysis/sensitivity.py
   ```
4. Figures:
   ```
   python cartpole/figures/figure_pooled/make_figure.py --repeats 6
   python cartpole/figures/figure_pooled/make_figure.py --repeats 6 --group relu
   ```

To check that the code reproduces the stored results exactly (after any change to the code; about 1 minute):

```
python cartpole/checks/reproduce.py
```

It retrains networks from scratch and requires them to be bit-identical to the stored ones, recomputes every
stored learning-rate choice and the 450-network analysis, and prints PASS or FAIL.

On 4 CPU cores, one repeat of step 1 takes about 8 hours. An interrupted run resumes where it stopped.

Networks go to `cartpole/results/budget/networks/repeat_<n>/standard_12deg/`, with one folder per
setup and budget. Each holds `choice.json` and one `.npz` file per network: its weights, the
normalisation statistics, training episode lengths and test episode lengths. The statistics go to
`cartpole/results/budget/analysis/`, and the report and summary are in `cartpole/results/budget/report/`.

## 12. Not done yet

- **Mean episode length as an alternative measure,** to see whether it changes any result.
- **Larger networks.**
