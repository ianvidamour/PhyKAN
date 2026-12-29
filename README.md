# PhyKAN normalisation

Experiments on normalising PhyKAN networks (arXiv:2606.23742), compared with standard networks (MLP).

Eleni Vasilaki designed the method of the comparison study.

**Codex (OpenAI).** The normalisation study for deep networks was developed with Codex: the deep network, the fix
for σ, and the proposed architecture and test. Codex was also used for pilot studies across all the simulations, and
for checks. Part of the code in this repository is Codex's.

**Claude (Anthropic).** Claude checked Codex's code, cleaned it up, rewrote it, and brought it together with its own
code into the shared code of this repository. Claude wrote the rest of the code, including a fast C++ trainer
checked against PyTorch. It also set up the seeds and the statistical tests, ran all the simulations, and drafted
the analyses, figures and reports. Claude also analysed results, and debugged why a PhyKAN without a hidden layer did
not train on CartPole.

The shared code is in `common/`. Each experiment has its own folder, which holds its code, its results and its report.

## PhyKAN filters

The [shared derivation](common/FILTER_PARAMETERISATION.md) shows how the original gain and two cutoff frequencies
determine the peak amplitude, centre frequency and sharpness. The Q filter learns these three quantities independently.
The figure shows why the original cascade is limited to $Q\leq 0.5$ and how the extension permits narrower peaks.

## CartPole: reliability per training budget

![PhyKAN against SiLU, six repeats pooled](cartpole/figures/figure_main/outputs/figure_main.png)

PhyKAN (19 parameters) is compared with SiLU networks of 19 weights and biases without normalisation, with a fixed
scale and with batch normalisation (which adds a scale and a shift per hidden unit: 23 parameters). PhyKAN is drawn with two filters: the corner filter of the paper, and the Q
filter, which also learns the sharpness of its peak. The corner filter learns faster (better than the Q filter at
50k and 100k steps) and does not differ significantly from it afterwards. From 250k steps on, it has significantly
more networks that never drop the pole than all three SiLU setups; at 350k, 99.4% of its networks, against
91.7–94.6%. The narrowest margin is against SiLU without normalisation (Holm p 0.03 to 0.045 from 250k on); at 350k
PhyKAN is ahead in all six repeats.

![The smaller networks, six repeats pooled](cartpole/figures/figure_small/outputs/figure_small.png)

The smaller networks: PhyKAN 16 against SiLU 13 and 15. The PhyKAN's output edge has the gain limit ±8 (all its
other edges ±1.5). Here the Q filter learns faster (better than the corner filter at 50k and 100k steps) and does not
differ significantly from it afterwards. It is better than SiLU with a fixed scale and with batch
normalisation at almost every budget, and does not differ from SiLU without normalisation except at 100k (SiLU
ahead) and 200k (PhyKAN ahead); from 250k on the two match.

PhyKAN 4-1 (13 parameters, no hidden layer; output gain limits 32 for the corner filter and 8 for the Q filter, from
the slope the task needs at the upright state) did not learn CartPole as first tried on 29 December 2026, without
normalisation and with the fixed rule on its inputs: at most about 10% of its networks never drop. It learns when
the mean of its output sum is subtracted during training, as the fixed rule does at every hidden node
([common/CENTRING.md](common/CENTRING.md)); the trained network is the plain 4-1. Its runs under the protocol
(`--setups smallest`) are in progress: in repeat 1, at 250k steps, 88% of the corner-filter networks and 73% of the
Q-filter networks never drop.

Each point: 450 new networks per repeat, six repeats (2700 networks), each network tested from 500 starts for
100 s. Paired t-test over the six repeats on the percentage of reliable networks of each repeat, Holm's
correction within each budget.

The method, with its diagram: [`cartpole/methods/methods.pdf`](cartpole/methods/methods.pdf).

## Map

```
PhyKAN_normalisation/
├── common/                      shared by every experiment
│   ├── phykan.py                PhyKAN: band-pass filter edges, sigmoid node
│   ├── FILTER_PARAMETERISATION.md    Derivation of the Q filter and the original sharpness bound
│   ├── mlp.py                   MLP: linear layers, activation silu or relu
│   ├── network.py               the network frame for both (shape, normalisation, output)
│   ├── normalisation.py         fixed / batchnorm / none, one class
│   ├── constants.py             the rule's constants (scale 0.19708...)
│   ├── seeds.py                 every seed, from one root number (numpy SeedSequence)
│   ├── selection.py             the method's settings and the rate choice (lexicographic order, tie test)
│   ├── stats.py                 paired t-test over repeats, sign-flip test, Holm correction, Wilson intervals
│   ├── ppo.py                   PPO in plain PyTorch (reference)
│   ├── fast_trainer/            the same PPO compiled in C++ (trainer.cpp, bridge.py, build.sh)
│   └── figkit/                  figure kit, copied unchanged (see SOURCE.txt)
├── cartpole/                    experiment: CartPole with PPO, PhyKAN against SiLU
│   ├── cartpole.py, cartpole.hpp    the task (Python, and C++ for the fast trainer)
│   ├── setups.py                the named setups, results folders, building and saving a network
│   ├── run_budget.py            the method: per budget, choose the learning rate, then train and test new networks
│   ├── methods/                 methods.tex and methods.pdf, the protocol diagram, references
│   ├── checks/                  agreement.py (C++ = PyTorch), drift/ (rounding over long training),
│   │                            start_policy.py (the untrained policies)
│   ├── figures/                 figure_main (the main comparison), figure_small (the smaller networks),
│   │                            budget_figure.py (their shared code), theme.py (colours per setup)
│   ├── results/
│   │   ├── networks/repeat_1 … repeat_6/standard_12deg_critic<width>/<network>/<normalisation>/<shape>/budget_<steps>/
│   │   │       (each rate choice in choice.json; the trained networks, .npz, are not in git)
│   │   └── analysis/start_policy.json   the untrained policies (checks/start_policy.py)
│   └── obsolete/                on disk only: budget/ (protocol 1, its code in commit 34e284f) and budget_protocol2/
│                                (the validation and test sets that every repeat shared before 26 December 2026)
├── fourier/                     experiment: small PhyKANs (61 parameters) on smooth, less smooth and not smooth
│   │                            functions, against additive and standard networks; its own README.md and METHODOLOGY.md
│   ├── smoothness/, choose.py, compare.py    the code
│   ├── figures/                 the figure, its data tables (data/) and its outputs (outputs/)
│   ├── results/                 choose/ and measure/ (every training run, .npz, not in git), logs/
│   ├── reparametrization/       a pilot with its own README.md, figures/ and results/
│   └── obsolete/                on disk only: the earlier Fourier work
└── regression/                  experiment: training a deep PhyKAN with the normalisation rule; its own README.md
    ├── phykan.py, results.py, compare.py, figures.py, node_plot.py    the code
    ├── data/                    the measurements
    ├── results/                 the comparisons computed from them (compare.py), the example's output
    ├── figures/                 the figures of the report
    └── report/                  PhyKAN_short.tex and PhyKAN_short.pdf
```

**The same layout in every experiment.** The code sits at the top of the experiment's folder. Under it, `figures/`
holds the figures, `results/` everything the runs produced, and `obsolete/` earlier work. `obsolete/` is on disk only
and never in git, and nothing reads it. The large files of `results/` (the trained networks, `.npz`) are not in git either.

**One standard for the PhyKAN.** `common/phykan.py` holds the values of the paper (arXiv:2606.23742, section 4.2):
inputs encoded as 10^(3.65 + 1.5 x), corners 10^(3.65 + 1.9 σ), gains in [−1.5, 1.5]. All three studies use it, with a wider limit on the output edges in two places, marked where
they occur: ±8 in the smaller CartPole PhyKAN (4-1-1) and ±30 in the Fourier study.

## Running

Build the fast trainer once (needs a C++ compiler; PyTorch provides the matrix library):

```
sh common/fast_trainer/build.sh
```

Python packages used: numpy, scipy, torch, matplotlib.

The stored results, repeat by repeat (`--repeat 1` to `6`): the main comparison, then the smaller networks.

```
python cartpole/run_budget.py --repeat 1 --budgets 0 50000 100000 150000 200000 250000 300000 350000 --only phykan/fixed_0.197/4-1-1-1 silu/no_normalisation/4-2-2-1 silu/fixed_1/4-2-2-1 silu/batchnorm_from_1/4-2-2-1
python cartpole/run_budget.py --repeat 1 --setups small
```

**Using more of your computer.** `--workers n` trains n networks at the same time, one per processor core (default 4).
Results do not depend on it; only the time does. Use about as many as your fast cores: on a Mac,
`sysctl -n hw.perflevel0.physicalcpu` prints that number (12 on an M3 Max); on Linux, `nproc` prints all cores. For example:

```
python cartpole/run_budget.py --repeat 1 --workers 12
```

An interrupted run resumes. Run again over stored results, it recomputes every rate choice from the stored
networks and trains nothing. Every network is stored as a `.npz` file; these files are not in git.

**The PhyKAN with the Q filter.** The same networks as "PhyKAN fixed" (19 parameters) and "PhyKAN fixed 4-1-1 gain 8"
(16 parameters), with the Q filter of `common/phykan.py` on every edge: a centre and a trained sharpness Q instead of two
corners. Each starts as the same function as its corner-filter counterpart, shares its seeds (so the two are paired),
and `cartpole/checks/agreement.py` checks it like the other setups. To run all six repeats of the 19-parameter network
on a machine with many cores, for example in the cloud, give the number of networks to train at once:

```
sh cartpole/run_cloud.sh 32
```

It builds the trainer, runs the agreement check, then `run_budget.py --setups q --only 4-1-1-1` for every budget and
repeat; it can be stopped and started again. The 16-parameter network was run with
`python cartpole/run_budget.py --repeat <r> --workers 4 --setups q --only output_gain8` for repeats 1 to 6. Copy `cartpole/results/networks/` back to combine its networks
with the other setups.

**A smaller critic.** Every network above is trained with the PPO critic 4-64-64-1. `--critic-width 16` (or 8) trains
with a 4-16-16-1 (or 4-8-8-1) critic instead; the width is part of every results folder's name
(`standard_12deg_critic64`, `standard_12deg_critic16`, `standard_12deg_critic8`), so the results never mix. The stored
16-unit and 8-unit results are the ten setups of both figures at budgets 0, 50k, 150k, 250k and 350k, six repeats, run
repeat by repeat with (shown for the 8-unit critic; `--critic-width 16` for the other)

```
python cartpole/run_budget.py --repeat 1 --critic-width 8 --budgets 0 50000 150000 250000 350000 --only phykan/fixed_0.197/4-1-1-1 silu/
python cartpole/run_budget.py --repeat 1 --critic-width 8 --budgets 0 50000 150000 250000 350000 --setups q --only 4-1-1-1
python cartpole/run_budget.py --repeat 1 --critic-width 8 --budgets 0 50000 150000 250000 350000 --setups small
python cartpole/run_budget.py --repeat 1 --critic-width 8 --budgets 0 50000 150000 250000 350000 --setups q --only output_gain8
```

The 16-unit critic was also run at 200k for the five setups of the main figure, six repeats, with
`--budgets 200000` in the first two commands.

The figures:

```
python cartpole/figures/figure_main/extract_data.py
python cartpole/figures/figure_main/make_figure.py
python cartpole/figures/figure_small/extract_data.py
python cartpole/figures/figure_small/make_figure.py
```

Check of the trainer:

```
python cartpole/checks/agreement.py            # C++ trainer = PyTorch, every setup
```

`python common/figkit/tests/demo_figure/make_figure.py` checks figkit itself.
