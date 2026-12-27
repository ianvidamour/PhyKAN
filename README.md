# PhyKAN normalisation

Experiments on normalising PhyKAN networks (arXiv:2606.23742), compared with standard networks (MLP).

Led by Eleni Vasilaki, who designed the method of the comparison study. The normalisation study for deep networks
was developed with Codex (OpenAI), including the deep network, the fix for σ, and the proposed architecture and test;
Codex was also used for the pilot studies of the comparison and for checks. Claude (Anthropic) checked that code and
rewrote it, and wrote all the code in this repository, including a fast C++ trainer checked against PyTorch. It also
set up the seeds and the statistical tests, ran all the simulations, and drafted the analyses, figures and reports.

The shared code is in `common/`. Each experiment has its own folder, which holds its code, its results and its report.

## PhyKAN filters

The [shared derivation](common/FILTER_PARAMETERISATION.md) shows how the original gain and two cutoff frequencies
determine the peak amplitude, centre frequency and sharpness. The Q filter learns these three quantities independently.
The figure shows why the original cascade is limited to $Q\leq 0.5$ and how the extension permits narrower peaks.

## CartPole: reliability per training budget

![PhyKAN against SiLU, six repeats pooled](cartpole/figures/figure_protocol2/outputs/figure_protocol2.png)

PhyKAN (19 parameters) is compared with SiLU networks of the same size without normalisation, with a fixed
scale and with batch normalisation. At every budget from 150k steps on, PhyKAN has significantly more networks
that never drop the pole than all three SiLU setups; at 350k, 99.4% of its networks, against 91.7–94.6%. It is
also ahead of SiLU without normalisation and with a fixed scale at 50k and 100k; there, batch normalisation and
PhyKAN do not differ significantly.

Each point: 450 new networks per repeat, six repeats (2700 networks), each network tested from 500 starts for
100 s. Exact paired test (McNemar) pooled over the repeats, Holm's correction within each budget.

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
│   ├── stats.py                 exact McNemar test, sign-flip test, Holm correction, Wilson intervals
│   ├── ppo.py                   PPO in plain PyTorch (reference)
│   ├── fast_trainer/            the same PPO compiled in C++ (trainer.cpp, bridge.py, build.sh)
│   └── figkit/                  figure kit, copied unchanged (see SOURCE.txt)
├── cartpole/                    experiment: CartPole with PPO, PhyKAN against SiLU and ReLU
    ├── cartpole.py, cartpole.hpp    the task (Python, and C++ for the fast trainer)
    ├── setups.py                the named setups, results folders, building and saving a network
    ├── run_budget.py            the method: per budget, choose the learning rate, then train and test new networks
    ├── methods/                 methods.tex and methods.pdf, the protocol diagram, references
    ├── checks/                  agreement.py (C++ = PyTorch), drift/ (rounding over long training),
    │                            start_policy.py (the untrained policies)
    ├── figures/                 figure_protocol2 (the result), theme.py (colours per setup)
    └── results/
        ├── budget_protocol2_repeat_sets/networks/
        │       repeat_1 … repeat_6/standard_12deg/<network>/<normalisation>/<shape>/budget_<steps>/
        │       (each rate choice in choice.json; the trained networks, .npz, are not in git)
        └── budget_protocol2/    record: the results with the validation and test sets that every repeat
                                 shared before 26 December 2026
├── fourier/                     experiment: small PhyKANs (61 parameters) on smooth, less smooth and not smooth
│                                functions, against additive and standard networks; its own README.md and METHODOLOGY.md
│   └── obsolete/                earlier Fourier work: on disk only, not in git
└── regression/                  experiment: training a deep PhyKAN with the normalisation rule; report PhyKAN_short.pdf
```

**One standard for the PhyKAN.** `common/phykan.py` holds the values of the paper (arXiv:2606.23742, section 4.2):
inputs encoded as 10^(3.65 + 1.5 x), corners 10^(3.65 + 1.9 σ), gains in [−1.5, 1.5]. All three studies use it.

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

**The PhyKAN with the Q filter.** The same network as "PhyKAN fixed" (19 parameters), with the Q filter of
`common/phykan.py` on every edge: a centre and a trained sharpness Q instead of two corners. It starts as the same function,
shares its seeds (so the two are paired), and `cartpole/checks/agreement.py` checks it like the other setups. To run
all six repeats on a machine with many cores, for example in the cloud, give the number of networks to train at once:

```
sh cartpole/run_cloud.sh 32
```

It builds the trainer, runs the agreement check, then `run_budget.py --setups q` for every budget and repeat; it can be
stopped and started again. Copy `cartpole/results/budget_protocol2_repeat_sets/networks/` back to combine its networks
with the other setups.

The figure:

```
python cartpole/figures/figure_protocol2/extract_data.py
python cartpole/figures/figure_protocol2/make_figure.py
```

Check of the trainer:

```
python cartpole/checks/agreement.py            # C++ trainer = PyTorch, every setup
```

`python common/figkit/tests/demo_figure/make_figure.py` checks figkit itself.
