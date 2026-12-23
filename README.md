# PhyKAN normalisation

Experiments on normalising PhyKAN networks (arXiv:2606.23742), compared with standard networks (MLP).

Led by Eleni Vasilaki, who designed the method of the comparison study. The normalisation study for deep networks
was developed with Codex (OpenAI), including the deep network, the fix for σ, and the proposed architecture and test;
Codex was also used for the pilot studies of the comparison and for checks. Claude (Anthropic) checked that code and
rewrote it, and wrote all the code in this repository, including a fast C++ trainer checked against PyTorch. It also
set up the seeds and the statistical tests, ran all the simulations, and drafted the analyses, figures and reports.

The shared code is in `common/`. Each experiment has its own folder, which holds its code, its results and its report.

## CartPole: reliability per training budget

![PhyKAN against SiLU, six repeats pooled](cartpole/figures/figure_pooled/outputs/figure_pooled_6.png)

With 19 parameters, PhyKAN gives the most reliable controller once it is trained enough. From 150k training
steps on it comes first at every budget. At 300k and 350k, 98.7% and 99.5% of PhyKAN networks hold the pole
for the full 100 s from all 100 starts, against 93–97% for the SiLU setups.

PhyKAN is significantly better than all three SiLU setups at 150k, 250k, 300k and 350k (p < 0.01 for every
comparison), and better than SiLU none and SiLU fixed 1 at 200k (p < 0.01). At 200k it is also ahead of SiLU
with batch normalisation, without significance (p = 0.056). At 100k SiLU with batch normalisation is ahead; at
50k the differences are at the edge of significance in both directions.

![PhyKAN against ReLU, six repeats pooled](cartpole/figures/figure_pooled/outputs/figure_pooled_6_relu.png)

Against ReLU (none, fixed 1, batch normalisation; six repeats, same seeds), PhyKAN is significantly better
than all three ReLU setups at every budget, from 50k on (every Holm p below 10⁻⁸), and ahead of each in every
repeat.

Seven budgets, each compared on its own; 450 final networks per setup and budget in each repeat, 2700 per
point over six repeats. Each setup gets its own learning rate at each budget: the rate with the most
networks, out of 25, that never drop the pole, the same criterion by which the final networks are judged. The conclusions are the
same with the earlier criterion (mean score) and with another tie-break parameter.

- Summary: [`cartpole/results/budget/report/SUMMARY.md`](cartpole/results/budget/report/SUMMARY.md)
- Report: [`cartpole/results/budget/report/REPORT.md`](cartpole/results/budget/report/REPORT.md)
- Full methods (how the learning rate is picked, the 100-start, 100-second test, seeds, statistics,
  how to reproduce): [`cartpole/METHODOLOGY.md`](cartpole/METHODOLOGY.md)

## Map

```
PhyKAN_normalisation/
├── common/                      shared by every experiment
│   ├── phykan.py                PhyKAN: band-pass filter edges, sigmoid node
│   ├── mlp.py                   MLP: linear layers, activation silu or relu
│   ├── network.py               the network frame for both (shape, normalisation, output)
│   ├── normalisation.py         fixed / batchnorm / none, one class
│   ├── constants.py             the rule's constants (scale 0.19708...)
│   ├── seeds.py                 every seed, from one root number (numpy SeedSequence)
│   ├── selection.py             the method's settings, the network score, the rate choice
│   ├── stats.py                 paired sign-flip test, Fisher, Holm, Wilson intervals
│   ├── ppo.py                   PPO in plain PyTorch (reference)
│   ├── fast_trainer/            the same PPO compiled in C++ (trainer.cpp, bridge.py, build.sh)
│   └── figkit/                  figure kit, copied unchanged (see SOURCE.txt)
└── cartpole/                    experiment: CartPole with PPO, PhyKAN against SiLU and ReLU
    ├── METHODOLOGY.md           the method in full
    ├── cartpole.py, cartpole.hpp    the task (Python, and C++ for the fast trainer)
    ├── setups.py                the named setups, results folders, building and saving a network
    ├── run_budget.py            per budget: pick the learning rate, then train and test new networks
    ├── analysis/                the statistics: budget450.py (each repeat), pooled.py (repeats pooled),
    │                            sensitivity.py (other ways of picking the rate), subsampling.py, repeats.py
    ├── checks/                  reproduce.py (stored results reproduced exactly), agreement.py (C++ = PyTorch),
    │                            drift/ (rounding differences over long training)
    ├── figures/                 one folder per figure (figkit), theme.py (colours per setup)
    └── results/budget/
        ├── report/              REPORT.md, SUMMARY.md and their PDFs
        ├── analysis/            the statistics: silu_repeat1.json … silu_repeat6.json, silu_pooled6.json,
        │                        relu_repeat1.json … relu_repeat6.json, relu_pooled6.json, sensitivity.json, ...
        └── networks/            repeat_1 … repeat_6/standard_12deg/<network>/<normalisation>/<shape>/budget_<steps>/
                                 (each rate choice in choice.json; the trained networks, .npz, are not in git)
```

## Running

Build the fast trainer once (needs a C++ compiler; PyTorch provides the matrix library):

```
sh common/fast_trainer/build.sh
```

The commands that made the stored results, the statistics and the figure are in
`cartpole/METHODOLOGY.md`, section 11. Every network is stored as a `.npz` file; these files are not
in git (about 2 GB).

Checks:

```
python cartpole/checks/reproduce.py            # the code reproduces every stored result exactly
python cartpole/checks/agreement.py            # C++ trainer = PyTorch, every setup
```

`python common/figkit/tests/demo_figure/make_figure.py` checks figkit itself.
