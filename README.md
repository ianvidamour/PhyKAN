# PhyKAN normalisation

Experiments on normalising PhyKAN networks (arXiv:2606.23742), compared with standard networks (MLP).

Developed by Eleni Vasilaki, with the help of Claude (Anthropic) and Codex (OpenAI).

The shared code is in `common/`. Each experiment has its own folder, which holds its code, its results and its report.

## CartPole: reliability per training budget

![The process (a) and no-drop networks per budget (b)](cartpole/figures/figure_budget/outputs/figure_budget.png)

From 150k training steps on, PhyKAN with the fixed normalisation (19 parameters) has the most
controllers that never drop the pole. At 300k, 448 of 450 never drop, significantly better than all
three SiLU setups.

- Report: [`cartpole/results/budget/REPORT_450.md`](cartpole/results/budget/REPORT_450.md)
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
└── cartpole/                    experiment: CartPole with PPO, PhyKAN against SiLU
    ├── METHODOLOGY.md           the method in full
    ├── cartpole.py, cartpole.hpp    the task (Python, and C++ for the fast trainer)
    ├── setups.py                the named setups, results folders, building and saving a network
    ├── run_budget.py            per budget: pick the learning rate, then train and test new networks
    ├── analysis/budget450.py    the statistics of the 450 final networks
    ├── checks/                  reproduce.py (stored results reproduced exactly), agreement.py (C++ = PyTorch),
    │                            drift/ (rounding differences over long training)
    ├── figures/                 figure_budget (figkit), theme.py (colours per setup)
    └── results/budget/          REPORT_450.md, results450.json,
                                 repeat_1/standard_12deg/<network>/<normalisation>/<shape>/budget_<steps>/
```

## Running

Build the fast trainer once (needs a C++ compiler; PyTorch provides the matrix library):

```
sh common/fast_trainer/build.sh
```

The commands that made the stored results, the statistics and the figure are in
`cartpole/METHODOLOGY.md`, section 11. Every network is stored as a `.npz` file; these files are not
in git (about 240 MB).

Checks:

```
python cartpole/checks/reproduce.py            # the code reproduces every stored result exactly
python cartpole/checks/agreement.py            # C++ trainer = PyTorch, every setup
```

`python common/figkit/tests/demo_figure/make_figure.py` checks figkit itself.
