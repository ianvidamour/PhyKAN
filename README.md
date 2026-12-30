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

PhyKAN 4-1 (13 parameters) has no hidden layer. It learns when the mean of its output sum is subtracted during
training, as the fixed rule does at every hidden node ([common/CENTRING.md](common/CENTRING.md)); the trained network
is the plain 4-1. Without this it did not learn: at most about 10% of its networks never dropped the pole. Its output
gain limits are ±32 for the corner filter and ±8 for the Q filter, from the slope the task needs at the upright state.

### Every network, with three critics

![Final performance of every network](cartpole/figures/figure_final_performance/outputs/figure_final_performance.png)

The percentage of networks that never drop the pole after the longest training (350k steps), grouped by number of
parameters. The critic is the network that judges the actions during training. We make it smaller (64, 16 or 8 units
per layer) to make the feedback less reliable. On the right, "best" is the highest percentage of the group: with a
star if it is significantly higher than every other network of the group, with n.s. if not. Each other network has a
star if it is significantly lower than the best.

- **19 parameters:** the two PhyKANs and the sigmoid without normalisation do not differ significantly with any critic.
  SiLU with a fixed scale and both ReLU networks are significantly lower than the best with every critic.
- **15–16 parameters:** PhyKAN with the Q filter has the highest percentage with every critic, significantly so with
  the two smaller ones.
- **13 parameters:** with the two smaller critics, the sigmoid without normalisation is significantly better than every
  other network. With the 64-unit critic, SiLU without normalisation is significantly better than both PhyKANs; the
  sigmoid has not been measured there yet.

Each point: 450 new networks per repeat, six repeats (2700 networks), each network tested from 500 starts for
100 s. Paired t-test over the six repeats on the percentage of reliable networks of each repeat, Holm's
correction within each budget. The first two figures compare PhyKAN with three SiLU networks, and the last one compares
the best network with every other of its size. More comparisons need a stricter correction, so a difference can be
significant in the first figures and not in the last.

The method, with its diagram: [`cartpole/methods/methods.pdf`](cartpole/methods/methods.pdf).

## Map

```
PhyKAN_normalisation/
├── common/                      shared by every experiment
│   ├── phykan.py                PhyKAN: band-pass filter edges, sigmoid node
│   ├── FILTER_PARAMETERISATION.md    Derivation of the Q filter and the original sharpness bound
│   ├── CENTRING.md              Why the mean of a sum of PhyKAN edges is subtracted
│   ├── figures/                 the figure of FILTER_PARAMETERISATION.md
│   ├── mlp.py                   MLP: linear layers, activation silu, relu or sigmoid
│   ├── network.py               the network frame for both (shape, normalisation, output)
│   ├── normalisation.py         fixed / batchnorm / none, one class
│   ├── constants.py             the rule's constants (scale 0.19708...)
│   ├── seeds.py                 every seed, from one root number (numpy SeedSequence)
│   ├── selection.py             the method's settings and the rate choice (lexicographic order, tie test)
│   ├── stats.py                 paired t-test over repeats, sign-flip test, Holm correction, Wilson intervals
│   ├── ppo.py                   PPO in plain PyTorch (reference)
│   ├── fast_trainer/            the same PPO compiled in C++ (trainer.cpp, bridge.py, build.sh)
│   └── figkit/                  figure kit, copied unchanged (see SOURCE.txt)
├── cartpole/                    experiment: CartPole with PPO, PhyKAN against standard networks
│   ├── cartpole.py, cartpole.hpp    the task (Python, and C++ for the fast trainer)
│   ├── setups.py                the table of networks, by number of parameters
│   ├── method.py                the method: per budget, choose the learning rate, then train and test new networks
│   ├── run_cartpole.py          the script that runs it: choose the networks and critics, press Run
│   ├── arrange_results.py       moves results stored before 30 December 2026 into the present folders
│   ├── methods/                 methods.tex and methods.pdf, the protocol diagram, references
│   ├── checks/                  agreement.py (C++ = PyTorch), drift.py (rounding over long training),
│   │                            start_policy.py (the untrained policies)
│   ├── figures/                 figure_main (19 and 23 parameters), figure_small (13 to 16),
│   │                            figure_final_performance (every network and critic, after the longest training),
│   │                            budget_figure.py (shared code), theme.py (colours)
│   ├── results/
│   │   ├── networks/parameters_<count>/<network>/critic_<width>/repeat_<n>/budget_<steps>/
│   │   │       (each rate choice in choice.json; the trained networks, .npz, are not in git)
│   │   └── analysis/start_policy.json   the untrained policies (checks/start_policy.py)
│   └── obsolete/                on disk only: budget/ (protocol 1, its code in commit 34e284f) and budget_protocol2/
│                                (the validation and test sets that every repeat shared before 26 December 2026)
├── fourier/                     experiment: small PhyKANs (61 parameters) on smooth, less smooth and not smooth
│   │                            functions, against additive and standard networks; its own README.md and METHODOLOGY.md
│   ├── smoothness/, choose.py, compare.py    the code
│   ├── figures/                 one folder per figure: its script, its geometry (figure.toml) and its outputs
│   │                            (outputs/); the main figure also has its data tables (extracted_data/)
│   ├── results/                 choose/ and measure/ (every training run, .npz, not in git), logs/
│   ├── reparametrization/       a pilot with its own README.md, figures/ and results/
│   └── obsolete/                on disk only: the earlier Fourier work
├── regression/                  experiment: does a PhyKAN with many layers learn; its own README.md
│   ├── run_regression.py        the script that runs it: press Run
│   ├── functions.py             the six functions
│   ├── figures/figure_depth/    error against the number of hidden layers
│   ├── results/networks/        each rate choice in choice.json; the trained networks, .npz, are not in git
│   └── obsolete/                on disk only: the earlier study, its code in commit 299d832c
└── zips/                        the trained networks as zip files (not in git), with their checksums and the script
                                 that makes them; its own README.md
```

**The same layout in every experiment.** The code sits at the top of the experiment's folder. Under it, `figures/`
holds the figures, `results/` everything the runs produced, and `obsolete/` earlier work. `obsolete/` is on disk only
and never in git, and nothing reads it. The large files of `results/` (the trained networks, `.npz`) are not in git either.

**One standard for the PhyKAN.** `common/phykan.py` holds the values of the paper (arXiv:2606.23742, section 4.2):
inputs encoded as 10^(3.65 + 1.5 x), corners 10^(3.65 + 1.9 σ), gains in [−1.5, 1.5]. All three studies use it,
with a wider limit on the output edges in three places, marked where they occur: ±8 in the CartPole PhyKAN with 16
parameters (4-1-1), ±32 (corner filter) and ±8 (Q filter) in the one with 13 (4-1), and ±30 in the Fourier study.

## Running

Build the fast trainer once (needs a C++ compiler; PyTorch provides the matrix library):

```
sh common/fast_trainer/build.sh
```

Python packages used: numpy, scipy, torch, matplotlib.

Every CartPole network has one line in the table of `cartpole/setups.py`. Its name gives the unit, the normalisation
and the number of parameters, for example "PhyKAN fixed 19" or "Sigmoid none 13". Networks are compared at the same
number of parameters, within 5%.

`cartpole/run_cartpole.py` runs them. Choose the networks and critics at the top of the file and press Run, or name
them on the command line:

```
python cartpole/run_cartpole.py --networks "PhyKAN fixed 19" "SiLU none 19" --critics 64 --workers 12
```

`--networks` also takes a part of a name: "mean only" runs every network with only the mean subtracted. `--critics` is
the width of the two hidden layers of the PPO critic: 64, 16 or 8. `--workers` is the number of networks trained at the
same time, about the number of fast processor cores; the results do not depend on it.

Each network runs with six repeats. The training budgets are 0 to 350k steps, every 50k, with the 64-unit critic, and
0, 50k, 150k, 250k and 350k with the smaller ones. An interrupted run continues where it stopped. Run again over stored
networks, it repeats every rate choice and trains nothing.

To add a network, add a line to the table.

The figures:

```
python cartpole/figures/figure_main/extract_data.py
python cartpole/figures/figure_main/make_figure.py
python cartpole/figures/figure_small/extract_data.py
python cartpole/figures/figure_small/make_figure.py
python cartpole/figures/figure_final_performance/extract_data.py
python cartpole/figures/figure_final_performance/make_figure.py
```

Check of the trainer:

```
python cartpole/checks/agreement.py            # C++ trainer = PyTorch, every setup
```

`python common/figkit/tests/demo_figure/make_figure.py` checks figkit itself.
