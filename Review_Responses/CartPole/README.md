# CartPole review experiments

This directory consolidates the continuous CartPole review-response work. The
Python files are the executable source of truth; saved arrays and checkpoints are
scientific evidence, not interchangeable outputs.

## Studies

- `PhyKAN_2filt/`: two-filter PhyKAN DDPG and PPO, including PPO initialisation,
  architecture, continuation, isolation, and tuning explorations. Start with
  `CartPole_Review_Overview.ipynb`.
- `SiLU_DDPG/`: SiLU MLP DDPG baseline. Start with
  `SiLU_Cartpole_Overview.ipynb`.
- `ReLU_DDPG/`: ReLU MLP DDPG comparison using the same architecture and
  training settings as `SiLU_DDPG/`. Results default to its `Model_Data/`
  directory and include `Activation=ReLU` in every filename.

## Simulation data layout

Simulation outputs are grouped first by study, then by model family and the
architecture or experimental change where that study tunes those factors.
The tree below shows the data-bearing directories; individual run files are
intentionally collapsed because some sweeps contain hundreds of seed-level
files.

```text
CartPole/
├── Hyperparameter Tuning/
│   ├── KANs/
│   │   └── DDPG/
│   │       ├── 6-filter 2-hidden-layers/   # saved 6-filter KAN network checkpoints
│   │       └── 2-filter 3-hidden-layers/   # default destination for its tuning runner
│   └── MLPs/
│       └── DDPG/
│           ├── ReLU/3-hidden-layers/       # default destination for ReLU tuning
│           └── SiLU/3-hidden-layers/       # default destination for SiLU tuning
├── PhyKAN_2filt/
│   ├── DDPG_Results/                       # two-filter DDPG sweep
│   ├── PPO_Results/
│   │   ├── Sweep/                          # PhyKAN PPO, 3 hidden layers
│   │   ├── Sweep_1L/                       # PhyKAN PPO, 1 hidden layer
│   │   ├── Sweep_2L/                       # PhyKAN PPO, 2 hidden layers
│   │   ├── MLP_Sweep/                      # Tanh MLP PPO, 3 hidden layers
│   │   ├── MLP_Sweep_1L/
│   │   ├── MLP_Sweep_2L/
│   │   ├── Action_Noise/
│   │   ├── Actor_Initialisation/
│   │   ├── Audit_Corrected/
│   │   ├── Continuation/
│   │   ├── Continuation_FeedbackExploration/
│   │   ├── Continuation_GAE099/
│   │   ├── Continuation_HigherLR/
│   │   ├── Continuation_KL002/
│   │   ├── Continuation_LongHorizon/
│   │   ├── Continuation_ValueScale/
│   │   ├── Continuation_WideStarts/
│   │   ├── Critic_Fit/
│   │   ├── Critic_Learning_Rate/
│   │   ├── Critic_Swap/
│   │   ├── Isolation/
│   │   ├── OutputGains/
│   │   ├── Small_PhyKAN_Diagnosis/
│   │   ├── Tuning/
│   │   └── Value_Scale/
│   └── MLP_CartPole_HPC_Tuning/
│       ├── ReLU_DDPG/Model_Data/
│       └── SiLU_DDPG/Model_Data/
├── PPO_Activation_Normalisation/
│   ├── PPO_Results/Sweep/
│   ├── PPO_Results/Sweep_1L/
│   ├── PPO_Results/Sweep_2L/
│   └── Validation/                         # 1L/, 2L/, 3L/
├── PPO_Minibatch_Normalisation/
│   ├── PPO_Results/Sweep/
│   ├── PPO_Results/Sweep_1L/
│   ├── PPO_Results/Sweep_2L/
│   └── Validation/                         # 1L/, 2L/, 3L/, Resume/
├── ReLU_DDPG/Model_Data/                   # ReLU MLP DDPG runs and sweep logs
├── SiLU_DDPG/Model_Data/                   # SiLU MLP DDPG runs
└── figures/                                # derived plots and summary tables
```

The KAN DDPG tuning archive contains 1,500 `.pt` actor/critic checkpoints for
the 6-filter, two-hidden-layer study: widths 5, 10 and 30; actor/critic learning
rates from the 5×5 grid; and 10 runs per setting. The original zip is kept next
to the extracted checkpoints. That archive does not include trial-length
arrays. The runner can create actor, critic, and trial-length outputs for new
runs in the same directory.

The KAN tuning runners are in `PhyKAN_2filt/Hyperparameter Tuning/`. Their
defaults map to `Hyperparameter Tuning/KANs/DDPG/<filter-count and layer-count>/`.
The MLP tuning runners are in
`PhyKAN_2filt/MLP_CartPole_HPC_Tuning/Hyperparameter Tuning/`; their defaults
map to `Hyperparameter Tuning/MLPs/DDPG/<activation>/3-hidden-layers/`. Both
families still accept `--output-dir` to select a deliberate alternate location.
Widths, learning rates, and run numbers remain in filenames so each result can
be traced to its grid setting. Existing completed PPO and DDPG studies remain
under their established experiment directories, described below.

| Experiment | Model family / variant | Saved data location | Producer or entry point |
| --- | --- | --- | --- |
| DDPG actor/critic learning-rate grid | KAN, 6 filters, 2 hidden layers | `Hyperparameter Tuning/KANs/DDPG/6-filter 2-hidden-layers/` | `PhyKAN_2filt/Hyperparameter Tuning/KAN_CartPole_continuous_HPC_2L_tuning.py` |
| DDPG actor/critic learning-rate grid | KAN, 2 filters, 3 hidden layers | `Hyperparameter Tuning/KANs/DDPG/2-filter 3-hidden-layers/` | `PhyKAN_2filt/Hyperparameter Tuning/KAN_CartPole_continuous_HPC_tuning.py` |
| DDPG actor/critic learning-rate grid | MLP, ReLU or SiLU, 3 hidden layers | `Hyperparameter Tuning/MLPs/DDPG/<activation>/3-hidden-layers/` | `PhyKAN_2filt/MLP_CartPole_HPC_Tuning/Hyperparameter Tuning/NN_CartPole_continuous_HPC*_tuning.py` |
| DDPG width sweep | two-filter PhyKAN | `PhyKAN_2filt/DDPG_Results/` | `PhyKAN_2filt/run_ddpg_sweep.py` |
| DDPG width sweep | SiLU MLP | `SiLU_DDPG/Model_Data/` | `SiLU_DDPG/NN_CartPole_continuous_HPC.py` |
| DDPG activation comparison | ReLU MLP | `ReLU_DDPG/Model_Data/` | `ReLU_DDPG/NN_CartPole_continuous_HPC_ReLU.py` |
| PPO architecture sweeps | PhyKAN and Tanh MLP | `PhyKAN_2filt/PPO_Results/{Sweep*,MLP_Sweep*}/` | `PhyKAN_2filt/run_ppo_sweep.py`, `run_ppo_mlp_sweep.py` |
| PPO normalization comparison | PhyKAN, activation or minibatch normalization | respective `PPO_*_Normalisation/PPO_Results/` and `Validation/` | each folder's `run_ppo_sweep.py` and `summarise_sweep.py` |
| PPO follow-ups | PhyKAN, action noise, initialization, continuation, critic, value scale, output gains | matching named subfolders under `PhyKAN_2filt/PPO_Results/` | `PhyKAN_2filt/run_ppo_*.py` |

For scripts that take an output directory, relative paths are interpreted from
the caller's working directory; the defaults above are resolved from the
script location. Keep seed, width, layer count, and hyperparameters in either
the directory name or the output filename when adding a new study.

The two-filter and SiLU environment source files are byte-identical. The filter
lookup arrays in `PhyKAN_2filt/` are also byte-identical to
`Review_Responses/shared/filters/`.

## Execution audit

Validated on 9 December 2026 with the repository `.venv`:

- All CartPole Python source compiles.
- The CartPole method tests pass: 8/8.
- The SiLU method tests pass: 4/4.
- Short isolated DDPG, PPO, and SiLU runs each produced non-empty actor, critic
  or checkpoint, training-length, and/or evaluation-length outputs.
- DDPG sweep bookkeeping reports 100/100 jobs complete.
- The original PhyKAN PPO sweep has 100 completed width/seed jobs. Its completion
  markers reference existing files.
- SiLU data contains 100 actor, 100 critic, and 100 trial-length files.
- All 500 saved model/checkpoint files in the three primary result sets are
  readable as PyTorch ZIP archives.

These checks establish that the active scripts and stored artefacts are usable.
They do not reproduce the full 1000-episode DDPG or SiLU sweeps.

## Evidence status

### PhyKAN PPO sweep

The original sweep contains 10 seeds at each width
`5, 6, 7, 8, 9, 10, 15, 20, 25, 30`, trained for 100,000 environment steps and
evaluated for 20 deterministic episodes. The 100 evaluation arrays have valid
shape and values in the inclusive range 1--500.

This is the strongest candidate for a paper figure. It nevertheless has a
ceiling effect at widths 5--20 and a marked reduction in reliability at widths
25 and 30, so a figure should retain seed-level observations rather than show
only means. PPO exploratory runs under `PPO_Results/Isolation/` are primarily
single-seed or sparsely replicated studies and should be treated as exploratory.

Training performance should use the repository's established CartPole metric:
apply a causal exponential moving average with time constant 10 and
`alpha = 0.1`, take the maximum filtered value for each run, then report the mean
and population SD across runs. The filtered series starts at zero, matching
`Continuous_CartPole/PlotResults.py`. This is a training-series metric; the
separately saved deterministic evaluation arrays remain an evaluation metric.

### PhyKAN DDPG and SiLU DDPG

Both result sets contain 100 runs with 1000 saved episode lengths, but the arrays
are legacy floating-point outputs whose maximum is 499 and which contain no 500
values. The current scripts count a fully capped episode as 500. The historical
source convention stored the final continuation-loop index, so 499 is presumed
to represent a 500-transition capped episode for exploratory interpretation only.

This assumption cannot distinguish a genuine failure on transition 499 from an
episode that exhausted the legacy loop. Do not use these arrays for a
current-code paper claim without either rerunning the sweeps or explicitly
labelling the cap conversion as legacy-data handling. DDPG and SiLU learning
curves may be shown together only as exploratory summaries, with seed coverage,
training episodes, and the legacy 499 convention stated in the caption.

Using the maximum-EMA metric, the PhyKAN DDPG means across 10 seeds are 258.15,
403.06, 461.74, 498.81, 466.42, 499.00, 499.00, 499.00, 499.00, and 498.98 for
widths 5 through 30 respectively. The SiLU DDPG means are 419.07, 497.94,
497.16, 498.37, 461.10, 486.55, 466.17, 420.92, 465.05, and 498.61 for widths 20
through 250 respectively. The many values at 499 show that this metric is
dominated by the legacy cap for these runs.

The DDPG and SiLU width grids overlap at 20 and 30, but width alone is not a
parameter-equivalent model comparison.

## Candidate figure roles

1. **PPO robustness by width:** seed-level evaluation mean and/or cap fraction
   against width, with 10 seeds and 20 evaluation episodes per seed.
2. **DDPG versus SiLU training:** exploratory training summaries at overlapping
   widths 20 and 30, using the legacy 499 convention.
3. **PPO initialisation/tuning:** component checks only, after deciding which
   sufficiently replicated condition answers a defined question.

## DDPG parameter-scaling figure

`plot_ddpg_parameter_scaling.py` produces the four-series DDPG comparison in
`figures/ddpg_cartpole_parameter_scaling.png` and PDF, plus the plotted summary
table in `figures/ddpg_cartpole_parameter_scaling.csv`. The historical ReLU MLP
and six-filter KAN arrays are read from:

```text
~/PhyKAN_ian/raw_data/Continuous_Cartpole/HPC_Data
```

The figure uses the established causal exponential moving average with
`alpha = 0.1`; takes the maximum filtered upright duration separately for each
run; and shows the run mean with a population-SD band. Parameter counts are for
the actor network only, matching the historical plotting convention. The KAN
counts are 6 and 18 parameters per edge for the two- and six-filter
implementations respectively; MLP counts include weights and biases for the
four-layer actor architecture.

Suggested caption:

> Peak DDPG upright duration on continuous CartPole as a function of trainable
> actor parameters for the ReLU MLP, SiLU MLP, six-filter PhyKAN, and two-filter
> PhyKAN. Each point is the mean across independent runs of each run's maximum
> episode length after causal exponential smoothing (`alpha = 0.1`); shading is
> the population SD. Historical ReLU MLP uses 20 runs per width; the remaining
> series use 10. The legacy DDPG arrays store the 500-transition cap as 499.

Three historical ReLU MLP runs contain 500 rather than 1000 saved episodes
(`N=30, Run=0`, `N=40, Run=0`, and `N=50, Run=0`). They are zero-padded to 1000
episodes to reproduce the historical plotting routine. Because this padding
cannot add a new positive peak, it does not change that run's reported maximum.

## PPO parameter-scaling figure

`plot_ppo_parameter_scaling.py` produces
`figures/ppo_cartpole_parameter_scaling.png` and PDF from the completed
100,000-step PhyKAN and Tanh MLP PPO sweeps. It also writes seed-level and
width-level CSV summaries. Each faint point is one seed's mean over 20
deterministic evaluation episodes. The upper panel's connected symbols show
the cross-seed mean and sample SD. The lower panel shows the mean across seeds
of the fraction of evaluation episodes that reached the 500-transition cap.

Suggested caption:

> PPO evaluation on continuous CartPole as a function of trainable actor
> parameters. (Top) Mean upright duration over 20 deterministic evaluation
> episodes for each seed, with the available cross-seed mean and sample SD.
> (Bottom) Mean across seeds of the fraction of the 20 episodes that reached
> the 500-transition cap.
> Each architecture uses the same network family for its actor and critic,
> with 10 seeds per width. Actor parameter counts exclude the policy's
> log-standard-deviation parameter.

The PPO evaluation figure is intentionally separate from the DDPG comparison.
The DDPG figure reports the historical maximum EMA-filtered training metric,
whereas PPO provides a fixed held-out deterministic evaluation.

### Reproducible matched-parameter PPO sweeps

`PhyKAN_2filt/KAN_CartPole_continuous_PPO_MLP.py` provides the same PPO route
with a Tanh `4-H-H-H-1` MLP actor and critic. The companion
`run_ppo_mlp_sweep.py` originally used 10 seeds at widths
`13, 16, 18, 21, 23, 25, 38, 50, 62, 75`, corresponding to 443, 641, 793, 1051,
1243, 1451, 3193, 5401, 8185, and 11851 actor parameters including biases.
These approximate the two-filter PhyKAN sweep's 450--11700 actor-parameter range.

The sweep runners now default to the three smaller settings. PhyKAN widths
`2, 3, 4` have 108, 198 and 312 actor parameters. MLP widths `6, 8, 11` have
121, 193 and 331 actor parameters. Each width uses the original 10 seeds and
training budget.

Inspect the planned jobs without training:

```bash
cd Review_Responses/CartPole/PhyKAN_2filt
../../../.venv/bin/python run_ppo_sweep.py --dry-run
../../../.venv/bin/python run_ppo_mlp_sweep.py --dry-run
```

Run the extensions with four workers per sweep:

```bash
../../../.venv/bin/python run_ppo_sweep.py --workers 4
../../../.venv/bin/python run_ppo_mlp_sweep.py --workers 4
```

Outputs are resumable and are stored under `PPO_Results/Sweep/` and
`PPO_Results/MLP_Sweep/`. The plot includes completed runs at the original
and smaller sizes.

### Small-network PPO critic swap

The critic swap uses the width-3 PhyKAN and width-8 Tanh MLP from the sweeps
above (198 and 193 parameters per network, respectively). The hybrid runs use
the original 10 seeds, 100,000 training steps and 20 deterministic evaluation
episodes per seed. Each actor starts with its sweep initialisation and rollout
random-number state. The replacement critic starts with the parameters from
its own sweep initialisation for that seed.

From `Review_Responses/CartPole/PhyKAN_2filt`, a single hybrid run can be
reproduced with the following command. Use `mlp` for the MLP actor with a
PhyKAN critic, and select a separate output directory for each run.

```bash
../../../.venv/bin/python run_ppo_critic_swap.py kan --seed 0 --output-dir /tmp/ppo-kan-mlp-seed0
```

The hybrid results are under `PPO_Results/Critic_Swap/`. The PhyKAN and MLP
controls come from the existing `Sweep/` and `MLP_Sweep/` results.

### Width-3 PhyKAN PPO value scale

`run_ppo_value_scale.py` repeats the 198-parameter PhyKAN PPO condition with
value scales 1 and 16, using seeds 0–9 and the original 100,000-transition
budget. It logs raw advantages on every training rollout. At the start and
approximately every 10,000 transitions, it compares the critic with 16
independent discounted returns from each of 32 fixed reset states using the
current stochastic actor. These probes use an independent random stream.
The telemetry runs are under `PPO_Results/Value_Scale/`.

From `Review_Responses/CartPole/PhyKAN_2filt`, reproduce a single run or redraw
the summary figure with the following commands.

```bash
../../../.venv/bin/python run_ppo_value_scale.py --seed 0 --value-scale 16 --output-dir /tmp/ppo-scale16-seed0
../../../.venv/bin/python plot_ppo_value_scale.py
```

The critic learning-rate follow-up keeps value scale 16 and compares the
original `0.001` runs with `0.002` at the same seeds and budget. New runs are
stored under `PPO_Results/Critic_Learning_Rate/`.

```bash
../../../.venv/bin/python run_ppo_value_scale.py --seed 0 --value-scale 16 --critic-lr 0.002 --output-dir /tmp/ppo-critic-lr-seed0
../../../.venv/bin/python plot_ppo_value_scale.py --critic-lr-results-dir PPO_Results/Critic_Learning_Rate
```

### Width-3 PhyKAN PPO action noise

`run_ppo_action_noise.py` trains the same ten seeds at initial pre-tanh action
standard deviations 0.15, 0.30 and 0.90. The existing 0.60 runs at value scale
16 and critic learning rate 0.001 provide the paired control. The action
standard deviation remains trainable during PPO. The `fixed` analysis also
evaluates the saved 0.60-condition actors at fixed action noise levels, using
the same start states and noise draws within each seed.

```bash
../../../.venv/bin/python run_ppo_action_noise.py --workers 10
../../../.venv/bin/python analyse_ppo_action_noise.py fixed
../../../.venv/bin/python analyse_ppo_action_noise.py sweep
```

The run outputs, seed summaries and figure are under `PPO_Results/Action_Noise/`.

### Width-3 PhyKAN PPO actor initialisation

The paired sweep compares requested `orthogonal-steep` initial layer
sensitivities of 1.1 and 1.6 with the saved 1.3 control at initial action noise
0.15. All conditions use value scale 16, critic learning rate 0.001, and
100,000 transitions. The analysis checks each reconstructed origin slope
against the training log and measures the whole actor's action sensitivity on
32 standard reset states.

```bash
../../../.venv/bin/python run_ppo_actor_initialisation.py --workers 10
../../../.venv/bin/python analyse_ppo_actor_initialisation.py
```

The run outputs and summaries are under `PPO_Results/Actor_Initialisation/`.

### Optimised PhyKAN PPO learning rates

The selected rates use output gains. The actor and critic each sweep
`0.0001, 0.001, 0.005, 0.01, 0.03, 0.05, 0.1`, including the original
0.001/0.001 setting. Rate pairs are ranked by seeds solved, with ties broken
by mean evaluation length.

| Architecture | Actor rate | Critic rate | Seeds solved | Mean evaluation steps |
| --- | ---: | ---: | ---: | ---: |
| 1 layer, width 4 | 0.01 | 0.03 | 9/10 | 453.4 |
| 2 layers, width 4 | 0.001 | 0.001 | 10/10 | 500.0 |
| 2 layers, width 4 | 0.001 | 0.03 | 10/10 | 500.0 |
| 3 layers, width 3 | 0.01 | 0.03 | 8/10 | 428.8 |

[Learning-rate heatmaps](figures/ppo_cartpole_learning_rate_heatmaps_broad.pdf).
Actor and critic rates are equally spaced as discrete settings. Colour and
cell labels show the number of seeds solved out of 10, and the outlines mark
the best grid scores, including exact ties. Each seed used 100,000 training
steps. A seed solved the task when all 20 deterministic evaluation episodes
reached 500 steps.

The [broad sweep](PhyKAN_2filt/PPO_Results/OutputGains/run_broad_learning_rate_sweeps.py)
reused 850 runs and trained 620 new ones to complete the three 49-pair grids.
The [selected settings](PhyKAN_2filt/PPO_Results/OutputGains/Learning_Rate_Broad/optimised_settings.csv)
record one pair per architecture and retain 0.001/0.001 for the two-layer model
among its two co-winners. From this directory, regenerate the figure with
`../../.venv/bin/python plot_ppo_learning_rate_heatmaps.py --broad`.

## Reproducibility commands

Run from the repository root:

```bash
cd Review_Responses/CartPole/PhyKAN_2filt
../../../.venv/bin/python -m unittest -v test_cartpole_methods.py
../../../.venv/bin/python run_ddpg_sweep.py --dry-run
../../../.venv/bin/python run_ppo_sweep.py --dry-run

cd ../SiLU_DDPG
../../../.venv/bin/python -m unittest -v test_silu_methods.py

cd ../ReLU_DDPG
../../../.venv/bin/python -m unittest -v test_relu_methods.py
../../../.venv/bin/python run_relu_sweep.py --workers 12
```

The ReLU command runs all 100 jobs in parallel, skips output sets that are
already complete, and records a separate log for each width/run combination.
The default is four workers; 12 workers is appropriate for the current 16-CPU
development machine. Use `--job 0` with
`NN_CartPole_continuous_HPC_ReLU.py` for one full 1,000-episode job or
`--output-dir` to select another destination.

To compare the completed ReLU and SiLU MLP sweeps, run:

```bash
cd Review_Responses/CartPole
../../.venv/bin/python plot_ddpg_parameter_scaling.py \
  --mlp-activation-comparison
```

This writes `ddpg_cartpole_relu_vs_silu.png`, PDF, and CSV to `figures/`. The
figure shows each run's maximum upright duration after causal exponential
smoothing (`alpha = 0.1`), together with the mean and population-SD band for
each width. Current ReLU outputs are used rather than the historical ReLU data.

The historical `PhyKAN_2filt/KAN_CartPole_continuous_HPC_2L.py` remains excluded
from the active sweep and should not be confused with
`PhyKAN_2filt/KAN_CartPole_continuous_HPC.py`.
