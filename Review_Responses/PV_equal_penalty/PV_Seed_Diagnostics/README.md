# Why two photovoltaic PhyKAN runs diverge

The weak run learned to move voltage down even when starting well below the power peak. Its critic strongly preferred those moves on states where forcing a positive move earned more reward. Swapping just the critic initialisation rescued much of this early deficit, and reciprocal swapping damaged the strong run. In a separate test, providing symmetric exploratory actions changed both the critic's preference and the weak actor's performance. Together these are evidence for a feedback problem between the critic's action rankings and the experience that the actor collects.

I ran 22 training jobs and measured 596 frozen checkpoints. At 2,000 episodes the two baseline reruns scored **94.48% and 69.32%** on identical evaluation draws. Under the original evaluation protocol, they scored **93.78% and 60.80%**, compared with **94.94% and 43.12%** in the archived trials. The strong–weak ordering reproduced, while the weak run partly recovered in the local rerun. The diagnosis characterises the observed rerun trajectories. The difference from the archived endpoint remains unresolved.

## Design and measurements

I selected seeds 0 and 1 from the historical width-20, one-layer, six-filter learning-rate grid. The actor has 1,800 trainable parameters. The actor and critic Adam rates are 0.001 and 0.01, the discount is 0.75, and the target critic uses an exponential update with coefficient 0.001. Each episode takes an initial environment step followed by 50 training updates. The training transition uses a −1 voltage-boundary penalty. Checkpoint scores use 50 post-action power readings over the same 256 curve/start draws for every actor, dividing each rollout by its sampled curve peak. These are new draws from the simulator's training curve pool. The historical evaluation uses 100 draws with seed equal to 1000 plus the training seed. [Historical trial files](../HPC_Data/Hyperparameter_Tuning/KANs/Learning_Rate_Followups/1L_6filt/tuning) · [Stock updates](../PV_LR_Tuning/pv_lr_models.py#L58) · [Training harness](train.py)

The harness calls the stock model, transition, and training update code. It preallocates replay and preserves the order and contents of occupied rows. In a 20-episode seed-0 check, all actor, critic, and target tensors matched the stock trainer bit for bit. The batched probe matched scalar transitions exactly in 100 test states and agreed with the stock scalar power score to within 0.000001 percentage points on a checked snapshot. The training records average per-episode measurements and the checkpoint probes run offline, so probes consume none of the training randomness. [Probe implementation](probe.py)

I used three complementary measurements.

- **Actor behaviour.** Measure first action in reset states at least 15 V below or above the sampled curve's peak, plus actual power, final voltage, and boundary proposals. A positive action increases voltage. Distance to the global peak is a heuristic for direction, since a partially shaded curve can have several local peaks.
- **Critic calibration and gradient.** Compare the critic's prediction on the actor's chosen action with 25 steps of discounted reward under that frozen actor and the training transition. Calculate ∂Q/∂a in raw volts and the fraction below the actor's 10⁻⁴ action-cost coefficient. The calibration measure uses common reset states outside the replay sampling loop. The logged critic training loss is the code's returned loss, which includes regularisation.
- **Critic action ranking.** Force each of +2 V and −2 V from the same reset, then follow the frozen actor for 24 more steps. On states at least 15 V below the curve peak where +2 V earns at least 0.01 more discounted reward, count whether the critic ranks +2 V higher. This probes counterfactual actions in the simulator. The set of informative states can vary between actors because continuation follows the actor being tested.

## How the failure develops

The power gap develops during learning. At initialisation seed 1 scored 65.23% on common draws and seed 0 scored 63.98%. By episode 250 the scores were **45.12%** and **88.94%**, respectively. A zero-action policy scores 65.18% on the same draws. Below the peak, the weak actor's mean first move was **−2.06 V** and the strong actor's was **+4.38 V**. Seed 1 produced only non-positive actions in **249 of the first 250 episodes**, counting the 50 updates per episode. It proposed a voltage at or beyond a boundary in **14.96%** of those training transitions versus **1.14%** for seed 0. Clipping the weak actor's evaluation voltage state changed its episode-250 score by less than 0.005 percentage points on either of two common evaluation banks. The weak policy already takes actions that reduce power, and its lower score persists when evaluated with training-style clipping.

At episode 250 the weak critic preferred +2 V in only **3 of 182** qualifying below-peak states. The strong critic preferred it in **181 of 181**. In the action scan over 179 below-peak states, the weak critic on average rated +2 V **0.765 discounted reward lower** than −2 V even though +2 V realised **0.194 more**. The strong critic rated +2 V **0.212 higher**, close to the realised **0.197** advantage. The weak critic's error on its own actor's actions was smaller (**0.376** versus **0.469** RMSE). Return calibration around the current policy therefore missed the ranking error on the direction the policy rarely tried.

The critic’s input sigmoid can flatten for sufficiently large voltage actions. At episode 250 none of its reset actions reached the ±3 V saturation threshold, and only 8.6% of its action gradients had magnitude below 10⁻⁴. The strong actor met the input-saturation threshold on 59.4% of resets, with 44.1% weak action gradients. The observed failure at episode 250 has a stronger signature of **misdirected critic feedback** than of a vanishing critic gradient. The behaviour is consistent with a feedback loop in which one-sided training actions leave the critic with poor information about the other direction, which the critic then discourages. The fact that the weak critic ranked +2 V correctly at initialisation and reversed that ranking by episode 5 also points to an error that emerges during the coupled updates.

![Learning trajectories for both baseline seeds](learning_dynamics.png)

*Figure 1. Baseline checkpoints and training traces. Top left uses 256 common 50-step rollouts. Top centre shows mean first action for starts at least 15 V below or above each curve peak. Top right averages boundary proposals over the preceding 40 training episodes. Bottom panels show 25-step return calibration on actor actions, the fraction of weak critic action gradients, and correct ranking of +2 V on the eligible below-peak states.*

![Episode-250 comparison of the actor and critic](actor_critic_episode_250.png)

*Figure 2. Top panels follow the two frozen actors for 50 steps from the first probe case starting between 60 and 100 V and at least 15 V below its curve peak. The lower panels show mean change in critic estimate and realised 25-step discounted reward relative to a first action of zero, over 179 common below-peak reset states. Each realised rollout applies the candidate action once and then continues with that checkpoint's own frozen actor. The two critic panels use the same vertical scale.*

## Which initial conditions matter?

I crossed actor initialisation, critic initialisation, and training draw seeds 0 and 1 in a 2 × 2 × 2 experiment. Swapping the critic also swaps its initial target copy. Swapping filters at episode 0 preserves fresh optimiser state. I verified the source and destination initial tensors and the sampled curve/start sequence for each training draw seed. This is one run per cell and compares the onset of learning at episode 300.

| Training draw seed | Actor seed | Critic seed 0 | Critic seed 1 |
|---:|---:|---:|---:|
| 0 | 0 | 90.24% | 49.83% |
| 0 | 1 | 90.61% | 66.38% |
| 1 | 0 | 54.83% | 56.02% |
| 1 | 1 | 85.82% | 46.40% |

With both the weak actor and its training draws fixed, changing the critic increased power by **39.42 points**. With the strong actor and its training draws fixed, the reciprocal change reduced power by **40.41 points**. Over the four matched contexts, critic initialisation seed 0 performed better in three, with a mean difference of 25.71 points. Switching both initialisations on training draw seed 1 yielded only 54.83%. The critic matters strongly in this pair and the outcome depends on its interaction with the actor and the experience generated during training.

![Initialisation crossings at episode 300](initialisation.png)

*Figure 3. Mean normalised power at episode 300 on the common 256 evaluation draws. Each square is one run. Panels fix the NumPy training draw seed and cross actor and critic initialisation seeds.*

## Mitigation tests

All three interventions kept the actor architecture, actor learning rate, boundary penalty and evaluation procedure fixed.

- **Critic action rescaling.** Divide the critic's action input by 10 consistently during fitting, target computation and actor updates. The previous-action state feature and the actual voltage command remain in volts.
- **Symmetric exploration.** Override the training action with −2 V or +2 V on 20% of steps, with the signs equally likely. A separate RNG keeps the original curve, start and replay index draws paired. The target policy and evaluation use the actor's own actions.
- **Lower critic learning rate.** Change 0.01 to 0.003, the rate selected for this architecture in the original grid. Run this comparison to episode 2,000 on both diagnostic seeds and on fresh seeds 3–5, which did not participate in that selection.

| Training seed | Episode-600 baseline | Critic input ÷ 10 | Symmetric exploration |
|---:|---:|---:|---:|
| 0 | 91.87% | 93.32% (+1.45 pp) | 95.00% (+3.13 pp) |
| 1 | 53.53% | 92.73% (+39.20 pp) | 93.82% (+40.29 pp) |
| 3 | 85.32% | 94.46% (+9.14 pp) | 84.45% (−0.87 pp) |
| **Mean** | **76.91%** | **93.51% (+16.60 pp)** | **91.09% (+14.18 pp)** |

Both changes rescued seed 1 during the first 600 episodes. Critic rescaling improved all three paired scores. Exploration improved two and reduced the third, even though that critic ranked +2 V correctly in the qualifying reset probe. A second 256-draw evaluation bank preserved the direction of all six effects. Rescaling also produced mean first steps of roughly **19–24 V** below the peak at episode 600, versus **7.2 V** for the strong baseline. The intervention changes how the critic represents actions, and the larger learned steps are part of its observed behaviour. The short experiments establish early learning effects in this simulator for three seeds. Their full-length stability remains open. [Second evaluation bank](endpoint_evaluations.csv)

### Full-length learning-rate comparison

| Training seed | Baseline critic rate 0.01 | Lower critic rate 0.003 | Change |
|---:|---:|---:|---:|
| 0, selected for diagnosis | 94.48% | 90.39% | −4.09 pp |
| 1, selected for diagnosis | 69.32% | 95.68% | +26.37 pp |
| 3, fresh | 86.51% | 87.64% | +1.14 pp |
| 4, fresh | 96.83% | 96.12% | −0.71 pp |
| 5, fresh | 83.72% | 88.63% | +4.90 pp |
| **Mean over fresh seeds** | **89.02%** | **90.80%** | **+1.78 pp** |

The weak baseline eventually stopped pushing against the lower boundary, but correction remained small. At episode 2,000 its mean first move below the peak was **+0.42 V** and its mean final distance from the curve peak was **56.1 V**, versus **+18.16 V** and **13.9 V** for the strong baseline. The lower-rate seed-1 run recovered earlier and reached 95.68% at the end. Its intermediate score still fell from 91.55% at episode 850 to 46.24% at episode 900 before recovering by episode 950. One final score conceals that instability.

On the three fresh training seeds, the lower rate improved two scores and slightly reduced one. Sample SD fell from 6.91 to 4.63 percentage points across those three actors. The second bank gave the same paired directions and a mean gain of 2.22 points on the fresh seeds. The benefit on this small fresh cohort is modest compared with the rescue of the originally weak seed. [Checkpoint measurements](checkpoint_probes.csv) · [Endpoint evaluations](endpoint_evaluations.csv)

![Mitigation comparisons](mitigations.png)

*Figure 4. The upper panels follow the original two diagnostic seeds. Line style denotes the intervention and colour identifies the seed. Lower panels show paired checkpoint scores, with matching training seeds and evaluation draws connected. The 2,000-episode panel shows the three fresh seeds. The 600-episode panels use seeds 0, 1 and 3. Black diamonds show the three-seed means.*

## Reproducibility and limits

The experiments used the PV code at `5c3ce148` and CPU PyTorch 2.9.1. The intervention code lives in the diagnostic harness. The archived runner and the active harness use the same nominal settings, and the harness matched the stock learner in the short tensor check. The archive does not establish the exact numerical environment or training trajectory of the original trials.

Run-level training logs, checkpoint filter tensors, and scores are in [runs](runs). [Checkpoint probes](checkpoint_probes.csv) record both actor and critic measurements, and the [episode-250 action scan](action_scan_episode_250.csv) records the curves shown in Figure 2. The [training harness](train.py), [probe code](probe.py), [plot code](plot.py) and [action scan code](profiles.py) reproduce the analysis. For example, from the PV workspace:

```bash
python PV_Seed_Diagnostics/train.py baseline 1 --output /tmp/pv_seed_reproduction
python PV_Seed_Diagnostics/probe.py --runs /tmp/pv_seed_reproduction \
    --output /tmp/pv_seed_reproduction/checkpoint_probes.csv
```

The controlled swaps and interventions support a role for critic feedback in this case. They leave open how often the same mechanism occurs under other architectures, whether action rescaling improves performance beyond 600 episodes, and how much each component of the coupled learning process contributes under new training draws.
