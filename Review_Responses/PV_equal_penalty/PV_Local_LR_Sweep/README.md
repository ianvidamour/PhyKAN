# Local PhyKAN learning-rate neighbourhood

The previous best pair, **actor 0.001 and critic 0.003**, remained the strongest endpoint setting after critic-action rescaling. Its mean normalised power was **95.60%** across three seeds after 2,000 episodes. Critic 0.01 with the same actor rate learned faster and finished **0.87 percentage points** behind. The rankings of all five pairs agreed across both evaluation banks and the original-protocol evaluation.

## Results at episode 2,000

| Actor LR | Critic LR | Seed 0 | Seed 1 | Seed 2 | Mean ± sample SD | Second-bank mean | Archived mean |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.001** | **0.003** | 94.64% | 96.19% | 95.97% | **95.60% ± 0.84 pp** | **94.55%** | **93.01%** |
| 0.001 | 0.01 | 93.37% | 96.48% | 94.35% | 94.74% ± 1.59 pp | 93.80% | 78.02% |
| 0.0003 | 0.003 | 92.21% | 94.15% | 96.45% | 94.27% ± 2.12 pp | 92.98% | 80.34% |
| 0.003 | 0.003 | 86.90% | 91.16% | 94.17% | 90.74% ± 3.65 pp | 88.42% | 80.82% |
| 0.001 | 0.001 | 72.15% | 92.64% | 94.71% | 86.50% ± 12.47 pp | 84.56% | 75.72% |

Each row uses three trained actors. The seed columns and sample SD use the primary bank. The archived mean uses the earlier unscaled critic and its own 100-episode evaluation per actor. The matching original-protocol scores for the new sweep are available alongside it in the [endpoint records](endpoints.csv).

Critic 0.01 reached a three-seed mean above 90% at episode 300. The previous best first crossed 90% at episode 600. At the endpoint the previous best beat critic 0.01 on seeds 0 and 2 in both banks. Critic 0.01 won seed 1 by 0.29 points on the primary bank and 0.42 on the second. The previous best's mean advantage was 0.87 and 0.75 points on the two banks, respectively. The faster early improvement makes critic 0.01 a candidate for shorter training budgets. The 2,000-episode comparison favours keeping the original pair for this architecture and seed cohort.

The previous diagnostics provide matched local unscaled controls for seeds 0 and 1 at both critic rates. On the primary bank, rescaling improved the mean by 2.38 points at critic 0.003 and 13.03 points at critic 0.01. The latter gain was mainly seed 1, which rose from 69.32% to 96.48%. This supports a sizeable improvement for that run and explains why the higher critic rate became competitive. These controls cover two seeds at two rates. The five-point neighbourhood and three reused training seeds bound the evidence for the rate ranking. [Unscaled local controls](../PV_Seed_Diagnostics/endpoint_evaluations.csv)

![Local learning curves and paired endpoint scores](learning_rate_comparison.png)

*Thick lines show the mean across three actors on the primary bank, and thin lines show individual actors. Endpoint circles show the primary and second evaluation banks for each actor. Diamonds mark the primary-bank means.* [PDF](learning_rate_comparison.pdf) · [Checkpoint records](checkpoint_scores.csv)

## Method

This experiment revisits the 1,800-trainable-actor-parameter PhyKAN from the seed diagnostics. It has one width-20 hidden layer and six filters per edge. The critic and target critic receive the proposed voltage change divided by ten. The actor's command and the previous-action state feature remain in volts. The boundary penalty is −1 and training clips the voltage state. [Seed diagnostics](../PV_Seed_Diagnostics/README.md)

The five pairs use the previous archived winner and one step along either learning-rate axis on the same grid.

| Position | Actor learning rate | Critic learning rate |
|---|---:|---:|
| Previous best | 0.001 | 0.003 |
| Actor one step lower | 0.0003 | 0.003 |
| Actor one step higher | 0.003 | 0.003 |
| Critic one step lower | 0.001 | 0.001 |
| Critic one step higher | 0.001 | 0.01 |

Each pair trains three actors on seeds 0–2 for 2,000 episodes at 50 updates per episode, reusing the original grid's seed indices across pairs. The primary evaluation uses 256 shared curve/start draws with seed 41000. Checkpoints use 50 post-action power readings per rollout, divided by the sampled curve's peak power. The second evaluation bank uses 256 draws with seed 41001. Evaluation leaves the voltage state unclipped. The original-protocol evaluation uses 100 draws per actor and seeds 1000–1002. [Previous selection record](../HPC_Data/Hyperparameter_Tuning/KANs/Learning_Rate_Followups/1L_6filt/adaptive/summary.json)

The comparison ranks rate pairs by mean power across the three actors at episode 2,000 on the primary bank. The second bank checks evaluation-draw sensitivity using the same actors. Both banks sample draws from the simulator's training curve pool. The archived scores benchmark the previous method, with numerical differences between the archived and local environments already observed in the unscaled reruns.

Run from the PV workspace:

```bash
python PV_Local_LR_Sweep/run_sweep.py
python PV_Local_LR_Sweep/analyse_sweep.py --require-complete
```

The training driver writes per-episode traces, checkpoint tensors, and original-protocol scores under `runs`. The analysis writes the primary learning curves and both common-bank endpoint scores, alongside the archived trials for the same rates and training seeds.

All 15 local jobs completed on CPU with PyTorch 2.9.1. Initial filter tensors matched across rates within each seed, and the sampled curve/start pairs matched through all 2,000 episodes. The repeated critic-0.01 runs for seeds 0 and 1 reproduced the earlier rescaled pilot's actor, critic and target tensors exactly at episode 600. The final analysis verified 360 checkpoints and all 15 endpoints.
