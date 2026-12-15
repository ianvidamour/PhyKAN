# CartPole PPO with hidden activation normalisation

This experiment applies the fixed normalisation in *PhyKAN short*, pages 3 and 5, to the actor and critic. Each hidden node receives the sigmoid input `0.197081 * (z - mean) / sqrt(variance + 1e-5)`. The mean and population variance are measured across observations at that node. The final layer still returns its raw filter sum.

Each run starts with statistics from 128 independent environment resets. After each PPO update, the updated filters are calibrated on the observations from the preceding rollout, in layer order. Statistics stay fixed while collecting the next rollout and updating on its minibatches. The final statistics are saved in the checkpoint and held fixed for evaluation. This keeps the policy independent of evaluation batch size and uses only training states for calibration.

The comparison uses the existing PhyKAN sweep settings. Widths are 2, 3 and 4 at each of one, two and three hidden layers. Each width uses seeds 0 through 9, 100,000 training steps and 20 deterministic evaluation episodes per run. The actor uses the same `orthogonal-steep` filter initialisation with a requested slope of 1.3. Actor and critic Adam rates stay at 0.001 to isolate the normalisation change.

From this folder, using the repository virtual environment:

```sh
for depth in 1 2 3; do
    ../../../.venv/bin/python -B run_ppo_sweep.py --hidden-layers "$depth" --workers 16 || exit
done
../../../.venv/bin/python -B summarise_sweep.py
```

The run logs, evaluation arrays and checkpoints are in `PPO_Results/`. The summary joins them with the saved raw-activation sweep from the parent CartPole experiment. The baseline is only needed to produce the comparison.
