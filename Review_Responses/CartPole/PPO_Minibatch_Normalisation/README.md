# CartPole PPO with differentiable minibatch normalisation

The actor and critic compute per-node minibatch means and population variances before the hidden sigmoids, with gradients through both statistics. The fixed scale is computed from the sigmoid slope bound with `s = 0.5`, `rho = 0.5`, and `delta = 0.05`. The offset is zero, the variance epsilon is `1e-5`, and the output layer returns its raw filter sum.

Single-state rollout actions use frozen statistics. The initial snapshot comes from 128 environment resets. Subsequent rollouts use a snapshot obtained by passing the preceding rollout's states through the updated model. The PPO probability ratio uses the actual logged rollout probability and a candidate probability computed with the current minibatch statistics. Those two probabilities can differ before the first optimizer step because they use different statistics.

For evaluation the final weights are applied to all 100,000 training observations to fit layerwise statistics. The checkpoints include the observation history and frozen statistics. Evaluation uses those statistics for all 20 held-out starts.

The sweep uses widths 2, 3, and 4 at depths 1, 2, and 3, with seeds 0 to 9 and 100,000 steps per run. It keeps the existing `orthogonal-steep` filter initialisation and Adam rates of 0.001.

Run from this directory:

```sh
for depth in 1 2 3; do
    ../../../.venv/bin/python -B run_ppo_sweep.py --hidden-layers "$depth" --workers 16 || exit
done
../../../.venv/bin/python -B summarise_sweep.py
```

The summary uses the saved raw and frozen-statistics sweeps in the sibling folders.
