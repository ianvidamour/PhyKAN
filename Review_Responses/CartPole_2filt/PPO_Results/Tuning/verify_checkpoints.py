import argparse
from pathlib import Path
import numpy as np
import torch
from CartPole_env import CartpoleEnvironment
from cartpole_support import MAX_EPISODE_STEPS, STATE_SCALE
from KAN_CartPole_continuous_PPO import evaluate_policy
from PhyKAN_Util_actorcritic import PhyKAN_actor


@torch.no_grad()
def batched_evaluation(env, actor, seed, episodes, horizon):
    np.random.seed(seed)
    states = np.asarray([env.reset()[:4] for _ in range(episodes)])
    active = np.arange(episodes)
    lengths = np.full(episodes, horizon)
    for step in range(horizon):
        if not len(active):
            break
        normalized = torch.from_numpy(states.astype(np.float32) / STATE_SCALE)
        force = actor(normalized)[-1].tanh().numpy().reshape(-1)
        x, xdot, theta, thetadot = states.T
        for _ in range(5):
            x, xdot, theta, thetadot = env.integrate(force, x, xdot, theta, thetadot)
        upright = (np.abs(x) <= 2.4) & (np.abs(theta) <= 0.2095)
        lengths[active[~upright]] = step + 1
        states = np.asarray([x, xdot, theta, thetadot]).T[upright]
        active = active[upright]
    return lengths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('runs', nargs='+', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = Path(__file__).resolve().parents[2]
    lookups = [np.load(source / f) for f in ('LowFilterVals.npy', 'HighFilterVals.npy')]
    env = CartpoleEnvironment()
    for folder in args.runs:
        checkpoint_path, = folder.glob('PPO Networks*.pt')
        stored_path, = folder.glob('PPO Evaluation*.npy')
        seed = int(checkpoint_path.stem.rsplit('=', 1)[-1])
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        actor = PhyKAN_actor(checkpoint['shape'], checkpoint['filters_per_unit'], *lookups)
        with torch.no_grad():
            for parameter, saved in zip(actor.filter_params, checkpoint['actor_filters'], strict=True):
                parameter.copy_(saved)
        original = np.load(stored_path)
        np.random.seed(seed + 1)
        restored = evaluate_policy(env, actor, len(original))
        np.testing.assert_array_equal(restored, original)
        batched = batched_evaluation(
            env,
            actor,
            seed + 1,
            len(original),
            MAX_EPISODE_STEPS,
        )
        np.testing.assert_array_equal(restored, batched)
        print(folder.name, 'steps', checkpoint['steps'], 'actor filters', sum(p.numel() for p in actor.filter_params))
        for starts, horizon in ((100, MAX_EPISODE_STEPS), (20, 2000)):
            results = batched_evaluation(env, actor, 654321 + seed, starts, horizon)
            print(f'  held-out {horizon}-step cap: {sum(results == horizon)}/{starts}, mean {results.mean():.2f}, min {results.min()}')
        print(flush=True)


if __name__ == '__main__':
    main()
