"""PPO for any actor built by network.py (plain PyTorch, float64). The C++ trainer does the same.

Follows KAN_CartPole_continuous_PPO.py of the arXiv:2606.23742 repository:
rollout 1024 steps, 10 passes in minibatches of 64, discount 0.99, GAE 0.95, clip 0.2,
gradient-norm clip 0.5. Policy: Gaussian on a pre-tanh action, mean = actor output, one learned
log sigma (start log 0.6, kept in [log 0.1, 1]); action = tanh(sample). A failure ends the
episode without bootstrapping; the step cap bootstraps; advantages never cross an episode end.
Critic: a SiLU MLP 4-W-W-1 without normalisation (W: critic width, 64 unless a run sets another), its own Adam
rate (0.001).

Normalised actors: during updates mu, var come from each minibatch, with gradient. For acting
they are stored: calibrated on random-action states before the first rollout, then on the
rollout's states after every update.

task: an object with make(seed) -> environment (reset(), step(state, action)), observe(state),
max_steps and observation size `inputs`.
"""
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from .network import Network
from .normalisation import DTYPE

SETTINGS = dict(rollout=1024, minibatch=64, epochs=10, gamma=0.99, lam=0.95, clip=0.2,
                grad_clip=0.5, min_log_std=math.log(0.1), max_log_std=1.0, initial_std=0.6,
                critic_lr=0.001, critic_width=64, warmup=1024)
_HALF_LOG_2PI = 0.5 * math.log(2 * math.pi)


def make_critic(seed, inputs=4, width=SETTINGS["critic_width"]):
    return Network("mlp", f"{inputs}-{width}-{width}-1", "none", seed=seed)


def start(actor, task, seeds, critic_width=SETTINGS["critic_width"]):
    """What both trainers (this file and fast_trainer/bridge.py) do before the first rollout: build the
    critic, calibrate a normalised actor on random-action states, and start the two random streams of
    training (action noise and minibatch order). Returns (critic, noise generator, minibatch generator)."""
    critic = make_critic(seeds["critic"], task.inputs, critic_width)
    if actor.normalised:
        actor.calibrate(warmup_states(task, seeds["warmup"], SETTINGS["warmup"]))
    noise_rng = torch.Generator().manual_seed(seeds["noise"])
    batch_rng = torch.Generator().manual_seed(seeds["minibatch"])
    return critic, noise_rng, batch_rng


def log_prob(mean, log_std, latent):
    """Log density of the pre-tanh sample (the tanh Jacobian cancels in every ratio)."""
    jacobian = 2.0 * (math.log(2.0) - latent - F.softplus(-2.0 * latent))
    return -0.5 * ((latent - mean) / log_std.exp()) ** 2 - log_std - _HALF_LOG_2PI - jacobian


def gae(rewards, values, next_values, terminal, episode_end, gamma, lam):
    deltas = rewards + gamma * next_values * (~terminal) - values
    advantages = np.empty_like(deltas)
    following = 0.0
    for t in reversed(range(len(rewards))):
        following = deltas[t] + gamma * lam * (not episode_end[t]) * following
        advantages[t] = following
    return advantages


@torch.no_grad()
def warmup_states(task, seed, count):
    """States visited with uniformly random actions, for the first calibration."""
    env = task.make(seed)
    state, states, steps = env.reset(), [], 0
    for _ in range(count):
        states.append(task.observe(state))
        state, _, fell = env.step(state, 2 * env.rng.random_sample() - 1)
        steps += 1
        if fell or steps == task.max_steps:
            state, steps = env.reset(), 0
    return torch.tensor(states, dtype=DTYPE)


def _step(optimiser, params, max_norm):
    """One Adam step with the gradient norm clipped; skipped (returns False) if the gradient is not finite."""
    norm = torch.nn.utils.clip_grad_norm_(params, max_norm)
    if not torch.isfinite(norm):
        optimiser.zero_grad()
        return False
    optimiser.step()
    return True


def update(actor, critic, log_std, actor_opt, critic_opt, obs, latents, old_log_probs,
           advantages, returns, cfg, batch_rng):
    """Clipped-PPO and value updates on one rollout. Returns the number of skipped steps."""
    n = len(obs)
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    actor_params = [*actor.parameters(), log_std]
    skipped = 0
    for _ in range(cfg["epochs"]):
        # a new random order of the rollout every pass, cut into minibatches of 64 (the last may be shorter)
        for b in torch.randperm(n, generator=batch_rng).split(cfg["minibatch"]):
            mean = actor(obs[b], batch=actor.normalised)
            lp = log_prob(mean, log_std.clamp(cfg["min_log_std"], cfg["max_log_std"]), latents[b])
            ratio = (lp - old_log_probs[b]).exp()
            clipped = ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"])
            loss = -torch.minimum(ratio * advantages[b], clipped * advantages[b]).mean()
            actor_opt.zero_grad()
            loss.backward()
            if not _step(actor_opt, actor_params, cfg["grad_clip"]):
                skipped += 1
            with torch.no_grad():
                log_std.clamp_(cfg["min_log_std"], cfg["max_log_std"])
            value_loss = F.mse_loss(critic(obs[b]), returns[b])
            critic_opt.zero_grad()
            value_loss.backward()
            if not _step(critic_opt, list(critic.parameters()), cfg["grad_clip"]):
                skipped += 1
    return skipped


def train(actor, task, lr, seeds, steps, critic_width=SETTINGS["critic_width"]):
    """Train `actor` (a Network) on `task` for `steps` steps. seeds: {stream: seed} (common/seeds.py).
    Returns a dict (the trained actor stays in `actor`)."""
    cfg = SETTINGS
    clock = time.perf_counter()
    critic, noise_rng, batch_rng = start(actor, task, seeds, critic_width)
    log_std = torch.nn.Parameter(torch.tensor(math.log(cfg["initial_std"]), dtype=DTYPE))
    actor_opt = torch.optim.Adam([*actor.parameters(), log_std], lr=lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=cfg["critic_lr"])
    env = task.make(seeds["starts"])
    state, episode_steps = env.reset(), 0
    log = dict(episode_length=[], update_step=[], log_sigma=[], skipped=[])
    done = 0
    while done < steps:
        n = min(cfg["rollout"], steps - done)
        obs = torch.empty(n, task.inputs, dtype=DTYPE)
        next_obs = torch.empty(n, task.inputs, dtype=DTYPE)
        means = torch.empty(n, dtype=DTYPE)
        rewards = np.empty(n)
        terminal = np.empty(n, dtype=bool)
        episode_end = np.empty(n, dtype=bool)
        noise = torch.randn(n, generator=noise_rng, dtype=DTYPE)
        with torch.no_grad():
            log_sigma = log_std.clamp(cfg["min_log_std"], cfg["max_log_std"])
            latents = torch.empty(n, dtype=DTYPE)
            for i in range(n):
                obs[i] = torch.tensor(task.observe(state), dtype=DTYPE)
                means[i] = actor(obs[i:i + 1])[0]
                latents[i] = means[i] + log_sigma.exp() * noise[i]
                state, rewards[i], fell = env.step(state, math.tanh(float(latents[i])))
                next_obs[i] = torch.tensor(task.observe(state), dtype=DTYPE)
                episode_steps += 1
                terminal[i] = fell
                episode_end[i] = fell or episode_steps == task.max_steps
                if episode_end[i]:
                    log["episode_length"].append(episode_steps)
                    state, episode_steps = env.reset(), 0
            old_log_probs = log_prob(means, log_sigma, latents)
            values, next_values = critic(obs), critic(next_obs)
        advantages = torch.from_numpy(gae(rewards, values.numpy(), next_values.numpy(),
                                          terminal, episode_end, cfg["gamma"], cfg["lam"]))
        skipped = update(actor, critic, log_std, actor_opt, critic_opt, obs, latents,
                         old_log_probs, advantages, values + advantages, cfg, batch_rng)
        if actor.normalised:
            actor.calibrate(obs)
        done += n
        log["update_step"].append(done)
        log["log_sigma"].append(float(log_std.detach()))
        log["skipped"].append(skipped)
    result = {}
    for key in log:
        result[key] = np.asarray(log[key])
    result.update(seconds=time.perf_counter() - clock, critic=critic, log_std=log_std)
    return result
