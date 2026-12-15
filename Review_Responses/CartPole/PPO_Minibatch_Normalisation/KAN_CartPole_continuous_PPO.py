#!/usr/bin/env python3
"""Train a two-filter PhyKAN policy with differentiable minibatch normalisation."""

import argparse
from math import log
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn import functional as F

from CartPole_env import CartpoleEnvironment
from cartpole_support import MAX_EPISODE_STEPS, STATE_SCALE, normalise_state_tensor
from PhyKAN_Util_actorcritic import PhyKAN_actor, PhyKAN_critic
from PhyKAN_Util_actorcritic_linear_output import PhyKAN_output_gain_actor, PhyKAN_output_gain_critic
from PhyKAN_ppo_initialisation import balance_initial_action, orthogonal_initial_sensitivity


# The exploration vector is expressed in physical state units. These factors
# retain useful sensitivity when a feedback sample is applied as an action.
FEEDBACK_EXPLORATION_SCALE = torch.from_numpy(
    STATE_SCALE * np.array([0.6, 0.8, 1.0, 0.8], dtype=np.float32)
)
FILTERS_PER_UNIT = 2
INITIAL_ACTION_LOG_STD = log(0.6)
INITIAL_VALUE_SCALE = 1.0
INITIAL_CALIBRATION_STATES = 128
NORMALISATION_METHOD = 'differentiable_hidden_minibatch_statistics'


class TrainingCartpoleEnvironment(CartpoleEnvironment):
    def reset(self):
        """Reset with wider linear velocities for policy training."""
        x, xdot, theta, thetadot, upright = super().reset()
        return 10.0 * x, 10.0 * xdot, theta, 3.0 * thetadot, upright


def normalise_state(state):
    return normalise_state_tensor(state)


def initialise_hidden_statistics(env, actor, critic, args):
    if actor.hidden_statistics and critic.hidden_statistics:
        return
    calibration_seed = (args.seed + 2) % 2**32
    rng = np.random.get_state()
    np.random.seed(calibration_seed)
    try:
        states = torch.stack([normalise_state(env.reset()) for _ in range(INITIAL_CALIBRATION_STATES)])
    finally:
        np.random.set_state(rng)
    if not actor.hidden_statistics:
        actor.calibrate_hidden_activations(states)
    if not critic.hidden_statistics:
        critic_states = states
        if args.feedback_exploration:
            generator = torch.Generator().manual_seed(calibration_seed)
            feedback = torch.randn(len(states), 4, generator=generator)
            feedback *= FEEDBACK_EXPLORATION_SCALE * args.feedback_exploration
            critic_states = torch.cat((states, feedback), dim=1)
        critic.calibrate_hidden_activations(critic_states)


def step_episode(env, state, action):
    *observation, _, reward = env.step_environment(action, *state)
    # step_environment() reports status using the pre-action state. PPO must
    # recheck the resulting observation so a crash receives a terminal reward.
    upright = env.failure_check(*observation)
    return (*observation, upright), np.asarray(reward).item() if upright else -1.0


def policy_distribution(actor, states, log_std, offsets=0.0, batch_statistics=False):
    mean = actor(states, batch_statistics=batch_statistics)[-1].squeeze(-1) + offsets
    return torch.distributions.Normal(mean, log_std.clamp(-5.0, 1.0).exp())


def action_log_prob(distribution, latent_action):
    # Change of variables for tanh, evaluated stably even near saturation.
    log_jacobian = 2.0 * (log(2.0) - latent_action - F.softplus(-2.0 * latent_action))
    return distribution.log_prob(latent_action) - log_jacobian


def compute_gae(rewards, values, next_values, terminal, episode_end, gamma, gae_lambda):
    """Return generalised advantage estimates with rollout-local boundaries."""
    deltas = rewards + gamma * next_values * (~terminal) - values
    advantages = np.empty_like(deltas)
    following_advantage = 0.0

    # A time limit bootstraps from its final observation, while a failure does
    # not. Either boundary stops future advantages crossing a reset.
    for t in reversed(range(len(rewards))):
        continuation = gamma * gae_lambda * (not episode_end[t])
        following_advantage = deltas[t] + continuation * following_advantage
        advantages[t] = following_advantage
    return torch.from_numpy(advantages)


@torch.no_grad()
def collect_rollout(env, state, episode_steps, feedback, actor, critic, log_std, steps, args):
    """Collect one fixed-length PPO rollout, including episode resets."""
    states = torch.empty((steps, 4))
    next_states = torch.empty_like(states)
    latent_actions = torch.empty(steps)
    old_log_probs = torch.empty(steps)
    old_means = torch.empty(steps)
    offsets = torch.empty(steps)
    contexts = torch.empty((steps, 4)) if args.feedback_exploration else None
    rewards = np.empty(steps, dtype=np.float32)
    terminal = np.empty(steps, dtype=bool)
    episode_end = np.empty(steps, dtype=bool)
    lengths = []
    for step_index in range(steps):
        states[step_index] = normalise_state(state)
        offsets[step_index] = torch.dot(states[step_index], feedback)
        if contexts is not None:
            contexts[step_index] = feedback
        distribution = policy_distribution(
            actor,
            states[step_index:step_index + 1],
            log_std,
            offsets[step_index],
        )
        latent = distribution.sample().squeeze(0)
        latent_actions[step_index] = latent
        old_means[step_index] = distribution.loc.item()
        old_log_probs[step_index] = action_log_prob(distribution, latent).item()
        state, reward = step_episode(env, state, latent.tanh().item())
        next_states[step_index] = normalise_state(state)
        rewards[step_index] = reward
        episode_steps += 1
        terminal[step_index] = not state[4]
        episode_end[step_index] = (
            terminal[step_index] or episode_steps == MAX_EPISODE_STEPS
        )
        if episode_end[step_index]:
            lengths.append(episode_steps)
            state = env.reset()
            episode_steps = 0
            if args.feedback_exploration:
                feedback = torch.randn(4) * FEEDBACK_EXPLORATION_SCALE * args.feedback_exploration

    # Episode-constant feedback affects which actions are good, so it is critic
    # context rather than a transient action perturbation.
    critic_states = states
    if contexts is not None:
        critic_states = torch.cat((states, contexts), dim=1)
        next_states = torch.cat((next_states, contexts), dim=1)
    values = args.value_scale * critic(critic_states)[-1].squeeze(-1)
    next_values = args.value_scale * critic(next_states)[-1].squeeze(-1)
    advantages = compute_gae(
        rewards,
        values.numpy(),
        next_values.numpy(),
        terminal,
        episode_end,
        args.gamma,
        args.gae_lambda,
    )
    old_std = log_std.clamp(-5.0, 1.0).exp()
    returns = values + advantages
    rollout = (
        states,
        critic_states,
        latent_actions,
        offsets,
        old_log_probs,
        old_means,
        old_std,
        advantages,
        returns,
    )
    return rollout, state, episode_steps, feedback, lengths


def update_policy(actor, critic, log_std, rollout, args):
    """Run clipped-PPO and value-function updates for a collected rollout."""
    (
        states,
        critic_states,
        latent_actions,
        offsets,
        old_log_probs,
        old_means,
        old_std,
        advantages,
        returns,
    ) = rollout
    if len(advantages) > 1:
        advantages = (
            (advantages - advantages.mean())
            / (advantages.std(unbiased=False) + 1e-8)
        )
    actor_params = [
        parameter
        for group in actor.filter_optim.param_groups
        for parameter in group['params']
    ]
    critic_params = [
        parameter
        for group in critic.filter_optim.param_groups
        for parameter in group['params']
    ]
    min_log_std = log(args.min_action_std)
    update_actor = True
    old_policy = torch.distributions.Normal(old_means, old_std)
    for _ in range(args.update_epochs):
        if args.target_kl and update_actor:
            with torch.no_grad():
                current_policy = policy_distribution(actor, states, log_std, offsets)
                kl = torch.distributions.kl_divergence(
                    old_policy,
                    current_policy,
                ).mean()
                # Stop only actor updates; the value function can continue to
                # fit the shared rollout after the policy budget is reached.
                update_actor = kl <= args.target_kl
        for batch in torch.randperm(len(states)).split(args.batch_size):
            if update_actor:
                distribution = policy_distribution(
                    actor, states[batch], log_std, offsets[batch], batch_statistics=True,
                )
                log_probs = action_log_prob(distribution, latent_actions[batch])
                log_ratio = log_probs - old_log_probs[batch]
                ratio = log_ratio.exp()
                unclipped = ratio * advantages[batch]
                clipped_ratio = ratio.clamp(
                    1.0 - args.clip_ratio,
                    1.0 + args.clip_ratio,
                )
                clipped = clipped_ratio * advantages[batch]
                policy_loss = -torch.minimum(unclipped, clipped).mean()

                actor.filter_optim.zero_grad()
                policy_loss.backward()
                torch.nn.utils.clip_grad_norm_(actor_params, 0.5, error_if_nonfinite=True)
                actor.filter_optim.step()
                with torch.no_grad():
                    log_std.clamp_(min=min_log_std, max=1.0)

            values = critic(critic_states[batch], batch_statistics=True)[-1].squeeze(-1)
            value_loss = F.mse_loss(values, returns[batch] / args.value_scale)
            critic.filter_optim.zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic_params, 0.5, error_if_nonfinite=True)
            critic.filter_optim.step()


@torch.no_grad()
def evaluate_policy(env, actor, episodes):
    """Evaluate a deterministic policy and report completed transition counts."""
    lengths = []
    for _ in range(episodes):
        state = env.reset()
        executed_steps = 0
        for executed_steps in range(1, MAX_EPISODE_STEPS + 1):
            action = actor(normalise_state(state).unsqueeze(0))[-1].tanh().item()
            state, _ = step_episode(env, state, action)
            if not state[4]:
                break
        lengths.append(executed_steps)
    return np.array(lengths, dtype=np.int64)


def save_checkpoint(path, actor, critic, log_std, steps, value_scale, states, critic_states):
    # PhyKAN filter tensors are not registered in state_dict(), so they and the
    # matching optimiser state must be persisted explicitly.
    checkpoint = {
        'shape': actor.KANshape,
        'critic_shape': critic.KANshape,
        'filters_per_unit': FILTERS_PER_UNIT,
        'actor_filters': [tensor.detach() for tensor in actor.filter_params],
        'critic_filters': [tensor.detach() for tensor in critic.filter_params],
        'activation_normalisation': NORMALISATION_METHOD,
        'actor_hidden_statistics': actor.hidden_statistics,
        'critic_hidden_statistics': critic.hidden_statistics,
        'calibration_states': states,
        'critic_calibration_states': critic_states,
        'log_std': log_std.detach(),
        'actor_optimizer': actor.filter_optim.state_dict(),
        'critic_optimizer': critic.filter_optim.state_dict(),
        'steps': steps,
        'value_scale': value_scale,
    }
    if isinstance(actor, PhyKAN_output_gain_actor):
        checkpoint['output_gain_implementation'] = 'edge_response_multiplier'
        checkpoint['actor_output_gains'] = actor.output_gains.detach()
        checkpoint['critic_output_gains'] = critic.output_gains.detach()
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            torch.save(checkpoint, temporary)
            temporary.flush()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def parse_arguments(script_dir):
    """Parse and validate command-line training settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--width', type=int, default=10)
    parser.add_argument('--hidden-layers', type=int, choices=(1, 2, 3), default=3)
    parser.add_argument(
        '--output-gains',
        '--linear-output-weights',
        dest='output_gains',
        action='store_true',
        help='Apply an unbounded trainable gain to each final-layer KAN edge response',
    )
    parser.add_argument(
        '--actor-init',
        choices=('original', 'balanced', 'orthogonal', 'orthogonal-steep'),
        default='original',
        help='Initialisation for a fresh actor',
    )
    parser.add_argument(
        '--actor-init-gain',
        type=float,
        help='Balanced gain multiplier (default 3) or orthogonal per-layer slope (default 1)',
    )
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument(
        '--steps',
        type=int,
        default=100_000,
        help='Additional training environment steps',
    )
    parser.add_argument('--resume', type=Path, help='Restore networks from a PPO checkpoint')
    parser.add_argument(
        '--until-solved',
        action='store_true',
        help='Run until every evaluation episode reaches the cap',
    )
    parser.add_argument(
        '--eval-interval',
        type=int,
        default=10_000,
        help='Steps between evaluations in until-solved mode',
    )
    parser.add_argument('--rollout-steps', type=int, default=1024)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--update-epochs', type=int, default=10)
    parser.add_argument('--actor-lr', type=float, help='Actor learning rate (fresh default: 0.001)')
    parser.add_argument('--critic-lr', type=float, help='Critic learning rate (fresh default: 0.001)')
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--gae-lambda', type=float, default=0.95)
    parser.add_argument('--clip-ratio', type=float, default=0.2)
    parser.add_argument(
        '--target-kl',
        type=float,
        default=0.0,
        help='Skip further actor epochs once mean rollout KL exceeds this threshold',
    )
    parser.add_argument(
        '--min-action-std',
        type=float,
        default=np.exp(-5.0),
        help='Minimum standard deviation before tanh',
    )
    parser.add_argument(
        '--wide-starts',
        action='store_true',
        help='Broaden training reset states while keeping standard evaluation starts',
    )
    parser.add_argument(
        '--value-scale',
        type=float,
        help='Return units per critic output unit (fresh default: 1)',
    )
    parser.add_argument(
        '--feedback-exploration',
        type=float,
        default=0.0,
        help='Scale of linear action perturbations held constant throughout an episode',
    )
    parser.add_argument(
        '--eval-episodes',
        type=int,
        default=20,
        help='Deterministic episodes per evaluation',
    )
    parser.add_argument('--output-dir', type=Path, default=script_dir / 'PPO_Results')
    args = parser.parse_args()
    positive_integers = (
        args.width,
        args.steps,
        args.rollout_steps,
        args.batch_size,
        args.update_epochs,
        args.eval_interval,
    )
    if min(positive_integers) < 1:
        parser.error('width, steps, rollout steps, batch size, update epochs and evaluation interval must be positive')
    if not 0 <= args.seed < 2**32 or args.eval_episodes < 0:
        parser.error('seed must be in [0, 2**32) and evaluation episodes must be nonnegative')
    if args.until_solved and args.eval_episodes == 0:
        parser.error('until-solved mode requires at least one evaluation episode')
    if any(lr is not None and not 0 < lr < float('inf') for lr in (args.actor_lr, args.critic_lr)):
        parser.error('learning rates must be finite and positive')
    if args.actor_init_gain is not None and (
        args.actor_init == 'original' or not 0 < args.actor_init_gain < float('inf')
    ):
        parser.error('actor init gain must be finite and positive and needs a non-original initialisation')
    if args.resume and args.actor_init != 'original':
        parser.error('actor initialisation applies only to a fresh run')
    if not (
        0 < args.gamma <= 1
        and 0 <= args.gae_lambda <= 1
        and 0 < args.clip_ratio < 1
    ):
        parser.error(
            'gamma and clip ratio must be positive, with gamma and GAE lambda '
            'at most one and clip ratio below one'
        )
    if not (
        0 <= args.target_kl < float('inf')
        and np.exp(-5.0) <= args.min_action_std <= np.exp(1.0)
    ):
        parser.error(
            'target KL must be finite and nonnegative, and minimum action '
            'standard deviation must be in [exp(-5), exp(1)]'
        )
    if args.value_scale is not None and not 0 < args.value_scale < float('inf'):
        parser.error('value scale must be finite and positive')
    if not 0 <= args.feedback_exploration < float('inf'):
        parser.error('feedback exploration must be finite and nonnegative')
    return parser, args


def restore_checkpoint(parser, args, actor, critic, log_std, shape, critic_shape):
    """Restore compatible checkpoint tensors and optimiser state."""
    checkpoint = torch.load(args.resume, map_location='cpu', weights_only=True)
    if checkpoint['shape'] != shape or checkpoint['filters_per_unit'] != FILTERS_PER_UNIT:
        parser.error('resume checkpoint must match the requested network shape and two-filter architecture')
    if checkpoint.get('activation_normalisation') != NORMALISATION_METHOD:
        parser.error('resume checkpoint must use the experiment\'s hidden activation normalisation')
    legacy_output_weights = 'actor_output_weights' in checkpoint
    saved_output_gains = 'actor_output_gains' in checkpoint
    if legacy_output_weights:
        parser.error('this checkpoint used the old linear-output implementation; rerun training from scratch')
    if saved_output_gains and not args.output_gains:
        parser.error('resume this checkpoint with --output-gains')
    if saved_output_gains and checkpoint.get('output_gain_implementation') != 'edge_response_multiplier':
        parser.error('checkpoint uses an unsupported output-gain implementation; rerun training from scratch')
    if args.output_gains and not saved_output_gains:
        print('Initialising output gains to one and starting fresh optimizer state.', flush=True)

    restore_critic = checkpoint.get('critic_shape', checkpoint['shape']) == critic_shape
    models = [(actor, 'actor', args.actor_lr)]
    if restore_critic:
        models.append((critic, 'critic', args.critic_lr))
    else:
        print('Initialising a new critic for the requested feedback inputs.', flush=True)

    with torch.no_grad():
        for model, name, _ in models:
            for parameter, saved in zip(
                model.filter_params,
                checkpoint[f'{name}_filters'],
                strict=True,
            ):
                parameter.copy_(saved)
            if saved_output_gains:
                model.output_gains.copy_(checkpoint[f'{name}_output_gains'])
            model.hidden_statistics = checkpoint[f'{name}_hidden_statistics']
        log_std.copy_(checkpoint['log_std'])

    for model, name, learning_rate in models:
        key = f'{name}_optimizer'
        if key in checkpoint and saved_output_gains == args.output_gains:
            model.filter_optim.load_state_dict(checkpoint[key])
            if learning_rate is not None:
                for group in model.filter_optim.param_groups:
                    group['lr'] = learning_rate

    previous_steps = checkpoint.get('steps', 0)
    previous_scale = checkpoint.get('value_scale', INITIAL_VALUE_SCALE)
    if args.value_scale is None:
        args.value_scale = previous_scale
    elif restore_critic and args.value_scale != previous_scale:
        # Preserve the critic's physical return prediction when only the
        # optimiser-facing value scale changes.
        with torch.no_grad():
            ratio = previous_scale / args.value_scale
            if args.output_gains:
                parameter = critic.output_gains
                parameter.mul_(ratio)
            else:
                parameter = critic.filter_params[-1]
                gains = parameter[..., 0]
                probability = 0.5 + (critic.sig(gains) - 0.5) * ratio
                gains.copy_(critic.sigmoid_s * torch.logit(probability, eps=1e-6))
        critic.filter_optim.state.pop(parameter, None)
    previous_critic_states = [checkpoint['critic_calibration_states']] if restore_critic else []
    return previous_steps, [checkpoint['calibration_states']], previous_critic_states


def main():
    script_dir = Path(__file__).resolve().parent
    parser, args = parse_arguments(script_dir)

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    low_vals = np.load(script_dir / 'LowFilterVals.npy')
    high_vals = np.load(script_dir / 'HighFilterVals.npy')
    shape = [4] + [args.width] * args.hidden_layers + [1]
    critic_shape = [8 if args.feedback_exploration else 4, *shape[1:]]
    actor_class = PhyKAN_output_gain_actor if args.output_gains else PhyKAN_actor
    critic_class = PhyKAN_output_gain_critic if args.output_gains else PhyKAN_critic
    actor = actor_class(
        shape,
        FILTERS_PER_UNIT,
        low_vals,
        high_vals,
        lr=args.actor_lr or 1e-3,
    )
    critic = critic_class(
        critic_shape,
        FILTERS_PER_UNIT,
        low_vals,
        high_vals,
        lr=args.critic_lr or 1e-3,
    )
    if args.actor_init == 'balanced':
        balance_initial_action(actor, args.actor_init_gain or 3.0)
    elif args.actor_init.startswith('orthogonal'):
        with torch.random.fork_rng(devices=[]):
            orthogonal_initial_sensitivity(
                actor, args.actor_init_gain or 1.0, tune_cutoffs=args.actor_init == 'orthogonal-steep'
            )
    if args.actor_init != 'original':
        origin = torch.zeros(1, shape[0], requires_grad=True)
        mean = actor(origin)[-1].squeeze()
        slope, = torch.autograd.grad(mean, origin)
        print(
            f'{args.actor_init.capitalize()} actor at zero: mean={mean.item():.6f}, '
            f'input slope norm={slope.norm().item():.6f}',
            flush=True,
        )
    log_std = torch.nn.Parameter(torch.tensor(INITIAL_ACTION_LOG_STD))
    actor.filter_optim.add_param_group({'params': [log_std]})
    previous_steps = 0
    training_states = []
    critic_training_states = []
    if args.resume:
        previous_steps, training_states, critic_training_states = restore_checkpoint(
            parser,
            args,
            actor,
            critic,
            log_std,
            shape,
            critic_shape,
        )
    args.value_scale = args.value_scale or INITIAL_VALUE_SCALE
    with torch.no_grad():
        log_std.clamp_(min=log(args.min_action_std), max=1.0)

    env = TrainingCartpoleEnvironment() if args.wide_starts else CartpoleEnvironment()
    initialise_hidden_statistics(env, actor, critic, args)
    eval_env = CartpoleEnvironment()
    state = env.reset()
    episode_steps = 0
    feedback = torch.zeros(4)
    if args.feedback_exploration:
        feedback = torch.randn(4) * FEEDBACK_EXPLORATION_SCALE * args.feedback_exploration
    training_lengths = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    variant = 'Output Gains, ' if args.output_gains else ''
    suffix = f'{variant}N={args.width}, Seed={args.seed}'
    steps = 0
    next_evaluation = args.eval_interval if args.until_solved else args.steps
    while args.until_solved or steps < args.steps:
        count = min(args.rollout_steps, next_evaluation - steps)
        rollout, state, episode_steps, feedback, lengths = collect_rollout(
            env, state, episode_steps, feedback, actor, critic, log_std, count, args
        )
        update_policy(actor, critic, log_std, rollout, args)
        # Rollout actions and value targets use a frozen snapshot. The optimizer
        # computes differentiable statistics from the minibatch on each forward.
        actor.calibrate_hidden_activations(rollout[0])
        critic.calibrate_hidden_activations(rollout[1])
        training_states.append(rollout[0])
        if args.feedback_exploration:
            critic_training_states.append(rollout[1])
        training_lengths.extend(lengths)
        steps += count
        step_label = str(steps) if args.until_solved else f'{steps}/{args.steps}'
        progress = f'{step_label} steps, {len(training_lengths)} complete episodes'
        if training_lengths:
            recent_length = np.mean(training_lengths[-100:])
            progress += f', recent mean trial length {recent_length:.1f}'
        print(progress, flush=True)
        if steps < next_evaluation:
            continue

        # For evaluation, recalculate layerwise statistics on the full stream
        # of training observations, using the current filters.
        calibration_states = torch.cat(training_states)
        critic_calibration_states = (
            torch.cat(critic_training_states) if args.feedback_exploration else calibration_states
        )
        actor.calibrate_hidden_activations(calibration_states)
        critic.calibrate_hidden_activations(critic_calibration_states)
        np.save(
            args.output_dir / f'PPO Training Trial Lengths, {suffix}.npy',
            np.asarray(training_lengths, dtype=np.int64),
        )
        save_checkpoint(
            args.output_dir / f'PPO Networks, {suffix}.pt',
            actor,
            critic,
            log_std,
            previous_steps + steps,
            args.value_scale,
            calibration_states,
            critic_calibration_states,
        )
        if args.eval_episodes:
            rng = np.random.get_state()
            np.random.seed((args.seed + 1) % 2**32)
            try:
                eval_lengths = evaluate_policy(eval_env, actor, args.eval_episodes)
            finally:
                np.random.set_state(rng)
            np.save(
                args.output_dir / f'PPO Evaluation Trial Lengths, {suffix}.npy',
                eval_lengths,
            )
            capped = np.count_nonzero(eval_lengths == MAX_EPISODE_STEPS)
            print(
                f'Evaluation at {steps} steps: mean {eval_lengths.mean():.1f}, '
                f'cap {capped}/{len(eval_lengths)}',
                flush=True,
            )
            if args.until_solved and capped == len(eval_lengths):
                print('Solved.', flush=True)
                break
        next_evaluation += args.eval_interval


if __name__ == '__main__':
    main()
