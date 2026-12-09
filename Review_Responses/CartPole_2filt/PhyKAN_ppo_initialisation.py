"""Optional actor initialisations for the two-filter PPO experiment."""

from math import atan, log10, pi, sqrt

import torch


def balance_initial_action(actor, multiplier):
    state = torch.zeros(1, actor.KANshape[0])
    final = actor.filter_params[-1]
    with torch.no_grad():
        for parameters in actor.filter_params:
            parameters[..., 0].mul_(min(multiplier, torch.finfo(parameters.dtype).max)).clamp_(-3.0, 3.0)
    output = actor(state)[-1].squeeze()
    gradient, = torch.autograd.grad(output, final)
    with torch.no_grad():
        probability = actor.sig(final[..., 0])
        gain = 3.0 * (probability - 0.5)
        derivative = (3.0 / actor.sigmoid_s) * probability * (1.0 - probability)
        response = gradient[..., 0] / derivative
        # Project onto the desired action at zero while retaining gain headroom.
        gain -= output * response / response.square().sum()
        if gain.abs().max() >= 1.5:
            gain.mul_(1.49 / gain.abs().max())
        final[..., 0].copy_(actor.sigmoid_s * torch.logit(0.5 + gain / 3.0))


def orthogonal_initial_sensitivity(actor, slope, tune_cutoffs=False):
    """Cancel each edge at zero and initialise the layer Jacobians."""
    with torch.no_grad():
        for parameters in actor.filter_params:
            if tune_cutoffs:
                # A matched low/high cutoff gives the steepest response at
                # carrier/cutoff ratios sqrt(2) +/- 1. Keep the seeded jitter.
                carrier = (4e6 / pi) * atan(pi * 10**4.4 / 4e6)
                cutoffs = [carrier * (sqrt(2) - 1), carrier * (sqrt(2) + 1)]
                probability = parameters.new_tensor([(log10(fc) - 3.65) / 1.9 for fc in cutoffs])
                centers = actor.sigmoid_s * torch.logit(probability)
                parameters[..., 1:].add_((centers - parameters.new_tensor([-1, 1])).unsqueeze(-1))
            # Measure each filter separately at unit gain using the same
            # transfer function as the actor.
            bank = parameters.reshape(1, -1, 1, 3).clone()
            bank[..., 0] = actor.sigmoid_s * torch.logit(bank.new_tensor(5.0 / 6.0))
            mask = bank.new_ones(bank.shape[:2])
            points = bank.new_tensor([[0.0], [-0.01], [0.01]])
            response = actor.band_pass_continuous(actor.sig(points), bank, mask)
            at_zero = response[0].reshape(parameters.shape[:-1])
            derivative = ((response[2] - response[1]) / 0.02).reshape_as(at_zero)
            # The coefficients are perpendicular to the zero-input response,
            # leaving one degree of freedom for the derivative of each edge.
            cancelling = torch.stack((at_zero[..., 1], -at_zero[..., 0]), dim=-1)
            sensitivity = (cancelling * derivative).sum(dim=-1, keepdim=True)
            if torch.any(sensitivity.abs() < 1e-6):
                raise ValueError('The two filters on each edge must have distinct slopes at zero')
            jacobian = torch.nn.init.orthogonal_(parameters.new_empty(parameters.shape[:2]))
            gains = jacobian.unsqueeze(-1) * cancelling / sensitivity
            gains.mul_(min(slope, 1.35 / gains.abs().max().item()))
            parameters[..., 0].copy_(actor.sigmoid_s * torch.logit(0.5 + gains / 3.0))
