"""PhyKAN actor and critic with unbounded gains on the final-layer edges."""

import torch

from PhyKAN_Util_actorcritic import PhyKAN_actor, PhyKAN_critic


class _OutputGains:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        shape = self.filter_params[-1].shape[:2]
        self.output_gains = torch.nn.Parameter(self.filter_params[-1].new_ones(shape))
        self.filter_optim.add_param_group({'params': [self.output_gains]})

    def scale_edge_response(self, response, params):
        if params is self.filter_params[-1]:
            return response * self.output_gains.unsqueeze(0).unsqueeze(-1)
        return response


class PhyKAN_output_gain_actor(_OutputGains, PhyKAN_actor):
    pass


class PhyKAN_output_gain_critic(_OutputGains, PhyKAN_critic):
    pass


# Preserve the old class names for existing imports; these now implement gains
# rather than a replacement linear output head.
PhyKAN_linear_output_actor = PhyKAN_output_gain_actor
PhyKAN_linear_output_critic = PhyKAN_output_gain_critic
