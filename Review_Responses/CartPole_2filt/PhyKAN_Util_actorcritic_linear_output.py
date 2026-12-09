"""PhyKAN actor and critic with trainable weights on the final-layer edges."""

import torch

from PhyKAN_Util_actorcritic import PhyKAN_actor, PhyKAN_critic


class _LinearOutputEdges:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        shape = self.filter_params[-1].shape[:2]
        self.output_weights = torch.nn.Parameter(self.filter_params[-1].new_ones(shape))
        self.filter_optim.add_param_group({'params': [self.output_weights]})

    def band_pass_continuous(self, Xin, params, mask):
        if params is self.filter_params[-1]:
            # Multiplying the mask applies the same weight to every filter on
            # the edge, equivalent to weighting their sum before node reduction.
            mask = mask * self.output_weights
        return super().band_pass_continuous(Xin, params, mask)

    def band_pass_discrete(self, Xin, params, mask):
        if params is self.filter_params[-1]:
            mask = mask * self.output_weights
        return super().band_pass_discrete(Xin, params, mask)


class PhyKAN_linear_output_actor(_LinearOutputEdges, PhyKAN_actor):
    pass


class PhyKAN_linear_output_critic(_LinearOutputEdges, PhyKAN_critic):
    pass
