"""Continuous PhyKAN comparisons with per-network gamma and output multipliers."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from Normalisation_Study.run import GAMMA, T
from PhyKAN_Util_v2 import PhyKAN_v2

GAMMAS = (0., GAMMA, .5, 1.)  # zero denotes bypass
LOW, HIGH = [np.load(ROOT/f'{name}FilterVals.npy') for name in ('Low','High')]


class Banks(torch.nn.Module):
    def __init__(self, shape, filters, seed, gamma, scale=1.):
        super().__init__()
        torch.manual_seed(seed)
        self.base = PhyKAN_v2(shape, filters, LOW, HIGH, encode_alpha=3.65,
                              encode_beta=1.9, normalised_input=True)
        self.register_buffer('gamma', torch.tensor(float(gamma)))
        self.register_buffer('scale', torch.tensor(float(scale)))

    def forward(self, x, stats=None):
        m = self.base
        saved, outside = [], []
        for i, p in enumerate(m.filter_params):
            _, z = m.band_pass_continuous(x, p, getattr(m, f'edge_mask_{i}'))
            if i == m.Nlayers-1:
                return self.scale*z, saved, torch.stack(outside)
            if stats is None:
                mean, var = z.mean(0), z.var(0, unbiased=False)
            else:
                mean, var = stats[i]
            u = torch.where(self.gamma == 0, z, self.gamma*(z-mean)/torch.sqrt(var+1e-5))
            x = m.sig(u)
            saved.append((mean.detach(), var.detach()))
            outside.append((u.detach().abs()>T).float().mean())


class Batch:
    """One independent model per leading index. Warm-up steps count towards the budget."""
    def __init__(self, models, lr):
        self.model = models[0].cuda()
        # Move the rest to the same device before stacking.
        params, buffers = stack_module_state([m.cuda() for m in models])
        self.params = {k:v.detach().requires_grad_() for k,v in params.items()}
        self.buffers = buffers
        self.opt = torch.optim.Adam(self.params.values(), lr=lr, fused=True, capturable=True)

    def predict(self, x, stats=None):
        def forward(p, b, *args):
            return functional_call(self.model, (p,b), args)
        args = (x,) if stats is None else (x,stats)
        return vmap(forward)(self.params, self.buffers, *args)

    def train(self, x, y, stops, batch_size=None):
        if batch_size:
            rng = torch.Generator(device='cuda').manual_seed(1701)
            draws = torch.randint(x.shape[1], (stops[-1],batch_size), generator=rng, device='cuda')
            index = torch.zeros((), device='cuda', dtype=torch.long)

        def step():
            self.opt.zero_grad(set_to_none=True)
            if batch_size:
                ids = draws.index_select(0,index.reshape(1))[0]
                inputs, target = x.index_select(1,ids), y.index_select(1,ids)
                index.add_(1)
            else:
                inputs, target = x, y
            pred = self.predict(inputs)[0]
            (pred-target).square().mean((1,2)).sum().backward()
            self.opt.step()

        # Check first member against an ordinary, unbatched Adam trajectory.
        single = torch.optim.Adam(self.model.parameters(), lr=self.opt.param_groups[0]['lr'], fused=True)
        for i in range(3):
            ids = draws[i] if batch_size else slice(None)
            single.zero_grad()
            (self.model(x[0,ids])[0]-y[0,ids]).square().mean().backward()
            single.step()
            step()
        for key, p in self.model.named_parameters():
            torch.testing.assert_close(self.params[key][0], p, atol=2e-4, rtol=2e-4)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
        previous = 3
        for stop in stops:
            for _ in range(stop-previous):
                graph.replay()
            previous = stop
            assert int(next(iter(self.opt.state.values()))['step'].item()) == stop
            if batch_size:
                assert index.item() == stop
            yield stop

    def saturation(self):
        q = torch.sigmoid(self.params[f'base.filter_params.{self.model.base.Nlayers-1}']/.5)
        return ((q < .01) | (q > .99)).float().flatten(1).mean(1)
