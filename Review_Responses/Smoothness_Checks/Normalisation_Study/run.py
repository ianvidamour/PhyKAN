"""Paired repeat of the primary walkthrough experiment on CUDA."""
from itertools import product
from pathlib import Path
import math
import sys

import numpy as np
import pandas as pd
import torch
from torch.func import functional_call, stack_module_state, vmap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from Generalisation_Study.study import dataset, network, SEEDS, STEPS

VARIANTS = ('original', 'hidden', 'input_and_hidden')
JOBS = list(product(SEEDS, range(3), (0., .2)))
S, RHO, DELTA = .5, .5, .05
Q = math.sqrt(1-RHO)
T = S*math.log((1+Q)/(1-Q))
GAMMA = T*math.sqrt(DELTA)


class Primary(torch.nn.Module):
    """One hidden layer. Pass training statistics explicitly at inference."""
    def __init__(self, seed, init, variant, name='10/20', dim=5):
        super().__init__()
        self.base = network(name, 70000+10*seed+init, dim)
        assert self.base.normalised_input and self.base.sigmoid_s == S
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant

    def forward(self, x, stats=None):
        m = self.base
        if self.variant == 'input_and_hidden':
            x = m.sig(x)
        _, z = m.band_pass_continuous(x, m.filter_params[0], m.edge_mask_0)
        if stats is None:
            mean, var = z.mean(0), z.var(0, unbiased=False)
        else:
            mean, var = stats
        u = z
        if self.variant != 'original':
            u = GAMMA*(z-mean)/torch.sqrt(var+1e-5)
        _, out = m.band_pass_continuous(m.sig(u), m.filter_params[1], m.edge_mask_1)
        return out.squeeze(-1), (mean.detach(), var.detach()), u


def fit(data, variant, name='10/20', dim=5, jobs=None):
    # Match the optimiser argument used by each archived CUDA graph.
    lr = torch.tensor(.01, device='cuda') if jobs is None else .01
    if jobs is None:
        jobs = [(seed, 'add', init, noise) for seed, init, noise in JOBS]
    models = [Primary(seed, init, variant, name, dim) for seed, kind, init, noise in jobs]
    model = models[0]
    count = sum(p.numel() for p in model.parameters())
    assert model.base.Nlayers == 2
    params, buffers = stack_module_state(models)
    params = {k: v.detach().cuda().requires_grad_() for k, v in params.items()}
    buffers = {k: v.cuda() for k, v in buffers.items()}

    def forward(p, b, *args):
        return functional_call(model, (p, b), args)
    predict = vmap(forward)
    # Both data builders stack rows in seed, target order.
    cases = list(dict.fromkeys((seed, kind) for seed, kind, _, _ in jobs))
    assert len(cases) == len(data['train'][0])
    idx = torch.tensor([cases.index(j[:2]) for j in jobs], device='cuda')
    noise = torch.tensor([j[-1] for j in jobs], device='cuda')[:, None]
    x, y, eps = [v[idx] for v in data['train']]
    labels = y + noise*eps
    opt = torch.optim.Adam(params.values(), lr=lr,
                           fused=True, capturable=True)

    def step():
        opt.zero_grad(set_to_none=True)
        pred, _, _ = predict(params, buffers, x)
        (pred-labels).square().mean(1).sum().backward()
        opt.step()

    # Check that vectorisation keeps each fit's batch statistics independent.
    ref = model.cuda()
    single = torch.optim.Adam(ref.parameters(), lr=.01, fused=True)
    for _ in range(3):
        single.zero_grad()
        (ref(x[0])[0]-labels[0]).square().mean().backward()
        single.step()
        step()
    for key, p in ref.named_parameters():
        torch.testing.assert_close(params[key][0], p, atol=2e-4, rtol=2e-4)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    previous = 3
    records = []
    for stop in STEPS:
        for _ in range(stop-previous):
            graph.replay()
        previous = stop
        with torch.no_grad():
            train, stats, u = predict(params, buffers, x)
            scores = dict(label=(train-labels).square().mean(1), train=(train-y).square().mean(1),
                          outside_train=(u.abs()>T).float().mean((1,2)))
            if variant != 'original':
                assert (u.abs()>T).float().mean(1).max().item() <= DELTA
            for node in range(stats[0].shape[1]):
                suffix = '' if node == 0 else f'_{node}'
                scores['hidden_mean'+suffix] = stats[0][:,node]
                scores['hidden_var'+suffix] = stats[1][:,node]
            for region in ('validation', 'iid', 'missing'):
                tensors = data[region]
                pred, _, test_u = predict(params, buffers, tensors[0][idx], stats)
                error = pred-tensors[1][idx]
                if region == 'validation':
                    error = error-noise*tensors[2][idx]
                scores[region] = error.square().mean(1)
                scores['outside_'+region] = (test_u.abs()>T).float().mean((1,2))
            frame = pd.DataFrame(torch.stack(list(scores.values()), 1).cpu().numpy(), columns=scores)
            assert np.isfinite(frame.values).all()
            cases_frame = pd.DataFrame(jobs, columns=['seed','kind','init','noise'])
            frame = pd.concat([cases_frame, frame], axis=1)
            frame['model'], frame['parameters'], frame['steps'] = variant, count, stop
            records.append(frame)
            print(name, variant, stop, flush=True)
    assert int(next(iter(opt.state.values()))['step'].item()) == STEPS[-1]
    return pd.concat(records, ignore_index=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    print(torch.__version__, torch.cuda.get_device_name(), GAMMA, flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        data = dataset(SEEDS, 'quadrant', 256, 5, 4, 'add')
        for variant in VARIANTS:
            frame = fit(data, variant).drop(columns='kind')
            assert frame.parameters.eq(210).all()
            frame[['seed','init']] = frame[['seed','init']].astype(float)
            frame.to_csv(HERE/(variant+'.csv'), index=False)
