"""Width and output saturation study. Uses the original continuous PhyKAN model."""
from pathlib import Path
import sys
from itertools import product
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.func import functional_call, stack_module_state, vmap

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/'Generalisation_Study'))
from study import network, design, target, STEPS

GRID = ('add', '0.01:0', '0.05:0', '0.1:0', '0.25:0', '0.05:2', '0.25:2')
WIDTHS = ('10/20','2:5/10','5:2/4','10:1/2','2:4/15','8/30')
MLPS = ('sigmoid','silu','relu')


def samples(seeds, kinds, dim, size):
    # With a common phase draw, mixtures reuse the additive and product components.
    rows = []
    for seed in seeds:
        points = design(seed, 'quadrant', size, dim)
        x = torch.cat(list(points.values()))
        a = target(x, seed, 4, 'add').double()
        pairs = {k.split(':')[1] for k in kinds if k != 'add'}
        b = {p: target(x, seed, 4, '1:'+p).double() for p in pairs}
        for kind in kinds:
            y = a
            if kind != 'add':
                rho, first = kind.split(':')
                y = np.sqrt(1-float(rho))*a + np.sqrt(float(rho))*b[first]
            row = {}
            for key, v in zip(points, y.float().split([len(p) for p in points.values()])):
                row[key] = (points[key], v)
                if key in ('train','validation'):
                    rng = torch.Generator().manual_seed((50000 if key=='train' else 60000)+seed)
                    row[key] += (torch.randn(v.shape, generator=rng),)
            rows.append(row)
    return {k: tuple(torch.stack(t).cuda() for t in zip(*(r[k] for r in rows))) for k in rows[0]}


class OutputScale(nn.Module):
    """Fixed units conversion or one trainable scalar after summing all edges."""
    def __init__(self, base, scale):
        super().__init__()
        self.base = base
        if scale == 'learn':
            self.scale = nn.Parameter(torch.tensor(1.))
        else:
            self.scale = float(scale)

    def forward(self, x):
        return self.base(x)[-1]*self.scale


def fit(data, jobs, name, dim, scale, cap):
    start = time.monotonic()
    models = [network(name, 70000+10*seed+init, dim) for seed, kind, init, noise in jobs]
    kan = hasattr(models[0], 'filter_params')
    if kan:
        models = [OutputScale(m, scale) for m in models]
    model = models[0]
    count = sum(p.numel() for p in model.parameters())
    params, buffers = stack_module_state(models)
    params = {k: v.detach().cuda().requires_grad_() for k, v in params.items()}
    buffers = {k: v.cuda() for k, v in buffers.items()}

    def forward(p, b, x):
        return functional_call(model, (p, b), x).squeeze(-1)
    predict = vmap(forward)
    # Samples are ordered by seed and target, with adjacent initialisations/noise levels.
    idx = torch.arange(len(data['train'][0]), device='cuda')
    idx = idx.repeat_interleave(len(jobs)//len(idx))
    noise = torch.tensor([j[-1] for j in jobs], device='cuda')[:, None]
    x, y, eps = [v[idx] for v in data['train']]
    labels = y + noise*eps
    opt = torch.optim.Adam(params.values(), lr=.01, fused=True, capturable=True)
    output = 'base.filter_params.1'

    def step():
        opt.zero_grad(set_to_none=True)
        (predict(params, buffers, x)-labels).square().mean(1).sum().backward()
        opt.step()
        if cap:
            with torch.no_grad():
                params[output].clamp_(-cap, cap)

    # Check against three updates of an unbatched model before graph replay.
    ref = model.cuda()
    single = torch.optim.Adam(ref.parameters(), lr=.01, fused=True)
    for _ in range(3):
        single.zero_grad()
        (ref(x[0]).flatten()-labels[0]).square().mean().backward()
        single.step()
        if cap:
            with torch.no_grad():
                ref.base.filter_params[1].clamp_(-cap, cap)
        step()
    for key, p in ref.named_parameters():
        torch.testing.assert_close(params[key][0], p, atol=2e-4, rtol=2e-4)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    records = []
    previous = 3
    for stop in STEPS:
        for _ in range(stop-previous):
            graph.replay()
        previous = stop
        with torch.no_grad():
            scores = {}
            if kan:
                q = torch.sigmoid(params[output]/model.base.sigmoid_s)
                extreme = ((q<.01)|(q>.99)).float()
                scores['saturation'] = extreme.flatten(1).mean(1)
                scores['gain'] = extreme[...,0].flatten(1).mean(1)
                scores['cutoff'] = extreme[...,1:].flatten(1).mean(1)
                scores['slope'] = (4*q*(1-q)).flatten(1).mean(1)
                if scale == 'learn':
                    scores['scale_value'] = params['scale']
            for region, tensors in data.items():
                inputs, truth = tensors[:2]
                pred = predict(params, buffers, inputs[idx])
                if region == 'train':
                    scores['label'] = (pred-labels).square().mean(1)
                residual = pred-truth[idx]
                if region == 'validation':
                    residual -= noise*tensors[2][idx]
                scores[region] = residual.square().mean(1)
            frame = pd.DataFrame(torch.stack(list(scores.values()), 1).cpu().numpy(), columns=scores)
            assert np.isfinite(frame.values).all()
            frame = pd.concat([pd.DataFrame(jobs, columns=['seed','kind','init','noise']), frame], axis=1)
            frame['model'], frame['parameters'], frame['steps'] = name, count, stop
            frame['scale'], frame['cap'] = scale, cap
            records.append(frame)
    assert int(next(iter(opt.state.values()))['step'].item()) == STEPS[-1]
    print(name, scale, cap, len(jobs), round(time.monotonic()-start,1), flush=True)
    return pd.concat(records)


def sweep(folder, names, kinds=GRID, seeds=range(300,308), inits=1, levels=(0.,),
          dim=5, size=256, variants=((1,0),)):
    path = HERE/folder
    path.mkdir(exist_ok=True)
    jobs = list(product(seeds, kinds, range(inits), levels))
    data = samples(seeds, kinds, dim, size)
    for name in names:
        for scale, cap in variants if '/' in name else [(1,0)]:
            dest = path/(name.replace(':','-').replace('/','_')+f'_{scale}_{cap}.csv')
            if dest.exists():
                continue
            frame = fit(data, jobs, name, dim, scale, cap)
            frame.to_csv(dest.with_suffix('.tmp'), index=False)
            dest.with_suffix('.tmp').replace(dest)


if __name__ == '__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        sweep('width', WIDTHS+MLPS)
