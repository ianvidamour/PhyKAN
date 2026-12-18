"""Exploratory 5D generalisation study. Run from this directory or the project root."""
import csv
from itertools import product
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from Fourier_ND import fourier_smoothness_test
from Fourier_ND_adam_30k_sweep import build_model
from Fourier_1D_KAN_test import fit_at_steps as fit_kan
from Fourier_1D_MLP_test import fit_at_steps as fit_mlp

LAYOUTS = {'kan_10_20': ('kan', (1,), (10, 20)),
           'kan_10_10_10': ('kan', (1, 1), (10, 10, 10)),
           **{name: (name, (30,), ()) for name in ('sigmoid', 'silu', 'relu')}}
STEPS = (500, 2000, 4000, 8000)
SEEDS = (11, 12, 13)


def design(seed):
    """Hold out the upper-right quadrant of the first two training coordinates."""
    def draw(offset):
        sampler = torch.quasirandom.SobolEngine(5, scramble=True, seed=1000*offset + seed)
        return sampler.draw(2048)

    def interior(offset, size):
        points = draw(offset)
        keep = (points[:, 0] < .5) | (points[:, 1] < .5)
        return .1 + .8*points[keep][:size]

    tests = {'id': interior(2, 1024)}
    combined = .1 + .8*draw(3)[:1024]
    combined[:, :2] = .5 + .5*(combined[:, :2] - .1)
    tests['combination'] = combined
    # Keep x2 low on both sides so the missing quadrant does not confound extrapolation.
    base = draw(4)[:1024]
    for label, start in [('left', 0.), ('right', .9)]:
        points = .1 + .8*base
        points[:, 0] = start + .1*base[:, 0]
        points[:, 1] = .1 + .4*base[:, 1]
        tests[label] = points
    return interior(1, 256), tests


def target(points, seed):
    values = fourier_smoothness_test(points.numpy().T, 100, 4, seed=seed)
    return torch.tensor(values, dtype=torch.float32)[:, None]


def run(job):
    seed, noise_std, name = job
    inputs, tests = design(seed)
    clean = target(inputs, seed)
    noise = noise_std*torch.randn(clean.shape, generator=torch.Generator().manual_seed(5000+seed))
    labels = clean + noise
    family, widths, filters = LAYOUTS[name]
    model = build_model(5, family, widths, filters, 6000+seed)
    assert sum(p.numel() for p in model.parameters()) == 210
    is_kan = family == 'kan'
    fits = (fit_kan(model, inputs, labels, STEPS) if is_kan
            else fit_mlp(model, inputs, labels, STEPS, .01))
    samples = {'train': inputs, **tests}
    truth = {key: target(points, seed) for key, points in samples.items()}
    rows = []
    for step, *_, label_mse in fits:
        row = dict(seed=seed, noise_std=noise_std, model=name, steps=step, label_mse=label_mse)
        with torch.no_grad():
            for key, points in samples.items():
                prediction = model(points)
                residual = (prediction[-1] if is_kan else prediction) - truth[key]
                row[key] = residual.square().mean().item()
                if key == 'train' and noise_std:
                    row['noise_projection'] = ((residual*noise).sum()/noise.square().sum()).item()
        rows.append(row)
    return rows


if __name__ == '__main__':
    torch.set_num_threads(1)
    with get_context('fork').Pool(3) as pool, (HERE/'runs.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['seed','noise_std','model','steps','label_mse',
                                                    'train','id','combination','left','right','noise_projection'])
        writer.writeheader()
        for rows in pool.imap_unordered(run, product(SEEDS, (0., .2), LAYOUTS)):
            writer.writerows(rows)
            stream.flush()
