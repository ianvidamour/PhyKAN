"""Fresh test of output-scale selection. Run from the original project with CUDA."""
from itertools import product
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'Interaction_Study'))
from experiment import fit, MLPS
from study import dataset

SEEDS = range(900, 912)
LEVELS = (0., .2)
CASES = [('12/10', 'add'), ('10/20', 'add'), ('2:5/10', '0.25:0'),
         ('2:5/10', '0.25:2'), ('12/10', 'coupled')]


def run():
    for i, (name, kind) in enumerate(CASES):
        data = dataset(SEEDS, 'quadrant', 256, 5, 4, kind)
        jobs = list(product(SEEDS, [kind], [0], LEVELS))
        if i != 1:  # Both additive layouts share the same dense references.
            for activation in MLPS:
                dest = HERE/f'case{i}_{activation}.csv'
                if not dest.exists():
                    frame = fit(data, jobs, activation, 5, 1, 0)
                    frame.to_csv(dest.with_suffix('.tmp'), index=False)
                    dest.with_suffix('.tmp').replace(dest)
        for scale in (1, 2, 4):
            dest = HERE/f'case{i}_x{scale}.csv'
            if dest.exists():
                continue
            frame = fit(data, jobs, name, 5, scale, 0)
            frame.to_csv(dest.with_suffix('.tmp'), index=False)
            dest.with_suffix('.tmp').replace(dest)


if __name__ == '__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        run()
