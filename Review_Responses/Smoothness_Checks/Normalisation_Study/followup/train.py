"""Fresh paired targets for the hidden normalisation study. See protocol.md."""
from itertools import product
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from Normalisation_Study.interaction import samples
from Normalisation_Study.run import fit, STEPS

SEEDS = range(500,520)
KINDS = ('add', '0.05:0', '0.1:0', '0.25:0', '0.25:2')
NOISE = (0., .05, .2)
LAYOUTS = {'4:5/10': 420, '2:5/10': 210, '2:10/20': 420}
JOBS = list(product(SEEDS, KINDS, [0], NOISE))


def runs():
    for name in LAYOUTS:
        for variant in ('original', 'hidden', 'input_and_hidden'):
            if variant == 'input_and_hidden' and name != '4:5/10':
                continue
            stem = name.replace(':','-').replace('/','_')
            yield name, variant, HERE/'runs'/f'{stem}_{variant}.csv'


def train():
    (HERE/'runs').mkdir(exist_ok=True)
    data = samples(SEEDS, KINDS, 5, 256)
    for name, variant, path in runs():
        if path.exists():
            continue
        frame = fit(data, variant, name, 5, JOBS)
        assert frame.parameters.eq(LAYOUTS[name]).all()
        assert len(frame) == len(JOBS)*len(STEPS)
        frame['variant'], frame['model'] = variant, name
        frame.to_csv(path.with_suffix('.tmp'), index=False)
        path.with_suffix('.tmp').replace(path)


if __name__ == '__main__':
    torch.set_num_threads(1)
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train()
