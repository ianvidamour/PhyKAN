"""Exploratory extension after seeing validation never select gamma 0.5 or 1."""
from gamma import SEEDS, KINDS, samples, run, torch

if __name__ == '__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        data = samples(SEEDS, KINDS, 5, 256)
        for width in (2,4):
            run(width, data, (.05,.1), 'smaller')
