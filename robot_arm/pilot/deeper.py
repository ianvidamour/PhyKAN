"""Six-axis arm: the networks of connections.py with 3 and 4 hidden layers, and with 1 curve on each connection.

The first test gave them 2 hidden layers, while the ordinary networks of trial.py had 2, 3 or 4. The number of
parameters stays within 5% of 1,998, and everything else is as before. One more learning rate (0.3) is tried, because the
sigmoid on the connections had its best rate at the edge.

    python deeper.py check                  sizes, and the graphics chip against the Fourier code and the reference
    python deeper.py original q             short, long and repeat stages for these curves
"""
import csv
import sys
from itertools import product

import torch

import connections as c

DEEP = {"20-24, 1 curve": ([6, 20, 24, 3], 1),
        "9-8-8, 3 curves": ([6, 9, 8, 8, 3], 3),
        "11-11-10, 2 curves": ([6, 11, 11, 10, 3], 2),
        "17-16-15, 1 curve": ([6, 17, 16, 15, 3], 1),
        "8-7-7-7, 3 curves": ([6, 8, 7, 7, 7, 3], 3),
        "10-9-9-8, 2 curves": ([6, 10, 9, 9, 8, 3], 2),
        "14-14-13-13, 1 curve": ([6, 14, 14, 13, 13, 3], 1)}
RATES = (0.003, 0.01, 0.03, 0.1, 0.3)
c.LAYOUTS.update(DEEP)


def check():
    sys.path.insert(0, str(c.Path(__file__).resolve().parents[2] / "fourier"))
    from smoothness.networks import filter_layer
    x = c.make_data()[0][:300]
    for name, curve in product(DEEP, ("original", "q")):
        layers = c.start(curve, name, 0)
        size = sum(a.numel() for a in layers)
        assert abs(size / 1998 - 1) < 0.05
        h = x.double()
        for i, layer in enumerate(layers[:-1]):
            if i:
                h = c.SCALE * (h - h.mean(0)) / torch.sqrt(h.var(0, correction=0) + c.EPS)
                h = torch.sigmoid(h / c.WIDTH)
            h = filter_layer(h, layer.double(), "q" if curve == "q" else "", c.GAIN_LIMIT)
        reference = c.predict([a.double()[None] for a in layers], x.double()[None], curve, "fixed")[0]
        chip = c.predict([a[None].to("mps") for a in layers], x[None].to("mps"), curve, "fixed")[0].cpu()
        print(f"{name}, {curve}: {size} parameters; reference - Fourier code {(reference - h).abs().max().item():.1e}, "
              f"chip - reference {(chip - reference).abs().max().item():.1e}")
    x, noisy, true = c.make_data()
    miss = noisy - true
    print(f"noise in what the networks learn from: squared error {miss.square().mean().item():.2e}, "
          f"typical miss {1000 * miss.norm(dim=1).median().item():.1f} mm")


def tune(curve):
    data = c.make_data()
    names = [f"deeper_{stage}_{curve}.csv" for stage in ("short", "long", "repeat")]
    wanted = list(product(DEEP, c.NORMALISATIONS, RATES, c.ENDS))
    c.write(names[0], c.run_settings(data, curve, wanted, c.SCREEN_RUNS, c.SHORT))
    c.write(names[1], c.run_settings(data, curve, c.ranking(names[0], curve)[:c.KEPT], c.SCREEN_RUNS, c.LONG))
    rows = c.run_settings(data, curve, c.ranking(names[1], curve)[:1], c.REPEAT_RUNS, c.LONG)
    c.write(names[2], rows)
    print("==", curve, rows[0]["layout"], "test", c.geometric_mean([row["test"] for row in rows]), flush=True)


if __name__ == "__main__":
    check() if sys.argv[1] == "check" else [tune(curve) for curve in sys.argv[1:]]
