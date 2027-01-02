"""Fans on one structure, step 1 of DESIGN_fans.md: can training FIND the resonances from readings of the total?

Input: the speeds of 6 fans, each from -1 (half speed) to 1 (full speed). Reading: the sum of six curves, 5% noise. Each curve
has three resonances at random places (assumed; damping given on the command line). The total is brought to mean 0, variance 1.
Fit on fresh random readings, 256 per step, 3,000 steps, the same rule for every network. Rates by the mean squared reading on sets 1 to 3,
widened at an edge; test on sets 4 to 9, one start each. The table and the exact formula: least squares on 8,000 readings.
Run:  python fans.py 6 WORKERS DAMPING [check]"""
import sys, time
from multiprocessing import Pool
import numpy as np
import torch
from scipy.optimize import least_squares
import shared_parts as rig
import shared_parts as mc
from common.phykan import FilterBank, S, GAIN_LIMIT

N, STEPS, BATCH, DAMPING, NOISE = 6, 3000, 256, float(sys.argv[3]), 0.05
SIZES = (55, 109)
KINDS = ("PhyKAN Q", "PhyKAN sharp", "Additive sigmoid", "Sigmoid", "SiLU")
UNITS = {55: 7, 109: 13}
GRID = np.linspace(-1, 1, 6001)


class SharpBank(FilterBank):
    """The Q filter with sharpness from 0.1 to 100 instead of 10."""
    def physical(self):
        g, c, q = torch.sigmoid(self.raw / S).unbind(dim=-1)
        return 2 * self.limit * (g - 0.5), 10 ** (3.65 + 1.9 * c), 10 ** (-1 + 3 * q)


def build(kind, p, seed):
    if kind in ("Sigmoid", "SiLU"): return rig.build(kind, UNITS[p], seed)
    net = rig.build("PhyKAN Q" if kind == "PhyKAN sharp" else kind, (p - 1) // 18, seed)
    if kind == "PhyKAN sharp":
        with torch.no_grad(): s = (np.log10(0.5) + 1) / 3; net.output.raw[..., 2] = S * np.log(s / (1 - s))      # the same start, Q = 0.5
        net.output.__class__ = SharpBank
    return net


def structure(member):
    """The six curves on GRID; the total has mean 0 and variance 1."""
    rng = np.random.default_rng([61, member]); f = 22.5 + 7.5 * GRID; C = []
    for _ in range(N):
        own, size = rng.uniform(15.5, 29.5, 3), rng.uniform(0.5, 1.5, 3)
        H = sum(s * 2 * DAMPING * f ** 2 / (o ** 2 - f ** 2 + 2j * DAMPING * o * f) for s, o in zip(size, own)); C.append(np.abs(H) ** 2)
    C = np.array(C); C -= C.mean(1, keepdims=True); return C / np.sqrt(C.var(1).sum())


def read(C, rng, count, noise):
    x = rng.uniform(-1, 1, (count, N)); return x, sum(np.interp(x[:, i], GRID, C[i]) for i in range(N)) + noise * rng.standard_normal(count)


def train(job):
    kind, p, rate, member = job; torch.set_num_threads(1)
    C, rng, net = structure(member), np.random.default_rng([62, member]), build(kind, p, member)
    opt = torch.optim.Adam(net.parameters(), lr=rate); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    for _ in range(STEPS):
        x, y = read(C, rng, BATCH, NOISE)
        loss = ((net(torch.as_tensor(x), batch=net.normalised).reshape(-1) - torch.as_tensor(y)) ** 2).mean()
        if not torch.isfinite(loss): return job, 9.0
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if net.normalised: net.calibrate(torch.as_tensor(read(C, rng, 8000, 0)[0]))
    x, y = read(C, np.random.default_rng([63, member]), 8000, 0)
    with torch.no_grad(): return job, float(((net(torch.as_tensor(x)).reshape(-1).numpy() - y) ** 2).mean() / y.var())


def table(job):
    entries, member = job; C = structure(member); knots = np.linspace(-1, 1, entries)
    B = lambda x: np.column_stack([np.ones(len(x))] + [np.interp(x[:, i], knots, e) for i in range(N) for e in np.eye(entries)[1:]])
    x, y = read(C, np.random.default_rng([64, member]), 8000, NOISE); X, Y = read(C, np.random.default_rng([63, member]), 8000, 0)
    return job, float(((B(X) @ np.linalg.lstsq(B(x), y, rcond=None)[0] - Y) ** 2).mean() / Y.var())


def formula(member):
    """The power near a resonance, three per fan, every place unknown: best of 3 starts by its own readings."""
    C = structure(member); rng = np.random.default_rng([64, member]); x, y = read(C, rng, 8000, NOISE); X, Y = read(C, np.random.default_rng([63, member]), 8000, 0)
    def f(q, x): c, w, a = q[:-1].reshape(3, N, 3); return (a / (1 + ((x[:, :, None] - c) / np.exp(w)) ** 2)).sum((1, 2)) + q[-1]
    best = (np.inf, None)
    for _ in range(3):
        q0 = np.r_[np.tile([-.6, 0, .6], N) + rng.uniform(-.3, .3, 3 * N), np.full(3 * N, np.log(.1)), np.ones(3 * N), 0]
        r = least_squares(lambda q: f(q, x[:2000]) - y[:2000], q0, max_nfev=60); best = min(best, (r.cost, r.x), key=lambda b: b[0])
    return float(((f(best[1], X) - Y) ** 2).mean() / Y.var())


if __name__ == "__main__" and "check" in sys.argv:
    print({p: {k: sum(q.numel() for q in build(k, p, 1).parameters()) for k in KINDS} for p in SIZES})
    a, b = build("PhyKAN Q", 55, 1), build("PhyKAN sharp", 55, 1); x = torch.rand(50, N, dtype=torch.float64) * 2 - 1
    print("the two PhyKANs start as the same function:", float((a(x, batch=True) - b(x, batch=True)).abs().max()))
    for k in KINDS: t = time.time(); print(k, train((k, 109, 0.01, 1))[1], f"{time.time() - t:.1f} s", flush=True)
    t = time.time(); print("table 18:", table((18, 1))[1], "table 40:", table((40, 1))[1], "formula:", formula(1), f"{time.time() - t:.1f} s")
elif __name__ == "__main__":
    began, cells, done, best = time.time(), [(k, p) for p in SIZES for k in KINDS], {}, {}
    with Pool(int(sys.argv[2])) as pool:
        todo = [(*c, r, m) for c in cells for r in (3e-3, 0.01, 0.03, 0.1) for m in (1, 2, 3)]
        while todo:
            done.update(pool.imap_unordered(train, todo)); todo = []
            for c in cells:
                tried = sorted({j[2] for j in done if j[:2] == c}); best[c] = min(tried, key=lambda r: np.mean([done[(*c, r, m)] for m in (1, 2, 3)]))
                i = rig.LADDER.index(best[c]); more = i - 1 if best[c] == tried[0] else i + 1 if best[c] == tried[-1] else -1
                if 0 <= more < len(rig.LADDER): todo += [(*c, rig.LADDER[more], m) for m in (1, 2, 3)]
        done.update(pool.imap_unordered(train, [(*c, best[c], m) for c in cells for m in range(4, 10)]))
        T = dict(pool.imap_unordered(table, [(e, m) for e in (10, 19, 40) for m in range(4, 10)])); F = pool.map(formula, range(4, 10))
    row = lambda name, v: print(f"  {name:34} median {np.median(v):6.1%}   sets " + " ".join(f"{x:6.1%}" for x in v))
    print(f"\ndamping {DAMPING:.0%}, share of the total missed, sets 4 to 9")
    for p in SIZES:
        print(f"{p} parameters")
        for k in KINDS: row(f"{k}, rate {best[k, p]:g}", [done[(k, p, best[k, p], m)] for m in range(4, 10)])
        row(f"table, {6 * ((10 if p == 55 else 19) - 1) + 1} parameters", [T[(10 if p == 55 else 19), m] for m in range(4, 10)])
    row("table, 235 parameters", [T[40, m] for m in range(4, 10)]); row("exact formula, 55 parameters", F)
    print(f"{len(done)} networks, {time.time() - began:.0f} s\nfinished")
