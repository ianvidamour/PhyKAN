"""Do the filters fail because they settle in the wrong places? (DESIGN_fans.md, 22:18.) 55 parameters, three units per fan, squared units.
Same readings, steps and learning rule as fans.py; rates chosen on sets 1 to 3 for each start.   Run:  python fans_start.py 6 WORKERS DAMPING start"""
import sys, time
from multiprocessing import Pool
import numpy as np
import torch
import fans as fa
import fans_follow as ff
import fans_square as sq
from common.phykan import S

N, KINDS, STARTS, RATES = fa.N, ("PhyKAN Q", "PhyKAN sharp", "Additive sigmoid"), ("usual", "true places", "table's peaks"), (1e-3, 3e-3, 0.01, 0.03, 0.1)
unsquash = lambda s: S * np.log(np.clip(s, 0.005, 0.995) / (1 - np.clip(s, 0.005, 0.995)))      # a place at the edge stays just inside


def peaks(C, member):
    """Places (-1 to 1) of the three highest peaks of each fan in a table of 40 points fitted to 8,000 readings."""
    x, y = fa.read(C, np.random.default_rng([64, member]), 8000, fa.NOISE); knots = np.linspace(-1, 1, 40)
    B = np.column_stack([np.ones(len(x))] + [np.interp(x[:, i], knots, e) for i in range(N) for e in np.eye(40)[1:]]); T = np.linalg.lstsq(B, y, rcond=None)[0][1:].reshape(N, 39); out = []
    for c in T:
        c = np.r_[-np.inf, 0, c, -np.inf]; j = sorted([k for k in range(1, 41) if c[k] >= c[k - 1] and c[k] >= c[k + 1]], key=lambda k: -c[k])[:3]
        out.append(knots[np.array(j + [20] * (3 - len(j))) - 1])
    return np.array(out)


def place(net, kind, where):
    """Every unit at its place, with the width of a resonance; gains and weights equal and small."""
    f = 22.5 + 7.5 * where
    with torch.no_grad():
        if kind == "Additive sigmoid":
            slope = 4 * torch.sign(net.w); net.w[...] = slope * 5; net.b[...] = -net.w * torch.as_tensor(where); return
        top = 1 if kind == "PhyKAN Q" else 2; q = np.minimum(1 / (2 * fa.DAMPING) / (1.5 * np.log(10) * f / 15), 0.9 * 10 ** top)       # sharpness after our stretching
        net.output.raw[:, 0, :, 1] = torch.as_tensor(unsquash(1.5 * (where + 1) / 2 / 1.9)); net.output.raw[:, 0, :, 2] = torch.as_tensor(unsquash((np.log10(q) + 1) / (1 + top)))
        net.output.raw[:, 0, :, 0] = unsquash(0.5 + 0.5 / (2 * net.output.limit))


def train(job):
    kind, start, rate, member = job; torch.set_num_threads(1)
    C, rng, net = fa.structure(member), np.random.default_rng([62, member]), fa.build(kind, 55, member)
    if start != "usual": place(net, kind, (np.array([p[0] for p in ff.places(member)]) - 22.5) / 7.5 if start == "true places" else peaks(C, member))
    opt = torch.optim.Adam(net.parameters(), lr=rate); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, fa.STEPS)
    for _ in range(fa.STEPS):
        x, y = fa.read(C, rng, fa.BATCH, fa.NOISE); loss = ((net(torch.as_tensor(x), batch=net.normalised).reshape(-1) - torch.as_tensor(y)) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if net.normalised: net.calibrate(torch.as_tensor(fa.read(C, rng, 8000, 0)[0]))
    x, y = fa.read(C, np.random.default_rng([63, member]), 8000, 0)
    with torch.no_grad(): return job, float(((net(torch.as_tensor(x)).reshape(-1).numpy() - y) ** 2).mean() / y.var())


if __name__ == "__main__":
    began = time.time(); cells = [(k, s) for k in KINDS for s in STARTS]
    with Pool(int(sys.argv[2])) as pool:
        D = dict(pool.imap_unordered(train, [(*c, r, m) for c in cells for r in RATES for m in (1, 2, 3)])); best = {c: min(RATES, key=lambda r: np.mean([D[(*c, r, m)] for m in (1, 2, 3)])) for c in cells}
        D.update(pool.imap_unordered(train, [(*c, best[c], m) for c in cells for m in range(4, 10)]))
    print(f"damping {fa.DAMPING:.0%}, 55 parameters, squared units, share missed, sets 4 to 9")
    for c in cells: v = [D[(*c, best[c], m)] for m in range(4, 10)]; print(f"  {c[0]:17} start: {c[1]:14} rate {best[c]:<6g} median {np.median(v):6.1%}   sets " + " ".join(f"{x:6.1%}" for x in v))
    print(f"{time.time() - began:.0f} s\nfinished")
