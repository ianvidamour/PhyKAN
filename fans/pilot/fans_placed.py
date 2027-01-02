"""Squared units started at the peaks of each fan's table (fans_start.py), 55 parameters: drift, and bent structures (DESIGN_fans.md, 22:21).
Run:  python fans_placed.py 6 WORKERS DAMPING placed drift | bent"""
import sys, time
from multiprocessing import Pool
import numpy as np
import torch
import fans as fa
import fans_follow as ff
import fans_real as fr
import fans_square as sq
import fans_start as st

fa.build = lambda kind, p, seed: sq.build(kind, 55, seed)            # fans_follow builds its networks through this
KINDS, RATE = st.KINDS, {"PhyKAN Q": 0.01, "PhyKAN sharp": 0.003, "Additive sigmoid": 0.1}


def learn(kind, member, draw, where):
    torch.set_num_threads(1); net = fa.build(kind, 55, member); st.place(net, kind, where)
    opt = torch.optim.Adam(net.parameters(), lr=RATE[kind]); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, fa.STEPS)
    for _ in range(fa.STEPS):
        x, y = draw(); loss = ((net(torch.as_tensor(x), batch=net.normalised).reshape(-1) - torch.as_tensor(y)) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net


def missed(net, x, y):
    with torch.no_grad(): return float(((net(torch.as_tensor(x)).reshape(-1).numpy() - y) ** 2).mean() / y.var())


def first(job):
    kind, member = job; C, rng = fa.structure(member), np.random.default_rng([62, member]); net = learn(kind, member, lambda: fa.read(C, rng, fa.BATCH, fa.NOISE), st.peaks(C, member))
    if net.normalised: net.calibrate(torch.as_tensor(fa.read(C, rng, 8000, 0)[0]))
    return job, ({k: v.clone() for k, v in net.state_dict().items()}, missed(net, *fa.read(C, np.random.default_rng([63, member]), 8000, 0)))


def drift(pool):
    A = dict(pool.imap_unordered(first, [(k, m) for k in KINDS for m in range(1, 10)])); ways = [(k, w) for k in KINDS for w in ("all", "places")]
    R = dict(pool.imap_unordered(ff.relearn, [(k, w, M, r, m, A[k, m][0]) for k, w in ways for M in ff.COUNTS for r in ff.RATES for m in (1, 2, 3)], chunksize=4))
    pick = {(k, w, M): min(((r, s) for r in ff.RATES for s in ff.STOPS), key=lambda c: np.mean([R[k, w, M, c[0], m][c[1]] for m in (1, 2, 3)])) for k, w in ways for M in ff.COUNTS}
    R.update(pool.imap_unordered(ff.relearn, [(k, w, M, pick[k, w, M][0], m, A[k, m][0]) for k, w in ways for M in ff.COUNTS for m in range(4, 10)], chunksize=4))
    print("drift, 55 parameters, placed; share missed, median of sets 4 to 9\n  " + " " * 28 + "  before   after" + "".join(f"{M:8d}" for M in ff.COUNTS) + "   sets at 100")
    for k, w in ways:
        at = lambda M: [R[k, w, M, pick[k, w, M][0], m][pick[k, w, M][1]] for m in range(4, 10)]
        print(f"  {k + ', ' + w:28}" + "".join(f"{x:8.1%}" for x in [np.median([A[k, m][1] for m in range(4, 10)]), np.median([R[k, w, 50, pick[k, w, 50][0], m][0] for m in range(4, 10)])] + [np.median(at(M)) for M in ff.COUNTS]) + "   " + " ".join(f"{x:.1%}" for x in at(100)))


def bent_one(job):
    kind, world, member, x, y = job; rng, z = np.random.default_rng([73, member]), y[:8000] + fa.NOISE * np.random.default_rng([74, member]).standard_normal(8000)
    def draw(): j = rng.integers(60000, size=fa.BATCH); return x[j], y[j] + fa.NOISE * rng.standard_normal(fa.BATCH)
    old = fa.read; fa.read = lambda *a: (x[:8000], z); where = st.peaks(None, member); fa.read = old          # the same table, from this structure's readings
    net = learn(kind, member, draw, where)
    if net.normalised: net.calibrate(torch.as_tensor(x[:8000]))
    return (kind, world, member), missed(net, x[60000:], y[60000:])


def bent(pool):
    W, sets = [("ideal", 0.0), ("own", .02), ("shared", .02), ("own", .08), ("shared", .08), ("tones", .8)], range(4, 10)
    S = dict(pool.imap_unordered(fr.store, [(w, m) for w in W for m in sets])); A = dict(pool.imap_unordered(bent_one, [(k, w, m, *S[w, m]) for w in W for k in KINDS for m in sets]))
    print("bent structures, 55 parameters, placed; median of sets 4 to 9\n  " + " " * 16 + "".join(f"{k:>18}" for k in KINDS))
    for w in W: print(f"  {w[0]:8}{w[1]:<8g}" + "".join(f"{np.median([A[k, w, m] for m in sets]):18.1%}" for k in KINDS))


if __name__ == "__main__":
    began = time.time(); print(f"damping {fa.DAMPING:.0%}")
    with Pool(int(sys.argv[2])) as pool: {"drift": drift, "bent": bent}[sys.argv[5]](pool)
    print(f"{time.time() - began:.0f} s\nfinished")
