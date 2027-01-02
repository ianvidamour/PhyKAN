"""Fans, step 2 of DESIGN_fans.md: the resonances MOVE. How many new readings until the error is small again?

Every network of 109 parameters is first trained as in fans.py (its rate from fans_1.log / fans_2.log). Then each resonance moves by itself, by
up to 2% of the speed range (assumed), and only M new readings of the total are given, 5% noise. Two ways of relearning, for every network:
  all      every parameter
  places   only where its curves sit: the filters' centres, the sigmoids' thresholds, the standard networks' hidden biases; and the constant
Adam on the M readings, 600 steps; rate and number of steps (30, 100, 300, 600) chosen on sets 1 to 3 for each M; test on sets 4 to 9.
Table: pulled towards the old table, strength chosen on sets 1 to 3. Formula: knows the true shape and the old places, moves the places.
Run:  python fans_follow.py 6 WORKERS DAMPING"""
import sys, time
from multiprocessing import Pool
import numpy as np
import torch
from scipy.optimize import least_squares
import fans as fa

RATE = {0.02: dict(zip(fa.KINDS, (0.01, 0.01, 0.1, 0.3, 0.1))), 0.01: dict(zip(fa.KINDS, (0.003, 0.003, 0.3, 0.3, 0.3)))}[fa.DAMPING]
COUNTS, STOPS, RATES, N = (50, 100, 200, 400), (30, 100, 300, 600), (1e-3, 3e-3, 0.01, 0.03, 0.1), fa.N


def places(member):
    rng = np.random.default_rng([61, member]); return [(rng.uniform(15.5, 29.5, 3), rng.uniform(0.5, 1.5, 3)) for _ in range(N)]


def raw(own, size):
    f = 22.5 + 7.5 * fa.GRID
    return np.array([np.abs(sum(s * 2 * fa.DAMPING * f ** 2 / (o ** 2 - f ** 2 + 2j * fa.DAMPING * o * f) for s, o in zip(size[i], own[i]))) ** 2 for i in range(N)])


def moved(member):
    """The curves after the drift, on the scale of the old ones; the old places and strengths."""
    P = places(member); own, size = np.array([p[0] for p in P]), np.array([p[1] for p in P])
    old = raw(own, size); mean, scale = old.mean(1, keepdims=True), np.sqrt(old.var(1).sum())
    new = raw(own + np.random.default_rng([65, member]).uniform(-0.3, 0.3, own.shape), size)
    return (new - mean) / scale, own, size, mean, scale


def new_readings(member, M): return fa.read(moved(member)[0], np.random.default_rng([66, member]), 400, fa.NOISE)[0][:M], fa.read(moved(member)[0], np.random.default_rng([66, member]), 400, fa.NOISE)[1][:M]
def test_readings(member): return fa.read(moved(member)[0], np.random.default_rng([67, member]), 4000, 0)


def first(job):
    """The network as it is before the drift."""
    kind, member = job; torch.set_num_threads(1)
    C, rng, net = fa.structure(member), np.random.default_rng([62, member]), fa.build(kind, 109, member)
    opt = torch.optim.Adam(net.parameters(), lr=RATE[kind]); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, fa.STEPS)
    for _ in range(fa.STEPS):
        x, y = fa.read(C, rng, fa.BATCH, fa.NOISE); loss = ((net(torch.as_tensor(x), batch=net.normalised).reshape(-1) - torch.as_tensor(y)) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if net.normalised: net.calibrate(torch.as_tensor(fa.read(C, rng, 8000, 0)[0]))
    return job, {k: v.clone() for k, v in net.state_dict().items()}


def masks(kind, net, way):
    """One mask per parameter: 1 where it may change."""
    out = []
    for name, p in net.named_parameters():
        m = torch.ones_like(p)
        if way == "places":
            if name == "output.raw": m[...] = 0; m[..., 1] = 1
            elif name in ("w", "v") or name.endswith("weight"): m[...] = 0
        out.append(m)
    return out


def relearn(job):
    kind, way, M, rate, member, state = job; torch.set_num_threads(1)
    net = fa.build(kind, 109, member); net.load_state_dict(state)
    x, y = map(torch.as_tensor, new_readings(member, M)); X, Y = test_readings(member); X, out = torch.as_tensor(X), {}
    opt, keep = torch.optim.Adam(net.parameters(), lr=rate), masks(kind, net, way)
    def miss():
        with torch.no_grad(): return float(((net(X).reshape(-1).numpy() - Y) ** 2).mean() / Y.var())
    out[0] = miss()
    for step in range(1, STOPS[-1] + 1):
        loss = ((net(x).reshape(-1) - y) ** 2).mean(); opt.zero_grad(); loss.backward()
        for p, m in zip(net.parameters(), keep): p.grad *= m
        opt.step()
        if step in STOPS: out[step] = miss()
    return (kind, way, M, rate, member), out


def table(job):
    entries, M, member = job; knots = np.linspace(-1, 1, entries)
    B = lambda x: np.column_stack([np.ones(len(x))] + [np.interp(x[:, i], knots, e) for i in range(N) for e in np.eye(entries)[1:]])
    x0, y0 = fa.read(fa.structure(member), np.random.default_rng([64, member]), 8000, fa.NOISE); old = np.linalg.lstsq(B(x0), y0, rcond=None)[0]
    x, y = new_readings(member, M); X, Y = test_readings(member); b, bx = B(x), B(X)
    return job, [float(((bx @ (old + b.T @ np.linalg.solve(b @ b.T + s * np.eye(M), y - b @ old)) - Y) ** 2).mean() / Y.var()) for s in 10. ** np.arange(-3, 4)]


def formula(job):
    M, member = job; C, own, size, mean, scale = moved(member); x, y = new_readings(member, M); X, Y = test_readings(member)
    f = lambda q, x: sum(np.interp(x[:, i], fa.GRID, c) for i, c in enumerate((raw(q.reshape(N, 3), size) - mean) / scale))
    q = least_squares(lambda q: np.r_[f(q, x) - y, fa.NOISE * (q - own.ravel()) / 0.3], own.ravel(), max_nfev=8).x
    return job, float(((f(q, X) - Y) ** 2).mean() / Y.var())


if __name__ == "__main__":
    began = time.time(); show = lambda name, v: print(f"  {name:36}" + "".join(f"{x:8.1%}" for x in v), flush=True)
    with Pool(int(sys.argv[2])) as pool:
        nets = dict(pool.imap_unordered(first, [(k, m) for k in fa.KINDS for m in range(1, 10)])); ways = [(k, w) for k in fa.KINDS for w in ("all", "places")]
        R = dict(pool.imap_unordered(relearn, [(k, w, M, r, m, nets[k, m]) for k, w in ways for M in COUNTS for r in RATES for m in (1, 2, 3)], chunksize=4)); pick = {}
        for k, w in ways:
            for M in COUNTS: pick[k, w, M] = min(((r, s) for r in RATES for s in STOPS), key=lambda c: np.mean([R[k, w, M, c[0], m][c[1]] for m in (1, 2, 3)]))
        R.update(pool.imap_unordered(relearn, [(k, w, M, pick[k, w, M][0], m, nets[k, m]) for k, w in ways for M in COUNTS for m in range(4, 10)], chunksize=4))
        T = dict(pool.imap_unordered(table, [(e, M, m) for e in (19, 40) for M in COUNTS for m in range(1, 10)])); F = dict(pool.imap_unordered(formula, [(M, m) for M in COUNTS for m in range(4, 10)]))
    print(f"\ndamping {fa.DAMPING:.0%}, share of the total missed after the drift, median of sets 4 to 9\n  new readings" + " " * 24 + "    none" + "".join(f"{M:8d}" for M in COUNTS))
    for k, w in ways: show(f"{k}, {w}", [np.median([R[k, w, 50, pick[k, w, 50][0], m][0] for m in range(4, 10)])] + [np.median([R[k, w, M, pick[k, w, M][0], m][pick[k, w, M][1]] for m in range(4, 10)]) for M in COUNTS])
    for e, p in ((19, 109), (40, 235)):
        v = [np.nan]
        for M in COUNTS: s = np.argmin(np.mean([T[e, M, m] for m in (1, 2, 3)], 0)); v.append(np.median([T[e, M, m][s] for m in range(4, 10)]))
        show(f"table, {p} parameters", v)
    show("formula with the true shape, places", [np.nan] + [np.median([F[M, m] for m in range(4, 10)]) for M in COUNTS])
    print("  chosen (rate, steps):", {f"{k}, {w}, {M}": v for (k, w, M), v in pick.items() if M in (100, 400)}); print(f"{time.time() - began:.0f} s\nfinished")
