"""Fans: every network started on the peaks as well as it can be, 20 test sets, 3 starts (DESIGN_fans.md, "Fair start and repeats").
Run:  python fans_fair.py 6 WORKERS DAMPING fair [check]"""
import pickle, sys, time
from multiprocessing import Pool
import numpy as np
import torch
from scipy.optimize import least_squares
import fans as fa
import fans_follow as ff
import fans_square as sq
import fans_start as st

N, D, NEW = fa.N, fa.DAMPING, (50, 100, 200, 400)
NETS = {"PhyKAN 55": [("PhyKAN Q", 55, True)], "PhyKAN 109": [("PhyKAN Q", 109, True)], "Additive sigmoid 109": [("Additive sigmoid", 109, False), ("Additive sigmoid", 109, True)],
        "Standard sigmoid 105": [("Sigmoid", 109, False), ("Sigmoid", 109, True)], "Standard SiLU 105": [("SiLU", 109, False)]}
RATES, WAYS = (1e-3, 3e-3, 0.01, 0.03, 0.1), ("all", "places")
TUNE, TEST, STARTS = (1, 2, 3), range(4, 24), (1, 2, 3)
build = lambda net, seed: (sq.build if net[2] else sq.plain)(net[0], net[1], seed)
sigmoid = lambda u: 1 / (1 + np.exp(-np.clip(u, -500, 500)))
UNIT = {("Additive sigmoid", False): sigmoid, ("Additive sigmoid", True): lambda u: sigmoid(u) ** 2, ("Sigmoid", False): sigmoid, ("Sigmoid", True): lambda u: sigmoid(u) ** 2, ("SiLU", False): lambda u: u * sigmoid(u)}


def drawing(net):
    """How this network's units best draw one resonance of half width 1: slopes, thresholds and weights of 2 (sigmoid) or 3 (SiLU) units; share missed."""
    act, x, best = UNIT[net[0], net[2]], np.linspace(-20, 20, 4001), (np.inf,); y = 1 / (1 + x ** 2); n = 3 if net[0] == "SiLU" else 2
    def B(q): return np.column_stack([act(q[k] * (x - q[n + k])) for k in range(n)] + [np.ones_like(x)])
    for slope in (1, 2, 4):
        for mirror in (1, -1):
            q0 = np.r_[slope * np.ones(n), np.linspace(-1.5, 1.5, n)]; q0[n - 1] *= mirror
            r = least_squares(lambda q: B(q) @ np.linalg.lstsq(B(q), y, rcond=1e-8)[0] - y, q0, max_nfev=200); w = np.linalg.lstsq(B(r.x), y, rcond=1e-8)[0]
            cost = r.cost * (1 if np.abs(w).max() < 20 else 1e3)                          # huge weights that cancel are a last resort
            if cost < best[0]: best = (cost, r.x[:n], r.x[n:], w[:n], r.cost)
    return best[1], best[2], best[3], 2 * best[4] / len(x) / y.var()


def sweep(C, member, start):
    """Places and heights of the three highest peaks of each fan in a table of 40 points fitted to 8,000 readings."""
    x, y = fa.read(C, np.random.default_rng([81, member, start]), 8000, fa.NOISE); g = np.linspace(-1, 1, 40)
    B = np.column_stack([np.ones(len(x))] + [np.interp(x[:, i], g, e) for i in range(N) for e in np.eye(40)[1:]]); T = np.linalg.lstsq(B, y, rcond=None)[0][1:].reshape(N, 39); at, high = [], []
    for c in T:
        c = np.r_[-np.inf, 0, c, -np.inf]; j = sorted([k for k in range(1, 41) if c[k] >= c[k - 1] and c[k] >= c[k + 1]], key=lambda k: -c[k])[:3]; j = np.array(j + [20] * (3 - len(j)))
        at.append(g[j - 1]); high.append(np.maximum(c[j] - c[1:-1].min(), 0.05))
    return np.array(at), np.array(high)


def place(net, spec, at, high, draw):
    """Put the units on the peaks, with the width of a resonance and the height seen in the table."""
    half = D * (22.5 + 7.5 * at) / 7.5                                                      # half width of each peak, on the scale of the inputs
    with torch.no_grad():
        if spec[0] == "PhyKAN Q":
            r, q = net.output.raw, np.minimum(1 / (2 * D) / (1.5 * np.log(10) * (22.5 + 7.5 * at) / 15), 9.0)
            r[:, 0, :3, 1] = torch.as_tensor(st.unsquash(1.5 * (at + 1) / 2 / 1.9)); r[:, 0, :3, 2] = torch.as_tensor(st.unsquash((np.log10(q) + 1) / 2)); r[:, 0, :3, 0] = torch.as_tensor(st.unsquash(0.5 + high / (2 * net.output.limit)))
            return
        slope, shift, w = draw; n = len(slope)
        if spec[0] == "Additive sigmoid":
            for k in range(3):
                for u in range(n): j = n * k + u; s = torch.as_tensor(slope[u] / half[:, k]); net.w[:, j] = s; net.b[:, j] = -s * torch.as_tensor(at[:, k] + shift[u] * half[:, k]); net.v[:, j] = torch.as_tensor(w[u] * high[:, k])
            return
        W, b, out = net.hidden[0].weight, net.hidden[0].bias, net.output.weight
        for p, flat in enumerate(np.argsort(-high.ravel())[:len(W) // n]):
            i, k = divmod(int(flat), 3)
            for u in range(n): j = n * p + u; s = slope[u] / half[i, k]; W[j] = 0; W[j, i] = s; b[j] = -s * (at[i, k] + shift[u] * half[i, k]); out[0, j] = w[u] * high[i, k]


def missed(net, x, y):
    with torch.no_grad(): return float(((net(torch.as_tensor(x)).reshape(-1).numpy() - y) ** 2).mean() / y.var())


def learn(job):
    spec, rate, member, start, draw = job; torch.set_num_threads(1); C, rng, net = fa.structure(member), np.random.default_rng([82, member, start]), build(spec, 100 * member + start)
    X = fa.read(C, np.random.default_rng([63, member]), 8000, 0); place(net, spec, *sweep(C, member, start), draw)
    if net.normalised: net.calibrate(torch.as_tensor(X[0]))
    begin = missed(net, *X); opt = torch.optim.Adam(net.parameters(), lr=rate); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, fa.STEPS)
    for _ in range(fa.STEPS):
        x, y = fa.read(C, rng, fa.BATCH, fa.NOISE); loss = ((net(torch.as_tensor(x), batch=net.normalised).reshape(-1) - torch.as_tensor(y)) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if net.normalised: net.calibrate(torch.as_tensor(fa.read(C, rng, 8000, 0)[0]))
    return (spec, rate, member, start), missed(net, *X), begin, {k: v.numpy().copy() for k, v in net.state_dict().items()}


def news(member, start, M):
    C = ff.moved(member)[0]; x, y = fa.read(C, np.random.default_rng([83, member, start]), 400, fa.NOISE); return x[:M], y[:M], fa.read(C, np.random.default_rng([67, member]), 4000, 0)


def relearn(job):
    """One network after the drift; every count of readings, one rate, one way: the share missed at each stop."""
    spec, way, todo, member, start, state = job; torch.set_num_threads(1); out = {}
    for M, rate in todo:
        net = build(spec, 1); net.load_state_dict({k: torch.as_tensor(v) for k, v in state.items()}); x, y, X = news(member, start, M); x, y = torch.as_tensor(x), torch.as_tensor(y)
        opt, keep = torch.optim.Adam(net.parameters(), lr=rate), ff.masks(spec[0], net, way); out[M, rate, 0] = missed(net, *X)
        for step in range(1, ff.STOPS[-1] + 1):
            loss = ((net(x).reshape(-1) - y) ** 2).mean(); opt.zero_grad(); loss.backward()
            for p, m in zip(net.parameters(), keep): p.grad *= m
            opt.step()
            if step in ff.STOPS: out[M, rate, step] = missed(net, *X)
    return (spec, way, member, start), out


def table(job):
    e, member, start = job; g = np.linspace(-1, 1, e); B = lambda x: np.column_stack([np.ones(len(x))] + [np.interp(x[:, i], g, c) for i in range(N) for c in np.eye(e)[1:]])
    C = fa.structure(member); x, y = fa.read(C, np.random.default_rng([81, member, start]), 8000, fa.NOISE); old = np.linalg.lstsq(B(x), y, rcond=None)[0]
    X, Y = fa.read(C, np.random.default_rng([63, member]), 8000, 0); out = {0: ((B(X) @ old - Y) ** 2).mean() / Y.var()}
    for M in NEW: x, y, (X, Y) = news(member, start, M); b, bx = B(x), B(X); out[M] = np.array([((bx @ (old + b.T @ np.linalg.solve(b @ b.T + s * np.eye(M), y - b @ old)) - Y) ** 2).mean() / Y.var() for s in 10. ** np.arange(-3, 4)])
    return job, out


def main(out="fans_fair"):
    began, check = time.time(), "check" in sys.argv; test = (4,) if check else TEST; starts = (1,) if check else STARTS; rates = (0.01, 0.1) if check else RATES; tune = (1,) if check else TUNE
    DRAW = {s: None if s[0] == "PhyKAN Q" else drawing(s) for v in NETS.values() for s in v}
    if check: print("one resonance as drawn by its units, share missed:", {f"{s[0]}{' squared' if s[2] else ''}": f"{d[3]:.1%}" for s, d in DRAW.items() if d})
    cut = lambda s: DRAW[s][:3] if DRAW[s] else None
    with Pool(int(sys.argv[2])) as pool:
        T = {j: (v, b, s) for j, v, b, s in pool.imap_unordered(learn, [(s, r, m, 1, cut(s)) for v in NETS.values() for s in v for r in rates for m in tune])}
        pick = {n: min(((s, r) for s in v for r in rates), key=lambda c: np.mean([T[(*c, m, 1)][0] for m in tune])) for n, v in NETS.items()}
        L = {j: (v, b, s) for j, v, b, s in pool.imap_unordered(learn, [(*pick[n], m, k, cut(pick[n][0])) for n in NETS for m in test for k in starts])}
        print(f"first learning done, {time.time() - began:.0f} s", flush=True)
        R = dict(pool.imap_unordered(relearn, [(pick[n][0], w, [(M, r) for M in NEW for r in rates], m, 1, T[(*pick[n], m, 1)][2]) for n in NETS for w in WAYS for m in tune]))
        how = {(n, M): min(((w, r, s) for w in WAYS for r in rates for s in ff.STOPS), key=lambda c: np.mean([R[pick[n][0], c[0], m, 1][M, c[1], c[2]] for m in tune])) for n in NETS for M in NEW}
        jobs = {}
        for n in NETS:
            for M in NEW: jobs.setdefault((n, how[n, M][0]), []).append((M, how[n, M][1]))
        F = {}
        for (n, w), todo in jobs.items(): F[n, w] = dict(pool.imap_unordered(relearn, [(pick[n][0], w, todo, m, k, L[(*pick[n], m, k)][2]) for m in test for k in starts]))
        print(f"relearning done, {time.time() - began:.0f} s", flush=True)
        G = dict(pool.imap_unordered(table, [(e, m, k) for e in (19, 40) for m in (*tune, *test) for k in starts])); H = dict(pool.imap_unordered(ff.formula, [(M, m) for M in NEW for m in test]))
    V = {}                                                                                  # name -> [set, column]: before the drift, right after it, then every count; mean over the starts
    for n in NETS:
        rows = [[[L[(*pick[n], m, k)][0], F[n, how[n, 100][0]][pick[n][0], how[n, 100][0], m, k][100, how[n, 100][1], 0]] + [F[n, how[n, M][0]][pick[n][0], how[n, M][0], m, k][M, *how[n, M][1:]] for M in NEW] for k in starts] for m in test]
        V[n] = np.array(rows)
    for e, n in ((19, "Table 109"), (40, "Table 235")):
        pull = {M: np.argmin(np.mean([G[e, m, k][M] for m in tune for k in starts], 0)) for M in NEW}; V[n] = np.array([[[G[e, m, k][0], np.nan] + [G[e, m, k][M][pull[M]] for M in NEW] for k in starts] for m in test])
    V["Formula, old places known"] = np.array([[[np.nan, np.nan] + [H[M, m] for M in NEW]] for m in test])
    if not check: pickle.dump((V, pick, how), open(sq.rig.RESULTS / f"{out}_{D:g}.pkl", "wb"))
    print(f"\ndamping {D:.0%}, share missed, median of {len(test)} sets (mean of {len(starts)} starts)\n  {'':28}  before   after" + "".join(f"{M:8d}" for M in NEW))
    for n, v in V.items(): print(f"  {n:28}" + "".join(f"{x:8.1%}" for x in np.median(v.mean(1), 0)) + (f"   at the start {np.median([L[(*pick[n], m, k)][1] for m in test for k in starts]):.0%}; {'squared' if pick[n][0][2] else 'plain'}, rate {pick[n][1]:g}; relearning {[how[n, M] for M in NEW]}" if n in NETS else ""))
    print(f"{time.time() - began:.0f} s\nfinished")


if __name__ == "__main__": main()
