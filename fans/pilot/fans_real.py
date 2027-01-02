"""Fans, step 4 of DESIGN_fans.md: bend the ideal physics step by step. When does the exact formula lose to the networks?

The ideal: each resonance keeps its place and damping, whatever the vibration. Real structures have joints that slip a little: the larger
the vibration, the lower the natural frequency and the higher the damping. Three departures, one at a time:
  own     each resonance is bent by its OWN vibration. The total is still a sum of one curve per fan
  shared  every resonance is bent by the TOTAL vibration, as joints are shared. The total is no longer a sum
  tones   each fan also shakes the structure at twice its speed and meets three more resonances nobody told the formula about
Size of own and shared: the drop of the natural frequency at vibration 1 (the peak of an ordinary resonance), 0.5, 1 and 2%, and 4 and 8%
(far: beyond what was found published); the damping grows with it, 1.8 times at 2%. Size of tones: strength against the main tone, 0.1, 0.2, 0.4 and 0.8 (assumed).
Where the bent curve has several answers, the smallest is taken: the machine starts from rest.
Networks of 109 parameters, rates of fans_1.log / fans_2.log (not chosen again), 3,000 steps on a store of 60,000 readings, 5% noise. Table and formula:
8,000 readings. The formula has 9 free numbers per fan (place, damping and strength of three resonances). One starts from the
TRUE ideal ones; one must find them: it starts at the three highest peaks of each fan's curve in the large table.
Run:  python fans_real.py 6 WORKERS DAMPING [check] [far] [formulas]"""
import sys, time
from multiprocessing import Pool
import numpy as np
import torch
from scipy.optimize import least_squares
import fans as fa
import fans_follow as ff

N, D = fa.N, fa.DAMPING
KINDS = ("PhyKAN Q", "Additive sigmoid", "Sigmoid", "SiLU")
NEAR = [("ideal", 0.0)] + [("own", s) for s in (.005, .01, .02)] + [("shared", s) for s in (.005, .01, .02)] + [("tones", s) for s in (.1, .2, .4)]
FAR = [("own", s) for s in (.04, .08)] + [("shared", s) for s in (.04, .08)] + [("tones", .8)]
WORLDS = FAR if "far" in sys.argv else NEAR
if "formulas" in sys.argv: KINDS = ()                                                                      # the rivals only
speed = lambda x: 22.5 + 7.5 * x


def modes(f, own, size, damping):
    """Complex answer of every resonance to a push at f; f [..., 1], own and size [3]."""
    return size * 2 * D * f ** 2 / (own ** 2 - f ** 2 + 2j * damping * own * f)


def smallest(gap, grid):
    """First place on the grid where gap = answer - vibration falls to zero, by straight line between points. gap [..., grid]."""
    down = gap <= 0; j = np.maximum(np.argmax(down, -1), 1); hi, lo = np.take_along_axis(gap, j[..., None], -1)[..., 0], np.take_along_axis(gap, j[..., None] - 1, -1)[..., 0]
    return grid[j - 1] + (grid[j] - grid[j - 1]) * np.where(lo > hi, lo / np.where(lo > hi, lo - hi, 1), 0)


def vibration(x, world, member):
    """Total vibration power for the speeds x [readings, 6], before scaling."""
    kind, s = world; P = ff.places(member); more = np.random.default_rng([71, member]); total = np.zeros(len(x))
    if kind == "own":
        level, f = np.linspace(0, 1.7, 160), speed(fa.GRID)[:, None, None]
        for i, (own, size) in enumerate(P):
            bend = lambda a: (own[:, None] * (1 - s * a) if a.ndim == 1 else own * (1 - s * a), D * (1 + 0.8 * s / 0.02 * a))
            o, d = bend(level); a = smallest(np.abs(modes(f, o, size[:, None], d)) - level, level)          # [speeds, 3]
            o, d = bend(a); total += np.interp(x[:, i], fa.GRID, np.abs(modes(f[:, :, 0], o, size, d).sum(-1)) ** 2)
        return total
    if kind == "shared":
        level = np.linspace(0, 4.5, 150)
        for part in np.array_split(np.arange(len(x)), max(1, len(x) // 2000)):
            p = sum(np.abs(modes(speed(x[part, i])[:, None, None], own * (1 - s * level[:, None]), size, D * (1 + 0.8 * s / 0.02 * level[:, None])).sum(-1)) ** 2 for i, (own, size) in enumerate(P))
            total[part] = smallest(np.sqrt(p) - level, level) ** 2
        return total
    for i, (own, size) in enumerate(P):
        f = speed(fa.GRID)[:, None]; c = np.abs(modes(f, own, size, D).sum(-1)) ** 2
        if kind == "tones": c = c + s ** 2 * np.abs(modes(2 * f, more.uniform(31, 59, 3), 4 * more.uniform(.5, 1.5, 3) / 4, D).sum(-1)) ** 2
        total += np.interp(x[:, i], fa.GRID, c)
    return total


def store(job):
    world, member = job; rng = np.random.default_rng([72, member]); x = rng.uniform(-1, 1, (68000, N)); y = vibration(x, world, member)
    return job, (x, (y - y[:60000].mean()) / y[:60000].std())


def network(job):
    kind, world, member, x, y = job; torch.set_num_threads(1)
    rng, net = np.random.default_rng([73, member]), fa.build(kind, 109, member)
    opt = torch.optim.Adam(net.parameters(), lr=ff.RATE[kind]); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, fa.STEPS)
    for _ in range(fa.STEPS):
        j = rng.integers(60000, size=fa.BATCH); t = torch.as_tensor(y[j] + fa.NOISE * rng.standard_normal(fa.BATCH))
        loss = ((net(torch.as_tensor(x[j]), batch=net.normalised).reshape(-1) - t) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if net.normalised: net.calibrate(torch.as_tensor(x[:8000]))
    with torch.no_grad(): return (kind, world, member), float(((net(torch.as_tensor(x[60000:])).reshape(-1).numpy() - y[60000:]) ** 2).mean() / y[60000:].var())


def rivals(job):
    world, member, x, y = job; X, Y = x[60000:], y[60000:]; r = y[:8000] + fa.NOISE * np.random.default_rng([74, member]).standard_normal(8000); z = x[:8000]; out = {}
    for e, p in ((19, 109), (40, 235)):
        B = lambda x: np.column_stack([np.ones(len(x))] + [np.interp(x[:, i], np.linspace(-1, 1, e), c) for i in range(N) for c in np.eye(e)[1:]])
        out[f"table, {p} parameters"] = ((B(X) @ np.linalg.lstsq(B(z), r, rcond=None)[0] - Y) ** 2).mean() / Y.var()
    P = ff.places(member); g = np.linspace(-1, 1, 1201)
    def curves(q): return [np.abs(modes(speed(g)[:, None], c[:3], c[3:6], D * np.exp(c[6:])).sum(-1)) ** 2 for c in q.reshape(N, 9)]
    def f(q, x): B = np.column_stack([np.ones(len(x)), sum(np.interp(x[:, i], g, c) for i, c in enumerate(curves(q)))]); return B
    def scaled(starts):
        q0 = np.concatenate([np.r_[o, s, np.zeros(3)] for o, s in starts]); w = np.linalg.lstsq(f(q0, z), r, rcond=None)[0]
        q0[np.tile(np.r_[np.zeros(3), np.ones(3), np.zeros(3)], N) > 0] *= np.sqrt(max(w[1], 1e-3)); return np.r_[q0, w[0]]      # on the scale of the readings
    def jac(q):                                                                                              # each number moves one fan's curve only
        J = np.empty((len(z), len(q) - 1 + 1)); base = curves(q[:-1])
        for k in range(len(q) - 1):
            i, h = k // 9, 1e-4 * max(1, abs(q[k])); c = q[9 * i:9 * i + 9].copy(); c[k % 9] += h
            J[:, k] = np.interp(z[:, i], g, (np.abs(modes(speed(g)[:, None], c[:3], c[3:6], D * np.exp(c[6:])).sum(-1)) ** 2 - base[i]) / h)
        J[:, -1] = 1; return J
    whole = lambda q, x: f(q[:-1], x)[:, 1] + q[-1]
    def fitted(starts):
        s = least_squares(lambda q: whole(q, z) - r, scaled(starts), jac=jac, max_nfev=40, x_scale="jac"); return ((whole(s.x, X) - Y) ** 2).mean() / Y.var()
    def peaks(c):                                                                                            # the three highest peaks of one fan's table
        low = c.min(); c = np.r_[-np.inf, c, -np.inf]; j = [k for k in range(1, 41) if c[k] >= c[k - 1] and c[k] >= c[k + 1]]; j = sorted(j, key=lambda k: -c[k])[:3]
        j = np.array(j + [20] * (3 - len(j))); return speed(np.linspace(-1, 1, 40)[j - 1]) + 1e-3 * np.arange(3), np.sqrt(np.maximum(c[j] - low, 1e-2))
    big = np.linalg.lstsq(B(z), r, rcond=None)[0][1:].reshape(N, 39)
    out["formula, true places"] = fitted(P); out["formula, finds places"] = fitted([peaks(np.r_[0, c]) for c in big]); return (world, member), out


if __name__ == "__main__":
    began, sets = time.time(), (4,) if "check" in sys.argv else range(4, 10); W = WORLDS[::3] if "check" in sys.argv else WORLDS
    with Pool(int(sys.argv[2])) as pool:
        S = dict(pool.imap_unordered(store, [(w, m) for w in W for m in sets])); print(f"readings made, {time.time() - began:.0f} s", flush=True)
        R = dict(pool.imap_unordered(rivals, [(w, m, *S[w, m]) for w in W for m in sets])); print(f"table and formula, {time.time() - began:.0f} s", flush=True)
        A = dict(pool.imap_unordered(network, [(k, w, m, *S[w, m]) for w in W for k in KINDS for m in sets]))
    names = ["formula, finds places", "formula, true places", *KINDS, "table, 109 parameters", "table, 235 parameters"]
    value = lambda n, w, m: A[n, w, m] if n in KINDS else R[w, m][n]
    print(f"\ndamping {D:.0%}: share of the total missed, median of {len(sets)} sets; in brackets: sets in which it beats the formula that finds the places\n  {'world':18}" + "".join(f"{n:>24}" for n in names))
    for w in W:
        print(f"  {w[0]:7} {w[1]:<10g}" + "".join(f"{np.median([value(n, w, m) for m in sets]):17.1%} ({sum(value(n, w, m) < value(names[0], w, m) for m in sets)}/{len(sets)}) " for n in names))
    print(f"{time.time() - began:.0f} s\nfinished")
