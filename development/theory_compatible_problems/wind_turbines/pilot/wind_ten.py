"""Quick test: ten wind turbines on one grid connection (wind_form.py; REPORT.md, 3.23).

Goal: steady total power. Input: for each turbine, its position between one blade passage and the next, from -1 to 1.
Output: the power a battery adds. Reward: minus the square of what still pulsates. Answer: one curve per turbine, added.
From the literature: the turbine and its dips (Dolan and Lehn 2006). ASSUMED: speeds 0.4 to 0.6 turns per second, the
zero of every angle sensor at random, a battery that follows at once, steady wind, 50 readings per second. One learning
step uses 16 seconds; 5,000 steps are 22 hours. The total pulsation is brought to variance 1.
Networks: exactly 61 and 121 parameters. Rates by the mean squared reading on sets 1 to 3, widened at an edge; test on
sets 4 to 9, one start each. Learning rule and exploration (0.3) as for the motors.
Passes if, from reward, the PhyKAN's median is below the standard sigmoid's and it is ahead in at least 5 of 6 sets, at
both sizes and with and without noise.
Predictions: both additive networks far ahead of the standard ones, more than for four motors, as a standard unit now
costs 12 parameters. PhyKAN against additive: a small lead at 61, as two sigmoids can also draw one dip; a tie at 121.
Run:  python wind_ten.py 10 WORKERS check | fit | reward NOISE"""
import sys, time
from multiprocessing import Pool
import numpy as np
import torch
import shared_parts as rig
import wind_form as wf

N, FS, BLOCK, STEPS = 10, 50, 800, 5000
SIZES = {61: 5, 121: 10}
KINDS = ("PhyKAN Q", "Additive sigmoid", "Sigmoid", "SiLU")
units = lambda kind, p: SIZES[p] if kind in ("Sigmoid", "SiLU") else (p - 1) // 30
GRID = np.linspace(-1, 1, 4001); CURVE = wf.torque((GRID + 1) * np.pi / 3)
CURVE = CURVE - CURVE[:-1].mean(); CURVE = CURVE / np.sqrt(N * (CURVE[:-1] ** 2).mean())


def farm(member):
    rng = np.random.default_rng([51, member]); return rng.uniform(0.4, 0.6, N), rng.uniform(0, 2, N), rng.uniform(0, 2, N)


def power(first, count, plant):
    speed, start, zero = plant
    true = (start + 2 * 3 * speed * (first + np.arange(count))[:, None] / FS) % 2 - 1
    return (true + 1 + zero) % 2 - 1, np.interp(true, GRID, CURVE).sum(1)


def train(job):
    way, kind, p, rate, member, noise = job
    torch.set_num_threads(1)
    net, rng, plant = rig.build(kind, units(kind, p), 1), np.random.default_rng([52, member]), farm(member)
    opt = torch.optim.Adam(net.parameters(), lr=rate); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    for step in range(STEPS):
        x, v = power(step * BLOCK, BLOCK, plant)
        out = net(torch.as_tensor(x), batch=net.normalised).reshape(-1)
        if way == "fit":
            loss = ((out + torch.as_tensor(v)) ** 2).mean()
        else:
            tried = 0.3 * rng.standard_normal(BLOCK)
            reward = -(v + out.detach().numpy() + tried + np.sqrt(noise) * rng.standard_normal(BLOCK)) ** 2
            loss = -(torch.as_tensor((reward - reward.mean()) * tried / 0.09) * out).mean()
        if not torch.isfinite(loss): return job, (1.0, float("inf"))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if net.normalised: net.calibrate(torch.as_tensor(power((STEPS - 5) * BLOCK, 5 * BLOCK, plant)[0]))
    x, v = power(STEPS * 4 * BLOCK, 20 * BLOCK, plant)
    with torch.no_grad(): e = v + net(torch.as_tensor(x)).reshape(-1).numpy()
    w = np.sqrt(noise) * np.random.default_rng([53, member]).standard_normal(len(e))
    return job, (float((e ** 2).mean() / (v ** 2).mean()), float(((e + w) ** 2).mean()))


if __name__ == "__main__" and sys.argv[3] == "check":
    for p in SIZES: print(p, {k: sum(q.numel() for q in rig.build(k, units(k, p), 1).parameters()) for k in KINDS})
    for m in range(1, 10):
        s = np.sort(farm(m)[0]); x, v = power(0, 400000, farm(m)); print(f"set {m}: variance {v.var():.2f}, mean {v.mean():.3f}, inputs {x.min():.2f} to {x.max():.2f}, closest speeds {np.diff(s).min():.4f}")
    began = time.time(); print(train(("fit", "PhyKAN Q", 61, 0.01, 4, 0.0))[1], f"{time.time() - began:.0f} s")
elif __name__ == "__main__":
    began, way, noise = time.time(), sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
    cells, done, best = [(k, p) for p in SIZES for k in KINDS], {}, {}
    job = lambda c, r, m: (way, *c, r, m, noise)
    with Pool(int(sys.argv[2])) as pool:
        todo = [job(c, r, m) for c in cells for r in rig.START[c[0]] for m in (1, 2, 3)]
        while todo:
            done.update(pool.imap_unordered(train, todo, chunksize=1)); todo = []
            for c in cells:
                tried = sorted({j[3] for j in done if j[1:3] == c}); best[c] = min(tried, key=lambda r: np.mean([done[job(c, r, m)][1] for m in (1, 2, 3)]))
                i = rig.LADDER.index(best[c]); more = i - 1 if best[c] == tried[0] else i + 1 if best[c] == tried[-1] else -1
                if 0 <= more < len(rig.LADDER): todo += [job(c, rig.LADDER[more], m) for m in (1, 2, 3)]
        done.update(pool.imap_unordered(train, [job(c, best[c], m) for c in cells for m in range(4, 10)], chunksize=1))
    for p in SIZES:
        print(f"\n{way}, noise {noise:g}, {p} parameters: pulsation left, sets 4 to 9")
        share = {k: np.array([done[job((k, p), best[k, p], m)][0] for m in range(4, 10)]) for k in KINDS}
        for k in KINDS:
            t = share[k]; print(f"  {rig.NAMES[k]:17} rate {best[k, p]:<6g} median {np.median(t):6.2%}  sets", " ".join(f"{x:.2%}" for x in t), " divided by the PhyKAN", (t / share["PhyKAN Q"]).round(1))
    print(f"{len(done)} networks, {time.time() - began:.0f} s\nfinished")
