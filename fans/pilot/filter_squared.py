"""Is the resonance formula our own filter? Calculated on single curves, no network trained.
|answer of one resonance| = 2 d f^2 / |o^2 - f^2 + 2 j d o f| = (f / o) / sqrt(1 + Q^2 (f/o - o/f)^2)  with Q = 1 / (2 d):  our Q filter times f / o.
The sensor reads POWER, the square. Three filters per curve (10 numbers), best places: the filter as it is, or squared; fed with our stretched
frequency or with the speed itself. Median of 24 curves of fans.py."""
import sys
import numpy as np
from scipy.optimize import least_squares
sys.argv = ["x", "6", "1", "0.01"]
import fans_follow as ff
f, own, d = np.linspace(15, 30, 1501), 21.0, 0.01
a = 2 * d * f ** 2 / np.abs(own ** 2 - f ** 2 + 2j * d * own * f); b = (f / own) / np.sqrt(1 + (f / own - own / f) ** 2 / (2 * d) ** 2)
print("largest difference between the two formulas:", np.abs(a - b).max())
def missed(y, places, power, stretch, limit):
    v = 10 ** (1.5 * (f - 15) / 15) if stretch else f / 15; c0 = np.interp(places, f, v)
    def B(q): return np.column_stack([np.ones_like(f)] + [(1 + (np.exp(q[3 + k]) * (v / (c0[k] * np.exp(q[k])) - c0[k] * np.exp(q[k]) / v)) ** 2) ** (-power / 2) for k in range(3)])
    def rest(q): m = B(q); return y - m @ np.linalg.lstsq(m, y, rcond=None)[0]
    lo, hi = np.r_[-.1 * np.ones(3), np.full(3, np.log(.1))], np.r_[.1 * np.ones(3), np.full(3, np.log(limit))]
    return (least_squares(rest, np.r_[np.zeros(3), np.full(3, np.log(limit * .5))], bounds=(lo, hi), max_nfev=80).fun ** 2).mean() / y.var()
for d in (.02, .01):
    curves = []
    for m in range(4, 8):
        for o, s in ff.places(m): curves.append((o, np.abs(sum(s[k] * 2 * d * f ** 2 / (o[k] ** 2 - f ** 2 + 2j * d * o[k] * f) for k in range(3))) ** 2))
    print(f"damping {d:.0%}: share of one curve missed")
    for power, word in ((1, "filter as it is"), (2, "filter squared")):
        for stretch in (True, False):
            print(f"   {word:16} {'stretched frequency' if stretch else 'speed itself':20}" + "".join(f"  sharpness up to {L}: {np.median([missed(y, o, power, stretch, L) for o, y in curves]):6.2%}" for L in (10, 100)))
