"""Fans with squared units (DESIGN_fans.md, "Squared units"): every unit's output is squared before it is weighted and added.
Run:  python fans_square.py 6 WORKERS DAMPING find | follow | real"""
import sys, time
from multiprocessing import Pool
import numpy as np
import torch
import shared_parts as rig
import shared_parts as mc
import fans as fa
import fans_follow as ff
import fans_real as fr
from common.phykan import FilterBank, encode

plain = fa.build
KINDS = ("PhyKAN Q", "PhyKAN sharp", "Additive sigmoid", "Sigmoid", "SiLU")


def squared_filters(self, activity):
    gain, centre, q = self.physical(); x = encode(activity)[:, :, None, None] / centre
    return (gain / (1 + (q * (x - 1 / x)).square())).sum(dim=(1, 3))


class SquareBank(FilterBank): forward = squared_filters
class SquareSharpBank(fa.SharpBank): forward = squared_filters


class SquareAdditive(mc.PerInput):
    def forward(self, x, batch=False):
        return (self.v * torch.sigmoid(self.w * x[:, :, None] + self.b).square()).sum(dim=(1, 2)) + self.c


def build(kind, p, seed):
    net = plain(kind, p, seed)
    if kind == "PhyKAN Q": net.output.__class__ = SquareBank
    elif kind == "PhyKAN sharp": net.output.__class__ = SquareSharpBank
    elif kind == "Additive sigmoid": net.__class__ = SquareAdditive
    else: act = net.unit.activation; net.unit.activation = lambda u: act(u).square()
    return net


fa.build = build                                     # fans, fans_follow and fans_real all build their networks through this
RATES_FILE = rig.RESULTS / f"fans_square_rates_{fa.DAMPING:g}.txt"
if sys.argv[4] in ("follow", "real"): ff.RATE.clear(); ff.RATE.update({k: float(v) for k, v in (line.rstrip("\n").split("\t") for line in open(RATES_FILE))})


def find(pool):
    cells, done, best = [(k, p) for p in fa.SIZES for k in KINDS], {}, {}
    todo = [(*c, r, m) for c in cells for r in (3e-3, 0.01, 0.03, 0.1) for m in (1, 2, 3)]
    while todo:
        done.update(pool.imap_unordered(fa.train, todo)); todo = []
        for c in cells:
            tried = sorted({j[2] for j in done if j[:2] == c}); best[c] = min(tried, key=lambda r: np.mean([done[(*c, r, m)] for m in (1, 2, 3)]))
            i = rig.LADDER.index(best[c]); more = i - 1 if best[c] == tried[0] else i + 1 if best[c] == tried[-1] else -1
            if 0 <= more < len(rig.LADDER): todo += [(*c, rig.LADDER[more], m) for m in (1, 2, 3)]
    done.update(pool.imap_unordered(fa.train, [(*c, best[c], m) for c in cells for m in range(4, 10)]))
    for p in fa.SIZES:
        print(f"{p} parameters, squared units")
        for k in KINDS: v = [done[(k, p, best[k, p], m)] for m in range(4, 10)]; print(f"  {k + ', rate ' + format(best[k, p], 'g'):30} median {np.median(v):6.1%}   sets " + " ".join(f"{x:6.1%}" for x in v))
    open(RATES_FILE, "w").write("".join(f"{k}\t{best[k, 109]:g}\n" for k in KINDS)); print(len(done), "networks")


def follow(pool):
    nets = dict(pool.imap_unordered(ff.first, [(k, m) for k in KINDS for m in range(1, 10)])); ways = [(k, w) for k in KINDS for w in ("all", "places")]
    R = dict(pool.imap_unordered(ff.relearn, [(k, w, M, r, m, nets[k, m]) for k, w in ways for M in ff.COUNTS for r in ff.RATES for m in (1, 2, 3)], chunksize=4))
    pick = {(k, w, M): min(((r, s) for r in ff.RATES for s in ff.STOPS), key=lambda c: np.mean([R[k, w, M, c[0], m][c[1]] for m in (1, 2, 3)])) for k, w in ways for M in ff.COUNTS}
    R.update(pool.imap_unordered(ff.relearn, [(k, w, M, pick[k, w, M][0], m, nets[k, m]) for k, w in ways for M in ff.COUNTS for m in range(4, 10)], chunksize=4))
    print("after the drift, squared units, median of sets 4 to 9; new readings: none" + "".join(f"{M:8d}" for M in ff.COUNTS))
    for k, w in ways: print(f"  {k + ', ' + w:28}" + "".join(f"{x:8.1%}" for x in [np.median([R[k, w, 50, pick[k, w, 50][0], m][0] for m in range(4, 10)])] + [np.median([R[k, w, M, pick[k, w, M][0], m][pick[k, w, M][1]] for m in range(4, 10)]) for M in ff.COUNTS]))


def real(pool):
    W, sets = [("ideal", 0.0), ("own", .02), ("shared", .02), ("own", .08), ("shared", .08), ("tones", .8)], range(4, 10)
    S = dict(pool.imap_unordered(fr.store, [(w, m) for w in W for m in sets])); A = dict(pool.imap_unordered(fr.network, [(k, w, m, *S[w, m]) for w in W for k in KINDS for m in sets]))
    print("bent structures, squared units, median of sets 4 to 9\n  " + " " * 16 + "".join(f"{k:>18}" for k in KINDS))
    for w in W: print(f"  {w[0]:8}{w[1]:<8g}" + "".join(f"{np.median([A[k, w, m] for m in sets]):18.1%}" for k in KINDS))


if __name__ == "__main__":
    began = time.time()
    if sys.argv[4] == "check":
        x = torch.rand(9, 6, dtype=torch.float64) * 2 - 1
        for k in KINDS: n = build(k, 109, 1); print(k, sum(q.numel() for q in n.parameters()), type(n.output).__name__ if hasattr(n, "output") else type(n).__name__)
        a, b = plain("PhyKAN Q", 55, 1), build("PhyKAN Q", 55, 1); g, c, q = a.output.physical(); v = encode((x + 1) / 2)[:, :, None, None] / c
        by_hand = (g * (1 / torch.sqrt(1 + (q * (v - 1 / v)) ** 2)) ** 2).sum(dim=(1, 3)); print("squared filter against by hand:", float((b.output((x + 1) / 2) - by_hand).abs().max().detach())); sys.exit()
    print(f"damping {fa.DAMPING:.0%}")
    with Pool(int(sys.argv[2])) as pool: {"find": find, "follow": follow, "real": real}[sys.argv[4]](pool)
    print(f"{time.time() - began:.0f} s\nfinished")
