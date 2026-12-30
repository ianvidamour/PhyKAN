"""Shared by the budget figures (figure_main: the networks of the main comparison; figure_small: the smaller
networks of the size study). Each figure compares the two PhyKAN filters, takes the better one as its reference,
and tests the reference against the three SiLU setups.

extract      writes the drops of every final network of the given setups (one row per network) to a TSV file
read         reads that file: {setup: {budget_k: no-drop outcome, one row per repeat, one column per network}}
reference    the better of the two PhyKAN: the one with more no-drop networks over all trained budgets
comparisons  the reference against each other setup, per budget: paired t-test over the repeats on the percentage
             of no-drop networks of each repeat; Holm over the comparisons within each budget
draw         the panel: no-drop percentage per budget (95% Wilson intervals), with the budgets where the reference
             is significantly better than every other setup marked; if there are none and a setup is given in
             match, the budgets where the reference and that setup do not differ significantly are marked instead
"""
import json

import numpy as np
from figkit import style, tables

from cartpole import method, setups as su
from common.selection import BUDGETS, FINAL_TEST_STEPS, SET_STARTS, TEST_NETWORKS
from common.stats import holm, paired_repeats, wilson

REPEATS = range(1, 7)
COLUMNS = ("setup", "budget_k", "repeat", "rate", "network", "drops")


def extract(setups, out, only=None, critic_width=64):
    """Budget 0 (the untrained networks) is included for the setups that have it. only: a list of budgets, to write
    just these. critic_width: of the PPO critic the networks were trained with."""
    rows = []
    for name in setups:
        budgets = ([0] if su.folder(name, critic_width, REPEATS[0], 0).is_dir() else []) + BUDGETS
        if only is not None:
            budgets = only
        for b in budgets:
            for r in REPEATS:
                where = su.folder(name, critic_width, r, b)
                rate = json.loads((where / "choice.json").read_text())["chosen"]
                for k in range(1, TEST_NETWORKS + 1):
                    with np.load(su.run_file(where, "test", rate, k)) as z:
                        assert tuple(z["address"]) == method.address(r, b, "test", None, k)
                        assert int(z["protocol"]) == 2
                        lengths = z["lengths"][-1]
                        assert len(lengths) == SET_STARTS and int(z["test_steps"]) == FINAL_TEST_STEPS
                    drops = int((lengths < FINAL_TEST_STEPS).sum())
                    rows.append((name, b // 1000, r, repr(float(rate)), k, drops))
    out.parent.mkdir(parents=True, exist_ok=True)
    head = (f"# protocol 2, one row per final network: {len(setups)} setups x the training budgets (0 = untrained, "
            f"where present) x {len(REPEATS)} repeats x {TEST_NETWORKS} networks; "
            f"drops = test starts (of {SET_STARTS}) "
            f"where the pole fell before {FINAL_TEST_STEPS} steps (100 s); rate 0.0 = untrained; source "
            f"cartpole/results/networks (each repeat its own validation and test sets)")
    out.write_text("\n".join([head, "\t".join(COLUMNS)] + ["\t".join(map(str, row)) for row in rows]) + "\n")
    print(f"  {out.name}: {len(rows)} rows")


def read(path):
    found = {}
    for row in tables.read_rows(path):
        key = (int(row["repeat"]), int(row["network"]))
        found.setdefault(row["setup"], {}).setdefault(int(row["budget_k"]), {})[key] = int(row["drops"]) == 0
    out = {}
    for s, d in found.items():
        for b, v in d.items():
            table = []                              # one row per repeat, one column per network
            for repeat in sorted({r for r, _ in v}):
                numbers = sorted(k for r, k in v if r == repeat)
                table.append([v[(repeat, k)] for k in numbers])
            out.setdefault(s, {})[b] = np.array(table)
    return out


def trained(ok, setup):
    return sorted(b for b in ok[setup] if b > 0)


def comparisons(ok, reference, others):
    rows = []
    for b in trained(ok, reference):
        a, found = ok[reference][b], []
        for s in others:
            o = ok[s][b]
            test = paired_repeats(100 * a.mean(axis=1), 100 * o.mean(axis=1))
            found.append(dict(budget=1000 * b, other=s, nodrop=[int(a.sum()), int(o.sum())], repeats=len(a), **test))
        for r, q in zip(found, holm([r["p"] for r in found]) if len(found) > 1 else [found[0]["p"]]):
            r["p_holm"] = q
        rows += found
    return rows


def reference(ok, phykans):
    """The PhyKAN with more no-drop networks over all trained budgets, and the comparison of the two."""
    total = {s: sum(int(ok[s][b].sum()) for b in trained(ok, s)) for s in phykans}
    best = max(phykans, key=total.get)
    return best, comparisons(ok, best, [s for s in phykans if s != best])


def draw(ax, ok, ref, phykans, others, theme, ylim, yticks, match=None, legend_loc="lower right"):
    budgets = trained(ok, ref)
    n = ok[ref][budgets[0]].size
    shift = {**theme.SHIFT_K, **{s: (0 if s == ref else -10) for s in phykans}}
    for s in phykans + others:
        if 0 in ok[s]:
            assert ok[s][0].sum() == 0 and ok[s][0].size == n, "an untrained network never dropped"
        k = np.array([ok[s][b].sum() for b in budgets])
        lo, hi = wilson(k, n)
        ax.errorbar(np.array(budgets) + shift[s], 100 * k / n, yerr=[100 * (k / n - lo), 100 * (hi - k / n)],
                    label=theme.BUDGET[s]["label"], capsize=0, elinewidth=0.8, zorder=3 if s == ref else 2,
                    **theme.budget_kw(s))
    ax.set_xticks(budgets)
    ax.set_xticklabels([f"{b}k" for b in budgets])
    ax.set_xlim(22, budgets[-1] + 20)
    ax.set_xlabel("Training budget (steps)")
    ax.set_ylim(*ylim); ax.set_yticks(yticks); ax.set_ylabel("Networks with no drop (%)")
    rows = comparisons(ok, ref, others)
    y = {b: 100 * ok[ref][b].mean() for b in budgets}
    if not theme.mark_better(ax, rows, "p_holm", ref, y, others) and match:
        theme.mark_match(ax, rows, "p_holm", ref, y, match)
    theme.tidy(ax)
    ax.legend(**{**style.LEGEND, "loc": legend_loc})
    return rows


def report(rows):
    for r in rows:
        lo, hi = r["ci95"]
        print(f"{r['budget'] // 1000:4d}k  {r['other']:28s} no drop {r['nodrop']}"
              f"  difference {r['mean_difference']:+.1f} [{lo:+.1f}, {hi:+.1f}] points"
              f"  ahead in {r['repeats_ahead']} of {r['repeats']}  Holm p {r['p_holm']:.2g}")
