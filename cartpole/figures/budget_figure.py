"""Shared by the CartPole figures (figure_budgets, figure_final_performance).

extract      writes the drops of every final network of the given setups (one row per network) to a TSV file
read         reads that file: {setup: {budget_k: no-drop outcome, one row per repeat, one column per network}}
trained      the training budgets of a setup, without budget 0
comparisons  one setup, the reference, against each other setup, per budget: paired t-test over the repeats on the
             percentage of no-drop networks of each repeat; Holm over the comparisons within each budget
"""
import json

import numpy as np
from figkit import tables

from cartpole import method, setups as su
from common.selection import BUDGETS, FINAL_TEST_STEPS, SET_STARTS, TEST_NETWORKS
from common.stats import holm, paired_repeats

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
