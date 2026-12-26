"""Protocol 2 with a validation and a test set of its own for every repeat (26 December 2026), from the results
with the sets shared by every repeat, without training again what need not be trained.

Every stored network keeps its weights; only its test changes. For each repeat, setup and budget:
  1. The picking networks of every rate tried are tested on the repeat's new validation set, and the rate is
     chosen again with the same rule (common/selection.py, choose()) over every rate tried. While the choice is
     at an edge of the rates tried, the next rate beyond it is tried (25 new picking networks, their usual seeds),
     as in cartpole/run_budget.py. A setup that learned nothing at any rate of RATES is marked, as there.
  2. Where the chosen rate is the one chosen before, the 450 final networks are tested on the new test set.
     Where it changed, the 450 final networks are trained at the new rate (their usual seeds; the final networks'
     seeds do not depend on the rate) and tested on the new test set.
  Budget 0 (untrained): the final networks are tested on the new test set.
Before a stored network is tested on a new set, its stored lengths are reproduced on the shared set it was
tested on (every picking network; the first 25 final networks of each setup and budget); any difference stops
the run.

The results go to results/budget_protocol2_repeat_sets, with the layout of cartpole/run_budget.py; a re-tested
network's file is its stored file with the lengths on the new set (sets = "per repeat", retested_from = the
stored file). The results with shared sets are not changed.

    python cartpole/retest_repeat_sets.py --phase pick      # step 1, then reports the networks to train
    python cartpole/retest_repeat_sets.py --phase final     # step 2
An interrupted run resumes: a file that exists is not made again.
"""
import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from cartpole import run_budget as rb, setups as su                                   # noqa: E402
from common import seeds                                                               # noqa: E402
from common.selection import (BUDGETS, RATES, PENALTY, SET_STARTS, TUNING_NETWORKS, TEST_NETWORKS,   # noqa: E402
                              PICK_TEST_STEPS, FINAL_TEST_STEPS, OUTPUT_SCALE, choose, neighbour, summary)

SETUPS = ["PhyKAN fixed", "SiLU none", "SiLU fixed 1", "SiLU BN"]
REPEATS = range(1, 7)
CHECKED_FINAL = 25          # final networks per setup and budget whose stored lengths are reproduced first


def make(label):
    return su.make_setup(label, backend="fast", output_scale=OUTPUT_SCALE, pick_test_steps=PICK_TEST_STEPS,
                         final_test_steps=FINAL_TEST_STEPS)


def stored(where):
    """The folder of the same setup, repeat and budget in the results with shared sets."""
    return su.NETWORKS2 / where.relative_to(su.NETWORKS2R)


def retest(job):
    """Test one stored network on its repeat's new set and save it in the new results."""
    label, repeat, where, stage, rate, k, check = job
    from common.fast_trainer import bridge
    dst = su.run_file(where, stage, rate, k)
    if dst.exists():
        return
    src = su.run_file(stored(where), stage, rate, k)
    setup = make(label)
    steps = rb.test_steps(setup, stage)
    task = rb.Task(su.radians(setup["angle_limit"]), setup["start_range"])
    actor = su.build(setup, 0)                       # only its shape is used
    with np.load(src, allow_pickle=False) as z:
        arrays = {key: z[key] for key in z.files}
    assert tuple(arrays["address"]) == rb.address(repeat, int(arrays["budget"]), stage, rate, k)
    assert int(arrays["test_steps"]) == steps and int(arrays["network"]) == k
    stats = arrays["stats"][-1] if "stats" in arrays else None
    kind = "validation" if stage == "tuning" else "test"
    if check:
        old = bridge.evaluate(actor, task, arrays["weights"][-1], stats, rb.shared_sets()[kind], steps)
        if not np.array_equal(old, arrays["lengths"][-1]):
            raise RuntimeError(f"stored lengths not reproduced: {src}")
    new = bridge.evaluate(actor, task, arrays["weights"][-1], stats, rb.repeat_sets(repeat)[kind], steps)
    arrays["lengths"] = new[None, :].astype(arrays["lengths"].dtype)
    arrays["sets"] = np.array("per repeat")
    arrays["retested_from"] = np.array(str(src.relative_to(su.RESULTS)))
    su.save_record(dst, **arrays)


def info_base(setup, budget, repeat, sets):
    return dict(protocol=2, setup=setup, budget=budget, repeat=repeat, root=str(seeds.ROOT),
                test_master=str(seeds.TEST_MASTER), sets="per repeat", set_labels=seeds.SET_LABELS,
                set_attempts=sets["attempts"], set_starts=SET_STARTS, output_scale=OUTPUT_SCALE,
                pick_test_steps=PICK_TEST_STEPS, final_test_steps=FINAL_TEST_STEPS,
                start_range=setup["start_range"], angle_limit=setup["angle_limit"])


def places():
    for repeat in REPEATS:
        for label in SETUPS:
            for budget in [0] + BUDGETS:
                yield repeat, label, budget, rb.folder(repeat, make(label), budget)


def pick(pool):
    """Step 1 for every repeat, setup and budget; writes choice.json with the new choice."""
    retests, extended, changed = 0, 0, []
    for repeat, label, budget, where in places():
        setup, before = make(label), json.loads((stored(where) / "choice.json").read_text())
        sets = rb.repeat_sets(repeat)
        where.mkdir(parents=True, exist_ok=True)
        if budget == 0:
            info = dict(info_base(setup, budget, repeat, sets), untrained=True, chosen=0.0,
                        test_networks=[1, TEST_NETWORKS], before=dict(chosen=0.0))
            (where / "choice.json").write_text(json.dumps(info, indent=2) + "\n")
            continue
        assert not before.get("learned_nothing"), "a main setup learned nothing before"
        tried = list(before["rates_tried"])
        jobs = [(label, repeat, where, "tuning", r, k, True) for r in tried for k in range(1, TUNING_NETWORKS + 1)]
        pool.map(retest, jobs, chunksize=4)
        retests += len(jobs)
        nothing = float(PENALTY ** SET_STARTS)
        if max(max(v) for v in rb.tuning_scores(where, RATES, PICK_TEST_STEPS).values()) <= nothing:
            info = dict(info_base(setup, budget, repeat, sets), tuning_networks=[1, TUNING_NETWORKS],
                        rates_tried=list(RATES), learned_nothing=True, chosen=None,
                        before=dict(chosen=before["chosen"], rates_tried=before["rates_tried"]))
            (where / "choice.json").write_text(json.dumps(info, indent=2) + "\n")
            changed.append((repeat, label, budget, before["chosen"], None))
            print(f"repeat {repeat} {label} {budget}: learned nothing on the new validation set", flush=True)
            continue
        first = choose(rb.tuning_scores(where, RATES, PICK_TEST_STEPS))[0]
        while True:                                  # extend while the choice is at an edge of the rates tried
            best = choose(rb.tuning_scores(where, tried, PICK_TEST_STEPS))[0]
            if best == max(tried):
                step = 1
            elif best == min(tried):
                step = -1
            else:
                break
            rate = neighbour(best, step)
            tried.append(rate)
            if not (stored(where) / "tuning" / f"lr{rate:g}").exists():
                extended += 1
            jobs = [(setup, where, "tuning", rate, k, budget, repeat) for k in range(1, TUNING_NETWORKS + 1)]
            pool.map(rb.train_one, jobs, chunksize=1)
        rate, report = choose(rb.tuning_scores(where, tried, PICK_TEST_STEPS))
        info = dict(info_base(setup, budget, repeat, sets), tuning_networks=[1, TUNING_NETWORKS], rates_tried=tried,
                    extensions=tried[len(RATES):], tuning=report, first_choice=first, chosen=rate,
                    test_networks=[1, TEST_NETWORKS],
                    before=dict(chosen=before["chosen"], rates_tried=before["rates_tried"]))
        (where / "choice.json").write_text(json.dumps(info, indent=2) + "\n")
        if rate != before["chosen"]:
            changed.append((repeat, label, budget, before["chosen"], rate))
        print(f"repeat {repeat} {label:13s} {budget // 1000:4d}k  chosen {rate:g} (before {before['chosen']:g})",
              flush=True)
    print(f"\npicking networks re-tested: {retests}; new rates tried (25 networks each): {extended}")
    print(f"choices changed: {len(changed)} of {len(SETUPS) * len(REPEATS) * len(BUDGETS)}")
    for c in changed:
        print(f"  repeat {c[0]} {c[1]:13s} {c[2] // 1000:4d}k  {c[3]:g} -> {c[4]}")
    print(f"final networks to train: {sum(TEST_NETWORKS for c in changed if c[4] is not None)}")


def final(pool):
    """Step 2: re-test the final networks where the choice stayed, train them where it changed."""
    retest_jobs, train_jobs, wheres = [], [], []
    for repeat, label, budget, where in places():
        info = json.loads((where / "choice.json").read_text())
        if info.get("learned_nothing"):
            continue
        rate = info["chosen"]
        wheres.append((where, rate))
        if rate == info["before"]["chosen"]:
            retest_jobs += [(label, repeat, where, "test", rate, k, k <= CHECKED_FINAL)
                            for k in range(1, TEST_NETWORKS + 1)]
        else:
            train_jobs += [(make(label), where, "test", rate, k, budget, repeat) for k in range(1, TEST_NETWORKS + 1)]
    print(f"final networks: {len(retest_jobs)} to re-test, {len(train_jobs)} to train", flush=True)
    pool.map(retest, retest_jobs, chunksize=8)
    pool.map(rb.train_one, train_jobs, chunksize=1)
    for where, rate in wheres:
        info = json.loads((where / "choice.json").read_text())
        info["test"] = summary(rb.scores(where, "test", rate, range(1, TEST_NETWORKS + 1), FINAL_TEST_STEPS))
        (where / "choice.json").write_text(json.dumps(info, indent=2) + "\n")
    print("done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", choices=["pick", "final"], required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(1)
    rb.SHARED_SETS = False                         # new results: per-repeat sets (before the workers start)
    with mp.get_context("fork").Pool(a.workers) as pool:
        (pick if a.phase == "pick" else final)(pool)
