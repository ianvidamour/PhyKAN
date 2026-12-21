"""The method (cartpole/METHODOLOGY.md, common/selection.py): for each training budget, pick a learning
rate per setup, then train new networks at the chosen rate and test them.

    python cartpole/run_budget.py --repeat 1                    # every budget, every setup
    python cartpole/run_budget.py --repeat 1 --budgets 50000
    python cartpole/run_budget.py --repeat 1 --angle-limit 30 --start-range 0.2   # harder task

The stored results (results/budget/REPORT_450.md) were made with:
    python cartpole/run_budget.py --repeat 1 --test-networks 50 --only phykan/ silu/
    python cartpole/run_budget.py --repeat 1 --only phykan/fixed_0.197 silu/no_normalisation silu/fixed_1/ silu/batchnorm_from_1
and the same two commands with --repeat 2 (the stability repeat).

--angle-limit       degrees the pole may lean before the episode fails (default 12, the standard task)
--start-range       every state variable starts uniform in [-r, r], for training and test (default 0.05)
--pick-test-steps   test episode cap when picking the rate (default 500 = 50 s simulated)
--final-test-steps  test episode cap for the final networks (default 1000 = 100 s)
--test-networks     final networks per setup and budget (default 450); raising it adds networks
--only              run only the setups whose results folder contains one of the given texts
Training episodes are always capped at 500 steps. A setting other than the default is part of the
task folder's name (e.g. standard_12deg_final2000), so results of different settings never mix.

Seeds (common/seeds.py): every network has an address, (repeat, budget, stage, rate, network number k),
and numpy's SeedSequence turns the root number and the address into the network's six seeds. Nothing is
shared between rates, budgets, picking and final networks, or repeats; setups share addresses (paired).
--repeat n is the n-th repeat of the whole experiment: every seed, the test starts included, is new.
An interrupted run resumes: a network whose file exists is not trained again.

Results: results/budget/repeat_<n>/<task>/<network>/<normalisation>_<value>/<shape>/budget_<steps>/
         tuning/lr<rate>/net<k>.npz, test/lr<rate>/net<k>.npz, choice.json
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from cartpole import setups as su                              # noqa: E402
from cartpole.cartpole import Task, STANDARD_START             # noqa: E402
from common import seeds                                       # noqa: E402
from common.selection import (RATES, BUDGETS, TUNING_NETWORKS, TEST_NETWORKS, TEST_STARTS,  # noqa: E402
                              PICK_TEST_STEPS, FINAL_TEST_STEPS, HIGHER_RATE, LOWER_RATE,
                              drop_score, summary, choose)


def test_seed(repeat):
    return seeds.single_seed((seeds.TEST_STARTS, repeat))


def test_starts(repeat, angle=12.0, start_range=STANDARD_START):
    """The same TEST_STARTS starting positions for every network of a repeat (uniform in
    [-start_range, start_range], like training)."""
    env = Task(su.radians(angle), start_range).make(test_seed(repeat))
    return np.array([env.reset() for _ in range(TEST_STARTS)], dtype="d")


def address(repeat, budget, stage, rate=None, k=1):
    """Where network k sits (common/seeds.py): picking (stage 0) has one set of networks per rate;
    the final networks (stage 1) do not depend on the chosen rate."""
    b = BUDGETS.index(budget)
    if stage == "tuning":
        # rate index: 0-5 the rates of RATES, 6 HIGHER_RATE, 7 LOWER_RATE (added last, so no address changed)
        return (seeds.NETWORK, repeat, b, 0, (RATES + [HIGHER_RATE, LOWER_RATE]).index(rate), k)
    return (seeds.NETWORK, repeat, b, 1, 0, k)


def folder(repeat, setup, budget):
    """Results of one setup and budget. Test lengths other than the defaults are part of the task folder's name."""
    name = su.task_folder(setup["angle_limit"], setup["start_range"])
    if setup["pick_test_steps"] != PICK_TEST_STEPS:
        name += f"_pick{setup['pick_test_steps']}"
    if setup["final_test_steps"] != FINAL_TEST_STEPS:
        name += f"_final{setup['final_test_steps']}"
    return su.RESULTS / "budget" / f"repeat_{repeat}" / name / su.setup_path(setup) / f"budget_{budget}"


def test_steps(setup, stage):
    if stage == "tuning":
        return setup["pick_test_steps"]
    return setup["final_test_steps"]


def train_network(setup, rate, where, budget, steps, repeat):
    """Train one network from scratch for `budget` steps, then test it from the test starts (at most `steps`).
    where: its address."""
    from common.fast_trainer import bridge
    task = Task(su.radians(setup["angle_limit"]), setup["start_range"])
    tests = test_starts(repeat, setup["angle_limit"], setup["start_range"])
    s = seeds.network_seeds(where)
    record = bridge.train(su.build(setup, s["actor"]), task, rate, s, budget, tests=tests, test_steps=steps)
    record.pop("full")
    return record


def train_one(job):
    setup, folder_, stage, rate, k, budget, repeat = job
    out = su.run_file(folder_, stage, rate, k)
    if out.exists():
        return
    start = time.monotonic()
    steps = test_steps(setup, stage)
    where = address(repeat, budget, stage, rate, k)
    record = train_network(setup, rate, where, budget, steps, repeat)
    setup_text = {}                                    # the setup, stored as text: setup_network, setup_shape, ...
    for key in setup:
        setup_text[f"setup_{key}"] = str(setup[key])
    su.save_record(out, rate=rate, network=k, address=np.array(where), root=str(seeds.ROOT), budget=budget,
                   test_steps=steps, **record, **setup_text)
    lengths = record["lengths"][-1]
    print(f"budget {budget} {stage} {rate:<7g} network {k:4d}  fails {int((lengths < steps).sum()):3d}/{len(lengths)}"
          f"  score {drop_score(lengths, steps):.3f}  {time.monotonic() - start:.0f} s", flush=True)


def scores(where, stage, rate, networks, steps):
    """Scores of the stored networks (numbers in `networks`) of one stage and rate, checking each file."""
    out = []
    for k in networks:
        with np.load(su.run_file(where, stage, rate, k), allow_pickle=False) as d:
            assert int(d["network"]) == k and float(d["rate"]) == rate and int(d["test_steps"]) == steps
            assert d["root"] == str(seeds.ROOT)
            out.append(drop_score(d["lengths"][-1], steps))
    return out


def tuning_scores(where, rates, steps):
    """{rate: scores of its picking networks} for one setup and budget."""
    result = {}
    for rate in rates:
        result[rate] = scores(where, "tuning", rate, range(1, TUNING_NETWORKS + 1), steps)
    return result


def main(repeat, budgets, workers, angle_limit=12.0, start_range=STANDARD_START, pick=PICK_TEST_STEPS,
         final=FINAL_TEST_STEPS, test_networks=TEST_NETWORKS, only=None):
    Task(su.radians(angle_limit), start_range)          # refuses a start range at or beyond the angle limit
    setups = []
    for label in su.SETUPS:
        setup = su.make_setup(label, angle_limit, start_range, pick_test_steps=pick, final_test_steps=final,
                              backend="fast")
        # --only, e.g. phykan/fixed_0.197 silu/no_normalisation: keep setups whose folder contains one of them
        if only is None or any(text in str(folder(repeat, setup, budgets[0])) for text in only):
            setups.append(setup)
    assert setups, "no setup matches --only"
    tuning_networks = range(1, TUNING_NETWORKS + 1)
    final_networks = range(1, test_networks + 1)
    with mp.get_context("fork").Pool(workers) as pool:
        for budget in budgets:
            places = []                                 # (setup, its results folder for this budget)
            for s in setups:
                places.append((s, folder(repeat, s, budget)))

            # 1. Picking networks at every rate of RATES.
            jobs = []
            for s, where in places:
                for r in RATES:
                    for n in tuning_networks:
                        jobs.append((s, where, "tuning", r, n, budget, repeat))
            pool.map(train_one, jobs, chunksize=1)

            # 2. A setup whose choice among RATES is the highest rate also tries HIGHER_RATE; one whose choice is
            #    the lowest rate also tries LOWER_RATE. Once, with no further extension.
            first, extra = {}, {}
            for s, where in places:
                first[where] = choose(tuning_scores(where, RATES, pick))[0]
                if first[where] == max(RATES):
                    extra[where] = HIGHER_RATE
                elif first[where] == min(RATES):
                    extra[where] = LOWER_RATE
            jobs = []
            for s, where in places:
                if where in extra:
                    for n in tuning_networks:
                        jobs.append((s, where, "tuning", extra[where], n, budget, repeat))
            pool.map(train_one, jobs, chunksize=1)

            # 3. The choice, over every rate tried, written to choice.json.
            chosen = {}
            for s, where in places:
                if where in extra:
                    rates = RATES + [extra[where]]
                else:
                    rates = RATES
                rate, report = choose(tuning_scores(where, rates, pick))
                chosen[where] = rate
                info = dict(setup=s, budget=budget, repeat=repeat, root=str(seeds.ROOT), test_starts=TEST_STARTS,
                            test_seed=test_seed(repeat),
                            pick_test_steps=pick, final_test_steps=final,
                            start_range=start_range, angle_limit=angle_limit,
                            tuning_networks=[1, TUNING_NETWORKS], tuning=report,
                            first_choice=first[where], chosen=rate,
                            test_networks=[1, test_networks])
                (where / "choice.json").write_text(json.dumps(info, indent=2) + "\n")
                means = []
                for r in report:
                    means.append(f"{r:g}:{report[r]['mean']:.3f}±{report[r]['se']:.3f}")
                print(f"budget {budget} {where.parent.relative_to(su.RESULTS / 'budget')}  chosen {rate}  "
                      + "  ".join(means), flush=True)

            # 4. The final networks at the chosen rate, and their summary added to choice.json.
            jobs = []
            for s, where in places:
                for n in final_networks:
                    jobs.append((s, where, "test", chosen[where], n, budget, repeat))
            pool.map(train_one, jobs, chunksize=1)
            for s, where in places:
                info = json.loads((where / "choice.json").read_text())
                info["test"] = summary(scores(where, "test", chosen[where], final_networks, final))
                (where / "choice.json").write_text(json.dumps(info, indent=2) + "\n")
                print(f"budget {budget} {where.parent.relative_to(su.RESULTS / 'budget')}  test at {chosen[where]}  "
                      f"mean {info['test']['mean']:.3f}  sd {info['test']['sd']:.3f}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repeat", type=int, required=True, help="1 = main result; 2, 3, ... = stability repeats")
    p.add_argument("--budgets", type=int, nargs="+", default=BUDGETS, choices=BUDGETS)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--angle-limit", type=float, default=12.0, help="degrees (default 12)")
    p.add_argument("--start-range", type=float, default=STANDARD_START, help="start range r (default 0.05)")
    p.add_argument("--pick-test-steps", type=int, default=PICK_TEST_STEPS, help="test cap when picking (default 500)")
    p.add_argument("--final-test-steps", type=int, default=FINAL_TEST_STEPS, help="test cap for the final networks (default 1000)")
    p.add_argument("--test-networks", type=int, default=TEST_NETWORKS, help="final networks per setup and budget (default 450)")
    p.add_argument("--only", nargs="+", help="run only setups whose folder contains one of these, e.g. phykan/fixed_0.197")
    a = p.parse_args()
    torch.set_num_threads(1)
    main(a.repeat, a.budgets, a.workers, a.angle_limit, a.start_range, a.pick_test_steps, a.final_test_steps,
         a.test_networks, a.only)
