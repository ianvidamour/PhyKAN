"""The method (common/selection.py, cartpole/methods/methods.tex): for each training budget, pick a learning rate
per setup, then train new networks at the chosen rate and test them.
  - every output layer starts at OUTPUT_SCALE = 0.01 times its usual start (common/network.py);
  - 25 picking networks per rate are tested on the validation set, the final networks on the test set:
    SET_STARTS = 500 starts each, from TEST_MASTER (common/seeds.py). Each repeat has its own two sets, the same
    for every setup, budget and network of that repeat. No start appears in two sets, among the earlier test
    starts (test_starts()), or in the two sets that every repeat shared before 26 December 2026 (shared_sets());
  - the rate is chosen by a lexicographic order of the picking networks' drop counts: the most networks with no
    drop, then the most with exactly one drop, and so on; rates still tied are told apart by testing the same
    networks from the same validation starts for the final test length (100 s), then the smaller rate
    (choose_lexicographic());
  - while the chosen rate is at an edge of the rates tried, the next rate beyond it is tried, with no limit;
  - a setup none of whose picking networks balances the pole from any validation start has learned nothing at
    that budget, and gets no final networks there.
Earlier versions of the method (protocol 1, and protocol 2 with shared sets or the mean score 0.9 ** drops) are in
the git history.

    python cartpole/run_budget.py --repeat 1                    # every budget, the seven main setups
    python cartpole/run_budget.py --repeat 1 --budgets 50000
    python cartpole/run_budget.py --repeat 1 --budgets 0 10000 25000   # the early budgets (0 = untrained)
    python cartpole/run_budget.py --repeat 1 --angle-limit 30 --start-range 0.2   # harder task

The commands that made the stored results are in README.md, "Running".

--angle-limit       degrees the pole may lean before the episode fails (default 12, the standard task)
--start-range       every state variable starts uniform in [-r, r], for training and test (default 0.05)
--pick-test-steps   test episode cap when picking the rate (default 500 = 50 s simulated)
--final-test-steps  test episode cap for the final networks (default 1000 = 100 s)
--test-networks     final networks per setup and budget (default 450); raising it adds networks
--only              run only the setups whose results folder contains one of the given texts
--setups            main (default: the seven setups of the main comparison), small (the size study), q (the PhyKAN
                    with the Q filter, 4-1-1-1 and 4-1-1; --only 4-1-1-1 or --only output_gain8 for one of them),
                    sigmoid (the MLP 4-2-2-1 with the logistic sigmoid, fixed 0.394 and none) or smallest (PhyKAN
                    4-1, 13 parameters, corner and Q filter, output sum centred)
--critic-width      width of the PPO critic's two hidden layers: 64 (default), 16 or 8
Training episodes are always capped at 500 steps. The critic width is always part of the task folder's name
(standard_12deg_critic64), and so is a test length other than the default (e.g. standard_12deg_critic64_final2000),
so results of different settings never mix.

Seeds (common/seeds.py): every network has an address, (repeat, budget, stage, rate, network number k),
and numpy's SeedSequence turns the root number and the address into the network's six seeds. Nothing is
shared between rates, budgets, picking and final networks, or repeats; setups share addresses (paired).
--repeat n is the n-th repeat of the whole experiment: every training seed is new, and so are the validation
and test sets.
An interrupted run resumes: a network whose file exists is not trained again.

Results: results/networks/repeat_<n>/<task>/<network>/<normalisation>_<value>/<shape>/budget_<steps>/
         tuning/lr<rate>/net<k>.npz, test/lr<rate>/net<k>.npz, choice.json,
         tie_test/lr<rate>/net<k>.npz (the picking networks of tied rates, tested for 100 s)
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from cartpole import setups as su                              # noqa: E402
from cartpole.cartpole import Task, STANDARD_START             # noqa: E402
from common import seeds                                       # noqa: E402
from common.selection import (RATES, BUDGETS, EARLY_BUDGETS, budget_index, TUNING_NETWORKS, TEST_NETWORKS, TEST_STARTS,  # noqa: E402
                              PICK_TEST_STEPS, FINAL_TEST_STEPS, SET_STARTS, OUTPUT_SCALE,
                              drops, choose_lexicographic, neighbour, rate_index)


def test_seed(repeat):
    return seeds.single_seed((seeds.TEST_STARTS, repeat))


def test_starts(repeat, angle=12.0, start_range=STANDARD_START):
    """The TEST_STARTS starting positions of a repeat used by the earlier protocol (uniform in
    [-start_range, start_range], like training). Not used for testing; kept so that the sets stay apart from them."""
    env = Task(su.radians(angle), start_range).make(test_seed(repeat))
    return np.array([env.reset() for _ in range(TEST_STARTS)], dtype="d")


def draw_sets(seed_of, taken, angle, start_range):
    """{"validation": starts, "test": starts, "attempts": {...}}, SET_STARTS starts each (uniform in
    [-start_range, start_range], like training), seed_of(kind, attempt) giving the seeds. Each set is drawn again
    (next attempt) until no start repeats within it or appears in `taken`, which then gains its starts."""
    task = Task(su.radians(angle), start_range)
    out, attempts = {}, {}
    for kind in seeds.SET_LABELS:
        attempt = 0
        while True:
            env = task.make(seed_of(kind, attempt))
            starts = np.array([env.reset() for _ in range(SET_STARTS)], dtype="d")
            rows = {tuple(s) for s in starts}
            if len(rows) == SET_STARTS and not rows & taken:
                break
            attempt += 1
        taken |= rows
        out[kind], attempts[kind] = starts, attempt
    out["attempts"] = attempts
    return out


@lru_cache(None)
def shared_sets(angle=12.0, start_range=STANDARD_START):
    """The two sets every repeat shared before 26 December 2026, apart from the earlier test starts. No longer used
    for testing; kept so that every repeat's own sets stay apart from them (repeat_sets())."""
    taken = {tuple(s) for r in range(1, 7) for s in test_starts(r, angle, start_range)}
    return draw_sets(seeds.shared_set_seed, taken, angle, start_range)


@lru_cache(None)
def repeat_sets(repeat, angle=12.0, start_range=STANDARD_START):
    """Repeat `repeat`'s own two sets, drawn after those of repeats 1 to repeat - 1 and apart from every earlier
    set: the earlier test starts (test_starts()), the shared sets and the sets of the earlier repeats."""
    taken = {tuple(s) for r in range(1, 7) for s in test_starts(r, angle, start_range)}
    for sets in [shared_sets(angle, start_range)] + [repeat_sets(r, angle, start_range) for r in range(1, repeat)]:
        taken |= {tuple(s) for kind in seeds.SET_LABELS for s in sets[kind]}
    return draw_sets(lambda kind, attempt: seeds.set_seed(kind, repeat, attempt), taken, angle, start_range)


def evaluation_starts(stage, repeat, angle=12.0, start_range=STANDARD_START):
    """The repeat's validation set for picking networks, its test set for final networks (a copy)."""
    return repeat_sets(repeat, angle, start_range)["validation" if stage == "tuning" else "test"].copy()


def address(repeat, budget, stage, rate=None, k=1):
    """Where network k sits (common/seeds.py): picking (stage 0) has one set of networks per rate;
    the final networks (stage 1) do not depend on the chosen rate."""
    b = budget_index(budget)
    if stage == "tuning":
        return (seeds.NETWORK, repeat, b, 0, rate_index(rate), k)
    return (seeds.NETWORK, repeat, b, 1, 0, k)


def folder(repeat, setup, budget):
    """Results of one setup and budget. The critic width, and test lengths other than the defaults, are part of
    the task folder's name."""
    name = su.task_folder(setup["angle_limit"], setup["start_range"]) + f"_critic{setup['critic_width']}"
    if setup["pick_test_steps"] != PICK_TEST_STEPS:
        name += f"_pick{setup['pick_test_steps']}"
    if setup["final_test_steps"] != FINAL_TEST_STEPS:
        name += f"_final{setup['final_test_steps']}"
    return su.NETWORKS_DIR / f"repeat_{repeat}" / name / su.setup_path(setup) / f"budget_{budget}"


def test_steps(setup, stage):
    if stage == "tuning":
        return setup["pick_test_steps"]
    return setup["final_test_steps"]


def train_network(setup, rate, where, budget, steps, stage):
    """Train one network from scratch for `budget` steps, then test it (at most `steps` per episode) on its
    repeat's validation set (picking networks) or test set (final networks). where: its address."""
    from common.fast_trainer import bridge
    task = Task(su.radians(setup["angle_limit"]), setup["start_range"])
    tests = evaluation_starts(stage, where[1], setup["angle_limit"], setup["start_range"])
    s = seeds.network_seeds(where)
    record = bridge.train(su.build(setup, s["actor"]), task, rate, s, budget, tests=tests, test_steps=steps,
                          critic_width=setup["critic_width"])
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
    record = train_network(setup, rate, where, budget, steps, stage)
    setup_text = {}                                    # the setup, stored as text: setup_network, setup_shape, ...
    for key in setup:
        setup_text[f"setup_{key}"] = str(setup[key])
    su.save_record(out, rate=rate, network=k, address=np.array(where), root=str(seeds.ROOT), budget=budget,
                   test_steps=steps, protocol=2, test_master=str(seeds.TEST_MASTER), sets="per repeat",
                   test_set="validation" if stage == "tuning" else "test", **record, **setup_text)
    lengths = record["lengths"][-1]
    print(f"budget {budget} {stage} {rate:<7g} network {k:4d}  fails {int((lengths < steps).sum()):3d}/{len(lengths)}"
          f"  {time.monotonic() - start:.0f} s", flush=True)


def network_drops(where, stage, rate, networks, steps):
    """Drop counts of the stored networks (numbers in `networks`) of one stage and rate, checking each file."""
    out = []
    for k in networks:
        with np.load(su.run_file(where, stage, rate, k), allow_pickle=False) as d:
            assert int(d["network"]) == k and float(d["rate"]) == rate and int(d["test_steps"]) == steps
            assert d["root"] == str(seeds.ROOT)
            out.append(drops(d["lengths"][-1], steps))
    return out


def tuning_drops(where, rates, steps):
    """{rate: drop counts of its picking networks} for one setup and budget."""
    result = {}
    for rate in rates:
        result[rate] = network_drops(where, "tuning", rate, range(1, TUNING_NETWORKS + 1), steps)
    return result


def tie_test_one(job):
    """The tie test of one picking network: the stored network is tested again from its repeat's validation
    starts, for `steps` steps (100 s), and its lengths stored in tie_test/lr<rate>/net<k>.npz. Its stored 50 s
    lengths are reproduced first, so the network tested is the one that was picked from."""
    setup, where, rate, k, repeat, steps = job
    out = su.run_file(where, "tie_test", rate, k)
    if out.exists():
        return
    from common.fast_trainer import bridge
    src = su.run_file(where, "tuning", rate, k)
    with np.load(src, allow_pickle=False) as z:
        arrays = {key: z[key] for key in z.files}
    assert tuple(arrays["address"]) == address(repeat, int(arrays["budget"]), "tuning", rate, k)
    task = Task(su.radians(setup["angle_limit"]), setup["start_range"])
    actor = su.build(setup, 0)                          # only its shape is used
    stats = arrays["stats"][-1] if "stats" in arrays else None
    starts = evaluation_starts("tuning", repeat, setup["angle_limit"], setup["start_range"])
    short = bridge.evaluate(actor, task, arrays["weights"][-1], stats, starts, int(arrays["test_steps"]))
    if not np.array_equal(short, arrays["lengths"][-1]):
        raise RuntimeError(f"stored 50 s lengths not reproduced: {src}")
    lengths = bridge.evaluate(actor, task, arrays["weights"][-1], stats, starts, steps)
    su.save_record(out, rate=rate, network=k, address=arrays["address"], root=arrays["root"],
                   budget=arrays["budget"], test_steps=steps, test_set="validation", sets="per repeat",
                   tested_from=str(src.relative_to(su.RESULTS)), lengths=lengths[None, :])


def choose_rate(pool, setup, where, rates, repeat):
    """The rate chosen among `rates` (common/selection.py, choose_lexicographic()), and its report for
    choice.json: each rate's share of networks that never drop and their drop counts, and the tie test."""
    pick_steps, tie_steps = setup["pick_test_steps"], setup["final_test_steps"]
    short = tuning_drops(where, rates, pick_steps)
    longer = {}

    def tie_test(tied):
        jobs = [(setup, where, r, k, repeat, tie_steps) for r in tied for k in range(1, TUNING_NETWORKS + 1)]
        pool.map(tie_test_one, jobs, chunksize=1)
        for r in tied:
            longer[r] = network_drops(where, "tie_test", r, range(1, TUNING_NETWORKS + 1), tie_steps)
        return {r: longer[r] for r in tied}

    chosen, tied, still = choose_lexicographic(short, tie_test)
    report = {}
    for r in sorted(short):
        report[r] = dict(never_drop=float(np.mean([d == 0 for d in short[r]])), drops=sorted(short[r]))
    tie = None
    if still is not None:
        tie = dict(tied=tied, test_steps=tie_steps, still_tied=still,
                   drops={r: sorted(longer[r]) for r in sorted(longer)})
    return chosen, report, tie


def main(repeat, budgets, workers, angle_limit=12.0, start_range=STANDARD_START, pick=PICK_TEST_STEPS,
         final=FINAL_TEST_STEPS, test_networks=TEST_NETWORKS, only=None, group="main", critic_width=64):
    Task(su.radians(angle_limit), start_range)          # refuses a start range at or beyond the angle limit
    setups = []
    for label in {"main": su.MAIN, "small": su.SMALL, "q": su.Q, "sigmoid": su.SIGMOID, "smallest": su.SMALLEST}[group]:
        setup = su.make_setup(label, angle_limit, start_range, critic_width=critic_width, pick_test_steps=pick,
                              final_test_steps=final,
                              backend="fast", output_scale=OUTPUT_SCALE)
        # --only, e.g. phykan/fixed_0.197 silu/no_normalisation: keep setups whose folder contains one of them
        if only is None or any(text in str(folder(repeat, setup, budgets[0])) for text in only):
            setups.append(setup)
    assert setups, "no setup matches --only"
    tuning_networks = range(1, TUNING_NETWORKS + 1)
    final_networks = range(1, test_networks + 1)
    # A setup that learns nothing at a budget is marked there (step 1b) and goes on to the next budget, until it
    # learns (rule of 26 December 2026). A setup that learns nothing at any budget lacks the computational power to
    # learn the task at the budgets tried.
    with mp.get_context("fork").Pool(workers) as pool:
        for budget in budgets:
            places = []                                 # (setup, its results folder for this budget)
            for s in setups:
                places.append((s, folder(repeat, s, budget)))

            if budget == 0:
                # Untrained networks: no rate to pick; the final networks are tested as they start
                # (stored under rate 0, which the trainer never uses when it takes no step).
                chosen = {}
                sets = repeat_sets(repeat, angle_limit, start_range)
                for s, where in places:
                    chosen[where] = 0.0
                    info = dict(protocol=2, setup=s, budget=budget, repeat=repeat, root=str(seeds.ROOT),
                                test_master=str(seeds.TEST_MASTER), sets="per repeat", set_labels=seeds.SET_LABELS,
                                set_attempts=sets["attempts"], set_starts=SET_STARTS, output_scale=OUTPUT_SCALE,
                                pick_test_steps=pick, final_test_steps=final,
                                start_range=start_range, angle_limit=angle_limit,
                                untrained=True, chosen=0.0, test_networks=[1, test_networks])
                    where.mkdir(parents=True, exist_ok=True)
                    (where / "choice.json").write_text(json.dumps(info, indent=2) + "\n")
            else:
                # 1. Picking networks at every rate of RATES.
                jobs = []
                for s, where in places:
                    for r in RATES:
                        for n in tuning_networks:
                            jobs.append((s, where, "tuning", r, n, budget, repeat))
                pool.map(train_one, jobs, chunksize=1)

                # 1b. A setup none of whose picking networks, at any rate of RATES, balances the pole from even one
                #     validation start has learned nothing at this budget: every rate has the same drop counts, so no
                #     rate can be chosen. It is marked (choice.json: learned_nothing) and gets no extension and no
                #     final networks.
                sets = repeat_sets(repeat, angle_limit, start_range)
                learning = []
                for s, where in places:
                    if min(min(v) for v in tuning_drops(where, RATES, pick).values()) < SET_STARTS:
                        learning.append((s, where))
                        continue
                    info = dict(protocol=2, setup=s, budget=budget, repeat=repeat, root=str(seeds.ROOT),
                                test_master=str(seeds.TEST_MASTER), sets="per repeat", set_labels=seeds.SET_LABELS,
                                set_attempts=sets["attempts"], set_starts=SET_STARTS, output_scale=OUTPUT_SCALE,
                                pick_test_steps=pick, final_test_steps=final,
                                start_range=start_range, angle_limit=angle_limit,
                                tuning_networks=[1, TUNING_NETWORKS], rates_tried=list(RATES),
                                learned_nothing=True, chosen=None)
                    (where / "choice.json").write_text(json.dumps(info, indent=2) + "\n")
                    print(f"budget {budget} {where.parent.relative_to(su.NETWORKS_DIR)}  learned nothing at any rate",
                          flush=True)
                places = learning

                # 2. While a setup's choice is the highest rate tried, it also tries the next rate above; while it is the
                #    lowest, the next rate below (common/selection.py, neighbour()). All setups that need it, in parallel.
                tried = {where: list(RATES) for s, where in places}
                first = {where: choose_rate(pool, s, where, RATES, repeat)[0] for s, where in places}
                while True:
                    extra = {}
                    for s, where in places:
                        best = choose_rate(pool, s, where, tried[where], repeat)[0]
                        if best == max(tried[where]):
                            extra[where] = neighbour(best, 1)
                        elif best == min(tried[where]):
                            extra[where] = neighbour(best, -1)
                    if not extra:
                        break
                    jobs = []
                    for s, where in places:
                        if where in extra:
                            tried[where].append(extra[where])
                            for n in tuning_networks:
                                jobs.append((s, where, "tuning", extra[where], n, budget, repeat))
                    pool.map(train_one, jobs, chunksize=1)

                # 3. The choice, over every rate tried, written to choice.json.
                chosen = {}
                for s, where in places:
                    rate, report, tie = choose_rate(pool, s, where, tried[where], repeat)
                    chosen[where] = rate
                    info = dict(protocol=2, setup=s, budget=budget, repeat=repeat, root=str(seeds.ROOT),
                                test_master=str(seeds.TEST_MASTER), sets="per repeat", set_labels=seeds.SET_LABELS,
                                set_attempts=sets["attempts"], set_starts=SET_STARTS, output_scale=OUTPUT_SCALE,
                                pick_test_steps=pick, final_test_steps=final,
                                start_range=start_range, angle_limit=angle_limit,
                                tuning_networks=[1, TUNING_NETWORKS], rates_tried=tried[where],
                                extensions=tried[where][len(RATES):], rule="lexicographic", tuning=report,
                                tie_test=tie, first_choice=first[where], chosen=rate,
                                test_networks=[1, test_networks])
                    (where / "choice.json").write_text(json.dumps(info, indent=2) + "\n")
                    shares = []
                    for r in report:
                        shares.append(f"{r:g}: {report[r]['never_drop']:.0%} never drop")
                    told = f"  (tie {tie['tied']} -> 100 s test -> {tie['still_tied']})" if tie else ""
                    print(f"budget {budget} {where.parent.relative_to(su.NETWORKS_DIR)}  chosen {rate}{told}  "
                          + "  ".join(shares), flush=True)

            # 4. The final networks at the chosen rate, and their summary added to choice.json.
            jobs = []
            for s, where in places:
                for n in final_networks:
                    jobs.append((s, where, "test", chosen[where], n, budget, repeat))
            pool.map(train_one, jobs, chunksize=1)
            for s, where in places:
                info = json.loads((where / "choice.json").read_text())
                d = network_drops(where, "test", chosen[where], final_networks, final)
                info["test"] = dict(never_drop=float(np.mean([x == 0 for x in d])), n=len(d))
                (where / "choice.json").write_text(json.dumps(info, indent=2) + "\n")
                print(f"budget {budget} {where.parent.relative_to(su.NETWORKS_DIR)}  test at {chosen[where]}  "
                      f"{info['test']['never_drop']:.1%} never drop", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repeat", type=int, required=True, help="1, 2, ...: each repeat has new seeds; the main result pools six")
    p.add_argument("--budgets", type=int, nargs="+", default=BUDGETS, choices=BUDGETS + EARLY_BUDGETS)
    p.add_argument("--workers", type=int, default=4, help="networks trained at the same time, one per processor core (default 4)")
    p.add_argument("--angle-limit", type=float, default=12.0, help="degrees (default 12)")
    p.add_argument("--start-range", type=float, default=STANDARD_START, help="start range r (default 0.05)")
    p.add_argument("--pick-test-steps", type=int, default=PICK_TEST_STEPS, help="test cap when picking (default 500)")
    p.add_argument("--final-test-steps", type=int, default=FINAL_TEST_STEPS, help="test cap for the final networks (default 1000)")
    p.add_argument("--test-networks", type=int, default=TEST_NETWORKS, help="final networks per setup and budget (default 450)")
    p.add_argument("--only", nargs="+", help="run only setups whose folder contains one of these, e.g. phykan/fixed_0.197")
    p.add_argument("--setups", choices=["main", "small", "q", "sigmoid", "smallest"], default="main",
                   help="main (default), small (size study), q (Q filter), sigmoid (sigmoid MLP) or smallest (PhyKAN 4-1)")
    p.add_argument("--critic-width", type=int, default=64, choices=[64, 16, 8], help="width of the critic's two hidden layers (default 64)")
    a = p.parse_args()
    torch.set_num_threads(1)
    main(a.repeat, a.budgets, a.workers, a.angle_limit, a.start_range, a.pick_test_steps, a.final_test_steps,
         a.test_networks, a.only, a.setups, a.critic_width)
