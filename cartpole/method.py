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

Training episodes are capped at 500 steps, the picking test at 500 (50 s) and the final test at 1000 (100 s).
The runs are chosen in cartpole/run_cartpole.py.

Seeds (common/seeds.py): every network has an address, (repeat, budget, stage, rate, network number k),
and numpy's SeedSequence turns the root number and the address into the network's six seeds. Nothing is
shared between rates, budgets, picking and final networks, or repeats; setups share addresses (paired).
Repeat n is the n-th repeat of the whole experiment: every training seed is new, and so are the validation
and test sets.
An interrupted run resumes: a network whose file exists is not trained again.

Results: results/networks/parameters_<count>/<network>/critic_<width>/repeat_<n>/budget_<steps>/
         tuning/lr<rate>/net<k>.npz, test/lr<rate>/net<k>.npz, choice.json,
         tie_test/lr<rate>/net<k>.npz (the picking networks of tied rates, tested for 100 s)
"""
import json
import multiprocessing as mp
import time
from functools import lru_cache

import numpy as np
import torch

from cartpole import setups as su
from cartpole.cartpole import Task, STANDARD_START
from common import seeds
from common.selection import (RATES, budget_index, TUNING_NETWORKS, TEST_NETWORKS, TEST_STARTS,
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


def read_choice(where):
    return json.loads((where / "choice.json").read_text())


def write_choice(where, info):
    where.mkdir(parents=True, exist_ok=True)
    (where / "choice.json").write_text(json.dumps(info, indent=2) + "\n")


def describe(setup, budget, repeat):
    """The first part of every choice.json: the setup and the settings of the method."""
    sets = repeat_sets(repeat, setup["angle_limit"], setup["start_range"])
    return dict(protocol=2, setup=setup, budget=budget, repeat=repeat, root=str(seeds.ROOT),
                test_master=str(seeds.TEST_MASTER), sets="per repeat", set_labels=seeds.SET_LABELS,
                set_attempts=sets["attempts"], set_starts=SET_STARTS, output_scale=OUTPUT_SCALE,
                pick_test_steps=PICK_TEST_STEPS, final_test_steps=FINAL_TEST_STEPS,
                start_range=setup["start_range"], angle_limit=setup["angle_limit"])


def report_line(where, budget, text):
    print(f"budget {budget} {where.parent.relative_to(su.NETWORKS_DIR)}  {text}", flush=True)


# The steps of the method for one budget. places: a list of (setup, its results folder for this budget).

def mark_untrained(places, repeat):
    """Budget 0: there is no rate to pick, and the final networks are tested as they start. They are stored under
    rate 0, which the trainer never uses when it takes no step. Returns {folder: 0}."""
    chosen = {}
    for setup, where in places:
        chosen[where] = 0.0
        write_choice(where, dict(**describe(setup, 0, repeat), untrained=True, chosen=0.0,
                                 test_networks=[1, TEST_NETWORKS]))
    return chosen


def train_picking(pool, places, new_rates, budget, repeat):
    """Step 1. Trains and tests the picking networks. new_rates: {folder: the rates to train there}."""
    jobs = []
    for setup, where in places:
        for rate in new_rates.get(where, []):
            for k in range(1, TUNING_NETWORKS + 1):
                jobs.append((setup, where, "tuning", rate, k, budget, repeat))
    pool.map(train_one, jobs, chunksize=1)


def learned_something(where):
    """True if at least one picking network, at any rate of RATES, balances the pole from at least one start."""
    for drop_counts in tuning_drops(where, RATES, PICK_TEST_STEPS).values():
        if min(drop_counts) < SET_STARTS:
            return True
    return False


def keep_learners(places, budget, repeat):
    """Step 2. The places where the setup learned something. Where it learned nothing, every rate has the same drop
    counts and no rate can be chosen: choice.json says learned_nothing, and no final networks are trained."""
    learners = []
    for setup, where in places:
        if learned_something(where):
            learners.append((setup, where))
        else:
            write_choice(where, dict(**describe(setup, budget, repeat), tuning_networks=[1, TUNING_NETWORKS],
                                     rates_tried=list(RATES), learned_nothing=True, chosen=None))
            report_line(where, budget, "learned nothing at any rate")
    return learners


def extend_rates(pool, places, budget, repeat):
    """Step 3. While the chosen rate is the highest tried, the next rate above is tried too; while it is the lowest,
    the next rate below (common/selection.py, neighbour()). Returns {folder: every rate tried}."""
    tried = {where: list(RATES) for _, where in places}
    while True:
        new_rates = {}
        for setup, where in places:
            best = choose_rate(pool, setup, where, tried[where], repeat)[0]
            if best == max(tried[where]):
                new_rates[where] = [neighbour(best, 1)]
            elif best == min(tried[where]):
                new_rates[where] = [neighbour(best, -1)]
        if not new_rates:
            return tried
        train_picking(pool, places, new_rates, budget, repeat)
        for where in new_rates:
            tried[where] += new_rates[where]


def write_choices(pool, places, tried, budget, repeat):
    """Step 4. Chooses the rate among all the rates tried and writes choice.json. Returns {folder: chosen rate}."""
    chosen = {}
    for setup, where in places:
        first = choose_rate(pool, setup, where, RATES, repeat)[0]       # the choice before any further rate was tried
        rate, report, tie = choose_rate(pool, setup, where, tried[where], repeat)
        chosen[where] = rate
        write_choice(where, dict(**describe(setup, budget, repeat), tuning_networks=[1, TUNING_NETWORKS],
                                 rates_tried=tried[where], extensions=tried[where][len(RATES):],
                                 rule="lexicographic", tuning=report, tie_test=tie, first_choice=first, chosen=rate,
                                 test_networks=[1, TEST_NETWORKS]))
        text = f"chosen {rate}"
        if tie:
            text += f"  (tie {tie['tied']} -> 100 s test -> {tie['still_tied']})"
        for r in report:
            text += f"  {r:g}: {report[r]['never_drop']:.0%} never drop"
        report_line(where, budget, text)
    return chosen


def measure(pool, places, chosen, budget, repeat):
    """Step 5. Trains and tests the final networks at the chosen rate, and adds their result to choice.json."""
    final_networks = range(1, TEST_NETWORKS + 1)
    jobs = []
    for setup, where in places:
        for k in final_networks:
            jobs.append((setup, where, "test", chosen[where], k, budget, repeat))
    pool.map(train_one, jobs, chunksize=1)
    for _, where in places:
        drop_counts = np.array(network_drops(where, "test", chosen[where], final_networks, FINAL_TEST_STEPS))
        never_drop = float(np.mean(drop_counts == 0))
        info = read_choice(where)
        info["test"] = dict(never_drop=never_drop, n=len(drop_counts))
        write_choice(where, info)
        report_line(where, budget, f"test at {chosen[where]}  {never_drop:.1%} never drop")


def main(names, critic_width, repeat, budgets, workers):
    """Runs the method for the networks called `names` (cartpole/setups.py), `workers` networks at a time."""
    torch.set_num_threads(1)
    with mp.get_context("fork").Pool(workers) as pool:
        for budget in budgets:
            places = []
            for name in names:
                places.append((su.make_setup(name, critic_width), su.folder(name, critic_width, repeat, budget)))
            if budget == 0:
                chosen = mark_untrained(places, repeat)
            else:
                all_rates = {where: RATES for _, where in places}
                train_picking(pool, places, all_rates, budget, repeat)
                places = keep_learners(places, budget, repeat)
                tried = extend_rates(pool, places, budget, repeat)
                chosen = write_choices(pool, places, tried, budget, repeat)
            measure(pool, places, chosen, budget, repeat)
    print("done", flush=True)
