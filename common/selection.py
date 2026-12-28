"""Learning-rate selection and the settings of the method (cartpole/methods/methods.tex).

The method (cartpole/run_budget.py). For each training budget, 25 new networks per rate are trained and tested
on the repeat's validation set (SET_STARTS starts, each repeat its own set, common/seeds.py, TEST_MASTER), for
PICK_TEST_STEPS steps (50 s). The rate is chosen by a lexicographic order of the networks' drop counts
(choose_lexicographic(), rule of 27 December 2026): the most networks with no drop wins; if tied, the most with
exactly one drop; then exactly two; and so on. Rates still tied are told apart by testing their same networks
from the same validation starts for FINAL_TEST_STEPS steps (100 s), and the order is applied again; a tie that
remains goes to the smaller rate. Then new networks are trained at the chosen rate and tested on the test set.
Every output layer starts at OUTPUT_SCALE times its usual start, and while the chosen rate is at an edge of the
rates tried, the next rate beyond it is tried (neighbour()), with no limit.

Protocol 1, which chose by a mean score 0.9 ** drops, is in the git history (commit 34e284f).
"""
import numpy as np

RATES = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]
HIGHER_RATE = 0.3              # tried only when the choice is the highest rate in RATES
LOWER_RATE = 0.0001            # tried only when the choice is the lowest rate in RATES (added 21 December 2026)
BUDGETS = [50_000, 100_000, 150_000, 200_000, 250_000, 300_000, 350_000]
EARLY_BUDGETS = [0, 10_000, 25_000]   # added 26 December 2026: where the curves start; 0 = untrained, no rate picked
TUNING_NETWORKS = 25           # new networks per rate, for picking the rate
TEST_NETWORKS = 450            # new networks at the chosen rate, for measuring
TEST_STARTS = 100              # starts per repeat of the earlier protocol: the sets stay apart from them
PICK_TEST_STEPS = 500          # test episode cap when picking the rate (500 steps = 50 s simulated)
FINAL_TEST_STEPS = 1000        # test episode cap for the final networks (100 s; training episodes stay at 500)
SET_STARTS = 500               # starts in the validation set and in the test set
OUTPUT_SCALE = 0.01            # the output layer starts at 0.01 times its usual start


def neighbour(rate, direction):
    """The next rate of the grid 1, 3, 10, 30, ... x 10^e above (direction +1) or below (-1) `rate`:
    0.1 -> 0.3 -> 1 -> 3; 0.0003 -> 0.0001 -> 0.00003."""
    e = int(np.floor(np.log10(rate) + 1e-9))
    m = round(rate / 10.0 ** e)
    assert m in (1, 3) and abs(rate - m * 10.0 ** e) < 1e-12 * rate, rate
    if direction > 0:
        m, e = (3, e) if m == 1 else (1, e + 1)
    else:
        m, e = (1, e) if m == 3 else (3, e - 1)
    return float(f"{m}e{e}")


def budget_index(budget):
    """The budget's place in a network's address (common/seeds.py): 0-6 the budgets of BUDGETS, then 7, 8, 9
    those of EARLY_BUDGETS, so the addresses of the networks already trained do not change."""
    return (BUDGETS + EARLY_BUDGETS).index(budget)


def rate_index(rate):
    """The rate's place in a network's address (common/seeds.py): 0-5 the rates of RATES, 6 HIGHER_RATE,
    7 LOWER_RATE, then 8, 10, 12, ... the rates further above and 9, 11, 13, ... further below."""
    known = RATES + [HIGHER_RATE, LOWER_RATE]
    for i, r in enumerate(known):
        if abs(rate - r) < 1e-12 * r:
            return i
    up, down, step = HIGHER_RATE, LOWER_RATE, 0
    while True:
        up, down, step = neighbour(up, 1), neighbour(down, -1), step + 1
        if abs(rate - up) < 1e-12 * up:
            return 6 + 2 * step
        if abs(rate - down) < 1e-12 * down:
            return 7 + 2 * step
        assert step < 40, rate


def drops(lengths, test_steps):
    """Number of starts from which the pole fell (lengths: test_steps for an episode that balanced to the end,
    minus the action of the fall otherwise; common/fast_trainer/trainer.cpp evaluate)."""
    return int((np.asarray(lengths) < test_steps).sum())


def lexicographic_best(drops_by_rate):
    """{rate: drop count of each network} -> the rates that come first, smallest first. Order: the most networks
    with 0 drops; if equal, the most with exactly 1 drop; then exactly 2; and so on. Comparing the drop counts
    sorted from smallest to largest gives this order: at the first place where two sorted lists differ, the
    smaller value belongs to the rate with more networks at that number of drops."""
    key = {rate: sorted(d) for rate, d in drops_by_rate.items()}
    best = min(key.values())
    return sorted(rate for rate in key if key[rate] == best)


def choose_lexicographic(short, longer):
    """short: {rate: drop counts in the 50 s validation test}. longer: function giving, for a list
    of tied rates, {rate: drop counts of the same networks from the same starts in a 100 s test}.
    Returns (chosen rate, rates tied at 50 s, rates still tied at 100 s or None if there was no tie)."""
    tied = lexicographic_best(short)
    if len(tied) == 1:
        return tied[0], tied, None
    still = lexicographic_best(longer(tied))
    return still[0], tied, still
