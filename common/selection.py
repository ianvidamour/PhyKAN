"""Learning-rate selection and the settings of the method (cartpole/METHODOLOGY.md).

For each training budget: 25 new networks per rate; each is tested from the same TEST_STARTS starts.
The rate with the largest share of networks that never drop wins; a tie goes to the higher mean score
PENALTY ** drops (exponential decay with the number of drops), and a further tie to the smaller rate
(rule adopted 23 December 2026; before, the mean score alone decided). Then new networks are trained at
the chosen rate and tested for longer.

Protocol 2 (24 December 2026; cartpole/run_budget.py): the picking networks are tested on a validation set
and the final networks on a separate test set, SET_STARTS starts each; each repeat has its own two sets,
the same for every network of that repeat (common/seeds.py, TEST_MASTER; per repeat since 26 December 2026); every output layer starts at OUTPUT_SCALE times its usual start; and while
the chosen rate is at an edge of the rates tried, the next rate beyond it is tried (neighbour()), with no
limit. Protocol 1 (the stored results in results/budget) is reproduced by git tag seven-budgets.
"""
import numpy as np

RATES = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]
HIGHER_RATE = 0.3              # tried only when the choice is the highest rate in RATES
LOWER_RATE = 0.0001            # tried only when the choice is the lowest rate in RATES (added 21 December 2026)
BUDGETS = [50_000, 100_000, 150_000, 200_000, 250_000, 300_000, 350_000]
EARLY_BUDGETS = [0, 10_000, 25_000]   # added 26 December 2026: where the curves start; 0 = untrained, no rate picked
TUNING_NETWORKS = 25           # new networks per rate, for picking the rate
TEST_NETWORKS = 450            # new networks at the chosen rate, for measuring
TEST_STARTS = 100
PICK_TEST_STEPS = 500          # test episode cap when picking the rate (500 steps = 50 s simulated)
FINAL_TEST_STEPS = 1000        # test episode cap for the final networks (100 s; training episodes stay at 500)
PENALTY = 0.9                  # P: score = P ** drops, so every drop multiplies the score by P
SET_STARTS = 500               # protocol 2: starts in the validation set and in the test set
OUTPUT_SCALE = 0.01            # protocol 2: the output layer starts at 0.01 times its usual start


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
    7 LOWER_RATE (as in protocol 1), then 8, 10, 12, ... the rates further above and 9, 11, 13, ... further below."""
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


def drop_score(lengths, test_steps):
    """lengths: test episode length from each start. 0 drops = 1, 1 drop = 0.9, 10 drops = 0.35."""
    drops = int((np.asarray(lengths) < test_steps).sum())
    return float(PENALTY ** drops)


def summary(scores):
    """Share of networks that never drop (score 1), and the mean, standard deviation (n - 1), standard error
    and count of network scores."""
    x = np.asarray(scores, dtype=float)
    sd = float(x.std(ddof=1)) if len(x) > 1 else 0.0
    return dict(never_drop=float((x == 1.0).mean()), mean=float(x.mean()), sd=sd, se=sd / np.sqrt(len(x)),
                n=len(x))


def choose(scores_by_rate):
    """{rate: network scores} -> (chosen rate, {rate: summary}). The largest share of networks that never
    drop wins; a tie goes to the higher mean score, and a further tie to the smaller rate."""
    report = {}
    for rate in sorted(scores_by_rate):
        report[rate] = summary(scores_by_rate[rate])
    chosen = None
    for rate in report:                      # from the smallest rate up, so a full tie keeps the smaller rate
        if chosen is None or rank(report[rate]) > rank(report[chosen]):
            chosen = rate
    return chosen, report


def rank(s):
    """What decides between two rates: first the share that never drops, then the mean score."""
    return (s["never_drop"], s["mean"])
