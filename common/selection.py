"""Learning-rate selection and the settings of the method (cartpole/METHODOLOGY.md).

For each training budget: 25 new networks per rate; each is tested from the same TEST_STARTS starts;
network score = PENALTY ** drops (exponential decay with the number of drops); the rate with the
highest mean score wins, an exact tie goes to the smaller rate. Then new networks are trained at the
chosen rate and tested for longer.
"""
import numpy as np

RATES = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]
HIGHER_RATE = 0.3              # tried only when the choice is the highest rate in RATES
LOWER_RATE = 0.0001            # tried only when the choice is the lowest rate in RATES (added 21 December 2026)
BUDGETS = [50_000, 100_000, 150_000, 200_000, 250_000, 300_000]
TUNING_NETWORKS = 25           # new networks per rate, for picking the rate
TEST_NETWORKS = 450            # new networks at the chosen rate, for measuring
TEST_STARTS = 100
PICK_TEST_STEPS = 500          # test episode cap when picking the rate (500 steps = 50 s simulated)
FINAL_TEST_STEPS = 1000        # test episode cap for the final networks (100 s; training episodes stay at 500)
PENALTY = 0.9                  # P: score = P ** drops, so every drop multiplies the score by P


def drop_score(lengths, test_steps):
    """lengths: test episode length from each start. 0 drops = 1, 1 drop = 0.9, 10 drops = 0.35."""
    drops = int((np.asarray(lengths) < test_steps).sum())
    return float(PENALTY ** drops)


def summary(scores):
    """Mean, standard deviation (n - 1), standard error and count of network scores."""
    x = np.asarray(scores, dtype=float)
    sd = float(x.std(ddof=1)) if len(x) > 1 else 0.0
    return dict(mean=float(x.mean()), sd=sd, se=sd / np.sqrt(len(x)), n=len(x))


def choose(scores_by_rate):
    """{rate: network scores} -> (chosen rate, {rate: summary}). The highest mean wins; an exact tie goes
    to the smaller rate."""
    report = {}
    for rate in sorted(scores_by_rate):
        report[rate] = summary(scores_by_rate[rate])
    chosen = None
    for rate in report:                      # from the smallest rate up, so a tie keeps the smaller rate
        if chosen is None or report[rate]["mean"] > report[chosen]["mean"]:
            chosen = rate
    return chosen, report
