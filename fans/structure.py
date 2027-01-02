"""The fans, the structure they shake, and what the sensor reads.

Six fans stand on one structure, each at its own constant speed. A fan shakes the structure at its speed, and near a
resonance of the structure the shaking is strong. One sensor reads the power of the vibration. With the fans at
different speeds their powers add up:

    reading = curve of fan 1 at its speed + ... + curve of fan 6 at its speed + noise of the sensor

The curve of a fan has three resonances, and nobody knows where they are. The answer of one resonance, at the place
`place` and with strength `strength`, to a fan at the speed `speed` is

    strength * 2 damping speed^2 / (place^2 - speed^2 + 2 i damping place speed)

The three answers of a fan add up, and the sensor reads the square of the size of their sum. Later the resonances
drift: each moves a little, by itself.

A speed is given to the networks as a number from -1 (half speed) to 1 (full speed). The curves are brought to a common
scale: each has mean 0, and the total of the six has spread 1. README.md says which numbers are published and which
are assumed.
"""
import numpy as np

FANS = 6
RESONANCES = 3                          # of the structure, for each fan
MIDDLE, HALF_RANGE = 22.5, 7.5          # turns per second: the fans run from 15 (half speed) to 30 (full speed)
FIRST_PLACE, LAST_PLACE = 15.5, 29.5    # turns per second: a resonance sits between these speeds
WEAKEST, STRONGEST = 0.5, 1.5           # strength of a resonance
NOISE = 0.05                            # of one reading of the sensor; the total has spread 1
DRIFT = 0.3                             # turns per second: a resonance moves by up to 2% of the range of speeds
SWEEP = 8000                            # readings of the sweep, which is taken before the training
NEW_READINGS = (50, 100, 200, 400)      # readings that exist after the drift
GRID = np.linspace(-1, 1, 6001)         # a curve is kept at these speeds and read by straight lines between them
SPEEDS = MIDDLE + HALF_RANGE * GRID     # the same speeds in turns per second
TEST_BEFORE, TEST_AFTER = 8000, 4000    # readings without noise that test a network, before and after the drift
# First number of the address of each stream of random numbers (the pilot used the same addresses)
STREAM = {"resonances": 61, "test before": 63, "drift": 65, "test after": 67, "sweep": 81, "training": 82,
          "new readings": 83}


def resonances(set_number):
    """Places (turns per second) and strengths of the resonances of one set of fans, each [fan, resonance]."""
    rng = np.random.default_rng([STREAM["resonances"], set_number])
    places, strengths = [], []
    for _ in range(FANS):
        places.append(rng.uniform(FIRST_PLACE, LAST_PLACE, RESONANCES))
        strengths.append(rng.uniform(WEAKEST, STRONGEST, RESONANCES))
    return np.array(places), np.array(strengths)


def power_curves(places, strengths, damping):
    """The power that each fan alone puts into the sensor, at every speed of SPEEDS: [fan, speed]."""
    curves = []
    for fan in range(len(places)):
        answer = 0
        for strength, place in zip(strengths[fan], places[fan]):
            answer = answer + strength * 2 * damping * SPEEDS ** 2 / (place ** 2 - SPEEDS ** 2
                                                                      + 2j * damping * place * SPEEDS)
        curves.append(np.abs(answer) ** 2)
    return np.array(curves)


def curves_before(set_number, damping):
    """The six curves before the drift, on the common scale."""
    places, strengths = resonances(set_number)
    curves = power_curves(places, strengths, damping)
    curves = curves - curves.mean(axis=1, keepdims=True)
    return curves / np.sqrt(curves.var(axis=1).sum())


def drifted_places(set_number):
    """Where the resonances of a set are after the drift, [fan, resonance]."""
    places, _ = resonances(set_number)
    return places + np.random.default_rng([STREAM["drift"], set_number]).uniform(-DRIFT, DRIFT, places.shape)


def on_the_old_scale(curves, set_number, damping):
    """Power curves brought to the scale that the curves of this set had before the drift."""
    places, strengths = resonances(set_number)
    old = power_curves(places, strengths, damping)
    return (curves - old.mean(axis=1, keepdims=True)) / np.sqrt(old.var(axis=1).sum())


def curves_after(set_number, damping):
    """The six curves after the drift. The sensor is the same, so the scale is the one from before the drift."""
    _, strengths = resonances(set_number)
    new = power_curves(drifted_places(set_number), strengths, damping)
    return on_the_old_scale(new, set_number, damping)


def total(curves, x):
    """What the sensor reads, without noise, for the speeds x [reading, fan]."""
    reading = 0
    for fan in range(FANS):
        reading = reading + np.interp(x[:, fan], GRID, curves[fan])
    return reading


def readings(curves, rng, count, noise=NOISE):
    """`count` readings at random speeds: the speeds [reading, fan] and what the sensor reads."""
    x = rng.uniform(-1, 1, (count, FANS))
    return x, total(curves, x) + noise * rng.standard_normal(count)


def sweep_readings(curves, set_number, start):
    """The sweep: 8,000 readings at random speeds, taken before the training of the start `start`."""
    return readings(curves, np.random.default_rng([STREAM["sweep"], set_number, start]), SWEEP)


def new_readings(curves, set_number, start, count):
    """The first `count` of the 400 readings taken after the drift. curves: the curves after the drift."""
    x, y = readings(curves, np.random.default_rng([STREAM["new readings"], set_number, start]), max(NEW_READINGS))
    return x[:count], y[:count]


def test_readings(curves, set_number, moment):
    """The readings without noise on which every network of a set is tested. moment: "before" or "after" the drift."""
    count = TEST_BEFORE if moment == "before" else TEST_AFTER
    return readings(curves, np.random.default_rng([STREAM[f"test {moment}"], set_number]), count, noise=0)


def share_missed(prediction, reading):
    """The share of the spread of the readings that a prediction misses: 0 is perfect, and 1 is what the mean of the
    readings alone would miss."""
    return float(((prediction - reading) ** 2).mean() / reading.var())
