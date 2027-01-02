"""A stretch of a superconducting linac whose cavities emit electrons: the radiation read by one detector.

Exploratory folder, 31 December 2026. A SIMULATION built from published numbers; no measurement is used, and the
accelerator's own data are not public.

THE PROBLEM. Each cavity accelerates the beam with a gradient (MV/m) that the operators set. Above its own onset a
cavity also pulls electrons out of its wall (field emission); they hit metal and make radiation. A detector beside
the linac reads the dose rate from the cavities near it. Wanted: the dose as a function of the gradients, so that the
gradients can be shared out anew with less radiation. The published solution (source 1) is a neural network with 550
hidden units for each detector, fed with the 16 gradients of the two cryomodules beside it, trained on 5,880 settings.

WHAT IS SIMULATED. 16 cavities. Every emitter follows the Fowler-Nordheim law in its own cavity's gradient G:
    dose = (G / onset)^2.5 exp( -k (1 / G - 1 / onset) ),     k = B W^1.5 / (ratio beta)
so that the dose is 1 at the onset. The unit of dose is the noise of one reading: the onset is defined in source 2 as
the gradient at which radiation reaches what the detector can resolve.

    Version "sum"       the detector reads the sum of all emitters. The cavities do not act on each other.
    Version "energy"    as source 1 describes ("rarely isolated"): electrons from an emitter are carried through the
                        following cavities and gain energy there. Dose of an emitter = its own law times
                        (energy gained / energy gained at the set points)^2. The energy gained is half its own
                        gradient plus the gradients of the next 0 to 3 cavities of the same cryomodule.

WHERE EVERY NUMBER COMES FROM.
    Published, read:    16 gradients for one detector; scans from 4 MV/m below to 0.5 MV/m above each set point;
                        5,880 settings, 5,145 to train and 735 held out (source 1). Mean onset 12.9 MV/m over 79
                        cavities; average usable gradient 19.2 MV/m for 108 MeV, 86 MeV run in 2022, so a mean set
                        point of 19.2 x 86 / 108 = 15.3 MV/m (source 2).
    Textbook, from memory, to be re-read: the law itself; B = 6830 MV/m per eV^1.5; W = 4 eV for niobium; peak
                        surface field 2.17 times the gradient; field enhancement beta between 50 and 500; dose of
                        stopped electrons growing about as the square of their energy.
    ASSUMED, no source: the spread of the set points (2.5 MV/m either side) and of the onsets (2.5 MV/m); beta drawn
                        between 100 and 400; a second emitter in half of the cavities, with an onset 0.5 to 3 MV/m
                        higher; no cavity radiating more than 100 times the reading noise at its set point; settings
                        drawn evenly and independently over the scan range; in version "energy", the number of
                        following cavities (0 to 3, at random) and the power 2.
    Check against source 1: the dose at the set points over the reading noise should fall between about 20 and 400
                        (its Tables 1 and 2, divided among the six detectors that see radiation: my division).

Sources: 1. Goldenberg et al., arXiv 2411.07018.   2. Adderley et al., Phys. Rev. Accel. Beams 27, 084802 (2024).

Use:    python plant.py         the numbers of the three simulated stretches
"""
import numpy as np

CAVITIES, IN_A_CRYOMODULE = 16, 8
BELOW, ABOVE = 4.0, 0.5                 # MV/m around a set point: the range of the scan
SET_POINT, SET_SPREAD = 15.3, 2.5       # MV/m
ONSET, ONSET_SPREAD = 12.9, 2.5         # MV/m
MOST = 100.0                            # largest dose of one emitter at its set point, in reading noises
PEAK_FIELD, WORK, FN = 2.17, 4.0, 6830.0
ENHANCEMENT = (100.0, 400.0)
SECOND = 0.5                            # chance of a second emitter in a cavity
HIGHER = (0.5, 3.0)                     # MV/m: its onset above the first
FOLLOW = (0, 1, 2, 3)                   # version "energy": following cavities that accelerate an emitter's electrons
YIELD_POWER = 2.0
VERSIONS = ("sum", "energy")
STRETCHES = (1, 2, 3)
READINGS = (100, 200, 400, 800, 1600, 5880)  # settings measured in all; 7 of 8 train, 1 of 8 for the choices
TEST = 8192


def law(gradient, onset, beta):
    """Dose of one emitter (1 at its onset)."""
    k = FN * WORK ** 1.5 / (PEAK_FIELD * beta)
    return (gradient / onset) ** 2.5 * np.exp(-k * (1 / gradient - 1 / onset))


def stretch(number):
    """The cavities of one simulated stretch: set points [16] and a list of emitters (cavity, onset, beta, follow)."""
    rng = np.random.default_rng([2411, number])
    set_point = rng.uniform(SET_POINT - SET_SPREAD, SET_POINT + SET_SPREAD, CAVITIES)
    emitters = []
    for cavity in range(CAVITIES):
        left = IN_A_CRYOMODULE - 1 - cavity % IN_A_CRYOMODULE          # cavities after this one in its cryomodule
        onset = None
        for _ in range(2 if rng.random() < SECOND else 1):
            while True:
                first = np.clip(rng.normal(ONSET, ONSET_SPREAD), 5.0, 22.0)
                new = first if onset is None else onset + rng.uniform(*HIGHER)
                beta = np.exp(rng.uniform(*np.log(ENHANCEMENT)))
                if law(set_point[cavity], new, beta) <= MOST:
                    break
            onset = new
            emitters.append((cavity, new, beta, min(int(rng.choice(FOLLOW)), left)))
    return {"number": number, "set_point": set_point, "emitters": emitters}


def gradients(one, x):
    """Settings x between 0 and 1 for every cavity -> gradients in MV/m."""
    return one["set_point"] - BELOW + (BELOW + ABOVE) * x


def energy(one, gradient, cavity, follow):
    """Energy an emitter's electrons gain, in MV/m times one cavity length."""
    return 0.5 * gradient[..., cavity] + gradient[..., cavity + 1:cavity + 1 + follow].sum(axis=-1)


def dose(one, x, version):
    """The dose the detector would read without noise, for each row of settings."""
    gradient = gradients(one, np.asarray(x, dtype=float))
    total = np.zeros(gradient.shape[:-1])
    for cavity, onset, beta, follow in one["emitters"]:
        part = law(gradient[..., cavity], onset, beta)
        if version == "energy":
            part = part * (energy(one, gradient, cavity, follow) / energy(one, one["set_point"], cavity, follow)) ** YIELD_POWER
        total += part
    return total


def at_set_points():
    return np.full(CAVITIES, BELOW / (BELOW + ABOVE))


def problem(number, version, readings, seed=0):
    """Training, validation and test points of one problem, outputs in units of the function's own spread.

    Training and validation: settings drawn evenly over the scan range, doses with reading noise (standard deviation
    1 in dose). Test: 8,192 settings with the dose without noise, so the score is the share of the true function's
    variance that a method misses. Returns the three parts and the scale (mean, standard deviation of the true dose).
    """
    one = stretch(number)
    rng = np.random.default_rng([number, VERSIONS.index(version), readings, seed])
    x_test = np.random.default_rng([number, 99]).uniform(0, 1, (TEST, CAVITIES))
    truth = dose(one, x_test, version)
    mean, spread = truth.mean(), truth.std()
    train = readings * 7 // 8
    x = rng.uniform(0, 1, (readings, CAVITIES))
    y = dose(one, x, version) + rng.normal(0, 1, readings)
    parts = [(x[:train], (y[:train] - mean) / spread), (x[train:], (y[train:] - mean) / spread),
             (x_test, (truth - mean) / spread)]
    return parts, (mean, spread)


def one_at_a_time(number, version, readings, scale, seed=0):
    """The same number of readings spent on one cavity at a time: each cavity is stepped evenly through its range
    while the others stay at their set points. Returns training and validation parts (7 of 8, 1 of 8, at random)."""
    one = stretch(number)
    rng = np.random.default_rng([number, VERSIONS.index(version), readings, seed, 7])
    steps = readings // CAVITIES
    x = np.tile(at_set_points(), (steps * CAVITIES, 1))
    for cavity in range(CAVITIES):
        x[cavity * steps:(cavity + 1) * steps, cavity] = np.linspace(0, 1, steps)
    y = (dose(one, x, version) + rng.normal(0, 1, len(x)) - scale[0]) / scale[1]
    order = rng.permutation(len(x))
    cut = len(x) * 7 // 8
    return (x[order[:cut]], y[order[:cut]]), (x[order[cut:]], y[order[cut:]])


if __name__ == "__main__":
    for number in STRETCHES:
        one = stretch(number)
        here = dose(one, at_set_points(), "sum")
        alone = np.zeros(CAVITIES)
        for cavity, onset, beta, follow in one["emitters"]:
            alone[cavity] += law(one["set_point"][cavity], onset, beta)
        x = np.random.default_rng(5).uniform(0, 1, (20000, CAVITIES))
        print(f"stretch {number}: {len(one['emitters'])} emitters; dose at the set points {here:6.1f} reading noises; "
              f"cavities above 1 at their set point: {(alone > 1).sum()} of {CAVITIES}; largest {alone.max():5.1f}")
        for version in VERSIONS:
            y = dose(one, x, version)
            print(f"    version {version:6}: over the scan range the dose has mean {y.mean():6.1f}, spread {y.std():5.1f}, "
                  f"smallest {y.min():5.1f}, largest {y.max():6.1f}")
