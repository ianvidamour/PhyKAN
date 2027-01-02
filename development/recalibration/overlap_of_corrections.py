"""How much do the corrections of the elements on one connection disturb each other? Peaks (filters) against steps (sigmoids).

The curve on a connection is a sum of a few elements. Changing one setting of one element a little changes the curve by a
small curve of its own: the effect of that setting. If the effects of two settings look alike, correcting one disturbs the
other. We compute the condition number of the Gram matrix of the normalised effects. A value of 1 means that these
effects are orthogonal. The number of readings also depends on the algorithm, noise and tolerance. See README.md.

A calculation only: nothing is trained and no chip is simulated. It takes a second.
Run, from the main folder of the repository:
    python development/recalibration/overlap_of_corrections.py
"""
import numpy as np

ELEMENTS = (3, 5, 8)                        # elements on the connection
SHARPER = (1, 4)                            # 1: the elements just cover the range of the input; 4: four times sharper
POINTS = 20001                              # inputs at which the curves are compared

x = np.linspace(0.0, 1.0, POINTS)           # the input of the connection
log_f = np.log(10.0) * (3.65 + 1.5 * x)     # logarithm of the frequency that carries it, as in common/phykan.py
RANGE = np.log(10.0) * 1.5                  # the range of the input, in the logarithm of the frequency


def peaks(number, sharper):
    """Effects of the settings of filters with the curve 1 / sqrt(1 + Q^2 (f/c - c/f)^2), centres equally spaced.
    With sharper = 1, a filter falls to half its height half-way to the next one."""
    spacing = RANGE / number
    q = sharper * np.sqrt(3.0) / (2.0 * np.sinh(spacing / 2.0))
    heights, places, sharpnesses = [], [], []
    for k in range(number):
        centre = np.log(10.0) * (3.65 + 1.5 * (k + 0.5) / number)
        s = np.sinh(log_f - centre)                                     # (f/c - c/f) / 2
        curve = 1.0 / np.sqrt(1.0 + 4.0 * q * q * s * s)
        heights.append(curve)                                           # a little more gain
        places.append(4.0 * q * q * s * np.cosh(log_f - centre) * curve ** 3)       # the centre a little higher
        sharpnesses.append(-4.0 * q * s * s * curve ** 3)               # a little more Q
    return heights, places, sharpnesses


def steps(number, sharper):
    """Effects of the settings of sigmoids, thresholds equally spaced.
    With sharper = 1, a sigmoid rises from 10% to 90% of its height over the distance to the next one."""
    rise = (1.0 / number) / 4.4 / sharper
    heights, places, sharpnesses = [], [], []
    for k in range(number):
        threshold = (k + 0.5) / number
        z = (x - threshold) / rise
        curve = 1.0 / (1.0 + np.exp(-z))
        heights.append(curve)                                           # a little more height
        places.append(curve * (1.0 - curve))                            # the threshold a little lower
        sharpnesses.append(z * curve * (1.0 - curve))                   # a little steeper
    return heights, places, sharpnesses


def condition(effects):
    """Condition number of the Gram matrix after scaling each effect to unit Euclidean norm."""
    table = np.array(effects).T
    table = table / np.sqrt((table ** 2).sum(0))
    strengths = np.linalg.svd(table, compute_uv=False)
    return (strengths[0] / strengths[-1]) ** 2


if __name__ == "__main__":
    bias = [np.ones(POINTS)]
    print("elements  sharper   heights only: peaks  steps     all settings and a bias: peaks  steps")
    for sharper in SHARPER:
        for number in ELEMENTS:
            p_heights, p_places, p_sharpnesses = peaks(number, sharper)
            s_heights, s_places, s_sharpnesses = steps(number, sharper)
            p_all = condition(p_heights + p_places + p_sharpnesses + bias)
            s_all = condition(s_heights + s_places + s_sharpnesses + bias)
            print(f"{number:8d} {sharper:8d} {condition(p_heights):21.1f} {condition(s_heights):6.1f}"
                  f" {p_all:32.0f} {s_all:6.0f}")

    print("\nHow far the error of one filter reaches (its curve away from the centre; 1 at the centre), Q = 3:")
    for name, ratio in (("one octave", 2.0), ("two octaves", 4.0), ("a decade", 10.0)):
        print(f"  {name:12s} {1.0 / np.sqrt(1.0 + (3.0 * (ratio - 1.0 / ratio)) ** 2):.3f}")
