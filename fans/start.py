"""The start on the peaks: every network begins with its units on the resonances that a sweep shows.

Before the training the fans are swept: 8,000 readings at random speeds. A table of 40 entries for each fan (rivals.py)
is fitted to them. The three highest peaks of a fan's table give, roughly, the places and the heights of its three
resonances. Every network then starts with its units drawing these peaks as well as its kind of unit can:

    PhyKAN Q            one filter on each peak: its centre at the place, its gain the height, and its sharpness that of
                        a resonance with the damping of the structure
    Additive sigmoid    two sigmoids on each peak, which together draw one bump
    Standard sigmoid    two hidden units on each peak; both see only the fan of that peak
    Standard SiLU       three hidden units on each peak

How two sigmoids, or three SiLU units, draw one bump best is found first, by least squares on the curve of one resonance
(drawing, below). A network with more units than its peaks need keeps the random start of the others. A network with
too few units draws the highest peaks only.
"""
import numpy as np
import torch
from scipy.optimize import least_squares

from common.constants import S
from common.phykan import CORNER_LOG_SPAN, ENCODE_LOG_SPAN, Q_LOG_F0, Q_LOG_SPAN
from fans.rivals import fit_table
from fans.structure import FANS, HALF_RANGE, MIDDLE, RESONANCES, sweep_readings

SWEEP_ENTRIES = 40                      # entries, for each fan, of the table that reads the sweep
LOWEST_HEIGHT = 0.05                    # a peak is given at least this height
HIGHEST_SHARPNESS = 9.0                 # of a filter at the start; the Q filter reaches 10
UNITS_PER_PEAK = {"Additive sigmoid": 2, "Standard sigmoid": 2, "Standard SiLU": 3}
_DRAWINGS = {}                          # the drawings already found: (network, squared units) -> drawing


def peaks(curves, set_number, start):
    """The three highest peaks of each fan in the sweep, highest first: their places (speeds from -1 to 1) and their
    heights above the lowest entry of the fan's table; each [fan, peak]."""
    x, y = sweep_readings(curves, set_number, start)
    tables = fit_table(x, y, SWEEP_ENTRIES)[1:].reshape(FANS, SWEEP_ENTRIES - 1)
    knots = np.linspace(-1, 1, SWEEP_ENTRIES)
    places, heights = [], []
    for table in tables:
        values = np.concatenate([[0.0], table])                 # the first entry, for which the constant stands
        beside = np.concatenate([[-np.inf], values, [-np.inf]])
        # an entry is a peak when no neighbour is higher
        tops = [k for k in range(SWEEP_ENTRIES) if values[k] >= beside[k] and values[k] >= beside[k + 2]]
        tops = sorted(tops, key=lambda k: -values[k])[:RESONANCES]
        while len(tops) < RESONANCES:                           # fewer peaks than resonances: the middle speed
            tops.append(SWEEP_ENTRIES // 2 - 1)
        tops = np.array(tops)
        places.append(knots[tops])
        heights.append(np.maximum(values[tops] - values.min(), LOWEST_HEIGHT))
    return np.array(places), np.array(heights)


def unit_answer(name, squared, u):
    """The answer of one unit of a network to its sum u, as numbers (not for training)."""
    sigmoid = 1 / (1 + np.exp(-np.clip(u, -500, 500)))
    if name == "Standard SiLU":
        return u * sigmoid
    return sigmoid ** 2 if squared else sigmoid


def drawing(name, squared):
    """How the units of a network draw one resonance of half width 1, the curve 1 / (1 + x^2), best: the slopes, the
    shifts and the weights of its two (sigmoid) or three (SiLU) units. Unit k answers to slope[k] (x - shift[k])."""
    if (name, squared) in _DRAWINGS:
        return _DRAWINGS[name, squared]
    count = UNITS_PER_PEAK[name]
    x = np.linspace(-20, 20, 4001)
    curve = 1 / (1 + x ** 2)

    def answers(q):                             # q: the slopes, then the shifts
        columns = [unit_answer(name, squared, q[k] * (x - q[count + k])) for k in range(count)]
        return np.column_stack(columns + [np.ones_like(x)])

    def misfit(q):                              # with the best weights and constant for these slopes and shifts
        columns = answers(q)
        return columns @ np.linalg.lstsq(columns, curve, rcond=1e-8)[0] - curve

    lowest = np.inf
    for slope in (1, 2, 4):                     # six first guesses; the best fit is kept
        for last_slope in (1, -1):
            guess = np.concatenate([slope * np.ones(count), np.linspace(-1.5, 1.5, count)])
            guess[count - 1] *= last_slope
            fit = least_squares(misfit, guess, max_nfev=200)
            weights = np.linalg.lstsq(answers(fit.x), curve, rcond=1e-8)[0]
            cost = fit.cost * (1 if np.abs(weights).max() < 20 else 1e3)    # huge weights that cancel: a last resort
            if cost < lowest:
                lowest = cost
                best = fit.x[:count], fit.x[count:], weights[:count]
    _DRAWINGS[name, squared] = best
    return best


def unsquash(share):
    """The raw number of a filter whose sigmoid gives `share`. A share at the edge stays just inside."""
    share = np.clip(share, 0.005, 0.995)
    return S * np.log(share / (1 - share))


def place_filters(filters, damping, places, heights):
    """One filter of each input on each peak of that fan. filters: the PhyKAN's output edges.

    Centre. The PhyKAN turns a speed x into the frequency 10^(3.65 + 1.5 (x + 1) / 2), and a filter's centre is
    10^(3.65 + 1.9 s) for its raw share s. The centre is on the peak when s = 1.5 (x + 1) / 2 / 1.9.
    Sharpness. A resonance has the sharpness 1 / (2 damping) along the fan's speed. The filter sees the logarithm of
    the speed stretched by 1.5 ln(10) speed / 15, so its own sharpness must be smaller by that factor.
    Gain. A squared filter is as high as its gain.
    """
    drawn = min(RESONANCES, filters.raw.shape[2])
    places, heights = places[:, :drawn], heights[:, :drawn]
    speed = MIDDLE + HALF_RANGE * places
    sharpness = 1 / (2 * damping) / (ENCODE_LOG_SPAN * np.log(10) * speed / (2 * HALF_RANGE))
    sharpness = np.minimum(sharpness, HIGHEST_SHARPNESS)
    raw = filters.raw                           # [input, 0, filter, (gain, centre, sharpness)]
    raw[:, 0, :drawn, 1] = torch.as_tensor(unsquash(ENCODE_LOG_SPAN * (places + 1) / 2 / CORNER_LOG_SPAN))
    raw[:, 0, :drawn, 2] = torch.as_tensor(unsquash((np.log10(sharpness) - Q_LOG_F0) / Q_LOG_SPAN))
    raw[:, 0, :drawn, 0] = torch.as_tensor(unsquash(0.5 + heights / (2 * filters.limit)))


def place_sigmoids(network, half_width, places, heights, slopes, shifts, weights):
    """The additive network: for each fan, a group of sigmoids on each of its peaks."""
    per_peak = len(slopes)
    for peak in range(min(RESONANCES, network.w.shape[1] // per_peak)):
        for part in range(per_peak):
            unit = per_peak * peak + part
            slope = torch.as_tensor(slopes[part] / half_width[:, peak])
            network.w[:, unit] = slope
            network.b[:, unit] = -slope * torch.as_tensor(places[:, peak] + shifts[part] * half_width[:, peak])
            network.v[:, unit] = torch.as_tensor(weights[part] * heights[:, peak])


def place_hidden_units(network, half_width, places, heights, slopes, shifts, weights):
    """A standard network: a group of hidden units on each peak, the highest peaks of all fans first. The units of a
    group see only the fan of their peak."""
    per_peak = len(slopes)
    inwards, biases, outwards = network.hidden[0].weight, network.hidden[0].bias, network.output.weight
    highest_first = np.argsort(-heights.ravel())[:len(inwards) // per_peak]
    for position, flat in enumerate(highest_first):
        fan, peak = divmod(int(flat), RESONANCES)
        for part in range(per_peak):
            unit = per_peak * position + part
            slope = slopes[part] / half_width[fan, peak]
            inwards[unit] = 0
            inwards[unit, fan] = slope
            biases[unit] = -slope * (places[fan, peak] + shifts[part] * half_width[fan, peak])
            outwards[0, unit] = weights[part] * heights[fan, peak]


def place(network, name, squared, damping, places, heights):
    """Puts the units of a network on the peaks, with the width of a resonance and the heights seen in the sweep."""
    with torch.no_grad():
        if name == "PhyKAN Q":
            place_filters(network.output, damping, places, heights)
            return
        # half the width of each peak on the scale of the inputs: damping times the speed, over half the range
        half_width = damping * (MIDDLE + HALF_RANGE * places) / HALF_RANGE
        if name == "Additive sigmoid":
            place_sigmoids(network, half_width, places, heights, *drawing(name, squared))
        else:
            place_hidden_units(network, half_width, places, heights, *drawing(name, squared))
