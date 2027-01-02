"""What a writing error does to the curve of one connection, for five ways of writing and correcting its cells.
A calculation on ideal cells: it takes seconds and nothing is trained. Press Run, or:
python development/memristor/calibration/writing_in_order.py

The ideal cell   below its level it adds nothing; above it, a current in proportion to its conductance and to the input
                 above the level. A connection has LEVELS levels with a plus cell and a minus cell at each, as in
                 design/. Its curve is the current of the plus cells minus that of the minus cells. In every way of
                 writing, a cell that is written ends with the same relative error.

1  each alone               every cell is written to its planned conductance and verified on the cell itself.
2  then constant and line   the same; the constant and the straight line of the connection are then set again.
3  then the gain too        the same, and the gain. More than the hardware has: a sum has one gain for all its
                            connections.
4  in order, strong last    from the lowest level up. At each level the weaker cell of the pair is written first,
                            then the stronger one until the curve, read at the next level, is right.
5  in order, weak last      the same, with the stronger cell first and the weaker one last.

The error of a drawn curve is a share of the curve's variance: 1 means that the curve is lost. Its amplification is
the root of the median share divided by the writing error. The program then takes, from the stored results of design/
(real cells as trained there, written as in 1), the amplification found there and the writing error that does as much
harm as the measured scatter of the bend.
"""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))                                    # the repository

import torch                                                                # noqa: E402

from development.memristor.design.curves import FAMILIES, REAL, X, targets, without_line      # noqa: E402

LEVELS = 8                                      # pairs of wires of a connection, as in design/
LOWEST = 0.2                                    # smallest conductance of the device over its largest (design/cell.py)
PLANNED_LOWEST = 0.3                            # conductance of the weaker cell of a pair in the plan: room to correct
WRITE_ERRORS = (0.05, 0.10, 0.25)               # relative error of a written conductance, as in design/
CURVES = 60                                     # curves of each family
CHIPS = 200
STORED = HERE.parent / "design" / "results" / "chips.tsv"
WAYS = ("each alone", "then constant and line", "then the gain too", "in order, strong last", "in order, weak last")


def plan(y):
    """The planned cells for the curves y, [curve, point]. Returns the ramps of the levels, [level, point]; the
    conductances of the plus and the minus cells, [curve, level], between PLANNED_LOWEST and 1; the size of one unit
    of conductance in the curve, [curve, 1]; and the curve the planned cells draw, [curve, point]."""
    levels = torch.arange(LEVELS, dtype=REAL) / LEVELS
    ramps = (X[None, :] - levels[:, None]).clamp(min=0)
    slopes = torch.zeros((len(y), LEVELS), dtype=REAL)          # the cells at level 0 draw a line: the plan leaves it
    slopes[:, 1:] = torch.linalg.lstsq(without_line(ramps[1:]).T, without_line(y).T).solution.T
    unit = slopes.abs().max(dim=1, keepdim=True).values / (1 - PLANNED_LOWEST)
    plus = PLANNED_LOWEST + slopes.clamp(min=0) / unit
    minus = PLANNED_LOWEST + (-slopes).clamp(min=0) / unit
    return ramps, plus, minus, unit, unit * ((plus - minus) @ ramps)


def errors(shape, write_error, random):
    """Factors by which written conductances are off, each about 1 with a spread of write_error."""
    return torch.exp(write_error * torch.randn(shape, generator=random, dtype=REAL))


def share(curve, wanted):
    """Share of the variance of the wanted curves missed by the drawn ones, [chip, curve]."""
    return (curve - wanted).pow(2).mean(dim=-1) / without_line(wanted).pow(2).mean(dim=-1)


def each_alone(ramps, plus, minus, unit, write_error, random):
    """The curves of CHIPS chips whose cells are each verified alone, [chip, curve, point]."""
    shape = (CHIPS, *plus.shape)
    return unit * ((plus * errors(shape, write_error, random) - minus * errors(shape, write_error, random)) @ ramps)


def after_line(curve, wanted):
    """Share missed once the best constant and line of each connection are set, [chip, curve]."""
    return without_line(curve - wanted).pow(2).mean(dim=-1) / without_line(wanted).pow(2).mean(dim=-1)


def after_gain(curve, wanted):
    """Share missed once the best gain, constant and line of each connection are set, [chip, curve]."""
    drawn, aim = without_line(curve), without_line(wanted)
    gain = (drawn * aim).sum(dim=-1, keepdim=True) / drawn.pow(2).sum(dim=-1, keepdim=True)
    return (aim - gain * drawn).pow(2).mean(dim=-1) / aim.pow(2).mean(dim=-1)


def in_order(ramps, plus, minus, unit, wanted, weak_last, write_error, random):
    """The curves of CHIPS chips written in order, [chip, curve, point], and the share of the last writes that asked
    for a conductance outside the device's range (these are written at the end of the range)."""
    shape = (CHIPS, *plus.shape)
    written_plus = plus * errors(shape, write_error, random)                # the first writes, each verified alone
    written_minus = minus * errors(shape, write_error, random)
    last_error = errors(shape, write_error, random)
    outside = 0
    for level in range(LEVELS):
        knot = round((level + 1) / LEVELS * (len(X) - 1))                   # the input at which the curve is read
        below = unit[:, 0] * ((written_plus[..., :level] - written_minus[..., :level]) @ ramps[:level, knot])
        needed = (wanted[:, knot] - below) / (unit[:, 0] * ramps[level, knot])                   # plus minus minus
        plus_is_strong = plus[:, level] >= minus[:, level]
        plus_is_last = ~plus_is_strong if weak_last else plus_is_strong
        value = torch.where(plus_is_last, needed + written_minus[..., level], written_plus[..., level] - needed)
        outside += ((value < LOWEST) | (value > 1)).double().mean().item() / LEVELS
        final = value.clamp(LOWEST, 1) * last_error[..., level]
        written_plus[..., level] = torch.where(plus_is_last, final, written_plus[..., level])
        written_minus[..., level] = torch.where(plus_is_last, written_minus[..., level], final)
    return unit * ((written_plus - written_minus) @ ramps), outside


def stored():
    """From design/: {(family, volts): (amplification, writing error that equals the measured scatter of the bend)}."""
    rows = list(csv.DictReader(open(STORED), delimiter="\t"))
    found = {}
    for row in rows:
        mine = [other for other in rows if (other["alpha"], other["volts"]) == (row["alpha"], row["volts"])]
        on_trend = [float(other["median_missed"]) ** 0.5 / float(other["write_error"]) for other in mine
                    if other["bends"] == "on the trend" and float(other["write_error"]) > 0]
        scatter = [float(other["median_missed"]) ** 0.5 for other in mine
                   if other["bends"] == "as measured" and float(other["write_error"]) == 0]
        amplification = sum(on_trend) / len(on_trend)
        found[FAMILIES[int(row["alpha"])], row["volts"]] = (amplification, scatter[0] / amplification)
    return found


def main():
    random = torch.Generator().manual_seed(0)
    print(f"Ideal cells: {LEVELS} levels, {CHIPS} chips, {CURVES} curves of each family. "
          f"Median share of the curve missed, and its amplification.")
    plans = {name: plan(targets(alpha, CURVES)) for alpha, name in FAMILIES.items()}
    for write_error in WRITE_ERRORS:
        print(f"\nConductances written within {100 * write_error:.0f}%")
        print(f"{'way':<24}" + "".join(f"{name:>22}" for name in plans))
        lines = {way: "" for way in WAYS}
        asked_outside = []
        for name, (ramps, plus, minus, unit, wanted) in plans.items():
            alone = each_alone(ramps, plus, minus, unit, write_error, random)
            strong_last, _ = in_order(ramps, plus, minus, unit, wanted, False, write_error, random)
            weak_last, outside = in_order(ramps, plus, minus, unit, wanted, True, write_error, random)
            asked_outside.append(f"{name.lower()} {100 * outside:.0f}%")
            found = (share(alone, wanted), after_line(alone, wanted), after_gain(alone, wanted),
                     share(strong_last, wanted), share(weak_last, wanted))
            for way, missed in zip(WAYS, found):
                median = missed.median().item()
                lines[way] += f"{100 * median:>13.2f}%{median ** 0.5 / write_error:>8.2f}"
        for way in WAYS:
            print(f"{way:<24}{lines[way]}")
        print("in order, weak last: last writes that asked for a conductance outside the device's range: "
              + ", ".join(asked_outside))

    print("\nStored results of design/: real cells as trained there, each verified alone, medians of 200 chips.")
    print(f"{'family':<14}{'input sent as':>15}{'amplification':>15}"
          f"{'scatter of the bend equals a writing error of':>48}")
    for (name, volts), (amplification, equal) in stored().items():
        print(f"{name:<14}{'0 to ' + volts + ' V':>15}{amplification:>15.1f}{100 * equal:>47.0f}%")


if __name__ == "__main__":
    main()
