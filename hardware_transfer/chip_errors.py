"""The transfer to a simulated chip whose filters are not exactly what was asked for.

Every filter multiplies its settings by random factors that the algorithm does not see. One standard deviation:
  corner or centre   0.5%   published: 0.25 to 0.72% at 40 kHz (Baccigalupi and Liccardo, IMEKO TC4 2007, table 2;
                            the chip before ours)
  gain               1%     published: "some 1%" while the output stays within 1 V (same paper)
  sharpness          1%     ASSUMED: no published value found
Three versions of the transfer:
  loaded     the settings and corrections calculated for a perfect chip, nothing read on this one
  re-read    the same settings; every node is read on the chip, to correct its scale and mean
  measured   the filters are swept first and the annealing uses their real curves; then the nodes are read
Run, from the main folder of the repository:
    python hardware_transfer/chip_errors.py fixed 19 1 10 6       (kind, parameters, networks 1 to 10, repeat 6)
"""
import sys

import numpy as np
import torch

from transfer import SimulatedBoard, judge, prepare, save, transfer

ERRORS = {"fixed": (0.01, 0.005, 0.005), "adjustable": (0.01, 0.005, 0.01)}     # gain, then the two other settings


def chip_with_errors(network, rng, noise=0.0):
    errors = [np.exp(np.array(ERRORS[network.kind]) * rng.normal(size=(len(f), 3))) for f in network.filters]
    return SimulatedBoard(network, errors, noise, rng)


if __name__ == "__main__":
    kind, parameters = sys.argv[1:3]
    first, last, repeat = (int(v) for v in sys.argv[3:6])
    torch.set_num_threads(1)
    rows = []
    for number in range(first, last + 1):
        network, states, others, allowed, rng = prepare(kind, parameters, repeat, number)
        chip_rng = np.random.default_rng([9, repeat, number])
        chip = chip_with_errors(network, chip_rng)
        settings, corrections = transfer(network, states, allowed, SimulatedBoard(network), rng)
        versions = {"loaded": (settings, corrections),
                    "re-read": transfer(network, states, allowed, chip, rng, settings),
                    "measured": transfer(network, states, allowed, chip, rng, settings, chip.measure(chip_rng))}
        falls, errors = zip(*(judge(network, others, chip, *version) for version in versions.values()))
        rows.append((repeat, number, network.falls, *falls, *errors))
        print(f"{kind} {parameters} repeat {repeat} network {number}: falls: trained {network.falls}, "
              + ", ".join(f"{name} {n} ({e:.3f}%)" for name, n, e in zip(versions, falls, errors)), flush=True)
    save("chip_errors", f"{kind}_{parameters}_repeat{repeat}_networks{first}-{last}",
         ("repeat", "network", "falls_trained", "falls_loaded", "falls_reread", "falls_measured",
          "error_loaded", "error_reread", "error_measured"), rows)
