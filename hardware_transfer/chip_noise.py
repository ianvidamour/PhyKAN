"""How much noise on the readings can a transferred network stand?

The chip of chip_errors.py, version "measured", with random noise on every reading of a node's sum: when the nodes are read
to correct their scale and mean, and at every step while the network balances the pole. The noise is independent at every
reading and has the same size at every node.
Volts: the input of the submitted set-up has a peak of 1.414 V and the reading is the mean of the rectified output, so a sum
of 1 on the board is 2 / pi x 1.414 = 0.90 V.
Run, from the main folder of the repository:
    python hardware_transfer/chip_noise.py fixed 19 1 10 6        (kind, parameters, networks 1 to 10, repeat 6)
"""
import sys

import numpy as np
import torch

from chip_errors import chip_with_errors
from transfer import SimulatedBoard, prepare, run, save, transfer

LEVELS = (0, 0.3, 1, 3, 10, 30)                 # millivolts, one standard deviation
VOLTS = 2 / np.pi * np.sqrt(2)                  # of a sum of 1 on the board

if __name__ == "__main__":
    kind, parameters = sys.argv[1:3]
    first, last, repeat = (int(v) for v in sys.argv[3:6])
    torch.set_num_threads(1)
    rows = []
    for number in range(first, last + 1):
        network, states, _, allowed, rng = prepare(kind, parameters, repeat, number)
        chip_rng = np.random.default_rng([9, repeat, number])
        chip = chip_with_errors(network, chip_rng)
        settings, _ = transfer(network, states, allowed, SimulatedBoard(network), rng)
        settings, _ = transfer(network, states, allowed, chip, rng, settings, chip.measure(chip_rng))
        falls = []
        for level in LEVELS:
            chip.noise = level / 1000 / VOLTS
            # the nodes are read with this noise
            _, corrections = transfer(network, states, allowed, chip, rng, settings)
            falls.append(run(network, network.starts, chip, settings, corrections)[0])
        rows.append((repeat, number, network.falls, *falls))
        print(f"{kind} {parameters} repeat {repeat} network {number}: falls: trained {network.falls}, "
              + ", ".join(f"{level} mV {n}" for level, n in zip(LEVELS, falls)), flush=True)
    save("chip_noise", f"{kind}_{parameters}_repeat{repeat}_networks{first}-{last}",
         ("repeat", "network", "falls_trained", *(f"falls_{level}mV" for level in LEVELS)), rows)
