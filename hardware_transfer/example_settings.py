"""Writes example_settings.tsv: the settings of one network, to try on the board. PhyKAN 4-1-1-1 with the
adjustable-sharpness filter (19 parameters, repeat 6, network 1), transferred to a perfect board.
Run, from the main folder of the repository:  python hardware_transfer/example_settings.py
"""
import numpy as np

from transfer import HERE, SimulatedBoard, judge, prepare, transfer

network, states, others, allowed, rng = prepare("adjustable", 19, 6, 1)
board = SimulatedBoard(network)
settings, corrections = transfer(network, states, allowed, board, rng)
falls, error = judge(network, others, board, settings, corrections)
print(f"falls {falls} of {len(network.starts)}, error of the action {error:.3f}% of the full force")

rows = []
for layer, (filters, chosen) in enumerate(zip(network.filters, settings)):
    scale, mean = corrections[layer]
    for trained, row, options in zip(filters, chosen, allowed[layer]):
        product, c2, c3, c4 = options.row(row[1], row[2])[2:]
        ca = max(c for c in range(1, 256) if product % c == 0 and product / c <= 255 and c * c <= product)
        cb = product / ca
        k = row[3] / (2 * np.pi)
        assert np.isclose(k * np.sqrt(c2 * c3 / (ca * cb)), row[1]) and np.isclose(np.sqrt(c2 * ca * cb / c3) / c4, row[2])
        rows.append((len(rows) + 1, layer + 1, *trained[:3], *row[:3], row[3] / 1e6, ca, cb, c2, c3, c4, scale, mean))
header = ("filter", "layer", "trained_gain", "trained_centre_Hz", "trained_Q", "board_gain", "board_centre_Hz", "board_Q",
          "clock_MHz", "CA", "CB", "C2", "C3", "C4", "divide_sum_by", "then_subtract")
np.savetxt(HERE / "example_settings.tsv", rows, delimiter="\t", comments="", fmt="%.6g", header="\t".join(header))
