"""Stores the paper's trained copy of the circuit as plain numbers, once, in trained_copy.npz. Press Run.

The copy is the network of the submitted paper that imitates the memristor unit: 6 inputs (the input voltage and five
numbers between 0 and 1 for the settings RL, R, Rs, alpha and I0), two hidden layers of 125 units with the rectifier,
one output (the output voltage). Its file is "MemKAN/MemdiodeMLP, 125 nodes.pt" in the paper's published repository,
kept in that repository's large-file store (71,689 bytes, sha256 4b653c1f...3eba12). Put that file beside this program
as trained_copy.pt; it is read as numbers only, no code in it is run, and it need not be kept afterwards.
"""
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "trained_copy.pt"
NUMBERS = HERE / "trained_copy.npz"


def main():
    torch.serialization.add_safe_globals([torch.nn.Sequential, torch.nn.Linear, torch.nn.ReLU])
    copy = torch.load(SOURCE, map_location="cpu", weights_only=True)
    layers = [layer for layer in copy if isinstance(layer, torch.nn.Linear)]
    assert [tuple(layer.weight.shape) for layer in layers] == [(125, 6), (125, 125), (1, 125)]
    stored = {}
    for number, layer in enumerate(layers, start=1):
        stored[f"weights_{number}"] = layer.weight.detach().numpy()
        stored[f"offsets_{number}"] = layer.bias.detach().numpy()
    np.savez(NUMBERS, **stored)
    print(f"stored {sum(values.size for values in stored.values()):,} numbers in {NUMBERS.name}")


if __name__ == "__main__":
    main()
