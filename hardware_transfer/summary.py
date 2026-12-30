"""The tables of README.md, from results/.  Run:  python hardware_transfer/summary.py"""
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
SHAPES = {13: "4-1", 16: "4-1-1", 19: "4-1-1-1"}


def read(test, kind, parameters):
    files = sorted((RESULTS / test).glob(f"{kind}_{parameters}_*.tsv"))
    names = files[0].read_text().splitlines()[0].split("\t")
    data = np.concatenate([np.loadtxt(file, skiprows=1, ndmin=2) for file in files])
    assert len({(row[0], row[1]) for row in data}) == len(data), "a network is there twice"
    return names, data


for test in ("perfect", "chip_errors", "chip_noise"):
    print(f"\n{test}: networks that never fell before the transfer and fall at least once in 500 starts after it")
    total, count = 0, 0
    for kind in ("fixed", "adjustable"):
        for parameters, shape in SHAPES.items():
            names, data = read(test, kind, parameters)
            never = data[data[:, 2] == 0]
            falls = [i for i, name in enumerate(names) if name.startswith("falls") and name != "falls_trained"]
            errors = [i for i, name in enumerate(names) if name.startswith("error")]
            lost = np.array([(never[:, i] > 0).sum() for i in falls])
            total, count = total + lost, count + len(never)
            print(f"  {kind:10s} {shape:8s} {len(data)} networks, {len(never)} never fell | "
                  + "  ".join(f"{names[i][6:]} {n}" for i, n in zip(falls, lost))
                  + "".join(f" | {names[i]} {np.median(data[:, i]):.3f}% (95%: {np.quantile(data[:, i], 0.95):.3f}%)" for i in errors))
    print(f"  all        {count} never fell | " + "  ".join(f"{names[i][6:]} {n}" for i, n in zip(falls, total)))
