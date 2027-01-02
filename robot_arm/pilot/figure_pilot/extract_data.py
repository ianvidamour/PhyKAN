"""Collects the pilot's final runs, four for each network, into extracted_data/final_runs.tsv. Nothing is trained.

The runs were made by trial.py (standard networks), connections.py and deeper.py (PhyKAN and additive networks).
Run, from the main folder of the repository:   python robot_arm/pilot/figure_pilot/extract_data.py
"""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
# file, column with the kind of network, its value there, name in the figure, numbers of hidden layers that were tried
NETWORKS = (
    ("repeat.csv", "unit", "silu", "Standard SiLU", "2-4"),
    ("repeat.csv", "unit", "sigmoid", "Standard sigmoid", "2-4"),
    ("repeat.csv", "unit", "relu", "Standard ReLU", "2-4"),
    ("deeper_repeat_q.csv", "curve", "q", "PhyKAN, Q filter", "2-4"),
    ("connections_repeat.csv", "curve", "original", "PhyKAN, corner filter", "2"),
    ("connections_repeat.csv", "curve", "silu", "Additive SiLU", "2"),
    ("connections_repeat.csv", "curve", "sigmoid", "Additive sigmoid", "2"),
)
WORDS = {"two layers": 2, "three layers": 3, "four layers": 4}


def hidden_layers(layout):
    """From the name of a layout: "four layers", or the nodes of each hidden layer, as in "10-9-9-8, 2 curves"."""
    return WORDS[layout] if layout in WORDS else len(layout.split(",")[0].split("-"))


def main():
    lines = [("network", "hidden_layers", "layers_tried", "run", "test_error_m2", "median_distance_mm")]
    for file, column, kind, name, tried in NETWORKS:
        with open(RESULTS / file) as f:
            rows = [row for row in csv.DictReader(f) if row[column] == kind]
        assert [row["run"] for row in rows] == ["6", "7", "8", "9"], f"{name}: not the four final runs"
        for row in rows:
            lines.append((name, hidden_layers(row["layout"]), tried, row["run"], row["test"],
                          row["median_distance_mm"]))
    with open(HERE / "extracted_data" / "final_runs.tsv", "w", newline="") as f:
        csv.writer(f, delimiter="\t", lineterminator="\n").writerows(lines)


if __name__ == "__main__":
    main()
