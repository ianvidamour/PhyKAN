"""Stage one: which memristor networks go to stage two, in each family of functions. The rules are those of
fourier/choose.py, and the work is done by its functions: the best at 10,000 iterations, those tied with it, and those
that are the best or tied at a shorter budget; validation errors only.

    python development/memristor/paper_unit/keep.py                    with --positive: the version with positive voltages only

It writes two tables to figures/figure_memristor/extracted_data/: candidates.tsv (all) and winners.tsv (the kept ones).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parents[2] / "fourier")]             # the repository, and the Fourier study

from choose import CANDIDATE_COLUMNS, WINNER_COLUMNS, choose_kind, validation               # noqa: E402
from development.memristor.paper_unit.networks import model, models                                # noqa: E402
from development.memristor.paper_unit.run import RESULTS, tables_of                                   # noqa: E402
from smoothness.models import LAYERS_WORD                                   # noqa: E402
from smoothness.run import FAMILIES, MEMBERS                                # noqa: E402


def category(name):
    """The kind and the hidden layers in words."""
    network = model(name)
    kind = "PhyKAN, memristor, positive voltages" if network.positive else "PhyKAN, memristor"
    return kind + LAYERS_WORD[len(network.hidden)]


def write_table(folder, name, columns, rows):
    """One line per row, the values separated by tabs."""
    lines = ["\t".join(str(value) for value in row) for row in [columns, *rows]]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text("\n".join(lines) + "\n")


def main(positive):
    candidates, winners, warnings = [], [], []
    for alpha in FAMILIES:
        found = {network: validation(RESULTS, alpha, network, MEMBERS["choose"]) for network in models(positive)}
        for table, more in zip((candidates, winners, warnings), choose_kind(alpha, found)):
            table += more
    for row in candidates + winners:
        row[1] = category(row[2])                                           # choose.py knows only the filters
    write_table(tables_of(positive), "candidates.tsv", CANDIDATE_COLUMNS, candidates)
    write_table(tables_of(positive), "winners.tsv", WINNER_COLUMNS, winners)
    for row in winners:
        print("\t".join(str(value) for value in row))
    if warnings:
        print("\nKept with the best rate at the edge of the rates run:\n" + "\n".join(warnings))


if __name__ == "__main__":
    main("--positive" in sys.argv)
