"""Read a committed observation table (``extracted_data/*.tsv``) into plain dicts.

Every figure's ``make_figure.py`` reads only these tables — reducing raw data happens
once, in the figure's own producer, and the plotter derives every mean and band from the
stored individual observations. That contract is the same in every figure, so its reader
is defined once here rather than copied into each build (it previously appeared, byte for
byte, in five ``make_figure.py`` files and two panel renderers).

The format is deliberately dumb: tab-separated, a header row of column names, one row per
observation, and ``#`` comment lines carrying provenance. Values come back as STRINGS —
the caller converts, because only the caller knows which columns are ints, floats or
labels, and a reader that guessed would quietly turn a run label like ``007`` into ``7``.

Public API:
- ``read_rows(path)`` -> list of ``{column: value}`` dicts, one per data row
"""

from __future__ import annotations

from pathlib import Path


def read_rows(path: "str | Path") -> "list[dict[str, str]]":
    """Rows of one TSV table as dicts, skipping blank and ``#`` comment lines."""
    lines = [ln for ln in Path(path).read_text().splitlines()
             if ln.strip() and not ln.lstrip().startswith("#")]
    header = lines[0].split("\t")
    return [dict(zip(header, ln.split("\t"))) for ln in lines[1:]]
