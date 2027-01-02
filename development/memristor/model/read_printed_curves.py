"""Reads the curves printed in the paper's supplement (five small panels, one per setting of the unit) off the image
files, once, into printed_curves.tsv: for every curve the output voltage at every input voltage. Press Run.

Each panel has axes from 0 to 0.5 V (input) and from 0 to 0.15 V (output), and up to ten curves in the ten standard
colours of the plotting library. A curve is found by its colour; the grey one is left out, because grey cannot be told
from the edges of the black lines. Where two curves cross or cover each other, the points are left out.
"""
from pathlib import Path

import matplotlib.image as image
import numpy as np

FIGURES = Path.home() / "LaTeX" / "PhyKAN"      # the folder of the submitted manuscript; its files are only read
PANELS = ("R", "RS", "RL", "alpha", "Io")       # files <panel>_BP_impact.png
INPUT_AXIS, OUTPUT_AXIS = (0.0, 0.5), (0.0, 0.15)
COLOURS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
GREY = "#7f7f7f"
CLOSE = 0.06                                    # a pixel has a curve's colour if every channel is within this
TABLE = Path(__file__).resolve().parent / "printed_curves.tsv"


def on_white(picture):
    """The picture's colours over a white page (the files have a transparent background)."""
    if picture.shape[2] == 4:
        opaque = picture[..., 3:4]
        return picture[..., :3] * opaque + (1 - opaque)
    return picture[..., :3]


def frame(colours):
    """Pixel positions of the four sides of the axes: the long black lines."""
    dark = colours.max(axis=2) < 0.25
    columns = np.flatnonzero(dark.mean(axis=0) > 0.6)
    rows = np.flatnonzero(dark.mean(axis=1) > 0.6)
    return columns.min(), columns.max(), rows.min(), rows.max()


def curves(path):
    """{number of the curve: points [input, output]} of one panel."""
    colours = on_white(image.imread(path))
    left, right, top, bottom = frame(colours)
    found = {}
    for number, colour in enumerate(COLOURS, start=1):
        if colour == GREY:
            continue
        wanted = np.array([int(colour[k:k + 2], 16) / 255 for k in (1, 3, 5)])
        close = np.abs(colours - wanted).max(axis=2) < CLOSE
        close[:, :left + 4] = close[:, right - 3:] = False
        close[:top + 4] = close[bottom - 3:] = False
        points = []
        for column in range(left + 4, right - 3):
            rows = np.flatnonzero(close[:, column])
            if len(rows) >= 2 and np.diff(rows).max() <= 2 and len(rows) < 60:          # one clean crossing of the line
                volts_in = INPUT_AXIS[0] + (column - left) / (right - left) * (INPUT_AXIS[1] - INPUT_AXIS[0])
                volts_out = OUTPUT_AXIS[0] + (bottom - rows.mean()) / (bottom - top) * (OUTPUT_AXIS[1] - OUTPUT_AXIS[0])
                points.append((volts_in, volts_out))
        if len(points) > 40:
            found[number] = np.array(points)
    return found


def main():
    lines = ["panel\tcurve\tinput_volts\toutput_volts"]
    for panel in PANELS:
        found = curves(FIGURES / f"{panel}_BP_impact.png")
        print(f"panel {panel}: {len(found)} curves, {sum(len(points) for points in found.values())} points")
        for number, points in found.items():
            lines += [f"{panel}\t{number}\t{volts_in:.5f}\t{volts_out:.5f}" for volts_in, volts_out in points]
    TABLE.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
