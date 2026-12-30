#!/usr/bin/env python3
"""Does a PhyKAN with many layers learn? Test error against the number of hidden layers for the six functions, without
normalisation, with only the mean subtracted, and with the fixed rule: median over the networks, and the middle half of
them as a band. One figure for the networks with 2 filters per connection and one for those with 6."""

from __future__ import annotations

# ---- FigKit no-install import header. Keep before figkit imports. ----
import sys
from pathlib import Path

FIGURE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = FIGURE_DIR.parents[2]            # the project
_FIGKIT = _REPO_ROOT / "common" / "figkit"
if not (_FIGKIT / "figkit").is_dir():
    raise RuntimeError(f"Could not find FigKit in common/figkit from {__file__}")
sys.path.insert(0, str(_FIGKIT))
# ---------------------------------------------------------------------

from figkit import config, layout, plotting, style, tables  # noqa: E402
from figkit.palettes import COLORS  # noqa: E402

CONFIG = config.load(FIGURE_DIR)
style.apply_matplotlib_style()

TITLES = {"cosine": "Cosine map", "arm": "Three-link arm", "friedman": "Friedman 1",
          "wave": "Two-cycle sine", "bump": "Localised peak", "feedback": "Four inputs"}
LOWEST = 3e-4           # bottom of the vertical axis, the same in both figures, below every band
# Each version has its own symbol, so that the lines can be told apart without colour. The three colours were tested
# together for normal vision and the three common kinds of colour blindness.
LINES = {"none": ("No normalisation", COLORS["blue_black"], "^"),
         "mean_only": ("Mean subtracted", COLORS["ochre"], "s"),
         "fixed": ("Mean subtracted, rescaled", COLORS["teal"], "o")}


def read(filters):
    """{(function, version): {layers: relative error of each network}}; 1 = no better than always answering the mean."""
    found = {}
    for row in tables.read_rows(FIGURE_DIR / "extracted_data" / "final_networks.tsv"):
        if int(row["filters"]) == filters and row["version"] in LINES:
            networks = found.setdefault((row["function"], row["version"]), {})
            networks.setdefault(int(row["layers"]), []).append(float(row["error"]) / float(row["constant_error"]))
    return found


def draw(filters):
    errors = read(filters)
    fig = layout.new_figure(CONFIG)
    grid = layout.grid(fig, CONFIG["layout"])
    axes = {}
    for place, (function, title) in enumerate(TITLES.items()):
        ax = fig.add_subplot(grid[place // 3, place % 3])
        for version, (label, color, marker) in LINES.items():
            networks = errors.get((function, version), {})
            layers = sorted(networks)
            bands = [plotting.median_band(networks[n]) for n in layers]
            plotting.draw_band(ax, layers, [b[0] for b in bands], [b[1] for b in bands], [b[2] for b in bands],
                               color=color, label=label, marker=marker)
            print(f"{filters} filters  {function:9s} {version:10s} networks per point: {[len(networks[n]) for n in layers]}"
                  f"  lowest point of the band {min(b[1] for b in bands):.1e}")
        ax.axhline(1, color=COLORS["blue_black"], lw=style.PLOT_STYLE["reference_lw"], ls=":", zorder=1)
        ax.set_yscale("log")
        ax.set_ylim(LOWEST, 2)
        ax.set_xlim(0.5, 12.5)
        ax.set_xticks([1, 2, 3, 4, 6, 12])
        ax.set_title(title)
        if place >= 3:
            ax.set_xlabel("Hidden layers")
        if place % 3 == 0:
            ax.set_ylabel("Relative test error")
        ax.set_axisbelow(True)
        ax.grid(True, axis="y", color=style.PLOT_STYLE["grid_color"], lw=style.PLOT_STYLE["grid_lw"],
                alpha=style.PLOT_STYLE["grid_alpha"])
        ax.spines[["top", "right"]].set_visible(False)
        axes["abcdef"[place]] = ax
    axes["c"].legend(**{**style.LEGEND, "loc": "lower left"})      # no data in this corner
    layout.place_panel_letters(fig, axes)
    layout.check_label_gutters(fig)
    layout.check_nature_dimensions(fig)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURE_DIR / "outputs" / f"{FIGURE_DIR.name}_{filters}_filters.{ext}", facecolor="white")


def main():
    for filters in CONFIG["data"]["filters"]:
        draw(filters)


if __name__ == "__main__":
    main()
