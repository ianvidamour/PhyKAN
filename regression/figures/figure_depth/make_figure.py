#!/usr/bin/env python3
"""Does a PhyKAN with many layers learn? Test error against the number of hidden layers for the six functions, without
normalisation and with the fixed rule: median over the networks, and the middle half of them as a band."""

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
LINES = {"none": ("No normalisation", COLORS["medium_gray"]), "fixed": ("Fixed rule", COLORS["teal"])}


def read():
    """{(function, version): {layers: relative error of each network}}; 1 = no better than always answering the mean."""
    found = {}
    for row in tables.read_rows(FIGURE_DIR / "extracted_data" / "final_networks.tsv"):
        if int(row["filters"]) == CONFIG["data"]["filters"] and row["version"] in LINES:
            networks = found.setdefault((row["function"], row["version"]), {})
            networks.setdefault(int(row["layers"]), []).append(float(row["error"]) / float(row["constant_error"]))
    return found


def main():
    errors = read()
    fig = layout.new_figure(CONFIG)
    grid = layout.grid(fig, CONFIG["layout"])
    axes = {}
    for place, (function, title) in enumerate(TITLES.items()):
        ax = fig.add_subplot(grid[place // 3, place % 3])
        for version, (label, color) in LINES.items():
            networks = errors.get((function, version), {})
            layers = sorted(networks)
            bands = [plotting.median_band(networks[n]) for n in layers]
            plotting.draw_band(ax, layers, [b[0] for b in bands], [b[1] for b in bands], [b[2] for b in bands],
                               color=color, label=label)
            print(f"{function:9s} {version:6s} networks per point: {[len(networks[n]) for n in layers]}")
        ax.axhline(1, color=COLORS["blue_black"], lw=style.PLOT_STYLE["reference_lw"], ls=":", zorder=1)
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 2)
        ax.set_xlim(0.5, 12.5)
        ax.set_xticks([1, 2, 3, 4, 6, 12])
        ax.set_title(title)
        if place >= 3:
            ax.set_xlabel("Hidden layers")
        if place % 3 == 0:
            ax.set_ylabel("Relative test error")
        ax.grid(True, axis="y", color=style.PLOT_STYLE["grid_color"], lw=style.PLOT_STYLE["grid_lw"],
                alpha=style.PLOT_STYLE["grid_alpha"])
        ax.spines[["top", "right"]].set_visible(False)
        axes["abcdef"[place]] = ax
    axes["a"].legend(**{**style.LEGEND, "loc": "upper left", "bbox_to_anchor": (0.0, 0.93)})
    layout.place_panel_letters(fig, axes)
    layout.check_label_gutters(fig)
    layout.check_nature_dimensions(fig)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURE_DIR / "outputs" / f"{FIGURE_DIR.name}.{ext}", facecolor="white")


if __name__ == "__main__":
    main()
